//! Prompt-lookup ("copy from context") drafter.
//!
//! On file rewrites and code edits the model often re-emits spans that are already in the context. This drafter
//! finds the longest earlier occurrence of the most recent tokens and proposes the tokens that followed it as a
//! chain, which the normal tree-verify pass checks in one step. It is CPU-only and deterministic; the verifier
//! samples its own token at every row, so a wrong draft only costs the rows it occupied, never correctness.
//!
//! Index: every window of `min_ngram` tokens is hashed; `head` maps the hash to the most recent end position and
//! `prev` links each position to the previous one with the same hash (a per-hash singly linked list). A query is
//! one hash lookup plus a bounded walk of that list; candidates are verified against the real tokens (so hash
//! collisions and stale entries can never yield a wrong draft) and the match is extended backwards up to
//! `max_ngram`. The index is maintained incrementally: [`PromptLookup::propose`] only hashes tokens appended since
//! the last call, and unwinds entries when the history was truncated or rewritten.

use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
};

use crate::{
    backends::common::gpu_types::trie::TrieNode,
    encodable_block::sampling::PRng,
    engine::prompt_lookup_config::{DEEP_ADAPTIVE_START_DRAFT, DeepVerifyConfig, PromptLookupConfig},
};

const NONE: u32 = u32::MAX;
/// Candidates examined per query. Bounds the worst case on highly repetitive text.
const MAX_CANDIDATES: usize = 256;
/// Tail length compared to detect that the history changed under the index (see `sync`).
const TAIL_CHECK: usize = 32;

/// `head` keys are already well-mixed hashes, so hashing them again would be wasted work.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(
        &mut self,
        bytes: &[u8],
    ) {
        for &byte in bytes {
            self.0 = (self.0 << 8) | byte as u64;
        }
    }

    fn write_u64(
        &mut self,
        value: u64,
    ) {
        self.0 = value;
    }
}

fn window_hash(window: &[u64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &token in window {
        hash = (hash.rotate_left(5) ^ token).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    hash ^ (hash >> 29)
}

pub struct PromptLookup {
    config: PromptLookupConfig,
    /// The tokens that are indexed. Lets the index unwind itself when the history shrinks.
    mirror: Vec<u64>,
    /// Window hash -> most recent end position (index of the window's last token).
    head: HashMap<u64, u32, BuildHasherDefault<IdentityHasher>>,
    /// `prev[end]` = the previous end position with the same window hash, or `NONE`. One entry per mirrored token.
    prev: Vec<u32>,
}

impl PromptLookup {
    pub fn new(config: PromptLookupConfig) -> Self {
        Self {
            config: config.sanitized(),
            mirror: Vec::new(),
            head: HashMap::default(),
            prev: Vec::new(),
        }
    }

    /// Proposes up to `max_draft` tokens that follow the longest earlier occurrence (ties: most recent) of the
    /// last tokens of `tokens`. The returned tokens come AFTER `tokens.last()` (it is not repeated). Returns an empty vec when there is no match of at least `min_ngram` tokens or fewer than
    /// `min_draft_tokens` tokens can be proposed.
    ///
    /// `tokens` must be the full history; the call is incremental in the usual append-only case.
    #[allow(dead_code)] // convenience wrapper over `propose_match`, used by tests
    pub fn propose(
        &mut self,
        tokens: &[u64],
        max_draft: usize,
    ) -> Vec<u64> {
        self.propose_match(tokens, max_draft).map(|(draft, _)| draft).unwrap_or_default()
    }

    /// Like [`Self::propose`], but also returns the length of the suffix match the draft follows (at most
    /// `max_ngram`), so callers can gate on match quality. `None` when there is no draft.
    pub fn propose_match(
        &mut self,
        tokens: &[u64],
        max_draft: usize,
    ) -> Option<(Vec<u64>, usize)> {
        let (min_ngram, max_ngram, min_draft) =
            (self.config.min_ngram, self.config.max_ngram, self.config.min_draft_tokens);
        // Positions are u32; a history beyond that is never indexed (lookup silently off).
        if tokens.len() >= NONE as usize {
            return None;
        }
        self.sync(tokens);
        let n = tokens.len();
        if max_draft < min_draft || n <= min_ngram {
            return None;
        }

        let query = window_hash(&tokens[n - min_ngram..]);
        let mut candidate = self.head.get(&query).copied().unwrap_or(NONE);
        let mut best: Option<(usize, usize)> = None; // (match_len, end position)
        let mut walked = 0;
        while candidate != NONE && walked < MAX_CANDIDATES {
            let end = candidate as usize;
            candidate = self.prev[end];
            // The query's own window is indexed too (end == n - 1) and is not a prior occurrence.
            if end + 1 >= n {
                continue;
            }
            walked += 1;
            // Tokens available after this occurrence; occurrences too close to the end cannot meet the minimum.
            if (n - end - 1).min(max_draft) < min_draft {
                continue;
            }
            let match_len = (0..max_ngram.min(end + 1)).take_while(|&i| tokens[end - i] == tokens[n - 1 - i]).count();
            if match_len < min_ngram {
                continue; // hash collision or stale entry
            }
            // Strictly longer only: the list is walked newest-first, so ties keep the most recent.
            if best.is_none_or(|(len, _)| match_len > len) {
                best = Some((match_len, end));
                if match_len == max_ngram {
                    break;
                }
            }
        }

        let (match_len, end) = best?;
        let start = end + 1;
        Some((tokens[start..(start + max_draft).min(n)].to_vec(), match_len))
    }

    /// Indexes `tokens` ahead of the next [`Self::propose`] (e.g. right after a prefill is submitted, while the
    /// GPU is busy). Same incremental semantics as `propose`.
    pub fn sync_tokens(
        &mut self,
        tokens: &[u64],
    ) {
        if tokens.len() < NONE as usize {
            self.sync(tokens);
        }
    }

    /// Number of tokens currently indexed.
    #[allow(dead_code)] // observability helper used by tests
    pub fn indexed_len(&self) -> usize {
        self.mirror.len()
    }

    pub fn config(&self) -> &PromptLookupConfig {
        &self.config
    }

    /// Brings the index in line with `tokens`: unwinds entries of any part of the history that is gone or
    /// changed, then indexes the new tail.
    fn sync(
        &mut self,
        tokens: &[u64],
    ) {
        let keep = self.common_prefix(tokens);
        self.truncate(keep);
        self.append(&tokens[keep..]);
    }

    /// Length of the indexed prefix that is still valid for `tokens`. The history only ever grows by appending
    /// and shrinks by truncation, so comparing the tail of the shorter side is enough in practice (and keeps the
    /// per-pass cost independent of the history size); on a tail mismatch the full prefix is compared. A change
    /// hidden from the tail check could only stale the index, never corrupt a draft: candidates are verified
    /// against the real tokens.
    fn common_prefix(
        &self,
        tokens: &[u64],
    ) -> usize {
        let shared = self.mirror.len().min(tokens.len());
        let tail = shared.min(TAIL_CHECK);
        if self.mirror[shared - tail..shared] == tokens[shared - tail..shared] {
            return shared;
        }
        self.mirror.iter().zip(tokens).take_while(|(a, b)| a == b).count()
    }

    fn truncate(
        &mut self,
        keep: usize,
    ) {
        let min_ngram = self.config.min_ngram;
        // Newest first: each position is the head of its list, so unlinking is a pop.
        for end in (keep..self.mirror.len()).rev() {
            if end + 1 < min_ngram {
                continue;
            }
            let hash = window_hash(&self.mirror[end + 1 - min_ngram..=end]);
            match self.prev[end] {
                NONE => {
                    self.head.remove(&hash);
                },
                previous => {
                    self.head.insert(hash, previous);
                },
            }
        }
        self.mirror.truncate(keep);
        self.prev.truncate(keep);
    }

    fn append(
        &mut self,
        new_tokens: &[u64],
    ) {
        let min_ngram = self.config.min_ngram;
        self.mirror.reserve(new_tokens.len());
        self.prev.reserve(new_tokens.len());
        self.head.reserve(new_tokens.len());
        for &token in new_tokens {
            self.mirror.push(token);
            let end = self.mirror.len() - 1;
            if end + 1 < min_ngram {
                self.prev.push(NONE);
                continue;
            }
            let hash = window_hash(&self.mirror[end + 1 - min_ngram..=end]);
            self.prev.push(self.head.insert(hash, end as u32).unwrap_or(NONE));
        }
    }
}

/// Samples before the adaptive gate trusts the lookup EWMA.
const GATE_WARMUP_PASSES: u32 = 4;
/// While lookup is being declined, it is tried again after this many declined opportunities.
const GATE_PROBE_INTERVAL: u32 = 32;
const GATE_EWMA_ALPHA: f64 = 0.2;
/// A draft at least this many times the DFlash EWMA is used even when lookup's own EWMA is lower.
const GATE_LONG_DRAFT_FACTOR: f64 = 2.0;

/// Decides, per pass, whether a lookup draft replaces the DFlash tree. Pure and deterministic; it only chooses
/// WHICH drafter proposes, the target verify stays exact either way.
///
/// 1. Match-quality gate: the suffix match must be at least `min_match` long, or have reached `max_ngram`.
/// 2. Adaptive gate: EWMAs (alpha 0.2) of tokens emitted per pass are kept for lookup passes and DFlash passes.
///    After [`GATE_WARMUP_PASSES`] lookup passes, lookup is used only if its EWMA >= DFlash's, or the draft is
///    long (>= 2x DFlash's EWMA); otherwise DFlash runs, except that lookup is re-probed every
///    [`GATE_PROBE_INTERVAL`] declined opportunities so it can recover.
#[derive(Debug, Clone)]
pub struct LookupGate {
    min_match: usize,
    max_ngram: usize,
    lookup_ewma: Option<f64>,
    dflash_ewma: Option<f64>,
    lookup_samples: u32,
    declined: u32,
}

fn ewma(
    current: &mut Option<f64>,
    sample: usize,
) {
    let sample = sample as f64;
    *current = Some(match *current {
        Some(previous) => previous + GATE_EWMA_ALPHA * (sample - previous),
        None => sample,
    });
}

impl LookupGate {
    pub fn new(config: &PromptLookupConfig) -> Self {
        let config = config.sanitized();
        Self {
            min_match: config.min_match,
            max_ngram: config.max_ngram,
            lookup_ewma: None,
            dflash_ewma: None,
            lookup_samples: 0,
            declined: 0,
        }
    }

    /// Whether a lookup draft of `draft_len` tokens following a `match_len` suffix match should replace DFlash.
    pub fn should_use(
        &mut self,
        match_len: usize,
        draft_len: usize,
    ) -> bool {
        if match_len < self.min_match && match_len < self.max_ngram {
            return false;
        }
        if self.lookup_samples < GATE_WARMUP_PASSES {
            return true;
        }
        let (Some(lookup), Some(dflash)) = (self.lookup_ewma, self.dflash_ewma) else {
            return true;
        };
        if lookup >= dflash || draft_len as f64 >= GATE_LONG_DRAFT_FACTOR * dflash {
            return true;
        }
        self.declined += 1;
        if self.declined >= GATE_PROBE_INTERVAL {
            self.declined = 0;
            return true;
        }
        false
    }

    /// Tokens emitted by a finished lookup pass (accepted draft tokens plus the bonus token).
    pub fn observe_lookup(
        &mut self,
        tokens_emitted: usize,
    ) {
        self.lookup_samples = self.lookup_samples.saturating_add(1);
        ewma(&mut self.lookup_ewma, tokens_emitted);
    }

    /// Tokens emitted by a finished DFlash tree pass.
    pub fn observe_dflash(
        &mut self,
        tokens_emitted: usize,
    ) {
        ewma(&mut self.dflash_ewma, tokens_emitted);
    }
}

/// Lays out `root` followed by `draft` as a chain trie, padded to `batch_size` rows, byte-for-byte like the
/// `linearize_chain` kernel that DFlash's argmax path uses (DFS preorder; `trie_end` is the last chain row;
/// padding rows have `trie_start == u32::MAX`). `root` is the previous pass's sampled token. A draft longer than
/// `batch_size - 1` is truncated. Seeds (only when `stochastic`) are `PRng::derive(root_position + depth)`, zero
/// on padding rows, as the kernel emits them.
///
/// Returns `(nodes, token_ids, seeds)`, each `batch_size` long (`seeds` is `None` unless `stochastic`).
pub fn build_chain(
    root: u64,
    draft: &[u64],
    batch_size: usize,
    prng_seed: u64,
    root_position: u32,
    stochastic: bool,
) -> (Vec<TrieNode>, Vec<u32>, Option<Vec<u64>>) {
    let chain = (draft.len() + 1).min(batch_size);
    let prng = PRng::new(prng_seed);
    let mut nodes = Vec::with_capacity(batch_size);
    let mut token_ids = Vec::with_capacity(batch_size);
    let mut seeds = stochastic.then(|| Vec::with_capacity(batch_size));
    for row in 0..batch_size {
        if row < chain {
            nodes.push(TrieNode {
                trie_start: row as u32,
                trie_end: (chain - 1) as u32,
                height: row as u32,
                parent: row as i32 - 1,
            });
            let token = if row == 0 {
                root
            } else {
                draft[row - 1]
            };
            token_ids.push(token as u32);
            if let Some(seeds) = seeds.as_mut() {
                seeds.push(prng.derive(root_position as u64 + row as u64));
            }
        } else {
            nodes.push(TrieNode {
                trie_start: u32::MAX,
                trie_end: 0,
                height: 0,
                parent: -1,
            });
            token_ids.push(0);
            if let Some(seeds) = seeds.as_mut() {
                seeds.push(0);
            }
        }
    }
    (nodes, token_ids, seeds)
}

/// Decides the final draft chain for a lookup pass from a draft proposed with `max_draft = ask_max` (see
/// [`deep_ask_max`]). Returns `true` when the pass is "deep" (the chain is longer than `normal_max` draft tokens);
/// returns `None` when there is no usable draft.
///
/// Without `deep`, or when the suffix match is shorter than `deep.min_match`, the draft is cut to `normal_max`,
/// which is exactly what `PromptLookup::propose_match(.., normal_max)` would have returned (the candidate filter and
/// the draft slice only depend on `max_draft` through `min(.., max_draft)`), so the flag cannot change shallow passes.
pub fn plan_lookup_draft(
    draft: &mut Vec<u64>,
    match_len: usize,
    normal_max: usize,
    min_draft_tokens: usize,
    deep: Option<&DeepVerifyConfig>,
) -> Option<bool> {
    let go_deep = deep.is_some_and(|deep| match_len >= deep.min_match) && draft.len() > normal_max;
    if !go_deep {
        draft.truncate(normal_max);
        if normal_max < min_draft_tokens || draft.len() < min_draft_tokens {
            return None;
        }
    }
    Some(go_deep)
}

/// The `max_draft` to ask [`PromptLookup::propose_match`] for: the normal limit, or the deep limit (bounded by the
/// context left: the chain, root included, must fit) when that is larger.
pub fn deep_ask_max(
    normal_max: usize,
    deep: Option<&DeepVerifyConfig>,
    remaining_context: Option<u32>,
) -> usize {
    let Some(deep) = deep else {
        return normal_max;
    };
    let fits = remaining_context.map_or(usize::MAX, |remaining| (remaining as usize).saturating_sub(1));
    normal_max.max(deep.max_draft.min(fits))
}

/// Adaptive deep cap: starts at `DEEP_ADAPTIVE_START_DRAFT` (bounded by `max_draft`) and grows `c -> 2c + 1` after
/// each lookup pass that drafted at least `cap` tokens and had all of them accepted, up to `max_draft`; any other
/// pass resets it. "At least `cap`" rather than "was deep": when the normal draft limit is already `>= cap` a pass at
/// the cap is not deep, and the cap must still be able to grow past it. Pure state, no I/O.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepRamp {
    cap: usize,
    max_draft: usize,
}

impl DeepRamp {
    pub fn new(max_draft: usize) -> Self {
        Self {
            cap: DEEP_ADAPTIVE_START_DRAFT.min(max_draft),
            max_draft,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The config to plan the next pass with: `base` with `max_draft` = current cap.
    pub fn config(
        &self,
        base: &DeepVerifyConfig,
    ) -> DeepVerifyConfig {
        DeepVerifyConfig {
            max_draft: self.cap,
            ..*base
        }
    }

    /// Called once per resolved pass, before the next pass is planned: `draft_len` = lookup draft tokens the pass
    /// carried (0 = not a lookup pass), `accepted` = how many of them the target accepted.
    pub fn observe(
        &mut self,
        draft_len: usize,
        accepted: usize,
    ) {
        let full_at_cap = draft_len > 0 && draft_len >= self.cap && accepted >= draft_len;
        self.cap = if full_at_cap {
            (2 * self.cap + 1).min(self.max_draft)
        } else {
            DEEP_ADAPTIVE_START_DRAFT.min(self.max_draft)
        };
    }
}

/// Number of buckets in [`LookupStats::accepted_run_histogram`]: runs `0..=7`, then `8+`.
pub const LOOKUP_RUN_BUCKETS: usize = 9;

/// Per-request prompt-lookup counters, kept next to the engine's shared `TokenStreamMetrics` (whose fields are part
/// of the public stats contract) so measuring deep verify does not change that contract.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LookupStats {
    pub passes: u32,
    pub deep_passes: u32,
    pub proposed: u32,
    pub accepted: u32,
    pub deep_proposed: u32,
    pub deep_accepted: u32,
    /// `accepted_run_histogram[n]` = lookup passes that accepted `n` draft tokens (the last bucket is `n >= 8`).
    pub accepted_run_histogram: [u32; LOOKUP_RUN_BUCKETS],
}

impl LookupStats {
    /// Records one resolved lookup pass that proposed `proposed` draft tokens and accepted `accepted` of them.
    pub fn record(
        &mut self,
        proposed: usize,
        accepted: usize,
        deep: bool,
    ) {
        self.passes += 1;
        self.proposed += proposed as u32;
        self.accepted += accepted as u32;
        if deep {
            self.deep_passes += 1;
            self.deep_proposed += proposed as u32;
            self.deep_accepted += accepted as u32;
        }
        self.accepted_run_histogram[accepted.min(LOOKUP_RUN_BUCKETS - 1)] += 1;
    }

    /// Mean accepted draft tokens per lookup pass (0 without passes).
    pub fn mean_accepted_run(&self) -> f64 {
        if self.passes == 0 {
            0.0
        } else {
            f64::from(self.accepted) / f64::from(self.passes)
        }
    }

    /// One log line, `None` when no lookup pass ran.
    pub fn summary(&self) -> Option<String> {
        if self.passes == 0 {
            return None;
        }
        let histogram = self.accepted_run_histogram.iter().map(|count| count.to_string()).collect::<Vec<_>>().join(",");
        Some(format!(
            "lookup passes={} accepted={}/{} mean_run={:.2} deep_passes={} deep_accepted={}/{} run_histogram[0..=8+]=[{histogram}]",
            self.passes,
            self.accepted,
            self.proposed,
            self.mean_accepted_run(),
            self.deep_passes,
            self.deep_accepted,
            self.deep_proposed,
        ))
    }
}

#[cfg(test)]
#[path = "../../unit/speculators/prompt_lookup_test.rs"]
mod tests;
