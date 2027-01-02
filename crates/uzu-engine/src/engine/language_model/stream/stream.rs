use std::{
    iter::{once, repeat_n},
    mem,
    range::Range,
    sync::Arc,
    time::Instant,
};

use futures::executor::block_on;
#[cfg(all(feature = "ane", target_os = "macos"))]
use half::bf16;
use shoji::{traits::backend::chat_token::TokenStreamMetrics, types::session::vision::VisionImage};

use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, Context, CpuBuffer,
        DeviceCapabilities, GlobalBufferCpuGpu, GpuBuffer,
        capture_matcher::{CAPTURE_MATCHER, CaptureMatcherSpan},
        gpu_types::trie::TrieNode as TrieNodeGpu,
        kernel::ContextRingUpdateKernel,
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        decoder::{DecoderEncodeOutput, DecoderError},
        sampling::SamplingMethod,
        vision::model::VisionEncodeError,
    },
    engine::{
        language_model::{
            LanguageModel,
            grammar::Grammar,
            state::LanguageModelState,
            stream::{LanguageModelInput, LanguageModelStreamError, LanguageModelStreamOptions},
        },
        prompt_lookup_config::{
            DeepVerifyConfig, cap_deep_verify_to_tree, deep_verify_adaptive, deep_verify_config, prompt_lookup_config,
        },
        radix_cache::{CheckpointAnchorKind, HybridPrefixCoordinator},
        restore_point_config::{prompt_restore_boundary, prompt_restore_point_enabled},
        spec_depth_config::spec_depth_control_enabled_for_budget,
    },
    speculators::{
        depth_controller::{DepthController, DepthStats},
        dflash_tfm::{DFlashTfmTreeShape, TreeDraft},
        prompt_lookup::{
            DeepRamp, LookupGate, LookupStats, PromptLookup, build_chain, deep_ask_max, plan_lookup_draft,
        },
    },
    trie,
    utils::{
        size_for_shape::size_for_shape,
        timestamps::{CpuSpan, TimestampSender, record, wait},
    },
};

pub struct LanguageModelStream<'a, B: Backend> {
    submitter: StreamEnqueuer<'a, B>,
    job: Option<GenerationJob<B>>,
    emitting: Option<(ResolvedJob<B>, usize)>,
}

/// Caps the number of tokens generated inside `<think>...</think>` by forcing a `</think>` once the cap is reached.
///
/// Limits:
/// - The cap is soft by up to one speculative pass: tokens accepted in the same pass that crosses the cap
///   are all counted, so a thinking block can exceed `max_thinking_tokens` by up to the pass's accepted length.
/// - A cap of 0 forces `</think>` as soon as thinking is observed, and only once per `<think>` block: after the
///   close is emitted the guard is idle until a new `<think>` is seen.
/// - It is inactive (and warns once) when the tokenizer has no single `</think>` token inside the model vocab.
#[derive(Debug, Clone)]
struct ThinkingGuard {
    max_thinking_tokens: u32,
    think_start_token_id: Option<u64>,
    think_end_token_id: u64,
    in_thinking: bool,
    thinking_tokens_used: u32,
}

impl ThinkingGuard {
    fn new(
        max_thinking_tokens: u32,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Option<Self> {
        let think_end_token_id = tokenizer.token_to_id("</think>").map(u64::from)?;
        let think_start_token_id = tokenizer.token_to_id("<think>").map(u64::from);
        Some(Self {
            max_thinking_tokens,
            think_start_token_id,
            think_end_token_id,
            in_thinking: false,
            thinking_tokens_used: 0,
        })
    }

    /// Builds the guard for a stream, warning once when `max_thinking_tokens` is set but cannot be honoured.
    fn for_model(
        max_thinking_tokens: u32,
        tokenizer: &tokenizers::Tokenizer,
        vocab_size: usize,
    ) -> Option<Self> {
        let guard =
            Self::new(max_thinking_tokens, tokenizer).filter(|guard| guard.think_end_token_id < vocab_size as u64);
        if guard.is_none() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                eprintln!(
                    "[thinking] max_thinking_tokens is set but the tokenizer has no single `</think>` token within the model vocabulary; the thinking budget will be ignored"
                );
            });
        }
        guard
    }

    fn should_force_close(&self) -> bool {
        self.in_thinking && self.thinking_tokens_used >= self.max_thinking_tokens
    }

    fn observe_tokens(
        &mut self,
        tokens: &[u64],
    ) {
        for &tok in tokens {
            if self.think_start_token_id == Some(tok) {
                self.in_thinking = true;
                self.thinking_tokens_used = 0;
            } else if tok == self.think_end_token_id {
                self.in_thinking = false;
            } else if self.in_thinking {
                self.thinking_tokens_used = self.thinking_tokens_used.saturating_add(1);
            }
        }
    }

    /// Observes a resolved job's tokens at most once: `observed` is the job's own flag. A resolved job can pass
    /// through several observation sites (get_and_queue_pass, resolve_take, re-entry with a `Resolved` job).
    fn observe_once(
        &mut self,
        observed: &mut bool,
        tokens: &[u64],
    ) {
        if !*observed {
            *observed = true;
            self.observe_tokens(tokens);
        }
    }

    /// Fills `bitmask` so the first (root) row can only sample `</think>`. Returns whether it forces the close.
    ///
    /// Only the root row is forced: it is the one row whose sample is always accepted. Rows after it (speculative
    /// tree nodes or chain positions) are only consulted if the drafter proposed `</think>` at the root, in which
    /// case that close already happened and the later rows must sample freely, otherwise a second `</think>` is
    /// emitted.
    ///
    /// If `</think>` is outside `vocab_size` nothing can be forced: the mask is left fully permissive (never
    /// uninitialised) and `false` is returned.
    fn fill_force_close_bitmask(
        &self,
        bitmask: &mut [u32],
        vocab_size: usize,
    ) -> bool {
        bitmask.fill(u32::MAX);
        self.force_close_root_row(bitmask, vocab_size)
    }

    /// Combines the forced `</think>` with the grammar's mask (grammar fill first, then this).
    ///
    /// `grammar_filled` says whether `bitmask` currently holds a grammar mask. If it does and its root row
    /// disallows `</think>`, the mask is left untouched (the grammar wins; forcing would leave an empty row) and
    /// `false` is returned. Otherwise a permissive mask is set up when there is no grammar mask, and the root row
    /// is forced to `</think>` (other rows are untouched). Returns whether the close was forced.
    fn force_close_unless_grammar_forbids(
        &self,
        bitmask: &mut [u32],
        vocab_size: usize,
        grammar_filled: bool,
    ) -> bool {
        let tok = self.think_end_token_id as usize;
        if grammar_filled {
            let allowed = tok < vocab_size && bitmask.get(tok / 32).is_some_and(|word| (word >> (tok % 32)) & 1 == 1);
            if !allowed {
                static LOGGED: std::sync::Once = std::sync::Once::new();
                LOGGED.call_once(|| {
                    eprintln!("[thinking][debug] grammar disallows `</think>` at the root row; grammar wins, not forcing the close");
                });
                return false;
            }
        } else {
            bitmask.fill(u32::MAX);
        }
        self.force_close_root_row(bitmask, vocab_size)
    }

    /// Overwrites only row 0 of `bitmask` with the force-close mask, leaving other rows (e.g. grammar masks)
    /// untouched. Returns false, changing nothing, when `</think>` cannot be represented.
    fn force_close_root_row(
        &self,
        bitmask: &mut [u32],
        vocab_size: usize,
    ) -> bool {
        let tok = self.think_end_token_id as usize;
        let words_per_row = vocab_size.div_ceil(DataType::U32.size_in_bits());
        if tok >= vocab_size || bitmask.len() < words_per_row {
            return false;
        }
        bitmask[..words_per_row].fill(0);
        bitmask[tok / 32] = 1u32 << (tok % 32);
        true
    }
}

struct StreamEnqueuer<'a, B: Backend> {
    model: &'a LanguageModel<B>,
    model_state: &'a mut LanguageModelState<B>,
    options: LanguageModelStreamOptions,
    allocation_pool: Arc<B::AllocationPool>,
    context_ring: Option<B::GlobalGpuBuffer>,
    metrics: TokenStreamMetrics,
    propose_trie: bool,
    /// Prompt-lookup gate. `Some` only when lookup is enabled process-wide AND a DFlash speculator is loaded;
    /// `None` keeps the decode path identical to before. The index itself lives in
    /// `LanguageModelState::prompt_lookup` so it persists across requests.
    lookup_gate: Option<LookupGate>,
    /// Opt-in deep verify (`UZU_LOOKUP_DEEP_VERIFY`), read once when the stream starts; `None` = off.
    deep_verify: Option<DeepVerifyConfig>,
    /// Adaptive deep cap (`UZU_LOOKUP_DEEP_ADAPTIVE`); `Some` only when deep verify is on and the flag is set.
    deep_ramp: Option<DeepRamp>,
    /// Per-request lookup counters (passes, accepted run lengths), logged by `close()`.
    lookup_stats: LookupStats,
    /// Adaptive speculative depth (`UZU_SPEC_DEPTH_CONTROL`). `Some` only when enabled process-wide, a DFlash
    /// speculator is loaded and it offers at least two arms; `None` keeps the decode path identical to before.
    depth_controller: Option<DepthController>,
    /// The arm of the last pass recorded into the controller; `None` after a pass that was not tagged, so the next
    /// sample is not treated as steady.
    last_recorded_arm: Option<usize>,
    /// When the previous pass resolved (pass-to-pass interval = the cost of a pass in a pipelined decode).
    last_resolve_at: Option<Instant>,
    thinking_guard: Option<ThinkingGuard>,
    prefix_coordinator: Option<&'a mut HybridPrefixCoordinator<B>>,
}

/// A draft chain built by the prompt-lookup drafter and uploaded in place of a DFlash tree.
struct LookupPass<B: Backend> {
    topology: BatchTopology<B>,
    token_ids: B::GlobalGpuBuffer,
    seeds: Option<B::GlobalGpuBuffer>,
    /// The CPU copy of the trie, so the downstream code never needs `copyout_trie` for this pass.
    trie_cpu: (Vec<TrieNodeGpu>, Vec<u32>),
    /// Draft tokens in the chain, excluding the root.
    draft_len: usize,
    /// The chain is longer than the DFlash budget allows (`UZU_LOOKUP_DEEP_VERIFY`).
    deep: bool,
}

fn upload<B: Backend, T: bytemuck::NoUninit + bytemuck::AnyBitPattern>(
    context: &B::Context,
    values: &[T],
) -> Result<B::GlobalGpuBuffer, B::Error> {
    let mut staging = context.create_buffer_cpu_gpu(size_of_val(values))?;
    staging.copyin(values);
    staging.handoff()
}

enum GenerationJob<B: Backend> {
    Pending {
        output_norm: Option<B::ScratchBuffer>,
        output_tokens: B::GlobalGpuBuffer,
        batch_dim: BatchTopology<B>,
        input_token_ids: Option<B::GlobalGpuBuffer>,
        trie_cpu: Option<(Vec<TrieNodeGpu>, Vec<u32>)>,
        tree_draft: Option<TreeDraft<B>>,
        trie_seeds: Option<B::GlobalGpuBuffer>,
        hidden_features: Box<[B::ScratchBuffer]>,
        capture_span: Option<CaptureMatcherSpan>,
        pendings: Box<[<<B as Backend>::CommandBuffer as CommandBuffer>::Pending]>,
        /// Draft tokens (excluding the root) when this pass was drafted by prompt lookup, else 0.
        lookup_draft_len: usize,
        /// Whether that lookup chain was a deep one (longer than `budget - 1` draft tokens).
        lookup_deep: bool,
        /// Depth-controller arm this pass ran (0 = plain; a lookup pass counts for the arm it replaced); `None` = not
        /// recorded (prefill, flush, no controller).
        depth_arm: Option<usize>,
    },
    Resolved(ResolvedJob<B>),
    Invalid,
}

struct ResolvedJob<B: Backend> {
    output_tokens: Box<[u64]>,
    output_norm_buffer: Option<B::ScratchBuffer>,
    output_tokens_buffer: B::GlobalGpuBuffer,
    batch_dim: BatchTopology<B>,
    hidden_features: Box<[B::ScratchBuffer]>,
    accepted_indices_and_input_tokens: Option<(Box<[u32]>, Box<[u64]>)>,
    capture_span: Option<CaptureMatcherSpan>,
    /// Set once `output_tokens` were fed to the `ThinkingGuard`, so the job is never counted twice.
    guard_observed: bool,
    /// Prompt-lookup draft tokens this pass carried (0 if none).
    lookup_draft_len: usize,
    /// Whether that lookup chain was a deep one.
    lookup_deep: bool,
    /// Set once this pass was counted in the lookup metrics / gate EWMAs, so it is never counted twice.
    gate_observed: bool,
    /// Depth-controller arm this pass ran; `None` = not recorded.
    depth_arm: Option<usize>,
}

impl<B: Backend> ResolvedJob<B> {
    fn observe_with(
        &mut self,
        guard: &mut ThinkingGuard,
    ) {
        guard.observe_once(&mut self.guard_observed, &self.output_tokens);
    }
}

impl<B: Backend> GenerationJob<B> {
    fn batch_dim(&self) -> &BatchTopology<B> {
        match self {
            Self::Pending {
                batch_dim,
                ..
            } => batch_dim,
            Self::Resolved(resolved) => &resolved.batch_dim,
            Self::Invalid => unreachable!(),
        }
    }

    fn output_tokens_buffer(&self) -> &B::GlobalGpuBuffer {
        match self {
            Self::Pending {
                output_tokens,
                ..
            } => output_tokens,
            Self::Resolved(resolved) => &resolved.output_tokens_buffer,
            Self::Invalid => unreachable!(),
        }
    }

    fn output_norm_buffer(&self) -> Option<&B::ScratchBuffer> {
        match self {
            Self::Pending {
                output_norm,
                ..
            } => output_norm.as_ref(),
            Self::Resolved(resolved) => resolved.output_norm_buffer.as_ref(),
            Self::Invalid => unreachable!(),
        }
    }

    async fn resolve(
        &mut self,
        context: &B::Context,
        grammar: Option<&mut Grammar>,
        timestamps: Option<&TimestampSender>,
    ) -> Result<&mut ResolvedJob<B>, LanguageModelStreamError<B>> {
        let owned = mem::replace(self, GenerationJob::Invalid);
        let resolved = match owned {
            GenerationJob::Pending {
                output_norm: output_norm_buffer,
                output_tokens: output_tokens_buffer,
                batch_dim,
                input_token_ids,
                trie_cpu,
                tree_draft,
                trie_seeds,
                hidden_features,
                capture_span,
                pendings,
                lookup_draft_len,
                lookup_deep,
                depth_arm,
            } => {
                let _span = CpuSpan::start(timestamps, "resolve");
                for pending in pendings {
                    wait(pending, timestamps).await.map_err(LanguageModelStreamError::Backend)?;
                }
                drop(tree_draft);
                drop(trie_seeds);
                let gpu_tokens =
                    context.copyout::<u32>(&output_tokens_buffer).await.map_err(LanguageModelStreamError::Backend)?;

                let mut output_tokens = gpu_tokens.iter().map(|&t| t as u64).collect::<Box<[_]>>();

                let accepted_indices_and_input_tokens = if batch_dim.full_accept() {
                    if let Some(grammar) = grammar {
                        for &token_id in &output_tokens {
                            grammar.accept_token(token_id)?
                        }
                    }
                    None
                } else {
                    let (trie_nodes, input_tokens) = match trie_cpu {
                        Some(copied) => copied,
                        None => {
                            let input_token_ids = input_token_ids.as_ref().expect("trie batch carries token ids");
                            copyout_trie(context, &batch_dim, input_token_ids).await?
                        },
                    };

                    let (accepted_token_indicies, accepted_input_token_ids, accepted_output_token_ids) =
                        trie::accept(&trie_nodes, &output_tokens, &input_tokens, grammar)?;

                    output_tokens = accepted_output_token_ids;
                    Some((accepted_token_indicies, accepted_input_token_ids))
                };

                ResolvedJob {
                    output_tokens,
                    output_norm_buffer,
                    output_tokens_buffer,
                    batch_dim,
                    hidden_features,
                    accepted_indices_and_input_tokens,
                    capture_span,
                    guard_observed: false,
                    lookup_draft_len,
                    lookup_deep,
                    gate_observed: false,
                    depth_arm,
                }
            },
            GenerationJob::Resolved(resolved) => resolved,
            GenerationJob::Invalid => unreachable!(),
        };

        *self = GenerationJob::Resolved(resolved);
        let GenerationJob::Resolved(resolved) = self else {
            unreachable!()
        };

        Ok(resolved)
    }
}

impl<B: Backend> ResolvedJob<B> {
    /// Returns row index and id
    fn last_output_token(&self) -> (usize, u32) {
        match self.accepted_indices_and_input_tokens.as_ref() {
            Some((accepted_indices, _)) => {
                (*accepted_indices.last().unwrap() as usize, *self.output_tokens.last().unwrap() as u32)
            },
            None => (0, self.output_tokens[0] as u32),
        }
    }
}

/// Plans chunk sizes for a text segment when on-disk n-gram embeddings are present.
/// GPU prefill (~125 us/tok) is ~2.2x slower than NVMe n-gram reads (~55 us/tok at QD=64), so a
/// geometric ramp hides each subsequent chunk's SSD fetch behind the preceding chunk's GPU pass
/// while exposing only the small first chunk's read latency.
fn plan_ngram_prefill_chunks(
    total: usize,
    max_batch: usize,
) -> Vec<usize> {
    const MIN_SPLIT: usize = 512;
    const TWO_CHUNK_MAX: usize = 1600;
    const FIRST_CHUNK: usize = 256;

    if total <= MIN_SPLIT.min(max_batch) {
        return vec![total];
    }
    if total <= TWO_CHUNK_MAX.min(max_batch + max_batch * 2 / 5) {
        let second = (total * 5 / 7).min(max_batch);
        return vec![total - second, second];
    }

    let mut chunks = Vec::new();
    let mut remaining = total;
    let mut target = FIRST_CHUNK.min(max_batch);
    while remaining > 0 {
        let next_cap = (target * 11 / 5).min(max_batch);
        let take = if remaining <= target {
            remaining
        } else if remaining <= target + next_cap {
            let second = (remaining * 11 / 16).min(max_batch);
            remaining - second
        } else if remaining <= max_batch * 2 && next_cap >= max_batch {
            remaining / 2
        } else {
            target
        };
        chunks.push(take);
        remaining -= take;
        target = (take * 11 / 5).min(max_batch);
    }
    chunks
}

fn prefill_token_chunks(
    tokens: &[u64],
    max_batch: usize,
    use_ngram_ramp: bool,
) -> Vec<&[u64]> {
    if tokens.is_empty() {
        return Vec::new();
    }
    if !use_ngram_ramp {
        return tokens.rchunks(max_batch).rev().collect();
    }
    let mut offset = 0;
    plan_ngram_prefill_chunks(tokens.len(), max_batch)
        .into_iter()
        .map(|size| {
            let chunk = &tokens[offset..offset + size];
            offset += size;
            chunk
        })
        .collect()
}

/// Asks the prompt-lookup drafter for a chain continuing `root` (the previous pass's sampled token) and, if it
/// finds one, builds the padded chain trie on the CPU and uploads it. `None` means "run DFlash as usual".
fn lookup_pass<B: Backend>(
    lookup: &mut PromptLookup,
    gate: &mut LookupGate,
    tokens: &[u64],
    sampling_method: &SamplingMethod,
    prng_seed: u64,
    context: &B::Context,
    root: u32,
    shape: &DFlashTfmTreeShape,
    context_length: u32,
    deep: Option<&DeepVerifyConfig>,
    remaining_context: Option<u32>,
) -> Result<Option<LookupPass<B>>, LanguageModelStreamError<B>> {
    // The drafter's context must end with the root. It does when every token of the previous pass was emitted
    // (the normal case); anything else (e.g. the final `close()` pass) just falls back to DFlash.
    if tokens.last().copied() != Some(root as u64) {
        return Ok(None);
    }
    let budget = shape.tree_budget as usize;
    if budget < 2 {
        return Ok(None);
    }
    // Row `d` of the chain is at depth `d`: honour both the batch size and the shape's depth limit (which
    // shrinks near the end of the context window).
    let max_draft = (budget - 1).min(shape.max_tree_depth as usize);
    // Deep verify (opt-in): ask for a longer chain, then keep it only if the suffix match is long enough; a shallow
    // pass is cut back to exactly what it would have been without the flag. Every structure of the verify pass
    // (batch topology, scratch, KV/GDN suffix, speculator accept) is sized from the pass's own row count. The GDN
    // tree verifier takes up to 16 rows and verifies longer chains (up to 128 rows) in 16-row chunks, so a chain
    // needs no startup allocation beyond a spare GDN state created on the first chain over 16 rows.
    let ask_max = deep_ask_max(max_draft, deep, remaining_context);
    let Some((mut draft, match_len)) = lookup.propose_match(tokens, ask_max) else {
        return Ok(None);
    };
    let Some(is_deep) = plan_lookup_draft(&mut draft, match_len, max_draft, lookup.config().min_draft_tokens, deep)
    else {
        return Ok(None);
    };
    // Match-quality and adaptive gates: lookup must never be expected to lose to the DFlash tree.
    if !gate.should_use(match_len, draft.len()) {
        return Ok(None);
    }

    let stochastic = matches!(sampling_method, SamplingMethod::Stochastic { .. });
    // A deep chain can need more rows than the DFlash budget; a shallow one keeps the budget-sized, padded batch.
    let rows = budget.max(draft.len() + 1);
    let (nodes, token_ids, seeds) = build_chain(root as u64, &draft, rows, prng_seed, context_length, stochastic);
    let nodes_buffer = upload::<B, _>(context, &nodes).map_err(LanguageModelStreamError::Backend)?;
    let token_buffer = upload::<B, _>(context, &token_ids).map_err(LanguageModelStreamError::Backend)?;
    let seeds_buffer = seeds
        .as_deref()
        .map(|seeds| upload::<B, _>(context, seeds))
        .transpose()
        .map_err(LanguageModelStreamError::Backend)?;

    Ok(Some(LookupPass {
        // A chain is "flat", like DFlash's argmax chain.
        topology: BatchTopology::trie(nodes_buffer, rows as u32, true),
        token_ids: token_buffer,
        seeds: seeds_buffer,
        trie_cpu: (nodes, token_ids),
        draft_len: draft.len().min(rows - 1),
        deep: is_deep,
    }))
}

impl<'a, B: Backend> StreamEnqueuer<'a, B> {
    fn new(
        model: &'a LanguageModel<B>,
        model_state: &'a mut LanguageModelState<B>,
        prefix_coordinator: Option<&'a mut HybridPrefixCoordinator<B>>,
        options: LanguageModelStreamOptions,
    ) -> Result<Self, LanguageModelStreamError<B>> {
        let allocation_pool = model.engine.context.create_allocation_pool();

        let context_ring_length = options.sampling_method.context_length();
        let context_ring = if let Some(suffix_repetition_length) = context_ring_length {
            let mut context_ring = model
                .engine
                .context
                .create_buffer_cpu_gpu(size_for_shape(&[2 + suffix_repetition_length], DataType::U32))
                .map_err(LanguageModelStreamError::Backend)?;

            let state_tokens_range = Range::from(
                model_state.tokens.len().saturating_sub(suffix_repetition_length as usize)..model_state.tokens.len(),
            );

            context_ring.copyin(
                &once(0) // offset
                    .chain(once(state_tokens_range.iter().len() as u64)) // length
                    .chain(model_state.tokens[state_tokens_range].iter().copied()) // tokens
                    .chain(repeat_n(0, suffix_repetition_length as usize - state_tokens_range.iter().len())) // pad if not full
                    .map(|x| x as u32)
                    .collect::<Box<[_]>>(),
            );

            Some(context_ring.handoff().map_err(LanguageModelStreamError::Backend)?)
        } else {
            None
        };

        let metrics = TokenStreamMetrics::default();
        let thinking_guard = options
            .max_thinking_tokens
            .and_then(|limit| ThinkingGuard::for_model(limit, model.tokenizer(), model.vocab_size));

        // Only with a DFlash speculator: the lookup chain replaces its draft on passes where it finds a match.
        let config = prompt_lookup_config();
        let lookup_gate = if model.speculator.is_some() && config.enabled {
            let config = config.sanitized();
            // Keep the session's index across requests; rebuild it only if the tuning changed.
            if model_state.prompt_lookup.as_ref().is_none_or(|lookup| *lookup.config() != config) {
                model_state.prompt_lookup = Some(PromptLookup::new(config));
            }
            Some(LookupGate::new(&config))
        } else {
            // Disabled: release any index left from an earlier enabled request.
            model_state.prompt_lookup = None;
            None
        };

        // A failed load-time chain check (ADR-022 phase 2) keeps every deep pass on the 16-row tree path.
        let deep_verify = lookup_gate.as_ref().and_then(|_| deep_verify_config()).map(|config| {
            if model.decoder().chain_verify_allowed() {
                config
            } else {
                cap_deep_verify_to_tree(config)
            }
        });
        let deep_ramp = deep_verify.filter(|_| deep_verify_adaptive()).map(|c| DeepRamp::new(c.max_draft));

        let depth_controller = model
            .speculator
            .as_ref()
            .filter(|speculator| {
                spec_depth_control_enabled_for_budget(
                    model.engine.context.supports_mxu(),
                    speculator.native_tree_budget(),
                )
            })
            .map(|speculator| speculator.depth_arm_count())
            .filter(|&arms| arms >= 2)
            .map(DepthController::new);

        let mut prefix_coordinator = prefix_coordinator;
        if let Some(coordinator) = prefix_coordinator.as_deref_mut() {
            // Stream is about to prefill/decode into `model_state`, so any previously matched
            // live-state checkpoint is no longer valid until a new capture completes at close.
            coordinator.invalidate_live_state();
        }
        Ok(StreamEnqueuer {
            model,
            model_state,
            options,
            allocation_pool,
            context_ring,
            metrics,
            propose_trie: true,
            lookup_gate,
            deep_verify,
            deep_ramp,
            lookup_stats: LookupStats::default(),
            depth_controller,
            last_recorded_arm: None,
            last_resolve_at: None,
            thinking_guard,
            prefix_coordinator,
        })
    }

    async fn capture_checkpoint_if_due(&mut self) -> Result<(), LanguageModelStreamError<B>> {
        let state = &self.model_state.transformer_state;
        // During speculative decode the newest pass is accepted only when the next pass is queued, so a checkpoint
        // that falls due here would snapshot a state with an unaccepted suffix (an assertion, then an abort in Drop).
        // Defer it: the next call, or the one at close after the final accept, captures it.
        if state.has_unaccepted_suffix() {
            return Ok(());
        }
        let current_tokens = state.context_length() as usize;
        let anchor = {
            let Some(coordinator) = self.prefix_coordinator.as_ref() else {
                return Ok(());
            };
            let has_c0 = coordinator.anchor_c0_id().is_some();
            let last_checkpoint = coordinator.latest_periodic_checkpoint_len().unwrap_or(0);
            coordinator.policy().classify_checkpoint(
                has_c0,
                last_checkpoint,
                current_tokens,
                coordinator.branch_pending(),
            )
        };
        let Some(anchor) = anchor else {
            return Ok(());
        };
        if current_tokens == 0 || current_tokens > self.model_state.tokens.len() {
            return Ok(());
        }

        let tokens = &self.model_state.tokens[..current_tokens];
        let mut command_buffer = self.start_recording("hybrid_checkpoint_capture")?;
        let spec_ctx_len = self.model_state.speculator_state.as_ref().map(|s| s.context_length());
        let coordinator = self.prefix_coordinator.as_deref_mut().expect("prefix coordinator remains present");
        coordinator
            .capture_checkpoint(tokens, state, anchor, Some(&mut command_buffer))
            .map_err(|error| LanguageModelStreamError::Checkpoint(error.to_string()))?;
        coordinator.set_live_state_speculator_ctx(spec_ctx_len);
        let pending = command_buffer.end_encoding().submit();
        wait(pending, self.options.timestamps.as_ref()).await.map_err(LanguageModelStreamError::Backend)?;
        Ok(())
    }

    /// Advances the coordinator's single rolling `Frontier` checkpoint at turn end so the next
    /// sequential solo turn resumes from this turn's full end instead of freezing at an older
    /// ancestor checkpoint (`C0` or `PeriodicBoundary`). Safe under high-context caps: replaces
    /// the previous rolling frontier in O(1) slot memory and never unpins `Anchor C0`.
    async fn advance_frontier_checkpoint(&mut self) -> Result<(), LanguageModelStreamError<B>> {
        let state = &self.model_state.transformer_state;
        if state.has_unaccepted_suffix() {
            return Ok(());
        }
        let current_tokens = state.context_length() as usize;
        if current_tokens == 0 || current_tokens > self.model_state.tokens.len() {
            return Ok(());
        }
        let should_advance = {
            let Some(coordinator) = self.prefix_coordinator.as_ref() else {
                return Ok(());
            };
            coordinator.radix_cache().checkpoint_at(&self.model_state.tokens[..current_tokens]).is_none()
        };
        if !should_advance {
            return Ok(());
        }
        let tokens = &self.model_state.tokens[..current_tokens];
        let mut command_buffer = self.start_recording("hybrid_frontier_advance")?;
        let spec_ctx_len = self.model_state.speculator_state.as_ref().map(|s| s.context_length());
        let coordinator = self.prefix_coordinator.as_deref_mut().expect("prefix coordinator remains present");
        let captured = coordinator
            .advance_frontier_checkpoint(tokens, state, Some(&mut command_buffer))
            .map_err(|error| LanguageModelStreamError::Checkpoint(error.to_string()))?;
        if captured.is_some() {
            coordinator.set_live_state_speculator_ctx(spec_ctx_len);
            let pending = command_buffer.end_encoding().submit();
            wait(pending, self.options.timestamps.as_ref()).await.map_err(LanguageModelStreamError::Backend)?;
        }
        Ok(())
    }

    /// Runs the capture planned at a prefill step boundary. C0 failures fail the request (as they always have);
    /// a restore-point failure is logged and skipped, since the request does not depend on it.
    fn capture_prefill_boundary(
        coordinator: Option<&mut HybridPrefixCoordinator<B>>,
        model_state: &LanguageModelState<B>,
        token_boundary: usize,
        kind: CheckpointAnchorKind,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        match kind {
            CheckpointAnchorKind::PinnedAnchorC0 => {
                Self::capture_anchor_c0(coordinator, model_state, token_boundary, command_buffer)
            },
            _ => {
                if let Err(error) =
                    Self::capture_restore_point(coordinator, model_state, token_boundary, command_buffer)
                {
                    eprintln!("[restore-point] capture skipped: {error}");
                }
                Ok(())
            },
        }
    }

    fn capture_restore_point(
        coordinator: Option<&mut HybridPrefixCoordinator<B>>,
        model_state: &LanguageModelState<B>,
        token_boundary: usize,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        let state = model_state.transformer_state();
        let actual_boundary = state.context_length() as usize;
        if actual_boundary != token_boundary || model_state.tokens().len() < token_boundary {
            return Err(LanguageModelStreamError::Checkpoint(format!(
                "restore point boundary mismatch: expected {token_boundary}, state at {actual_boundary}, token history has {}",
                model_state.tokens().len()
            )));
        }
        let Some(coordinator) = coordinator else {
            return Ok(());
        };
        coordinator
            .capture_checkpoint(
                &model_state.tokens()[..token_boundary],
                state,
                CheckpointAnchorKind::Frontier,
                Some(command_buffer),
            )
            .map_err(|error| LanguageModelStreamError::Checkpoint(error.to_string()))?;
        Ok(())
    }

    fn capture_anchor_c0(
        coordinator: Option<&mut HybridPrefixCoordinator<B>>,
        model_state: &LanguageModelState<B>,
        token_boundary: usize,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        let state = model_state.transformer_state();
        let actual_boundary = state.context_length() as usize;
        if actual_boundary != token_boundary || model_state.tokens().len() < token_boundary {
            return Err(LanguageModelStreamError::Checkpoint(format!(
                "Anchor C0 boundary mismatch: expected {token_boundary}, state at {actual_boundary}, token history has {}",
                model_state.tokens().len()
            )));
        }
        let Some(coordinator) = coordinator else {
            return Ok(());
        };
        if coordinator.anchor_c0_id().is_some() {
            return Ok(());
        }
        coordinator
            .capture_checkpoint(
                &model_state.tokens()[..token_boundary],
                state,
                CheckpointAnchorKind::PinnedAnchorC0,
                Some(command_buffer),
            )
            .map_err(|error| LanguageModelStreamError::Checkpoint(error.to_string()))?;
        Ok(())
    }

    fn start_recording(
        &self,
        name: &str,
    ) -> Result<<B::CommandBuffer as CommandBuffer>::Encoding, LanguageModelStreamError<B>> {
        let command_buffer = self
            .model
            .engine
            .context
            .create_command_buffer(Some(name), Some(self.allocation_pool.clone()))
            .map_err(LanguageModelStreamError::Backend)?;
        Ok(record(command_buffer, self.options.timestamps.as_ref()))
    }

    #[cfg(all(feature = "ane", target_os = "macos"))]
    fn try_ane_lfm3_prefill(
        &mut self,
        input: &[LanguageModelInput<'_>],
    ) -> Result<Option<GenerationJob<B>>, LanguageModelStreamError<B>> {
        let Some(binding) = self.model.ane_lfm3_binding().cloned() else {
            return Ok(None);
        };
        let context_length = self.model_state.transformer_state.context_length();
        let tokens = match input {
            [LanguageModelInput::Tokens(tokens)] => *tokens,
            _ => {
                eprintln!("[ane] lfm3 prefill fallback: mixed text/image input is not supported by the ANE handoff");
                return Ok(None);
            },
        };
        if context_length != 0 {
            eprintln!("[ane] lfm3 prefill fallback: non-zero prefix context ({context_length} tokens)");
            return Ok(None);
        }
        if tokens.len() < crate::backends::ane::ANE_PREFILL_MIN_BATCH as usize {
            eprintln!(
                "[ane] lfm3 prefill fallback: {} tokens is below the ANE minimum of {}",
                tokens.len(),
                crate::backends::ane::ANE_PREFILL_MIN_BATCH
            );
            return Ok(None);
        }
        if self.model.speculator.is_some() {
            eprintln!("[ane] lfm3 prefill fallback: attached speculator requires Metal hidden features");
            return Ok(None);
        }
        if self.model.decoder.has_ngram_embeddings() || self.model.decoder.has_pre_ngram_steps() {
            eprintln!("[ane] lfm3 prefill fallback: per-layer n-gram inputs are not supported by the ANE handoff");
            return Ok(None);
        }

        let token_ids = tokens.iter().map(|&token| token as u32).collect::<Vec<_>>();
        if tokens.iter().zip(&token_ids).any(|(&source, &narrowed)| source != narrowed as u64) {
            eprintln!("[ane] lfm3 prefill fallback: prompt contains token IDs outside the ANE u32 range");
            return Ok(None);
        }

        if let Err(error) =
            crate::backends::ane::check_prefill_len(tokens.len(), crate::backends::ane::prefill_max_tokens())
        {
            eprintln!("[ane] lfm3 prefill fallback: ANE evaluation failed ({error})");
            return Ok(None);
        }

        let arbiter = self.model.engine.governor().arbiter();
        {
            use crate::engine::sidecar_routing as routing;
            let mode = routing::sidecar_routing_mode();
            let coder_active = arbiter.active_coder_count() > 0;
            let battery = routing::battery_routing();
            // The power source is only queried when the opt-in rule could use it.
            let on_battery = battery.enabled
                && mode == routing::SidecarRoutingMode::Auto
                && !coder_active
                && crate::engine::power_source::current_power_source().is_battery();
            let (device, reason) = routing::choose_sidecar_prefill_device_with_battery(
                mode,
                true,
                coder_active,
                battery,
                on_battery,
                tokens.len(),
            );
            if device == routing::PrefillDevice::Metal {
                arbiter.record_sidecar_prefill_on_metal_by_routing();
                eprintln!("[ane] lfm3 prefill routed to Metal: {}", reason.describe());
                return Ok(None);
            }
            if reason == routing::RouteReason::OnBattery {
                eprintln!("[ane] lfm3 prefill routed to ANE: {}", reason.describe());
            }
        }

        let started = std::time::Instant::now();
        let ane_output = match binding.prefill_tokens(&token_ids, Some(self.model.engine.governor().arbiter())) {
            Ok(output) => output,
            Err(error) => {
                eprintln!("[ane] lfm3 prefill fallback: ANE evaluation failed ({error})");
                return Ok(None);
            },
        };
        self.model.engine.governor().arbiter().record_sidecar_prefill_on_ane();
        let sequence_length = ane_output.sequence_length;
        if sequence_length != tokens.len() {
            eprintln!(
                "[ane] lfm3 prefill fallback: ANE returned {sequence_length} tokens for {} input tokens",
                tokens.len()
            );
            return Ok(None);
        }

        let mut command_buffer = self.start_recording("ANE LFM3 state handoff")?;
        self.model
            .decoder
            .import_ane_lfm3_prefill_state(
                &mut self.model_state.transformer_state,
                &ane_output.layer_states,
                sequence_length as u32,
                &mut command_buffer,
            )
            .map_err(LanguageModelStreamError::Backend)?;
        self.model_state.tokens.extend_from_slice(tokens);

        let last_hidden = ane_output.final_hidden
            [(sequence_length - 1) * binding.model_dim..sequence_length * binding.model_dim]
            .iter()
            .map(|&value| bf16::from_f32(value))
            .collect::<Vec<_>>();
        let hidden_input =
            command_buffer.allocate_constant_from_slice(&last_hidden).map_err(LanguageModelStreamError::Backend)?;
        let mut final_hidden = command_buffer
            .allocate_scratch(size_for_shape(&[1, binding.model_dim as u32], DataType::BF16))
            .map_err(LanguageModelStreamError::Backend)?;
        command_buffer.encode_copy(&hidden_input, &mut final_hidden);
        let logits = self
            .model
            .decoder
            .readout_ane_prefill_hidden(&final_hidden, &mut command_buffer)
            .map_err(LanguageModelStreamError::Decoder)?;

        let prompt_ids =
            command_buffer.allocate_constant_from_slice(&token_ids).map_err(LanguageModelStreamError::Backend)?;
        let last_id = *token_ids.last().expect("ANE prompt is non-empty");
        let sample_token_ids =
            command_buffer.allocate_constant_from_slice(&[last_id]).map_err(LanguageModelStreamError::Backend)?;

        let batch_dim = BatchTopology::flat(1);
        let seeds = if matches!(self.options.sampling_method, SamplingMethod::Stochastic { .. }) {
            Some(
                command_buffer
                    .allocate_constant_from_slice(&[self
                        .model_state
                        .prng
                        .derive(self.model_state.tokens.len() as u64 - 1)])
                    .map_err(LanguageModelStreamError::Backend)?,
            )
        } else {
            None
        };
        let force_think_close = self.thinking_guard.as_ref().is_some_and(ThinkingGuard::should_force_close);
        let bitmask = if self.options.grammar.is_some() || force_think_close {
            let mut bitmask = command_buffer
                .allocate_constant(
                    self.model.vocab_size.div_ceil(DataType::U32.size_in_bits()) * DataType::U32.size_in_bytes(),
                )
                .map_err(LanguageModelStreamError::Backend)?;
            if force_think_close {
                // Grammar first, then force `</think>` only if the grammar's root row allows it.
                let grammar_filled = match self.options.grammar.as_mut() {
                    Some(grammar) => grammar.next_bitmask(bitmask.as_slice_mut()),
                    None => false,
                };
                self.thinking_guard.as_ref().unwrap().force_close_unless_grammar_forbids(
                    bitmask.as_slice_mut(),
                    self.model.vocab_size,
                    grammar_filled,
                );
                Some(bitmask)
            } else if let Some(grammar) = self.options.grammar.as_mut()
                && grammar.next_bitmask(bitmask.as_slice_mut())
            {
                Some(bitmask)
            } else {
                None
            }
        } else {
            None
        };
        let output_tokens = self
            .model
            .sampling
            .encode(
                &logits,
                seeds.as_ref(),
                bitmask.as_ref(),
                self.context_ring.as_ref(),
                Some(&sample_token_ids),
                &batch_dim,
                (0..1).into(),
                &self.options.sampling_method,
                &mut command_buffer,
            )
            .map_err(LanguageModelStreamError::Backend)?;
        if let Some(length) = self.options.sampling_method.context_length() {
            self.model.context_ring_update.encode(
                &prompt_ids,
                self.context_ring.as_mut().unwrap(),
                length,
                sequence_length as u32,
                &mut command_buffer,
            );
        }
        drop(prompt_ids);
        drop(sample_token_ids);
        drop(hidden_input);
        drop(seeds);
        drop(bitmask);

        self.metrics.num_prefill_forward_passes += 1;
        self.metrics.num_tokens_prefilled += sequence_length;
        self.metrics.num_tokens_proposed += 1;
        let pending = command_buffer.end_encoding().submit();
        eprintln!(
            "[ane] lfm3 prefill: {} tokens on ANE ({:.1} ms) {}",
            sequence_length,
            started.elapsed().as_secs_f64() * 1000.0,
            ane_output.timings.summary()
        );

        Ok(Some(GenerationJob::Pending {
            output_norm: None,
            output_tokens,
            batch_dim,
            input_token_ids: None,
            trie_cpu: None,
            tree_draft: None,
            trie_seeds: None,
            hidden_features: Box::new([]),
            capture_span: None,
            pendings: vec![pending].into_boxed_slice(),
            lookup_draft_len: 0,
            lookup_deep: false,
            depth_arm: None,
        }))
    }

    async fn resolve_take(
        &mut self,
        mut job: GenerationJob<B>,
    ) -> Result<ResolvedJob<B>, LanguageModelStreamError<B>> {
        let resolved = job
            .resolve(&self.model.engine.context, self.options.grammar.as_mut(), self.options.timestamps.as_ref())
            .await?;
        if let Some(guard) = self.thinking_guard.as_mut() {
            resolved.observe_with(guard);
        }
        let GenerationJob::Resolved(mut resolved) = job else {
            unreachable!()
        };

        // Feed the lookup metrics and the adaptive gate once per pass (the job can pass through here again).
        if !resolved.gate_observed {
            resolved.gate_observed = true;
            let emitted = resolved.output_tokens.len();
            // Runs before the next pass is planned (`generate` resolves a pass before queuing the next one), so the
            // next lookup chain already uses the updated cap.
            if let Some(ramp) = self.deep_ramp.as_mut() {
                ramp.observe(resolved.lookup_draft_len, emitted.saturating_sub(1));
            }
            if resolved.lookup_draft_len > 0 {
                // Accepted-in-pass: the path is the root plus the accepted draft tokens and ends with the target's
                // bonus sample, so accepted draft tokens = `path - 1`. Counted when the pass resolves, even if the
                // consumer stops before emitting all of them.
                self.metrics.num_lookup_tokens_accepted += emitted.saturating_sub(1);
                self.lookup_stats.record(resolved.lookup_draft_len, emitted.saturating_sub(1), resolved.lookup_deep);
                if let Some(gate) = self.lookup_gate.as_mut() {
                    gate.observe_lookup(emitted);
                }
            } else if !resolved.batch_dim.full_accept()
                && let Some(gate) = self.lookup_gate.as_mut()
            {
                // A DFlash tree pass: the baseline lookup has to beat.
                gate.observe_dflash(emitted);
            }

            if let Some(controller) = self.depth_controller.as_mut() {
                // Interval since the previous pass resolved. Untagged passes (prefill, flush) only move
                // the clock and break the "steady" chain.
                let now = Instant::now();
                let elapsed = self.last_resolve_at.replace(now).map(|previous| now.duration_since(previous));
                match (resolved.depth_arm, elapsed) {
                    (Some(arm), Some(elapsed)) => {
                        controller.record(arm, emitted, elapsed.as_secs_f64(), self.last_recorded_arm == Some(arm));
                        self.last_recorded_arm = Some(arm);
                    },
                    (Some(arm), None) => self.last_recorded_arm = Some(arm),
                    (None, _) => self.last_recorded_arm = None,
                }
            }
        }

        Ok(resolved)
    }

    pub fn prefill(
        &mut self,
        input: &[LanguageModelInput<'_>],
    ) -> Result<GenerationJob<B>, LanguageModelStreamError<B>> {
        if let Some(guard) = self.thinking_guard.as_mut() {
            for &part in input {
                if let LanguageModelInput::Tokens(tokens) = part {
                    guard.observe_tokens(tokens);
                }
            }
            guard.thinking_tokens_used = 0;
        }
        let _capture_span = CAPTURE_MATCHER.capture::<B>(&self.model.engine.context, "prefill")?;

        let batch_size = self.model.decoder.transformer().prefill_chunk_capacity() as usize;
        let use_ngram_ramp = self.model.decoder.has_ngram_embeddings();

        let mut total_input_length = 0;
        let mut max_batch_length = 0;
        let mut number_of_batches = 0;
        for &part in input {
            match part {
                LanguageModelInput::Tokens(tokens) => {
                    total_input_length += tokens.len();
                    for chunk in prefill_token_chunks(tokens, batch_size, use_ngram_ramp) {
                        max_batch_length = max_batch_length.max(chunk.len());
                        number_of_batches += 1;
                    }
                },
                LanguageModelInput::Image {
                    image,
                    ..
                } => {
                    let vision = self.model.vision_model.as_ref().ok_or(VisionEncodeError::<B>::NoVisionEncoder)?;
                    let part_length = vision.image_token_count(image).map_err(VisionEncodeError::<B>::from)?;
                    total_input_length += part_length;
                    max_batch_length = max_batch_length.max(part_length.min(batch_size));
                    number_of_batches += part_length.div_ceil(batch_size);
                },
            }
        }

        if total_input_length == 0 {
            return Err(LanguageModelStreamError::NoSeedToken);
        }

        if self.model_state.max_context_length.is_some_and(|limit| {
            self.model_state.transformer_state.context_length() as usize + total_input_length > limit as usize
        }) {
            return Err(LanguageModelStreamError::ContextOverflow);
        }

        #[cfg(all(feature = "ane", target_os = "macos"))]
        if let Some(job) = self.try_ane_lfm3_prefill(input)? {
            return Ok(job);
        }

        let _span = CpuSpan::start(self.options.timestamps.as_ref(), "prefill");

        let mut prefill_parts = input.iter().copied().filter(|part| !matches!(part, LanguageModelInput::Tokens([])));
        let Some(LanguageModelInput::Tokens(last_tokens)) = prefill_parts.next_back() else {
            return Err(VisionEncodeError::<B>::ImageAtEnd.into());
        };

        // Only the last nonempty text chunk supplies logits for sampling.
        let mut last_chunks = prefill_token_chunks(last_tokens, batch_size, use_ngram_ramp);
        let final_chunk = last_chunks.pop().expect("last_tokens is non-empty");
        let prefill_end = self.model_state.transformer_state.context_length() + total_input_length as u32;

        let prefix_steps = prefill_parts
            .flat_map(|part| match part {
                LanguageModelInput::Tokens(tokens) => prefill_token_chunks(tokens, batch_size, use_ngram_ramp)
                    .into_iter()
                    .map(LanguageModelInput::Tokens)
                    .collect::<Vec<_>>(),
                image => vec![image],
            })
            .chain(last_chunks.into_iter().map(LanguageModelInput::Tokens))
            .chain(once(LanguageModelInput::Tokens(final_chunk)));

        // Split the initial prefill exactly at the renderer-provided stable-prefix boundary.
        // Each step is accepted before its checkpoint is captured, so recurrent suffix markers
        // have been cleared and the checkpoint contains no conversational tokens.
        let initial_context = self.model_state.transformer_state.context_length() as usize;
        let anchor_boundary = self
            .options
            .anchor_c0_tokens
            .filter(|&boundary| initial_context == 0 && boundary > 0 && boundary < prefill_end as usize)
            .filter(|_| {
                self.prefix_coordinator.as_ref().is_some_and(|coordinator| coordinator.anchor_c0_id().is_none())
            });
        // Opt-in prompt restore point: a Frontier checkpoint `PROMPT_RESTORE_MARGIN` tokens before the prompt end.
        // Text-only prefills only (an image step has no token boundary to split at), and never when it would
        // coincide with, or sit within the margin of, the C0 capture planned above or the latest checkpoint.
        let restore_boundary = self
            .prefix_coordinator
            .as_ref()
            .filter(|_| {
                prompt_restore_point_enabled() && input.iter().all(|part| matches!(part, LanguageModelInput::Tokens(_)))
            })
            .and_then(|coordinator| {
                let nearby: Vec<usize> =
                    coordinator.latest_checkpoint_len().into_iter().chain(anchor_boundary).collect();
                prompt_restore_boundary(
                    initial_context,
                    prefill_end as usize,
                    coordinator.policy().anchor_c0_tokens,
                    &nearby,
                )
            });
        let capture_boundaries: Vec<(usize, CheckpointAnchorKind)> = anchor_boundary
            .map(|boundary| (boundary, CheckpointAnchorKind::PinnedAnchorC0))
            .into_iter()
            .chain(restore_boundary.map(|boundary| (boundary, CheckpointAnchorKind::Frontier)))
            .collect();
        let mut scheduled_steps = Vec::new();
        let mut consumed_tokens = initial_context;
        for step in prefix_steps {
            match step {
                LanguageModelInput::Tokens(mut tokens) => {
                    // Split at every capture boundary strictly inside the step; the piece ending exactly at one
                    // carries its capture, which runs after that piece has been fully computed.
                    while let Some(&(boundary, kind)) = capture_boundaries
                        .iter()
                        .filter(|(boundary, _)| {
                            *boundary > consumed_tokens && *boundary < consumed_tokens + tokens.len()
                        })
                        .min_by_key(|(boundary, _)| *boundary)
                    {
                        let split_at = boundary - consumed_tokens;
                        scheduled_steps.push((LanguageModelInput::Tokens(&tokens[..split_at]), Some((boundary, kind))));
                        tokens = &tokens[split_at..];
                        consumed_tokens = boundary;
                    }
                    consumed_tokens += tokens.len();
                    let capture_after =
                        capture_boundaries.iter().find(|(boundary, _)| *boundary == consumed_tokens).copied();
                    scheduled_steps.push((LanguageModelInput::Tokens(tokens), capture_after));
                },
                image @ LanguageModelInput::Image {
                    ..
                } => scheduled_steps.push((image, None)),
            }
        }
        let Some((last_step, capture_after_last)) = scheduled_steps.pop() else {
            return Err(LanguageModelStreamError::NoSeedToken);
        };
        let LanguageModelInput::Tokens(mut final_chunk) = last_step else {
            return Err(VisionEncodeError::<B>::ImageAtEnd.into());
        };
        let new_context_length = prefill_end - final_chunk.len() as u32;
        self.model_state
            .transformer_state
            .prepare(new_context_length, max_batch_length as u32)
            .map_err(LanguageModelStreamError::Backend)?;
        let mut command_buffer = self.start_recording("prefill")?;
        let mut pendings = Vec::with_capacity(number_of_batches);
        command_buffer.debug_point(&format!(
            "prefill at context {}, suffix {} ({} batches)",
            self.model_state.transformer_state.context_length(),
            total_input_length,
            number_of_batches
        ));

        for (step, capture_after) in scheduled_steps {
            match step {
                LanguageModelInput::Tokens(chunk) => {
                    Self::prefill_tokens(
                        self.model,
                        self.model_state,
                        &self.options,
                        self.context_ring.as_mut(),
                        &self.allocation_pool,
                        chunk,
                        false,
                        false,
                        prefill_end,
                        &mut command_buffer,
                        &mut pendings,
                    )?;
                    if let Some((boundary, kind)) = capture_after {
                        Self::capture_prefill_boundary(
                            self.prefix_coordinator.as_deref_mut(),
                            self.model_state,
                            boundary,
                            kind,
                            &mut command_buffer,
                        )?;
                    }
                    pendings.push(command_buffer.end_encoding().submit());
                    command_buffer = self.start_recording("prefill")?;
                },
                LanguageModelInput::Image {
                    image,
                    pad_token_id,
                } => Self::prefill_image(
                    self.model,
                    self.model_state,
                    &self.options,
                    image,
                    pad_token_id,
                    prefill_end,
                    &mut command_buffer,
                )?,
            }
        }

        if self.model.decoder.prefill_cache_skips_trailing_layers() && final_chunk.len() > 1 {
            let (prefix, last) = final_chunk.split_at(final_chunk.len() - 1);
            Self::prefill_tokens(
                self.model,
                self.model_state,
                &self.options,
                self.context_ring.as_mut(),
                &self.allocation_pool,
                prefix,
                false,
                false,
                prefill_end,
                &mut command_buffer,
                &mut pendings,
            )?;
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording("prefill")?;
            final_chunk = last;
        }

        let screened = self.screened_readout();
        let (decoder_output, token_ids) = Self::prefill_tokens(
            self.model,
            self.model_state,
            &self.options,
            self.context_ring.as_mut(),
            &self.allocation_pool,
            final_chunk,
            true,
            screened,
            prefill_end,
            &mut command_buffer,
            &mut pendings,
        )?;
        if let Some((boundary, kind)) = capture_after_last {
            Self::capture_prefill_boundary(
                self.prefix_coordinator.as_deref_mut(),
                self.model_state,
                boundary,
                kind,
                &mut command_buffer,
            )?;
        }
        let batch_dim = BatchTopology::flat(final_chunk.len() as u32);
        let logits = decoder_output.logits.unwrap();

        let seeds = if matches!(self.options.sampling_method, SamplingMethod::Stochastic { .. }) {
            Some(
                command_buffer
                    .allocate_constant_from_slice(&[self
                        .model_state
                        .prng
                        .derive(self.model_state.tokens.len() as u64 - 1)])
                    .map_err(LanguageModelStreamError::Backend)?,
            )
        } else {
            None
        };

        let force_think_close = self.thinking_guard.as_ref().is_some_and(ThinkingGuard::should_force_close);
        let bitmask = if self.options.grammar.is_some() || force_think_close {
            let mut bitmask = command_buffer
                .allocate_constant(
                    self.model.vocab_size.div_ceil(DataType::U32.size_in_bits()) * DataType::U32.size_in_bytes(),
                )
                .map_err(LanguageModelStreamError::Backend)?;

            if force_think_close {
                // Grammar first, then force `</think>` only if the grammar's root row allows it.
                let grammar_filled = match self.options.grammar.as_mut() {
                    Some(grammar) => grammar.next_bitmask(bitmask.as_slice_mut()),
                    None => false,
                };
                self.thinking_guard.as_ref().unwrap().force_close_unless_grammar_forbids(
                    bitmask.as_slice_mut(),
                    self.model.vocab_size,
                    grammar_filled,
                );
                Some(bitmask)
            } else if let Some(grammar) = self.options.grammar.as_mut()
                && grammar.next_bitmask(bitmask.as_slice_mut())
            {
                Some(bitmask)
            } else {
                None
            }
        } else {
            None
        };

        let output_norm = decoder_output.final_hidden.filter(|_| self.model.speculator.is_some());
        let sampled_row = batch_dim.size() - 1;
        let output_token = self
            .model
            .sampling
            .encode(
                &logits,
                seeds.as_ref(),
                bitmask.as_ref(),
                self.context_ring.as_ref(),
                Some(&token_ids),
                &batch_dim,
                (sampled_row..sampled_row + 1).into(),
                &self.options.sampling_method,
                &mut command_buffer,
            )
            .map_err(LanguageModelStreamError::Backend)?;

        if let Some(suffix_repetition_length) = self.options.sampling_method.context_length() {
            self.model.context_ring_update.encode(
                &token_ids,
                self.context_ring.as_mut().unwrap(),
                suffix_repetition_length,
                batch_dim.size(),
                &mut command_buffer,
            );
        }

        drop(seeds);
        drop(bitmask);
        drop(token_ids);

        self.metrics.num_prefill_forward_passes += 1;
        self.metrics.num_tokens_prefilled += total_input_length;
        self.metrics.num_tokens_proposed += 1;

        pendings.push(command_buffer.end_encoding().submit());

        // Index the prompt for prompt lookup while the GPU runs the prefill (incremental: only new tokens).
        if self.lookup_gate.is_some()
            && let Some(lookup) = self.model_state.prompt_lookup.as_mut()
        {
            lookup.sync_tokens(&self.model_state.tokens);
        }

        Ok(GenerationJob::Pending {
            output_norm,
            output_tokens: output_token,
            batch_dim,
            input_token_ids: None,
            trie_cpu: None,
            tree_draft: None,
            trie_seeds: None,
            hidden_features: decoder_output.hidden_features,
            capture_span: None,
            pendings: pendings.into_boxed_slice(),
            lookup_draft_len: 0,
            lookup_deep: false,
            depth_arm: None,
        })
    }

    /// `target_accept_len`: `last_job`'s target accept, encoded behind the draft.
    pub async fn get_and_queue_pass(
        &mut self,
        mut last_job: GenerationJob<B>,
        target_accept_len: Option<usize>,
    ) -> Result<(ResolvedJob<B>, GenerationJob<B>), LanguageModelStreamError<B>> {
        let mut capture_span = CAPTURE_MATCHER
            .capture::<B>(&self.model.engine.context, &format!("decode:{}", self.metrics.num_decode_forward_passes))?;

        let queue_span = CpuSpan::start(self.options.timestamps.as_ref(), "queue pass");
        let round = self.metrics.num_decode_forward_passes;
        let mut command_buffer = self.start_recording(&format!("decode {round}"))?;
        let mut pendings = Vec::new();

        // Speculator pass
        let context_length =
            self.model_state.transformer_state.context_length() + target_accept_len.unwrap_or(0) as u32;
        let mut cpu_token = None;
        let mut trie_cpu = None;
        let mut tree_draft = None;
        let mut lookup_draft_len = 0;
        let mut lookup_deep = false;
        let mut depth_arm = None;
        // With depth control the controller picks this pass's arm; without it `make_shape` is called exactly as
        // before.
        let planned_arm = if self.propose_trie && self.model.speculator.is_some() {
            self.depth_controller.as_mut().map(DepthController::next_arm)
        } else {
            None
        };
        let (batch_dim, token_ids, trie_seeds, mut speculator_pendings) = if self.propose_trie
            && let Some(speculator) = &self.model.speculator
            && let Some(shape) = {
                let remaining_context =
                    self.model_state.max_context_length.map(|max_context_length| max_context_length - context_length);
                match planned_arm {
                    Some(arm) => speculator.make_shape_at(remaining_context, arm),
                    None => speculator.make_shape(remaining_context),
                }
            } {
            let last_batch_dim = last_job.batch_dim();

            let (target_output_norm, target_output_token) = if last_batch_dim.full_accept() {
                let norm_buffer = last_job.output_norm_buffer().unwrap();
                let token_buffer = last_job.output_tokens_buffer();
                (norm_buffer.subrange(..), token_buffer.subrange(..))
            } else {
                // TODO(perf): CPU-bubble: for `accepted_indices`, to find where the root of the
                // speculator should be (technically this is always resolved by having to wait for
                // what tokens where emitted, so the actual bubble is in `generate`)
                let resolved = last_job
                    .resolve(
                        &self.model.engine.context,
                        self.options.grammar.as_mut(),
                        self.options.timestamps.as_ref(),
                    )
                    .await?;
                let batch_dim = &resolved.batch_dim;
                let norm_buffer = resolved.output_norm_buffer.as_ref().unwrap();
                let token_buffer = &resolved.output_tokens_buffer;

                let (accepted_indices, _) = resolved.accepted_indices_and_input_tokens.as_ref().unwrap();
                cpu_token = Some(resolved.last_output_token().1);

                let row = (*accepted_indices.last().unwrap()) as usize;
                let norm_row_bytes = norm_buffer.size() / batch_dim.size() as usize;
                let token_word_bytes = DataType::U32.size_in_bytes();
                (
                    norm_buffer.subrange(row * norm_row_bytes..(row + 1) * norm_row_bytes),
                    token_buffer.subrange(row * token_word_bytes..(row + 1) * token_word_bytes),
                )
            };

            // Prompt lookup (opt-in): when the recent tokens repeat an earlier span of the context, propose the
            // span's continuation as a chain INSTEAD of running the DFlash draft for this pass. Needs the root
            // (previous sampled token) on the CPU, which is only already the case after a trie job resolved
            // (`cpu_token`); otherwise it is skipped rather than adding a CPU bubble.
            let effective_deep = match (self.deep_ramp.as_ref(), self.deep_verify.as_ref()) {
                (Some(ramp), Some(base)) => Some(ramp.config(base)),
                _ => self.deep_verify,
            };
            let lookup_pass = match (self.lookup_gate.as_mut(), self.model_state.prompt_lookup.as_mut(), cpu_token) {
                (Some(gate), Some(lookup), Some(root)) => lookup_pass::<B>(
                    lookup,
                    gate,
                    &self.model_state.tokens,
                    &self.options.sampling_method,
                    self.model_state.prng.seed(),
                    &self.model.engine.context,
                    root,
                    &shape,
                    context_length,
                    effective_deep.as_ref(),
                    self.model_state
                        .max_context_length
                        .map(|max_context_length| max_context_length.saturating_sub(context_length)),
                )?,
                _ => None,
            };
            if let Some(lookup) = lookup_pass {
                // Everything downstream (verify, grammar, n-gram reads, accept, `encode_accept` of the speculator
                // from the target's hidden features) works on any trie; DFlash is simply not drafted this pass.
                lookup_draft_len = lookup.draft_len;
                lookup_deep = lookup.deep;
                self.metrics.num_lookup_passes += 1;
                self.metrics.num_lookup_tokens_proposed += lookup.draft_len;
                trie_cpu = Some(lookup.trie_cpu);
                // A lookup chain replaces this arm's DFlash draft, so its yield and time count for the arm: with
                // lookup on, a tree arm's throughput includes the copy wins plain decode can never get (lookup
                // needs the CPU root of a resolved tree pass).
                depth_arm = planned_arm;
                (lookup.topology, lookup.token_ids, lookup.seeds, None)
            } else {
                depth_arm = planned_arm;
                let mut draft = speculator.encode_draft(
                    self.model_state.speculator_state.as_mut().unwrap(),
                    target_output_token,
                    self.model.decoder.embedding(),
                    &shape,
                    &mut command_buffer,
                )?;

                let draft_pending = command_buffer.end_encoding().submit();
                command_buffer = self.start_recording(&format!("decode {round} (tree)"))?;

                let proposal = speculator.propose_tree(
                    &mut draft,
                    target_output_norm,
                    target_output_token,
                    self.model.decoder.embedding(),
                    shape,
                    &self.options.sampling_method,
                    &self.model_state.prng,
                    &mut command_buffer,
                )?;

                tree_draft = Some(draft);
                let trie_pending = command_buffer.end_encoding().submit();
                command_buffer = self.start_recording(&format!("decode {round} (forward pass)"))?;

                (proposal.topology, proposal.token_ids, proposal.seeds, Some([draft_pending, trie_pending]))
            }
        } else {
            if planned_arm == Some(0) {
                depth_arm = Some(0);
            }
            let batch_dim = BatchTopology::flat(1);
            let context = command_buffer.context();
            let token_word_bytes = DataType::U32.size_in_bytes();
            let mut token_ids = context
                .create_buffer_gpu(batch_dim.size() as usize * token_word_bytes)
                .map_err(LanguageModelStreamError::Backend)?;

            let token_range = if last_job.batch_dim().full_accept() {
                0..token_word_bytes
            } else {
                // Technically a CPU-bubble, but only hit at the end of context window.
                let resolved = last_job
                    .resolve(
                        &self.model.engine.context,
                        self.options.grammar.as_mut(),
                        self.options.timestamps.as_ref(),
                    )
                    .await?;
                let (row, token) = resolved.last_output_token();
                cpu_token = Some(token);
                row * token_word_bytes..(row + 1) * token_word_bytes
            };

            command_buffer.encode_copy(last_job.output_tokens_buffer().subrange(token_range), &mut token_ids);

            (batch_dim, token_ids, None, None)
        };

        if let (Some(accept_len), GenerationJob::Resolved(resolved)) = (target_accept_len, &last_job) {
            let accepted_indices = &resolved.accepted_indices_and_input_tokens.as_ref().unwrap().0[..accept_len];
            self.model_state
                .transformer_state
                .encode_accept(&resolved.batch_dim, accepted_indices, &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;
        }

        // Main (verifier) forward pass
        command_buffer.debug_point(&format!(
            "decode round {} at context {} suffix {}",
            self.metrics.num_decode_forward_passes,
            context_length,
            batch_dim.size()
        ));

        self.model_state
            .transformer_state
            .prepare(context_length, batch_dim.size())
            .map_err(LanguageModelStreamError::Backend)?;

        let encode_span = CpuSpan::start(self.options.timestamps.as_ref(), "encode layers");
        let mut pass = self.model.decoder.begin(
            &token_ids,
            &batch_dim,
            Some((0..batch_dim.size()).into()),
            &mut command_buffer,
        )?;

        // The layers before the n-gram get their own command buffer, so they run during
        // the read, but we can still *encode* the rest while we're fetching rows.
        if self.model.decoder.has_pre_ngram_steps() {
            pass = self.model.decoder.encode_pre_ngram(
                pass,
                &batch_dim,
                &mut self.model_state.transformer_state,
                &mut command_buffer,
            )?;
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording(&format!("decode {round} (n-gram layers)"))?;
        }
        let screened = self.screened_readout();
        let decoder_output = self.model.decoder.finish_with_readout(
            pass,
            &batch_dim,
            &mut self.model_state.transformer_state,
            screened,
            &mut command_buffer,
        )?;
        drop(encode_span);

        let mut ngram_ahead = None;
        if self.model.decoder.has_ngram_embeddings()
            && let Some([draft_pending, trie_pending]) = speculator_pendings.take()
        {
            let wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for speculator");
            wait(draft_pending, self.options.timestamps.as_ref()).await.map_err(LanguageModelStreamError::Backend)?;
            // Read the guessed nodes' rows while the tree is built.
            if let (Some(root), Some(draft)) = (cpu_token, &tree_draft)
                && let Some((tokens, parents)) = draft
                    .guess(&self.model.engine.context, root, batch_dim.size() as usize)
                    .await
                    .map_err(LanguageModelStreamError::Backend)?
            {
                ngram_ahead = Some(self.model.decoder.start_ngram_read(
                    &mut self.model_state.transformer_state,
                    &tokens,
                    Some(&parents),
                    None,
                ));
            }
            wait(trie_pending, self.options.timestamps.as_ref()).await.map_err(LanguageModelStreamError::Backend)?;
            drop(wait_span);

            let _copyout_span = CpuSpan::start(self.options.timestamps.as_ref(), "copyout trie");
            trie_cpu = Some(copyout_trie(&*self.model.engine.context, &batch_dim, &token_ids).await?);
        }

        let mut ngram_read = None;
        if self.model.decoder.has_ngram_embeddings() {
            if let Some((nodes, tokens)) = &trie_cpu {
                // trim padding rows
                let real = nodes.iter().position(|node| node.trie_start == u32::MAX).unwrap_or(nodes.len());
                let parents = nodes[..real].iter().map(|node| node.parent).collect::<Box<[_]>>();
                let _read_span = CpuSpan::start(self.options.timestamps.as_ref(), "start n-gram read");
                ngram_read = Some(self.model.decoder.start_ngram_read(
                    &mut self.model_state.transformer_state,
                    &tokens[..real],
                    Some(&parents),
                    ngram_ahead,
                ));
            } else {
                let token = match cpu_token {
                    Some(token) => token,
                    None => {
                        last_job
                            .resolve(
                                &self.model.engine.context,
                                self.options.grammar.as_mut(),
                                self.options.timestamps.as_ref(),
                            )
                            .await?
                            .last_output_token()
                            .1
                    },
                };
                let _read_span = CpuSpan::start(self.options.timestamps.as_ref(), "start n-gram read");
                ngram_read = Some(self.model.decoder.start_ngram_read(
                    &mut self.model_state.transformer_state,
                    &[token],
                    None,
                    None,
                ));
            }
        }

        if let Some(read) = ngram_read {
            let _wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for n-gram rows");
            self.model
                .decoder
                .finish_ngram_read(&mut self.model_state.transformer_state, read)
                .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
        }

        let thinking_guard_active = self.thinking_guard.is_some();
        if self.options.grammar.is_some() || thinking_guard_active {
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording(&format!("decode {round} (sample and accept)"))?;

            // Not a CPU-bubble, forward pass is overlapped.
            let resolved = last_job
                .resolve(&self.model.engine.context, self.options.grammar.as_mut(), self.options.timestamps.as_ref())
                .await?;
            if let Some(guard) = self.thinking_guard.as_mut() {
                resolved.observe_with(guard);
            }
        }

        let force_think_close = self.thinking_guard.as_ref().is_some_and(ThinkingGuard::should_force_close);
        let bitmask = if self.options.grammar.is_some() || force_think_close {
            let mut bitmask = command_buffer
                .allocate_constant(
                    self.model.vocab_size.div_ceil(DataType::U32.size_in_bits())
                        * DataType::U32.size_in_bytes()
                        * batch_dim.size() as usize,
                )
                .map_err(LanguageModelStreamError::Backend)?;

            if force_think_close && self.options.grammar.is_none() {
                self.thinking_guard
                    .as_ref()
                    .unwrap()
                    .fill_force_close_bitmask(bitmask.as_slice_mut(), self.model.vocab_size);
                Some(bitmask)
            } else if let Some(grammar) = self.options.grammar.as_mut() {
                let was_filled = if batch_dim.nodes().is_some() {
                    if trie_cpu.is_none()
                        && let Some(speculator_pendings) = speculator_pendings.take()
                    {
                        let wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for speculator");
                        for pending in speculator_pendings {
                            wait(pending, self.options.timestamps.as_ref())
                                .await
                                .map_err(LanguageModelStreamError::Backend)?;
                        }
                        drop(wait_span);

                        let _copyout_span = CpuSpan::start(self.options.timestamps.as_ref(), "copyout trie");
                        trie_cpu = Some(copyout_trie(&*self.model.engine.context, &batch_dim, &token_ids).await?);
                    }
                    let (trie_nodes, trie_tokens) = trie_cpu.as_ref().unwrap();
                    let trie_tokens = trie_tokens.iter().map(|&t| t as u64).collect::<Box<[_]>>();

                    trie::fill_bitmasks(
                        trie_nodes,
                        &trie_tokens,
                        bitmask.as_slice_mut(),
                        self.model.vocab_size,
                        grammar,
                    )
                } else {
                    grammar.next_bitmask(bitmask.as_slice_mut())
                };

                if force_think_close {
                    // Rows 1.. keep their grammar masks; the root row is forced to `</think>` unless the
                    // grammar forbids it there (the grammar wins, so the row is never empty).
                    self.thinking_guard.as_ref().unwrap().force_close_unless_grammar_forbids(
                        bitmask.as_slice_mut(),
                        self.model.vocab_size,
                        was_filled,
                    );
                    Some(bitmask)
                } else {
                    was_filled.then_some(bitmask)
                }
            } else {
                None
            }
        } else {
            None
        };

        pendings.extend(speculator_pendings.into_iter().flatten());

        let flat_seed =
            if trie_seeds.is_none() && matches!(self.options.sampling_method, SamplingMethod::Stochastic { .. }) {
                Some(
                    command_buffer
                        .allocate_constant_from_slice(&[self.model_state.prng.derive(context_length as u64)])
                        .map_err(LanguageModelStreamError::Backend)?,
                )
            } else {
                None
            };

        let seeds = trie_seeds
            .as_ref()
            .map(|seeds| seeds as &dyn GpuBuffer<Backend = B>)
            .or_else(|| flat_seed.as_ref().map(|seed| seed as &dyn GpuBuffer<Backend = B>));

        let output_tokens = self
            .model
            .sampling
            .encode(
                &decoder_output.logits.unwrap(),
                seeds,
                bitmask.as_ref(),
                self.context_ring.as_ref(),
                Some(&token_ids),
                &batch_dim,
                (0..batch_dim.size()).into(),
                &self.options.sampling_method,
                &mut command_buffer,
            )
            .map_err(LanguageModelStreamError::Backend)?;

        drop(bitmask);

        // new job and statistics
        self.metrics.num_decode_forward_passes += 1;
        self.metrics.num_tokens_proposed += batch_dim.size() as usize;

        if batch_dim.full_accept() {
            self.model_state
                .transformer_state
                .encode_accept(&batch_dim, &(0..batch_dim.size()).collect::<Box<[u32]>>(), &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;

            if let Some(speculator) = self.model.speculator.as_ref() {
                let speculator_state = self.model_state.speculator_state.as_mut().unwrap();
                speculator.encode_accept(
                    speculator_state,
                    &decoder_output.hidden_features,
                    &(0..batch_dim.size()).collect::<Box<[u32]>>(),
                    None,
                    &mut command_buffer,
                )?;
            }

            if let Some(suffix_repetition_length) = self.options.sampling_method.context_length() {
                self.model.context_ring_update.encode(
                    &token_ids,
                    self.context_ring.as_mut().unwrap(),
                    suffix_repetition_length,
                    batch_dim.size(),
                    &mut command_buffer,
                );
            }
        }

        drop(flat_seed);

        pendings.push(command_buffer.end_encoding().submit());
        drop(queue_span);

        if batch_dim.full_accept() {
            capture_span.take();
        }

        let new_job = GenerationJob::Pending {
            output_norm: decoder_output.final_hidden.filter(|_| self.model.speculator.is_some()),
            output_tokens,
            batch_dim,
            input_token_ids: Some(token_ids),
            trie_cpu,
            tree_draft,
            trie_seeds,
            hidden_features: decoder_output.hidden_features,
            capture_span,
            pendings: pendings.into_boxed_slice(),
            lookup_draft_len,
            lookup_deep,
            depth_arm,
        };

        // Return results
        // NOTE: not a CPU bubble. The next job has already been scheduled.
        let resolved_job = self.resolve_take(last_job).await?;

        Ok((resolved_job, new_job))
    }

    fn encode_accept(
        &mut self,
        resolved: &mut ResolvedJob<B>,
        accept_len: usize,
        target: bool,
    ) -> Result<Option<<<B as Backend>::CommandBuffer as CommandBuffer>::Pending>, LanguageModelStreamError<B>> {
        let batch_dim = &resolved.batch_dim;

        if batch_dim.full_accept() {
            return Ok(None);
        }

        let mut command_buffer = self.start_recording("accept")?;

        let (accepted_token_indices, accepted_input_token_ids) =
            resolved.accepted_indices_and_input_tokens.as_ref().unwrap();
        let accepted_token_indices = &accepted_token_indices[..accept_len];
        let accepted_input_token_ids = &accepted_input_token_ids[..accept_len];

        if target {
            self.model_state
                .transformer_state
                .encode_accept(batch_dim, accepted_token_indices, &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;
        }

        if let Some(speculator) = self.model.speculator.as_ref() {
            speculator.encode_accept(
                self.model_state.speculator_state.as_mut().unwrap(),
                &resolved.hidden_features,
                accepted_token_indices,
                None,
                &mut command_buffer,
            )?;
        }

        if let Some(suffix_repetition_length) = self.options.sampling_method.context_length() {
            // TODO: This can be provided by a `verify_trie` kernel.
            let accepted_input_token_ids_const = command_buffer
                .allocate_constant_from_slice(
                    &accepted_input_token_ids.iter().map(|token_id| *token_id as u32).collect::<Box<[u32]>>(),
                )
                .map_err(LanguageModelStreamError::Backend)?;

            self.model.context_ring_update.encode(
                &accepted_input_token_ids_const,
                self.context_ring.as_mut().unwrap(),
                suffix_repetition_length,
                accepted_token_indices.len() as u32,
                &mut command_buffer,
            );
            drop(accepted_input_token_ids_const);
        }

        let pending = command_buffer.end_encoding().submit();
        resolved.capture_span.take();

        Ok(Some(pending))
    }

    /// Whether this stream's logits only feed a plain greedy argmax, so the exact screened readout can replace the
    /// full one (it leaves pruned vocabulary rows at `-inf`).
    fn screened_readout(&self) -> bool {
        let plain_greedy = matches!(
            self.options.sampling_method,
            SamplingMethod::Greedy {
                temperature: None,
                top_k: None,
                top_p: None,
                min_p: None,
                repetition_penalty: None,
                presence_penalty: None,
                frequency_penalty: None,
                ..
            }
        );
        crate::engine::screened_head_config::screened_head_enabled()
            && self.model.decoder.embedding().has_screened_head()
            && plain_greedy
            && self.options.grammar.is_none()
            && self.thinking_guard.is_none()
    }

    fn prefill_tokens(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        options: &LanguageModelStreamOptions,
        context_ring: Option<&mut B::GlobalGpuBuffer>,
        allocation_pool: &Arc<B::AllocationPool>,
        tokens: &[u64],
        sample: bool,
        screened: bool,
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        pendings: &mut Vec<<B::CommandBuffer as CommandBuffer>::Pending>,
    ) -> Result<(DecoderEncodeOutput<B>, B::ConstantBuffer), LanguageModelStreamError<B>> {
        let row_count = tokens.len() as u32;
        let tokens_u32 = tokens.iter().map(|&id| id as u32).collect::<Box<[_]>>();

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
        let mut token_ids =
            command_buffer.allocate_constant_from_slice(&tokens_u32).map_err(LanguageModelStreamError::Backend)?;
        let batch_dim = BatchTopology::flat(row_count);
        let output_range = sample.then(|| (row_count - 1..row_count).into());
        let mut pass = model.decoder.begin(&token_ids, &batch_dim, output_range, command_buffer)?;

        // Overlap first layer (this is mostly for chunk 0, later chunks are overllaped with entire earlier chunks)
        if model.decoder.has_pre_ngram_steps() {
            pass =
                model.decoder.encode_pre_ngram(pass, &batch_dim, &mut model_state.transformer_state, command_buffer)?;
            let next = model
                .engine
                .context
                .create_command_buffer(Some("prefill (n-gram layers)"), Some(allocation_pool.clone()))
                .map_err(LanguageModelStreamError::Backend)?;
            let next = record(next, options.timestamps.as_ref());
            drop(token_ids);
            pendings.push(mem::replace(command_buffer, next).end_encoding().submit());
            token_ids =
                command_buffer.allocate_constant_from_slice(&tokens_u32).map_err(LanguageModelStreamError::Backend)?;
        }
        drop(encode_span);

        let ngram_read = model.decoder.has_ngram_embeddings().then(|| {
            let _read_span = CpuSpan::start(options.timestamps.as_ref(), "start n-gram read");
            model.decoder.start_ngram_read(&mut model_state.transformer_state, &tokens_u32, None, None)
        });

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
        let output = model.decoder.finish_with_readout(
            pass,
            &batch_dim,
            &mut model_state.transformer_state,
            sample && screened,
            command_buffer,
        )?;
        drop(encode_span);

        if let Some(read) = ngram_read {
            let _wait_span = CpuSpan::start(options.timestamps.as_ref(), "wait for n-gram rows");
            model
                .decoder
                .finish_ngram_read(&mut model_state.transformer_state, read)
                .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
        }

        Self::accept_prefill(model, model_state, &batch_dim, &output.hidden_features, prefill_end, command_buffer)?;
        model_state.tokens.extend_from_slice(tokens);

        if !sample && let Some(length) = options.sampling_method.context_length() {
            model.context_ring_update.encode(&token_ids, context_ring.unwrap(), length, row_count, command_buffer);
        }

        Ok((output, token_ids))
    }

    fn prefill_image(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        options: &LanguageModelStreamOptions,
        image: &VisionImage,
        pad_token_id: u64,
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        let vision_model = model.vision_model.as_ref().ok_or(VisionEncodeError::<B>::NoVisionEncoder)?;

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "vision encode");
        let image = vision_model.encode(image, command_buffer)?;
        drop(encode_span);

        let row_count = image.grid.cell_count();
        let row_size = image.embeddings.size() / row_count as usize;
        let image_chunk_capacity = model.decoder.transformer().prefill_chunk_capacity();
        for start in (0..row_count).step_by(image_chunk_capacity as usize) {
            let length = (row_count - start).min(image_chunk_capacity);

            if model.decoder.has_ngram_embeddings() {
                let pads = vec![pad_token_id as u32; length as usize];
                model
                    .decoder
                    .prepare_ngram_rows(&mut model_state.transformer_state, &pads, None)
                    .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
            }

            let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
            let mut embedded = command_buffer
                .allocate_scratch(length as usize * row_size)
                .map_err(LanguageModelStreamError::Backend)?;
            command_buffer.encode_copy(
                image.embeddings.subrange(start as usize * row_size..(start + length) as usize * row_size),
                &mut embedded,
            );
            let batch_dim = BatchTopology::image(image.grid, start..start + length);
            let output = model
                .decoder
                .transformer()
                .encode(
                    embedded,
                    None::<&B::ScratchBuffer>,
                    &batch_dim,
                    None,
                    Some(&mut model_state.transformer_state),
                    command_buffer,
                )
                .map_err(DecoderError::from)?;
            drop(encode_span);

            Self::accept_prefill(model, model_state, &batch_dim, &output.hidden_features, prefill_end, command_buffer)?;
        }
        Ok(())
    }

    fn accept_prefill(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        batch_dim: &BatchTopology<B>,
        hidden_features: &[B::ScratchBuffer],
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        let rows = (0..batch_dim.size()).collect::<Box<[_]>>();
        model_state
            .transformer_state
            .encode_accept(batch_dim, &rows, command_buffer)
            .map_err(LanguageModelStreamError::Backend)?;
        if let Some(speculator) = model.speculator.as_ref() {
            speculator.encode_accept(
                model_state.speculator_state.as_mut().unwrap(),
                hidden_features,
                &rows,
                Some(prefill_end),
                command_buffer,
            )?;
        }
        Ok(())
    }
}

async fn copyout_trie<B: Backend>(
    context: &B::Context,
    batch_dim: &BatchTopology<B>,
    token_ids: &B::GlobalGpuBuffer,
) -> Result<(Vec<TrieNodeGpu>, Vec<u32>), LanguageModelStreamError<B>> {
    let nodes = context
        .copyout::<TrieNodeGpu>(batch_dim.nodes().expect("trie batch carries trie nodes"))
        .await
        .map_err(LanguageModelStreamError::Backend)?;
    let tokens = context.copyout::<u32>(token_ids).await.map_err(LanguageModelStreamError::Backend)?;
    Ok((nodes, tokens))
}

impl<'a, B: Backend> LanguageModelStream<'a, B> {
    pub fn new(
        model: &'a LanguageModel<B>,
        input: &[LanguageModelInput<'_>],
        model_state: &'a mut LanguageModelState<B>,
        options: LanguageModelStreamOptions,
    ) -> Result<Self, LanguageModelStreamError<B>> {
        Self::new_with_prefix_coordinator(model, input, model_state, None, options)
    }

    pub fn new_with_prefix_coordinator(
        model: &'a LanguageModel<B>,
        input: &[LanguageModelInput<'_>],
        model_state: &'a mut LanguageModelState<B>,
        prefix_coordinator: Option<&'a mut HybridPrefixCoordinator<B>>,
        options: LanguageModelStreamOptions,
    ) -> Result<Self, LanguageModelStreamError<B>> {
        let mut submitter = StreamEnqueuer::new(model, model_state, prefix_coordinator, options)?;
        let job = submitter.prefill(input)?;

        Ok(Self {
            submitter,
            emitting: None,
            job: Some(job),
        })
    }

    pub fn closed(&self) -> bool {
        self.job.is_none() && self.emitting.is_none()
    }

    fn emit_token(&mut self) -> Option<u64> {
        let (resolved, i) = self.emitting.as_mut()?;
        if *i >= resolved.output_tokens.len() {
            return None;
        }

        let token = resolved.output_tokens[*i];
        *i += 1;

        self.submitter.model_state.tokens.push(token);
        self.submitter.metrics.num_tokens_accepted += 1;
        self.submitter.metrics.num_tokens_returned += 1;
        Some(token)
    }

    pub async fn generate(&mut self) -> Result<Option<u64>, LanguageModelStreamError<B>> {
        if let Some(token) = self.emit_token() {
            return Ok(Some(token));
        }

        if let Some(job) = self.job.take() {
            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() >= max_context_length
            });

            if job.batch_dim().full_accept() && !context_full {
                let (last_job, new_job) = self.submitter.get_and_queue_pass(job, None).await?;
                self.job = Some(new_job);
                self.emitting = Some((last_job, 0));
            } else {
                let resolved = self.submitter.resolve_take(job).await?;
                self.submitter.capture_checkpoint_if_due().await?;
                self.emitting = Some((resolved, 0))
            }
        } else if let Some((mut queued, emitted_len)) = self.emitting.take() {
            let target_accept_len = (!queued.batch_dim.full_accept()).then_some(emitted_len);
            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() + target_accept_len.unwrap_or(0) as u32
                    >= max_context_length
            });

            // Accepted behind the next draft, unless there is none.
            let accept_pending = self.submitter.encode_accept(&mut queued, emitted_len, context_full)?;

            let queued_pass = if !context_full {
                Some(self.submitter.get_and_queue_pass(GenerationJob::Resolved(queued), target_accept_len).await?)
            } else {
                None
            };

            // NOTE: not a CPU bubble. The next pass has already been queued behind the accept.
            if let Some(pending) = accept_pending {
                let _span = CpuSpan::start(self.submitter.options.timestamps.as_ref(), "wait for accept");
                wait(pending, self.submitter.options.timestamps.as_ref())
                    .await
                    .map_err(LanguageModelStreamError::Backend)?;
            }

            // Important to keep `last_resolved` alive
            if let Some((last_resolved, new_job)) = queued_pass {
                let resolved_new = self.submitter.resolve_take(new_job).await?;
                self.submitter.capture_checkpoint_if_due().await?;
                drop(last_resolved);
                self.emitting = Some((resolved_new, 0))
            } else {
                assert!(self.emit_token().is_none());
            }
        }

        Ok(self.emit_token())
    }

    pub fn metrics(&self) -> &TokenStreamMetrics {
        &self.submitter.metrics
    }

    /// Per-request prompt-lookup counters (passes, accepted run lengths, deep passes).
    pub fn lookup_stats(&self) -> &LookupStats {
        &self.submitter.lookup_stats
    }

    /// Adaptive-depth statistics; `None` unless `UZU_SPEC_DEPTH_CONTROL` is on and a speculator with at least
    /// two arms is loaded.
    pub fn depth_stats(&self) -> Option<DepthStats> {
        self.submitter.depth_controller.as_ref().map(DepthController::stats)
    }

    pub async fn close(&mut self) -> Result<(), LanguageModelStreamError<B>> {
        let result = self.close_inner().await;
        if let Some(summary) = self.submitter.lookup_stats.summary() {
            eprintln!("[lookup] {summary}");
        }
        if let Some(controller) = self.submitter.depth_controller.as_ref() {
            eprintln!("[spec-depth] {}", controller.summary());
        }
        result
    }

    /// Cleanly drains any in-flight speculative pass while leaving the last emitted token
    /// un-encoded (`tokens.len() == context_length + 1`, `has_unaccepted_suffix() == false`) so
    /// the caller can promote this `LanguageModelState` directly into `BatchedPoolState` via
    /// `import_slot_from_prefill` and feed `tokens.last()` to `step_batched_decode`.
    ///
    /// Returns `Some(extra_token)` only if a pre-queued job (e.g. immediately after prefill) had
    /// to accept one row to clear its pending suffix; the caller should emit that token too.
    pub async fn close_for_promotion(&mut self) -> Result<Option<u64>, LanguageModelStreamError<B>> {
        if let Some(coordinator) = self.submitter.prefix_coordinator.as_deref_mut() {
            coordinator.invalidate_live_state();
        }
        let mut extra_token = None;
        if let Some((mut last_resolved, emitted_len)) = self.emitting.take() {
            if !last_resolved.batch_dim.full_accept() {
                assert!(emitted_len > 0, "cannot promote speculative batch with 0 emitted tokens");
                let accept_pending = self.submitter.encode_accept(&mut last_resolved, emitted_len, true)?;
                if let Some(pending) = accept_pending {
                    wait(pending, self.submitter.options.timestamps.as_ref())
                        .await
                        .map_err(LanguageModelStreamError::Backend)?;
                }
                drop(last_resolved);
                if let Some(job) = self.job.take() {
                    let mut next_resolved = self.submitter.resolve_take(job).await?;
                    if !next_resolved.batch_dim.full_accept() {
                        let accept_pending = self.submitter.encode_accept(&mut next_resolved, 1, true)?;
                        if let Some(pending) = accept_pending {
                            wait(pending, self.submitter.options.timestamps.as_ref())
                                .await
                                .map_err(LanguageModelStreamError::Backend)?;
                        }
                    }
                    let tok = next_resolved.output_tokens[0];
                    self.submitter.model_state.tokens.push(tok);
                    self.submitter.metrics.num_tokens_accepted += 1;
                    self.submitter.metrics.num_tokens_returned += 1;
                    extra_token = Some(tok);
                }
            } else {
                // Prefill job already accepted its prompt rows. If `emitted_len == 0`, push its token.
                if emitted_len == 0 && !last_resolved.output_tokens.is_empty() {
                    let tok = last_resolved.output_tokens[0];
                    self.submitter.model_state.tokens.push(tok);
                    self.submitter.metrics.num_tokens_accepted += 1;
                    self.submitter.metrics.num_tokens_returned += 1;
                    extra_token = Some(tok);
                }
                if let Some(job) = self.job.take() {
                    let mut next_resolved = self.submitter.resolve_take(job).await?;
                    if !next_resolved.batch_dim.full_accept() {
                        let accept_pending = self.submitter.encode_accept(&mut next_resolved, 1, true)?;
                        if let Some(pending) = accept_pending {
                            wait(pending, self.submitter.options.timestamps.as_ref())
                                .await
                                .map_err(LanguageModelStreamError::Backend)?;
                        }
                    }
                    let tok = next_resolved.output_tokens[0];
                    self.submitter.model_state.tokens.push(tok);
                    self.submitter.metrics.num_tokens_accepted += 1;
                    self.submitter.metrics.num_tokens_returned += 1;
                    extra_token = Some(tok);
                }
                drop(last_resolved);
            }
        } else if let Some(job) = self.job.take() {
            let mut resolved = self.submitter.resolve_take(job).await?;
            if !resolved.batch_dim.full_accept() {
                let accept_pending = self.submitter.encode_accept(&mut resolved, 1, true)?;
                if let Some(pending) = accept_pending {
                    wait(pending, self.submitter.options.timestamps.as_ref())
                        .await
                        .map_err(LanguageModelStreamError::Backend)?;
                }
            }
            if !resolved.output_tokens.is_empty() {
                let tok = resolved.output_tokens[0];
                self.submitter.model_state.tokens.push(tok);
                self.submitter.metrics.num_tokens_accepted += 1;
                self.submitter.metrics.num_tokens_returned += 1;
                extra_token = Some(tok);
            }
        }
        Ok(extra_token)
    }

    async fn close_inner(&mut self) -> Result<(), LanguageModelStreamError<B>> {
        if let Some((mut last_resolved, emitted_len)) = self.emitting.take() {
            let output_len = last_resolved.output_tokens.len();
            let accept_len = output_len.min(emitted_len + 1);
            let accept_pending = self.submitter.encode_accept(&mut last_resolved, accept_len, true)?;
            if let Some(pending) = accept_pending {
                wait(pending, self.submitter.options.timestamps.as_ref())
                    .await
                    .map_err(LanguageModelStreamError::Backend)?;
            }

            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() >= max_context_length
            });

            // Make sure last token is accepted.
            if emitted_len == output_len && !context_full {
                // Important to keep `prev_resolved` alive
                let (prev_resolved, next_job) = match self.job.take() {
                    Some(job) => (None, job),
                    None => {
                        self.submitter.propose_trie = false;
                        let queued =
                            self.submitter.get_and_queue_pass(GenerationJob::Resolved(last_resolved), None).await;
                        self.submitter.propose_trie = true;
                        let (prev_resolved, next_job) = queued?;
                        (Some(prev_resolved), next_job)
                    },
                };
                let mut next_resolved = self.submitter.resolve_take(next_job).await?;
                drop(prev_resolved);
                let accept_pending = self.submitter.encode_accept(&mut next_resolved, 1, true)?;
                if let Some(pending) = accept_pending {
                    wait(pending, self.submitter.options.timestamps.as_ref())
                        .await
                        .map_err(LanguageModelStreamError::Backend)?;
                }
            }
        };

        if let Some(job) = self.job.take() {
            self.submitter.resolve_take(job).await?;
        }

        // A checkpoint deferred while a draft was in flight is captured now that everything is accepted (skipped again
        // if a suffix is still pending). It is an optimisation for later turns, so a failure does not fail the close.
        if let Err(error) = self.submitter.capture_checkpoint_if_due().await {
            eprintln!("[prefix-cache] checkpoint at close skipped: {error}");
        }
        if let Err(error) = self.submitter.advance_frontier_checkpoint().await {
            eprintln!("[prefix-cache] frontier advance at close skipped: {error}");
        }
        if let Some(coordinator) = self.submitter.prefix_coordinator.as_ref()
            && let Err(error) = coordinator.persist_state_to_disk_with_speculator(
                &self.submitter.model_state.tokens,
                &self.submitter.model_state.transformer_state,
                self.submitter.model_state.speculator_state.as_ref(),
                &self.submitter.model.engine.context,
            )
        {
            eprintln!("[radix-disk] persist at close skipped: {error}");
        }

        Ok(())
    }
}

impl<'a, B: Backend> Drop for LanguageModelStream<'a, B> {
    fn drop(&mut self) {
        // While a panic unwinds, the state may be mid-pass: closing it would panic again and abort the process.
        if !self.closed()
            && !std::thread::panicking()
            && self
                .submitter
                .model
                .engine
                .context
                .device_capabilities()
                .contains(DeviceCapabilities::GLOBAL_BUFFERS_CPU_ACCESSIBLE)
        {
            let _ = block_on(self.close());
        }
    }
}

#[cfg(test)]
mod thinking_guard_tests {
    use tokenizers::{Tokenizer, models::wordlevel::WordLevel};
    use uzu_engine_macros::uzu_test;

    use super::ThinkingGuard;

    fn test_guard(max_thinking_tokens: u32) -> ThinkingGuard {
        let vocab = ["a", "b", "<think>", "</think>", "<eos>", "<unk>"]
            .into_iter()
            .enumerate()
            .map(|(id, tok)| (tok.to_string(), id as u32))
            .collect();
        let tokenizer = Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().unwrap());
        ThinkingGuard::new(max_thinking_tokens, &tokenizer).expect("guard")
    }

    #[uzu_test]
    fn thinking_guard_counts_each_job_once_across_observation_sites() {
        let mut guard = test_guard(100);
        guard.observe_tokens(&[2]);
        let tokens = [0u64];
        let mut job_observed = false;
        // get_and_queue_pass: job resolved and observed.
        guard.observe_once(&mut job_observed, &tokens);
        // resolve_take: same job resolved again (cached) and observed again.
        guard.observe_once(&mut job_observed, &tokens);
        // get_and_queue_pass re-entered with GenerationJob::Resolved(same job).
        guard.observe_once(&mut job_observed, &tokens);
        assert_eq!(guard.thinking_tokens_used, 1);
        // The next job has its own flag and is counted once.
        let mut next_observed = false;
        guard.observe_once(&mut next_observed, &[1]);
        guard.observe_once(&mut next_observed, &[1]);
        assert_eq!(guard.thinking_tokens_used, 2);
    }

    #[uzu_test]
    fn thinking_guard_forces_close_at_token_budget() {
        let vocab = ["a", "b", "<think>", "</think>", "<eos>", "<unk>"]
            .into_iter()
            .enumerate()
            .map(|(id, tok)| (tok.to_string(), id as u32))
            .collect();
        let tokenizer = Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().unwrap());
        let mut guard = ThinkingGuard::new(3, &tokenizer).expect("guard");

        // Prompt ends with <think>: active at 0 tokens used.
        guard.observe_tokens(&[0, 2]);
        guard.thinking_tokens_used = 0;
        assert!(!guard.should_force_close());

        guard.observe_tokens(&[0, 1]);
        assert!(!guard.should_force_close());

        guard.observe_tokens(&[1]);
        assert!(guard.should_force_close());

        let mut bitmask = [u32::MAX; 1];
        guard.fill_force_close_bitmask(&mut bitmask, 6);
        assert_eq!(bitmask, [1 << 3]);

        guard.observe_tokens(&[3]);
        assert!(!guard.should_force_close());
    }

    #[uzu_test]
    fn force_close_forces_only_the_root_row() {
        let guard = test_guard(0);
        // 3 rows of 1 word each (vocab 6).
        let mut bitmask = [0xDEAD_BEEFu32; 3];
        guard.fill_force_close_bitmask(&mut bitmask, 6);
        assert_eq!(bitmask, [1 << 3, u32::MAX, u32::MAX]);
    }

    #[uzu_test]
    fn force_close_root_row_keeps_other_rows_untouched() {
        let guard = test_guard(0);
        let mut bitmask = [0b101u32, 0b110, 0b011];
        assert!(guard.force_close_root_row(&mut bitmask, 6));
        assert_eq!(bitmask, [1 << 3, 0b110, 0b011]);
        let mut small = [0b101u32];
        assert!(!guard.force_close_root_row(&mut small, 3));
        assert_eq!(small, [0b101]);
    }

    #[uzu_test]
    fn force_close_outside_vocab_leaves_a_defined_permissive_mask() {
        let guard = test_guard(0);
        // `</think>` is id 3; a model vocab of 3 cannot represent it.
        let mut bitmask = [0xDEAD_BEEFu32; 2];
        guard.fill_force_close_bitmask(&mut bitmask, 3);
        assert_eq!(bitmask, [u32::MAX; 2]);
    }

    #[uzu_test]
    fn for_model_is_none_without_single_close_token_or_when_outside_vocab() {
        let vocab = ["a", "<unk>"].into_iter().enumerate().map(|(id, tok)| (tok.to_string(), id as u32)).collect();
        let tokenizer = Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().unwrap());
        assert!(ThinkingGuard::for_model(8, &tokenizer, 2).is_none());

        let vocab = ["a", "b", "<think>", "</think>", "<eos>", "<unk>"]
            .into_iter()
            .enumerate()
            .map(|(id, tok)| (tok.to_string(), id as u32))
            .collect();
        let tokenizer = Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().unwrap());
        assert!(ThinkingGuard::for_model(8, &tokenizer, 3).is_none());
        assert!(ThinkingGuard::for_model(8, &tokenizer, 6).is_some());
    }

    #[uzu_test]
    fn zero_cap_forces_once_per_think_block() {
        let mut guard = test_guard(0);
        assert!(!guard.should_force_close());
        guard.observe_tokens(&[2]);
        assert!(guard.should_force_close());
        guard.observe_tokens(&[3]);
        assert!(!guard.should_force_close());
    }

    #[uzu_test]
    fn force_close_yields_to_a_grammar_that_forbids_close() {
        let guard = test_guard(0);
        // Row 0 allows only tokens 0 and 1 (not `</think>` = 3); row 1 is arbitrary.
        let mut bitmask = [0b000011u32, 0b110];
        assert!(!guard.force_close_unless_grammar_forbids(&mut bitmask, 6, true));
        assert_eq!(bitmask, [0b000011, 0b110]);
        assert_ne!(bitmask[0], 0);
    }

    #[uzu_test]
    fn force_close_applies_when_grammar_allows_close_or_no_grammar() {
        let guard = test_guard(0);
        let mut bitmask = [0b001011u32, 0b110];
        assert!(guard.force_close_unless_grammar_forbids(&mut bitmask, 6, true));
        assert_eq!(bitmask, [1 << 3, 0b110]);

        // No grammar mask: stale contents are replaced, later rows stay permissive.
        let mut bitmask = [0xDEAD_BEEFu32, 0xDEAD_BEEF];
        assert!(guard.force_close_unless_grammar_forbids(&mut bitmask, 6, false));
        assert_eq!(bitmask, [1 << 3, u32::MAX]);
    }

    #[uzu_test]
    fn thinking_budget_is_enforced_when_the_prompt_opened_think() {
        let mut guard = test_guard(2);
        // Prompt (as observed at prefill) ends with `<think>`; the model never emits it itself.
        guard.observe_tokens(&[0, 1, 2]);
        assert!(guard.in_thinking);
        assert!(!guard.should_force_close());
        guard.observe_tokens(&[0]);
        assert!(!guard.should_force_close());
        guard.observe_tokens(&[1]);
        assert!(guard.should_force_close());
        guard.observe_tokens(&[3]);
        assert!(!guard.should_force_close());
    }

    #[uzu_test]
    fn closed_think_in_prompt_does_not_arm_the_guard() {
        let mut guard = test_guard(0);
        guard.observe_tokens(&[2, 0, 3, 1]);
        assert!(!guard.should_force_close());
    }
}
