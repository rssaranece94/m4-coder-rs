use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use parking_lot::{Condvar, Mutex};
use tokenizers::Tokenizer;
use xgrammar::{CompiledGrammar, GrammarCompiler, GrammarMatcher, TokenizerInfo, get_bitmask_size};

use crate::engine::language_model::grammar::{GrammarConfig, GrammarError, engagement::GrammarEngagementState};

const MAX_CACHED_COMPILERS: usize = 16;
const MAX_CACHED_GRAMMARS: usize = 256;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GrammarCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
}

#[derive(Clone)]
struct CachedGrammarEntry {
    compiled: CompiledGrammar,
    bitmask_size: usize,
}

/// Identity of a tokenizer for compilation purposes: a 128-bit digest of the
/// FULL vocabulary (every token, in id order) and decoder, plus the vocab size
/// and stop ids, which are compared exactly.
///
/// Compute it once per loaded tokenizer with [`TokenizerKey::compute`] and pass it to
/// [`Grammar::new_with_key`]; recomputing it per request costs tens of milliseconds on large vocabularies.
#[derive(Hash, PartialEq, Eq, Clone, Debug)]
pub struct TokenizerKey {
    fingerprint: (u64, u64),
    vocab_size: usize,
    stop_token_ids: Option<Vec<i32>>,
}

impl TokenizerKey {
    pub fn compute(
        tokenizer: &Tokenizer,
        stop_token_ids: Option<&[i32]>,
    ) -> Self {
        tokenizer_key(tokenizer, stop_token_ids)
    }
}

/// Grammar cache key. The full config is stored so lookups compare by
/// equality, never by hash alone.
#[derive(Hash, PartialEq, Eq, Clone)]
struct GrammarCacheKey {
    tokenizer: TokenizerKey,
    config: GrammarConfig,
}

struct FlightState<E> {
    done: bool,
    /// The leader's failure, handed to the callers that were waiting on this attempt only.
    error: Option<E>,
}

/// Completion latch for one in-flight computation.
struct Flight<E> {
    state: Mutex<FlightState<E>>,
    condvar: Condvar,
}

/// Bounded LRU map with per-key single-flight bookkeeping.
/// A capacity of 0 disables caching: concurrent callers wait for the in-flight attempt, then recompute
/// (serialized, not coalesced).
struct SingleFlightLru<K, V, E> {
    entries: HashMap<K, V>,
    order: Vec<K>,
    inflight: HashMap<K, Arc<Flight<E>>>,
    capacity: usize,
}

impl<K, V, E> SingleFlightLru<K, V, E> {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: Vec::new(),
            inflight: HashMap::new(),
            capacity,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lookup {
    Hit,
    Computed,
}

struct FlightGuard<'a, K: Hash + Eq + Clone, V, E> {
    cache: &'a Mutex<SingleFlightLru<K, V, E>>,
    key: K,
    flight: Arc<Flight<E>>,
}

impl<K: Hash + Eq + Clone, V, E> Drop for FlightGuard<'_, K, V, E> {
    fn drop(&mut self) {
        // Runs on success, error and panic: waiters always wake and re-check.
        self.cache.lock().inflight.remove(&self.key);
        self.flight.state.lock().done = true;
        self.flight.condvar.notify_all();
    }
}

/// Returns the cached value for `key`, or runs `compute` exactly once across
/// concurrent callers with the same key (others block until it finishes).
/// `compute` runs outside the cache lock. If it fails, the leader and every
/// caller that was waiting on that attempt get the same error (duplicated with
/// `duplicate`); it is not cached, so later callers retry. If the leader
/// panics, waiters wake and one of them recomputes.
fn get_or_compute<K: Hash + Eq + Clone, V: Clone, E>(
    cache: &Mutex<SingleFlightLru<K, V, E>>,
    key: &K,
    duplicate: impl Fn(&E) -> E,
    compute: impl FnOnce() -> Result<V, E>,
) -> Result<(V, Lookup), E> {
    let flight = loop {
        let mut guard = cache.lock();
        if let Some(value) = guard.entries.get(key).cloned() {
            if let Some(position) = guard.order.iter().position(|candidate| candidate == key) {
                let k = guard.order.remove(position);
                guard.order.push(k);
            }
            return Ok((value, Lookup::Hit));
        }
        if let Some(flight) = guard.inflight.get(key).cloned() {
            drop(guard);
            let mut state = flight.state.lock();
            while !state.done {
                flight.condvar.wait(&mut state);
            }
            if let Some(error) = state.error.as_ref() {
                return Err(duplicate(error));
            }
            continue;
        }
        let flight = Arc::new(Flight {
            state: Mutex::new(FlightState {
                done: false,
                error: None,
            }),
            condvar: Condvar::new(),
        });
        guard.inflight.insert(key.clone(), flight.clone());
        break flight;
    };
    let _flight_guard = FlightGuard {
        cache,
        key: key.clone(),
        flight,
    };

    let value = match compute() {
        Ok(value) => value,
        Err(error) => {
            _flight_guard.flight.state.lock().error = Some(duplicate(&error));
            return Err(error);
        },
    };

    let mut guard = cache.lock();
    if guard.capacity == 0 {
        return Ok((value, Lookup::Computed));
    }
    if guard.entries.len() >= guard.capacity && !guard.entries.contains_key(key) && !guard.order.is_empty() {
        let evict = guard.order.remove(0);
        guard.entries.remove(&evict);
    }
    guard.order.push(key.clone());
    guard.entries.insert(key.clone(), value.clone());
    Ok((value, Lookup::Computed))
}

static COMPILER_CACHE: OnceLock<Mutex<GrammarCompileCacheCompilers>> = OnceLock::new();
static GRAMMAR_CACHE: OnceLock<Mutex<SingleFlightLru<GrammarCacheKey, CachedGrammarEntry, GrammarError>>> = OnceLock::new();
static GRAMMAR_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static GRAMMAR_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Returns global hit/miss/entry telemetry for the compiled `xgrammar-rs` grammar cache.
pub fn grammar_cache_stats() -> GrammarCacheStats {
    let entries = GRAMMAR_CACHE.get().map_or(0, |cache| cache.lock().entries.len());
    GrammarCacheStats {
        hits: GRAMMAR_CACHE_HITS.load(Ordering::Relaxed),
        misses: GRAMMAR_CACHE_MISSES.load(Ordering::Relaxed),
        entries,
    }
}

/// Two independent 64-bit SipHash digests (distinct prefixes) over every input,
/// giving a 128-bit digest. Feed identical data to both with [`Fingerprint::feed`].
struct Fingerprint(std::collections::hash_map::DefaultHasher, std::collections::hash_map::DefaultHasher);

impl Fingerprint {
    fn new() -> Self {
        let mut h1 = std::collections::hash_map::DefaultHasher::new();
        let mut h2 = std::collections::hash_map::DefaultHasher::new();
        0xA5A5_5A5Au32.hash(&mut h1);
        0x1234_FEDCu32.hash(&mut h2);
        Self(h1, h2)
    }

    fn feed<T: Hash + ?Sized>(
        &mut self,
        value: &T,
    ) {
        value.hash(&mut self.0);
        value.hash(&mut self.1);
    }

    fn finish(&self) -> (u64, u64) {
        (self.0.finish(), self.1.finish())
    }
}

fn json_or_empty<T: serde::Serialize>(value: Option<&T>) -> String {
    value.and_then(|value| serde_json::to_string(value).ok()).unwrap_or_default()
}

/// One pass over `get_vocab(true)` sorted by id (ids may have gaps), plus every input xgrammar derives the
/// vocabulary type from: decoder, normalizer, pre-tokenizer and the added-token flags. Hashing borrows the
/// token strings, so beyond the vocab map itself there is no per-token allocation.
fn tokenizer_key(
    tokenizer: &Tokenizer,
    stop_token_ids: Option<&[i32]>,
) -> TokenizerKey {
    let vocab = tokenizer.get_vocab(true);
    let mut entries: Vec<(u32, &str)> = vocab.iter().map(|(token, id)| (*id, token.as_str())).collect();
    entries.sort_unstable();
    let vocab_size = entries.last().map_or(0, |(id, _)| *id as usize + 1);

    let mut fingerprint = Fingerprint::new();
    fingerprint.feed(&json_or_empty(tokenizer.get_decoder()));
    fingerprint.feed(&json_or_empty(tokenizer.get_normalizer()));
    fingerprint.feed(&json_or_empty(tokenizer.get_pre_tokenizer()));
    for (id, token) in &entries {
        fingerprint.feed(id);
        fingerprint.feed(*token);
    }
    let added = tokenizer.get_added_tokens_decoder();
    let mut added: Vec<_> = added.iter().collect();
    added.sort_unstable_by_key(|(id, _)| **id);
    for (id, token) in added {
        fingerprint.feed(id);
        fingerprint.feed(&(token.special, token.lstrip, token.rstrip, token.single_word, token.normalized));
    }
    TokenizerKey {
        fingerprint: fingerprint.finish(),
        vocab_size,
        stop_token_ids: stop_token_ids.map(<[i32]>::to_vec),
    }
}

#[derive(Default)]
struct GrammarCompileCacheCompilers {
    compilers: HashMap<TokenizerKey, (Arc<GrammarCompiler>, usize)>,
    compiler_order: Vec<TokenizerKey>,
}

fn get_or_create_compiler(
    tokenizer_key: &TokenizerKey,
    tokenizer: &Tokenizer,
    stop_token_ids: Option<&[i32]>,
) -> Result<(Arc<GrammarCompiler>, usize), GrammarError> {
    let compiler_mutex = COMPILER_CACHE.get_or_init(|| Mutex::new(GrammarCompileCacheCompilers::default()));
    {
        let mut cache = compiler_mutex.lock();
        if let Some(entry) = cache.compilers.get(tokenizer_key).cloned() {
            if let Some(position) = cache.compiler_order.iter().position(|candidate| candidate == tokenizer_key) {
                let key = cache.compiler_order.remove(position);
                cache.compiler_order.push(key);
            }
            return Ok(entry);
        }
    }
    let tokenizer_info =
        TokenizerInfo::from_huggingface(tokenizer, None, stop_token_ids).map_err(GrammarError::XGrammar)?;
    let bitmask_size = get_bitmask_size(tokenizer_info.vocab_size()) as usize;
    let created = (Arc::new(GrammarCompiler::with_defaults(tokenizer_info)), bitmask_size);
    let mut cache = compiler_mutex.lock();
    if let Some(existing) = cache.compilers.get(tokenizer_key) {
        return Ok(existing.clone());
    }
    if cache.compilers.len() >= MAX_CACHED_COMPILERS
        && !cache.compiler_order.is_empty()
    {
        let evict = cache.compiler_order.remove(0);
        cache.compilers.remove(&evict);
    }
    cache.compiler_order.push(tokenizer_key.clone());
    cache.compilers.insert(tokenizer_key.clone(), created.clone());
    Ok(created)
}

impl GrammarError {
    fn duplicate(&self) -> Self {
        match self {
            Self::GrammarReject => Self::GrammarReject,
            Self::XGrammar(message) => Self::XGrammar(message.clone()),
            Self::Compile(error) => Self::Compile(error.clone()),
        }
    }
}

fn get_or_compile_grammar(
    config: &GrammarConfig,
    tokenizer: &Tokenizer,
    stop_token_ids: Option<&[i32]>,
    tokenizer_key: &TokenizerKey,
) -> Result<(CompiledGrammar, usize), GrammarError> {
    let key = GrammarCacheKey {
        tokenizer: tokenizer_key.clone(),
        config: config.clone(),
    };
    let cache_mutex = GRAMMAR_CACHE.get_or_init(|| Mutex::new(SingleFlightLru::new(MAX_CACHED_GRAMMARS)));

    let (entry, lookup) = get_or_compute(cache_mutex, &key, GrammarError::duplicate, || {
        let (compiler, bitmask_size) = get_or_create_compiler(&key.tokenizer, tokenizer, stop_token_ids)?;
        let compiled = match config {
            GrammarConfig::JsonSchema {
                schema,
                any_whitespace,
                indent,
                separators,
                strict_mode,
            } => {
                let separators_ref = separators.as_ref().map(|(a, b)| (a.as_str(), b.as_str()));
                compiler.compile_json_schema(schema, *any_whitespace, *indent, separators_ref, *strict_mode, None)?
            },
            GrammarConfig::Regex {
                pattern,
                print_converted_ebnf,
            } => {
                let compiled = compiler.compile_regex(pattern)?;
                if *print_converted_ebnf {
                    println!("{}", compiled.grammar());
                }
                compiled
            },
            GrammarConfig::BuiltinJson => compiler.compile_builtin_json_grammar(),
        };
        Ok::<_, GrammarError>(CachedGrammarEntry {
            compiled,
            bitmask_size,
        })
    })?;
    match lookup {
        Lookup::Hit => GRAMMAR_CACHE_HITS.fetch_add(1, Ordering::Relaxed),
        Lookup::Computed => GRAMMAR_CACHE_MISSES.fetch_add(1, Ordering::Relaxed),
    };
    Ok((entry.compiled, entry.bitmask_size))
}

pub struct Grammar {
    bitmask_size: usize,
    matcher: GrammarMatcher,
    engagement_state: GrammarEngagementState,
}

impl Grammar {
    /// Convenience wrapper that fingerprints the whole vocabulary on every call. Prefer [`Grammar::new_with_key`]
    /// with a [`TokenizerKey`] computed once per tokenizer.
    pub fn new(
        config: &GrammarConfig,
        tokenizer: &Tokenizer,
        trigger_token_sequence: Option<Vec<u64>>,
        stop_token_ids: Option<&[i32]>,
    ) -> Result<Self, GrammarError> {
        let key = TokenizerKey::compute(tokenizer, stop_token_ids);
        Self::new_with_key(config, tokenizer, trigger_token_sequence, stop_token_ids, &key)
    }

    /// `tokenizer_key` must be `TokenizerKey::compute(tokenizer, stop_token_ids)` for the same arguments.
    pub fn new_with_key(
        config: &GrammarConfig,
        tokenizer: &Tokenizer,
        trigger_token_sequence: Option<Vec<u64>>,
        stop_token_ids: Option<&[i32]>,
        tokenizer_key: &TokenizerKey,
    ) -> Result<Self, GrammarError> {
        debug_assert_eq!(
            tokenizer_key.stop_token_ids.as_deref(),
            stop_token_ids,
            "TokenizerKey was computed for different stop token ids"
        );
        let (compiled, bitmask_size) = get_or_compile_grammar(config, tokenizer, stop_token_ids, tokenizer_key)?;
        let matcher = GrammarMatcher::from_compiled_grammar(&compiled, true);

        let engagement_state = match trigger_token_sequence.filter(|sequence| !sequence.is_empty()) {
            Some(trigger_sequence) => GrammarEngagementState::Triggered {
                trigger_sequence,
                match_history: Vec::new(),
            },
            None => GrammarEngagementState::Always,
        };

        Ok(Self {
            bitmask_size,
            matcher,
            engagement_state,
        })
    }
}

impl Grammar {
    pub fn next_bitmask(
        &mut self,
        bitmask: &mut [u32],
    ) -> bool {
        assert!(bitmask.len() >= self.bitmask_size); // NOTE: tokenizer vocab can be smaller than model vocab

        if self.engagement_state.is_engaged() {
            bitmask[self.bitmask_size..].fill(0);
            self.matcher
                .fill_next_token_bitmask(
                    bytemuck::cast_slice_mut(&mut bitmask[..self.bitmask_size]),
                    &[self.bitmask_size as i64],
                    0,
                )
                .expect("bitmask shape matches the tokenizer vocabulary")
        } else {
            bitmask.fill(u32::MAX);

            false
        }
    }

    pub fn accept_token(
        &mut self,
        token_id: u64,
    ) -> Result<(), GrammarError> {
        // A terminated matcher cannot advance and its bitmask only allows stop
        // tokens, which close generation without being part of the grammar, so
        // tokens sampled after termination must not be rejected.
        if self.engagement_state.is_engaged()
            && !self.matcher.is_terminated()
            && !self.matcher.accept_token(token_id as i32)
        {
            return Err(GrammarError::GrammarReject);
        }

        self.engagement_state.accept_token(token_id);
        Ok(())
    }

    pub fn rollback(
        &mut self,
        num_tokens: usize,
    ) {
        let num_grammar_tokens = self.engagement_state.rollback(num_tokens);

        if num_grammar_tokens > 0 {
            self.matcher
                .rollback(num_grammar_tokens as i32)
                .expect("cannot roll back more tokens than the grammar accepted");
        }
    }

    pub fn is_terminated(&self) -> bool {
        self.matcher.is_terminated()
    }
}

#[cfg(test)]
#[path = "../../../../unit/engine/language_model/grammar/grammar_test.rs"]
mod tests;
