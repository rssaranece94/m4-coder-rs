use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use parking_lot::Mutex;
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

#[derive(Hash, PartialEq, Eq, Clone)]
struct GrammarCacheKey {
    tokenizer_hash: u64,
    config_hash: u64,
}

#[derive(Default)]
struct GrammarCompileCache {
    compilers: HashMap<u64, (Arc<GrammarCompiler>, usize)>,
    compiler_order: Vec<u64>,
    grammars: HashMap<GrammarCacheKey, CachedGrammarEntry>,
    grammar_order: Vec<GrammarCacheKey>,
}

static GRAMMAR_CACHE: OnceLock<Mutex<GrammarCompileCache>> = OnceLock::new();
static GRAMMAR_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static GRAMMAR_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Returns global hit/miss/entry telemetry for the compiled `xgrammar-rs` grammar cache.
pub fn grammar_cache_stats() -> GrammarCacheStats {
    let entries = GRAMMAR_CACHE.get().map_or(0, |cache| cache.lock().grammars.len());
    GrammarCacheStats {
        hits: GRAMMAR_CACHE_HITS.load(Ordering::Relaxed),
        misses: GRAMMAR_CACHE_MISSES.load(Ordering::Relaxed),
        entries,
    }
}

fn hash_value<H: Hash>(value: &H) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn tokenizer_fingerprint(
    tokenizer: &Tokenizer,
    stop_token_ids: Option<&[i32]>,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let vocab_size = tokenizer.get_vocab_size(true);
    vocab_size.hash(&mut hasher);
    stop_token_ids.hash(&mut hasher);

    let stride_count = 256usize;
    let stride = vocab_size.div_ceil(stride_count as usize).max(1);
    let mut id = 0usize;
    while id < vocab_size {
        if let Some(tok) = tokenizer.id_to_token(id as u32) {
            id.hash(&mut hasher);
            tok.hash(&mut hasher);
        }
        id = id.saturating_add(stride);
    }
    if vocab_size > 0 {
        let id = vocab_size - 1;
        if let Some(tok) = tokenizer.id_to_token(id as u32) {
            id.hash(&mut hasher);
            tok.hash(&mut hasher);
        }
    }
    hasher.finish()
}

fn get_or_compile_grammar(
    config: &GrammarConfig,
    tokenizer: &Tokenizer,
    stop_token_ids: Option<&[i32]>,
) -> Result<(CompiledGrammar, usize), GrammarError> {
    let tokenizer_hash = tokenizer_fingerprint(tokenizer, stop_token_ids);
    let config_hash = hash_value(config);
    let key = GrammarCacheKey {
        tokenizer_hash,
        config_hash,
    };

    let cache_mutex = GRAMMAR_CACHE.get_or_init(|| Mutex::new(GrammarCompileCache::default()));
    {
        let mut cache = cache_mutex.lock();
        if let Some((compiled, bitmask_size)) = cache.grammars.get(&key).map(|entry| (entry.compiled.clone(), entry.bitmask_size)) {
            if let Some(position) = cache.grammar_order.iter().position(|candidate| candidate == &key) {
                let key = cache.grammar_order.remove(position);
                cache.grammar_order.push(key);
            }
            GRAMMAR_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok((compiled, bitmask_size));
        }
    }

    let (compiler, bitmask_size) = {
        let maybe_existing = {
            let mut cache = cache_mutex.lock();
            let maybe_existing = cache.compilers.get(&tokenizer_hash).cloned();
            if maybe_existing.is_some()
                && let Some(position) = cache.compiler_order.iter().position(|candidate| *candidate == tokenizer_hash)
            {
                let key = cache.compiler_order.remove(position);
                cache.compiler_order.push(key);
            }
            maybe_existing
        };
        if let Some(entry) = maybe_existing {
            entry
        } else {
            let tokenizer_info =
                TokenizerInfo::from_huggingface(tokenizer, None, stop_token_ids).map_err(GrammarError::XGrammar)?;
            let bitmask_size = get_bitmask_size(tokenizer_info.vocab_size()) as usize;
            let created = (Arc::new(GrammarCompiler::with_defaults(tokenizer_info)), bitmask_size);
            let mut cache = cache_mutex.lock();
            if let Some(existing) = cache.compilers.get(&tokenizer_hash) {
                existing.clone()
            } else {
                if cache.compilers.len() >= MAX_CACHED_COMPILERS
                    && let Some(evict) = cache.compiler_order.first().copied()
                {
                    cache.compiler_order.remove(0);
                    cache.compilers.remove(&evict);
                }
                cache.compiler_order.push(tokenizer_hash);
                cache.compilers.insert(tokenizer_hash, created.clone());
                created
            }
        }
    };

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

    GRAMMAR_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    let mut cache = cache_mutex.lock();
    if !cache.grammars.contains_key(&key) {
        if cache.grammars.len() >= MAX_CACHED_GRAMMARS
            && let Some(evict) = cache.grammar_order.first().cloned()
        {
            cache.grammar_order.remove(0);
            cache.grammars.remove(&evict);
        }
        cache.grammar_order.push(key.clone());
        cache.grammars.insert(
            key,
            CachedGrammarEntry {
                compiled: compiled.clone(),
                bitmask_size,
            },
        );
    }

    Ok((compiled, bitmask_size))
}

pub struct Grammar {
    bitmask_size: usize,
    matcher: GrammarMatcher,
    engagement_state: GrammarEngagementState,
}

impl Grammar {
    pub fn new(
        config: &GrammarConfig,
        tokenizer: &Tokenizer,
        trigger_token_sequence: Option<Vec<u64>>,
        stop_token_ids: Option<&[i32]>,
    ) -> Result<Self, GrammarError> {
        let (compiled, bitmask_size) = get_or_compile_grammar(config, tokenizer, stop_token_ids)?;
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
