use tokenizers::{Tokenizer, models::wordlevel::WordLevel};
use uzu_engine_macros::uzu_test;

use super::{Grammar, GrammarConfig, GrammarError};

fn grammar(
    config: &GrammarConfig,
    trigger: Option<Vec<u64>>,
) -> Grammar {
    let vocab = ["a", "b", "ab", "{", "}", "[", "]", "<eos>", "<unk>"]
        .into_iter()
        .enumerate()
        .map(|(id, token)| (token.to_string(), id as u32))
        .collect();
    let tokenizer = Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("<unk>".into()).build().unwrap());
    Grammar::new(config, &tokenizer, trigger, Some(&[7])).unwrap()
}

#[uzu_test]
fn regex_masks_reject_invalid_tokens_and_allow_stop_after_completion() {
    let mut grammar = grammar(&GrammarConfig::regex("ab".into(), false), None);
    let mut mask = [u32::MAX; 3];
    assert!(grammar.next_bitmask(&mut mask));
    assert_eq!(mask, [0b101, 0, 0]);
    assert!(matches!(grammar.accept_token(1), Err(GrammarError::GrammarReject)));
    grammar.accept_token(0).unwrap();
    assert!(grammar.next_bitmask(&mut mask));
    assert_eq!(mask, [0b10, 0, 0]);
    grammar.accept_token(1).unwrap();
    assert!(grammar.is_terminated());
    assert!(grammar.next_bitmask(&mut mask));
    assert_eq!(mask, [1 << 7, 0, 0]);
    grammar.accept_token(7).unwrap();
}

#[uzu_test]
fn rollback_restores_masks_and_termination() {
    let mut grammar = grammar(&GrammarConfig::regex("ab".into(), false), None);
    grammar.accept_token(0).unwrap();
    grammar.accept_token(1).unwrap();
    grammar.rollback(1);
    assert!(!grammar.is_terminated());
    let mut mask = [0];
    grammar.next_bitmask(&mut mask);
    assert_eq!(mask, [0b10]);
    grammar.rollback(1);
    grammar.next_bitmask(&mut mask);
    assert_eq!(mask, [0b101]);
}

#[uzu_test]
fn trigger_rollback_restores_unconstrained_sampling() {
    let mut grammar = grammar(&GrammarConfig::regex("ab".into(), false), Some(vec![5, 6]));
    let mut mask = [0; 2];
    assert!(!grammar.next_bitmask(&mut mask));
    assert_eq!(mask, [u32::MAX; 2]);
    grammar.accept_token(5).unwrap();
    grammar.accept_token(6).unwrap();
    grammar.accept_token(2).unwrap();
    assert!(grammar.is_terminated());
    grammar.rollback(2);
    assert!(!grammar.is_terminated());
    assert!(!grammar.next_bitmask(&mut mask));
    assert_eq!(mask, [u32::MAX; 2]);
    grammar.accept_token(6).unwrap();
    assert!(grammar.next_bitmask(&mut mask));
    assert_eq!(mask, [0b101, 0]);
}

#[uzu_test]
fn json_and_json_schema_accept_complete_objects() {
    for config in [
        GrammarConfig::builtin_json(),
        GrammarConfig::json_schema_simple(r#"{"type":"object","additionalProperties":false}"#.into()),
    ] {
        let mut grammar = grammar(&config, None);
        grammar.accept_token(3).unwrap();
        grammar.accept_token(4).unwrap();
        assert!(grammar.is_terminated());
        let mut mask = [u32::MAX; 2];
        assert!(grammar.next_bitmask(&mut mask));
        assert_eq!(mask, [1 << 7, 0]);
    }
}

#[uzu_test]
fn invalid_grammars_preserve_compilation_errors() {
    let tokenizer = Tokenizer::new(WordLevel::default());
    for config in [GrammarConfig::regex("[".into(), false), GrammarConfig::json_schema_simple("{".into())] {
        let error = match Grammar::new(&config, &tokenizer, None, None) {
            Err(error) => error,
            Ok(_) => panic!("invalid grammar compiled"),
        };
        assert!(matches!(error, GrammarError::Compile(_)));
        assert!(std::error::Error::source(&error).is_some());
    }
}

#[uzu_test]
fn compiled_grammar_cache_hits_on_repeated_schema() {
    let schema = r#"{"type":"object","properties":{"path":{"type":"string"},"ok":{"type":"boolean"}},"required":["path","ok"],"additionalProperties":false}"#;
    let config = GrammarConfig::json_schema_simple(schema.to_string());
    let before = super::grammar_cache_stats();
    let _first = grammar(&config, None);
    let after_first = super::grammar_cache_stats();
    let _second = grammar(&config, None);
    let after_second = super::grammar_cache_stats();
    assert!(after_first.misses >= before.misses + 1);
    assert!(after_second.hits >= after_first.hits + 1);
}

#[uzu_test]
fn grammar_compile_cache_promotes_hot_entries_as_lru() {
    let hot = GrammarConfig::regex("hot-lru".into(), false);
    let before = super::grammar_cache_stats();
    let _ = grammar(&hot, None);
    for index in 0..255 {
        let config = GrammarConfig::regex(format!("lru-fill-{index}"), false);
        let _ = grammar(&config, None);
    }
    let _ = grammar(&hot, None);
    let after_capacity = GrammarConfig::regex("lru-after-capacity".into(), false);
    let _ = grammar(&after_capacity, None);

    let after = super::grammar_cache_stats();
    let hits_before_hot_lookup = after.hits;
    let _ = grammar(&hot, None);
    let after_hot_lookup = super::grammar_cache_stats();
    assert!(after_hot_lookup.hits >= hits_before_hot_lookup + 1);
    assert!(after_hot_lookup.entries <= 256);
    assert!(after_hot_lookup.misses >= before.misses + 257);
}

fn wide_tokenizer(middle: &str) -> Tokenizer {
    // 600 tokens: sampling stride is 3, so id 1 is never sampled by a strided hash.
    let vocab = (0..600u32)
        .map(|id| {
            let token = match id {
                1 => middle.to_string(),
                599 => "<eos>".to_string(),
                _ => format!("t{id}"),
            };
            (token, id)
        })
        .collect();
    Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("t0".into()).build().unwrap())
}

#[uzu_test]
fn vocabs_differing_only_in_unsampled_token_do_not_share_cache_entry() {
    let config = GrammarConfig::regex("a".into(), false);
    let tok_a = wide_tokenizer("a");
    let tok_q = wide_tokenizer("q");
    let mut grammar_a = Grammar::new(&config, &tok_a, None, Some(&[599])).unwrap();
    let mut grammar_q = Grammar::new(&config, &tok_q, None, Some(&[599])).unwrap();
    let mut mask_a = [0u32; 19];
    let mut mask_q = [0u32; 19];
    grammar_a.next_bitmask(&mut mask_a);
    grammar_q.next_bitmask(&mut mask_q);
    assert_eq!(mask_a[0] & 0b10, 0b10, "token 'a' at id 1 must be allowed");
    assert_eq!(mask_q[0] & 0b10, 0, "id 1 is 'q' here and must not be allowed");
}

#[uzu_test]
fn tokenizer_key_covers_full_vocab_and_stop_ids() {
    let a = super::tokenizer_key(&wide_tokenizer("a"), Some(&[599]));
    assert_eq!(a, super::tokenizer_key(&wide_tokenizer("a"), Some(&[599])));
    assert_ne!(a, super::tokenizer_key(&wide_tokenizer("q"), Some(&[599])));
    assert_ne!(a, super::tokenizer_key(&wide_tokenizer("a"), Some(&[598])));
    assert_ne!(a, super::tokenizer_key(&wide_tokenizer("a"), None));
}

#[uzu_test]
fn concurrent_identical_requests_compile_once() {
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    use parking_lot::Mutex;

    let cache = Arc::new(Mutex::new(super::SingleFlightLru::<u32, u32, &'static str>::new(4)));
    let compiles = Arc::new(AtomicUsize::new(0));
    let computed = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(8));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let (cache, compiles, computed, barrier) =
                (cache.clone(), compiles.clone(), computed.clone(), barrier.clone());
            std::thread::spawn(move || {
                barrier.wait();
                let (value, lookup) = super::get_or_compute(
                    &cache,
                    &7,
                    |e| *e,
                    || {
                        compiles.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        Ok::<_, &'static str>(42)
                    },
                )
                .unwrap();
                assert_eq!(value, 42);
                if lookup == super::Lookup::Computed {
                    computed.fetch_add(1, Ordering::SeqCst);
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().unwrap();
    }
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    assert_eq!(computed.load(Ordering::SeqCst), 1);
}

#[uzu_test]
fn failed_compute_wakes_waiters_and_is_not_cached() {
    use parking_lot::Mutex;
    let cache = Mutex::new(super::SingleFlightLru::<u32, u32, &'static str>::new(4));
    assert!(super::get_or_compute(&cache, &1, |e| *e, || Err::<u32, &'static str>("boom")).is_err());
    let (value, lookup) = super::get_or_compute(&cache, &1, |e| *e, || Ok::<_, &'static str>(5)).unwrap();
    assert_eq!((value, lookup), (5, super::Lookup::Computed));
    assert!(cache.lock().inflight.is_empty());
}

fn spawn_waiters(
    cache: &std::sync::Arc<parking_lot::Mutex<super::SingleFlightLru<u32, u32, String>>>,
    count: usize,
    compiles: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
    leader: impl Fn() -> Result<u32, String> + Send + Clone + 'static,
) -> Vec<std::thread::JoinHandle<Result<u32, String>>> {
    use std::sync::{Arc, Barrier, atomic::Ordering};
    let barrier = Arc::new(Barrier::new(count));
    (0..count)
        .map(|_| {
            let (cache, compiles, barrier, leader) = (cache.clone(), compiles.clone(), barrier.clone(), leader.clone());
            std::thread::spawn(move || {
                barrier.wait();
                super::get_or_compute(
                    &cache,
                    &1,
                    |e: &String| e.clone(),
                    || {
                        compiles.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(150));
                        leader()
                    },
                )
                .map(|(value, _)| value)
            })
        })
        .collect()
}

#[uzu_test]
fn concurrent_failures_share_the_leaders_error_without_recompiling() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let cache = Arc::new(parking_lot::Mutex::new(super::SingleFlightLru::<u32, u32, String>::new(4)));
    let compiles = Arc::new(AtomicUsize::new(0));
    let handles = spawn_waiters(&cache, 8, &compiles, || Err("bad schema".to_string()));
    for handle in handles {
        assert_eq!(handle.join().unwrap(), Err("bad schema".to_string()));
    }
    // A thread scheduled after the failed attempt finished may legitimately start one more attempt;
    // serial retry (the old behaviour) would compile once per thread.
    assert!(compiles.load(Ordering::SeqCst) <= 2, "errors must be shared, not retried serially");
    assert!(cache.lock().entries.is_empty());
    assert!(cache.lock().inflight.is_empty());
}

#[uzu_test]
fn leader_panic_wakes_waiters_and_one_recomputes() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let cache = Arc::new(parking_lot::Mutex::new(super::SingleFlightLru::<u32, u32, String>::new(4)));
    let compiles = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let leader = {
        let calls = calls.clone();
        move || {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                panic!("leader panics");
            }
            Ok(9)
        }
    };
    let handles = spawn_waiters(&cache, 4, &compiles, leader);
    let results: Vec<_> = handles.into_iter().map(|handle| handle.join()).collect();
    assert_eq!(results.iter().filter(|result| result.is_err()).count(), 1, "only the leader panics");
    assert!(results.iter().filter_map(|result| result.as_ref().ok()).all(|result| *result == Ok(9)));
    assert_eq!(compiles.load(Ordering::SeqCst), 2);
    assert!(cache.lock().inflight.is_empty());
}

#[uzu_test]
fn zero_capacity_does_not_cache() {
    let cache = parking_lot::Mutex::new(super::SingleFlightLru::<u32, u32, String>::new(0));
    for expected in [super::Lookup::Computed, super::Lookup::Computed] {
        let (_, lookup) = super::get_or_compute(&cache, &1, |e: &String| e.clone(), || Ok::<_, String>(1)).unwrap();
        assert_eq!(lookup, expected);
    }
    assert!(cache.lock().entries.is_empty() && cache.lock().order.is_empty());
}

#[uzu_test]
fn tokenizer_key_covers_normalizer_pre_tokenizer_and_added_token_flags() {
    use tokenizers::{AddedToken, normalizers::Lowercase, pre_tokenizers::whitespace::Whitespace};
    let base = || wide_tokenizer("a");
    let key = |tokenizer: &Tokenizer| super::tokenizer_key(tokenizer, None);
    let plain = key(&base());

    let mut normalized = base();
    normalized.with_normalizer(Some(Lowercase));
    assert_ne!(plain, key(&normalized));

    let mut pre = base();
    pre.with_pre_tokenizer(Some(Whitespace {}));
    assert_ne!(plain, key(&pre));

    let mut special = base();
    special.add_special_tokens(&[AddedToken::from("t5", true)]);
    let mut not_special = base();
    not_special.add_tokens(&[AddedToken::from("t5", false)]);
    assert_ne!(key(&special), key(&not_special));
}

#[uzu_test]
fn tokenizer_key_uses_max_id_when_ids_have_gaps() {
    let vocab = [("a".to_string(), 0u32), ("b".to_string(), 9u32)].into_iter().collect();
    let tokenizer = Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("a".into()).build().unwrap());
    assert_eq!(super::tokenizer_key(&tokenizer, None).vocab_size, 10);
}

#[uzu_test]
#[ignore]
fn timing_cache_hit_new_vs_new_with_key() {
    let vocab = (0..200_000u32).map(|id| (format!("tok{id}"), id)).collect();
    let tokenizer = Tokenizer::new(WordLevel::builder().vocab(vocab).unk_token("tok0".into()).build().unwrap());
    let config = GrammarConfig::regex("tok1".into(), false);
    let key = super::TokenizerKey::compute(&tokenizer, Some(&[5]));
    let _ = Grammar::new_with_key(&config, &tokenizer, None, Some(&[5]), &key).unwrap();
    let start = std::time::Instant::now();
    for _ in 0..5 {
        let _ = Grammar::new(&config, &tokenizer, None, Some(&[5])).unwrap();
    }
    eprintln!("TIMING Grammar::new (hit): {:?} per call", start.elapsed() / 5);
    let start = std::time::Instant::now();
    for _ in 0..5 {
        let _ = Grammar::new_with_key(&config, &tokenizer, None, Some(&[5]), &key).unwrap();
    }
    eprintln!("TIMING Grammar::new_with_key (hit): {:?} per call", start.elapsed() / 5);
}
