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
