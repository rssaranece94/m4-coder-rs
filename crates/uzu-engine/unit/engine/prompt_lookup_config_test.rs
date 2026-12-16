use uzu_engine_macros::uzu_test;

use super::{PromptLookupConfig, parse_prompt_lookup_config, prompt_lookup_config, set_prompt_lookup_config};

#[uzu_test]
fn parser_defaults_are_off_and_silent() {
    let (config, warnings) = parse_prompt_lookup_config(None, None, None, None, None);
    assert_eq!(config, PromptLookupConfig::default());
    assert!(!config.enabled);
    assert_eq!((config.min_ngram, config.max_ngram, config.min_draft_tokens), (3, 8, 3));
    assert_eq!(config.min_match, 5);
    assert!(warnings.is_empty());
    assert_eq!(parse_prompt_lookup_config(Some(" "), Some(""), None, None, Some(" ")).1.len(), 0);
}

#[uzu_test]
fn parser_accepts_flags_and_numbers() {
    for on in ["1", "true", "TRUE", " True "] {
        assert!(parse_prompt_lookup_config(Some(on), None, None, None, None).0.enabled, "{on}");
    }
    for off in ["0", "false", "False"] {
        let (config, warnings) = parse_prompt_lookup_config(Some(off), None, None, None, None);
        assert!(!config.enabled && warnings.is_empty(), "{off}");
    }
    let (config, warnings) = parse_prompt_lookup_config(Some("1"), Some("2"), Some("16"), Some("5"), Some("7"));
    assert!(warnings.is_empty());
    assert_eq!(
        (config.enabled, config.min_ngram, config.max_ngram, config.min_draft_tokens, config.min_match),
        (true, 2, 16, 5, 7)
    );
}

#[uzu_test]
fn parser_warns_and_falls_back_per_invalid_value() {
    let (config, warnings) = parse_prompt_lookup_config(Some("yes"), Some("0"), Some("abc"), Some("-1"), Some("x"));
    assert_eq!(config, PromptLookupConfig::default());
    assert_eq!(warnings.len(), 5);
    assert!(warnings[4].contains("UZU_PROMPT_LOOKUP_MIN_MATCH"));
    assert!(warnings[0].contains("UZU_PROMPT_LOOKUP="));
    assert!(warnings[1].contains("UZU_PROMPT_LOOKUP_MIN_NGRAM"));
    assert!(warnings[2].contains("UZU_PROMPT_LOOKUP_MAX_NGRAM"));
    assert!(warnings[3].contains("UZU_PROMPT_LOOKUP_MIN_DRAFT"));
    let (config, warnings) = parse_prompt_lookup_config(None, Some("99999"), None, None, None);
    assert_eq!(config.min_ngram, 3);
    assert_eq!(warnings.len(), 1);
}

#[uzu_test]
fn parser_raises_max_ngram_to_min_ngram_with_warning() {
    let (config, warnings) = parse_prompt_lookup_config(Some("1"), Some("6"), Some("4"), None, None);
    assert_eq!((config.min_ngram, config.max_ngram), (6, 6));
    assert_eq!(warnings.len(), 1);
}

#[uzu_test]
fn setter_roundtrips_and_sanitizes() {
    let previous = prompt_lookup_config();
    let wanted = PromptLookupConfig {
        enabled: true,
        min_ngram: 4,
        max_ngram: 12,
        min_draft_tokens: 2,
        min_match: 6,
    };
    set_prompt_lookup_config(wanted);
    assert_eq!(prompt_lookup_config(), wanted);
    set_prompt_lookup_config(PromptLookupConfig {
        enabled: true,
        min_ngram: 0,
        max_ngram: 0,
        min_draft_tokens: 0,
        min_match: 0,
    });
    let clamped = prompt_lookup_config();
    assert_eq!((clamped.min_ngram, clamped.max_ngram, clamped.min_draft_tokens, clamped.min_match), (1, 1, 1, 1));
    set_prompt_lookup_config(previous);
    assert_eq!(prompt_lookup_config(), previous);
}
