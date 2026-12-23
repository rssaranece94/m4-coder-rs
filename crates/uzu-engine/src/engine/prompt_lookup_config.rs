//! Process-wide configuration of the prompt-lookup (copy-from-context) drafter.
//!
//! The drafter (see `speculators::prompt_lookup`) proposes the tokens that followed an earlier occurrence of the
//! most recent tokens in the context. It only runs when a DFlash speculator is loaded, and is OFF by default.
//! Pattern follows [`super::sidecar_routing`]: a pure parser, a process-wide atomic seeded lazily from the
//! environment, and an explicit setter that wins over the environment.

use std::sync::atomic::{AtomicU64, Ordering};

/// `1`/`true` (case-insensitive) enables, `0`/`false` disables.
pub const PROMPT_LOOKUP_ENV: &str = "UZU_PROMPT_LOOKUP";
/// Length of the context window that is hashed and looked up (also the minimum match length).
pub const PROMPT_LOOKUP_MIN_NGRAM_ENV: &str = "UZU_PROMPT_LOOKUP_MIN_NGRAM";
/// Longest suffix match that is searched for.
pub const PROMPT_LOOKUP_MAX_NGRAM_ENV: &str = "UZU_PROMPT_LOOKUP_MAX_NGRAM";
/// Lookup replaces the DFlash draft only when at least this many draft tokens were found.
pub const PROMPT_LOOKUP_MIN_DRAFT_ENV: &str = "UZU_PROMPT_LOOKUP_MIN_DRAFT";
/// Lookup is used only when the suffix match is at least this long (or reached `max_ngram`): short boilerplate
/// matches often lose to the DFlash tree.
pub const PROMPT_LOOKUP_MIN_MATCH_ENV: &str = "UZU_PROMPT_LOOKUP_MIN_MATCH";

pub const DEFAULT_MIN_NGRAM: usize = 3;
pub const DEFAULT_MAX_NGRAM: usize = 8;
pub const DEFAULT_MIN_DRAFT_TOKENS: usize = 3;
pub const DEFAULT_MIN_MATCH: usize = 5;
/// Values are packed into 16 bits each in the process-wide state; this is far above any useful setting.
pub const MAX_CONFIG_VALUE: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptLookupConfig {
    pub enabled: bool,
    pub min_ngram: usize,
    pub max_ngram: usize,
    pub min_draft_tokens: usize,
    pub min_match: usize,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_ngram: DEFAULT_MIN_NGRAM,
            max_ngram: DEFAULT_MAX_NGRAM,
            min_draft_tokens: DEFAULT_MIN_DRAFT_TOKENS,
            min_match: DEFAULT_MIN_MATCH,
        }
    }
}

impl PromptLookupConfig {
    /// Clamps to a usable configuration: `1 <= min_ngram <= max_ngram`, `min_draft_tokens >= 1`, all
    /// `<= MAX_CONFIG_VALUE`.
    pub fn sanitized(self) -> Self {
        let min_ngram = self.min_ngram.clamp(1, MAX_CONFIG_VALUE);
        Self {
            enabled: self.enabled,
            min_ngram,
            max_ngram: self.max_ngram.clamp(min_ngram, MAX_CONFIG_VALUE),
            min_draft_tokens: self.min_draft_tokens.clamp(1, MAX_CONFIG_VALUE),
            min_match: self.min_match.clamp(1, MAX_CONFIG_VALUE),
        }
    }

    /// One-line description for startup logs.
    pub fn describe(&self) -> String {
        format!(
            "prompt-lookup: {} (min_ngram={}, max_ngram={}, min_draft_tokens={}, min_match={})",
            if self.enabled {
                "enabled"
            } else {
                "disabled"
            },
            self.min_ngram,
            self.max_ngram,
            self.min_draft_tokens,
            self.min_match
        )
    }
}

fn parse_bool(
    name: &str,
    raw: Option<&str>,
    warnings: &mut Vec<String>,
) -> bool {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    if raw == "1" || raw.eq_ignore_ascii_case("true") {
        true
    } else if raw == "0" || raw.eq_ignore_ascii_case("false") {
        false
    } else {
        warnings.push(format!("[prompt-lookup] ignoring invalid {name}={raw:?} (expected 1|true|0|false); disabled"));
        false
    }
}

fn parse_count(
    name: &str,
    raw: Option<&str>,
    default: usize,
    warnings: &mut Vec<String>,
) -> usize {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return default;
    };
    match raw.parse::<usize>() {
        Ok(value) if (1..=MAX_CONFIG_VALUE).contains(&value) => value,
        _ => {
            warnings.push(format!(
                "[prompt-lookup] ignoring invalid {name}={raw:?} (expected an integer in 1..={MAX_CONFIG_VALUE}); \
                 using {default}"
            ));
            default
        },
    }
}

/// Pure parser over the raw environment values (`None` = unset). Unset/blank values use the defaults silently;
/// invalid values produce one warning each and fall back to the default. The result is
/// [`PromptLookupConfig::sanitized`] (a `max_ngram` below `min_ngram` is raised to it, with a warning).
pub fn parse_prompt_lookup_config(
    enabled: Option<&str>,
    min_ngram: Option<&str>,
    max_ngram: Option<&str>,
    min_draft_tokens: Option<&str>,
    min_match: Option<&str>,
) -> (PromptLookupConfig, Vec<String>) {
    let mut warnings = Vec::new();
    let enabled = parse_bool(PROMPT_LOOKUP_ENV, enabled, &mut warnings);
    let min_ngram = parse_count(PROMPT_LOOKUP_MIN_NGRAM_ENV, min_ngram, DEFAULT_MIN_NGRAM, &mut warnings);
    let max_ngram = parse_count(PROMPT_LOOKUP_MAX_NGRAM_ENV, max_ngram, DEFAULT_MAX_NGRAM, &mut warnings);
    let min_draft_tokens =
        parse_count(PROMPT_LOOKUP_MIN_DRAFT_ENV, min_draft_tokens, DEFAULT_MIN_DRAFT_TOKENS, &mut warnings);
    let min_match = parse_count(PROMPT_LOOKUP_MIN_MATCH_ENV, min_match, DEFAULT_MIN_MATCH, &mut warnings);
    if max_ngram < min_ngram {
        warnings.push(format!(
            "[prompt-lookup] {PROMPT_LOOKUP_MAX_NGRAM_ENV}={max_ngram} is below min_ngram={min_ngram}; using {min_ngram}"
        ));
    }
    let config = PromptLookupConfig {
        enabled,
        min_ngram,
        max_ngram,
        min_draft_tokens,
        min_match,
    }
    .sanitized();
    (config, warnings)
}

// Packed state: 0 = unset, else bit 0 = initialised, bit 1 = enabled, min_match in bits 2..16 (14 bits, values
// are <= MAX_CONFIG_VALUE), 16-bit fields at shifts 16/32/48.
const ENABLED_BIT: u64 = 2;
const INITIALISED_BIT: u64 = 1;
static CONFIG: AtomicU64 = AtomicU64::new(0);

fn pack(config: PromptLookupConfig) -> u64 {
    let config = config.sanitized();
    INITIALISED_BIT
        | if config.enabled {
            ENABLED_BIT
        } else {
            0
        }
        | (config.min_match as u64) << 2
        | (config.min_ngram as u64) << 16
        | (config.max_ngram as u64) << 32
        | (config.min_draft_tokens as u64) << 48
}

fn unpack(bits: u64) -> PromptLookupConfig {
    PromptLookupConfig {
        enabled: bits & ENABLED_BIT != 0,
        min_match: ((bits >> 2) & 0x3fff) as usize,
        min_ngram: ((bits >> 16) & 0xffff) as usize,
        max_ngram: ((bits >> 32) & 0xffff) as usize,
        min_draft_tokens: ((bits >> 48) & 0xffff) as usize,
    }
}

/// Sets the process-wide configuration, overriding the environment. Call before engines and models are created
/// (streams read it when they start).
pub fn set_prompt_lookup_config(config: PromptLookupConfig) {
    CONFIG.store(pack(config), Ordering::SeqCst);
}

/// Effective process-wide configuration. Until [`set_prompt_lookup_config`] is called it is read once from the
/// `UZU_PROMPT_LOOKUP*` environment (invalid values warn once and use the defaults).
pub fn prompt_lookup_config() -> PromptLookupConfig {
    let bits = CONFIG.load(Ordering::SeqCst);
    if bits != 0 {
        return unpack(bits);
    }
    let var = |name: &str| std::env::var(name).ok();
    let (config, warnings) = parse_prompt_lookup_config(
        var(PROMPT_LOOKUP_ENV).as_deref(),
        var(PROMPT_LOOKUP_MIN_NGRAM_ENV).as_deref(),
        var(PROMPT_LOOKUP_MAX_NGRAM_ENV).as_deref(),
        var(PROMPT_LOOKUP_MIN_DRAFT_ENV).as_deref(),
        var(PROMPT_LOOKUP_MIN_MATCH_ENV).as_deref(),
    );
    // Only the first initialiser prints the warnings; an explicit setter always wins.
    match CONFIG.compare_exchange(0, pack(config), Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            config
        },
        Err(current) => unpack(current),
    }
}

// ---- deep verify (opt-in experiment) ---------------------------------------------------------------------------

/// `UZU_LOOKUP_DEEP_VERIFY=<max_draft>`: for prompt-lookup passes with a long suffix match, let the draft chain be up
/// to `max_draft` tokens (verify batch of `max_draft + 1` rows) instead of `budget - 1`. Valid `4..=127` (a chain of up
/// to `GDN_MAX_CHAIN_SIZE` = 128 rows); values from 16 up are verified in 16-row chunks by the GDN chain verifier. Unset
/// or invalid (warned once) leaves the lookup behaviour exactly as it is without the flag.
pub const LOOKUP_DEEP_VERIFY_ENV: &str = "UZU_LOOKUP_DEEP_VERIFY";
/// Minimum suffix match length for a pass to go deep (default [`DEFAULT_DEEP_MIN_MATCH`]). The match length is capped
/// at `UZU_PROMPT_LOOKUP_MAX_NGRAM` (default 8), so a larger value than that never fires.
pub const LOOKUP_DEEP_MIN_MATCH_ENV: &str = "UZU_LOOKUP_DEEP_MIN_MATCH";
pub const DEEP_VERIFY_MIN_DRAFT: usize = 4;
pub const DEEP_VERIFY_MAX_DRAFT: usize = 127;

/// Longest deep draft that keeps every verify pass on the 16-row GDN tree path (15 drafted tokens plus the root). Deep
/// verify is capped here when the load-time chain check (`UZU_KERNEL_CHECK`, ADR-022 phase 2) fails.
pub const DEEP_VERIFY_TREE_MAX_DRAFT: usize = 15;

/// `config` with its longest draft capped at [`DEEP_VERIFY_TREE_MAX_DRAFT`] (min-match unchanged).
pub fn cap_deep_verify_to_tree(config: DeepVerifyConfig) -> DeepVerifyConfig {
    DeepVerifyConfig {
        max_draft: config.max_draft.min(DEEP_VERIFY_TREE_MAX_DRAFT),
        ..config
    }
}
pub const DEFAULT_DEEP_MIN_MATCH: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepVerifyConfig {
    /// Longest lookup draft (excluding the root) on a deep pass, in `DEEP_VERIFY_MIN_DRAFT..=DEEP_VERIFY_MAX_DRAFT`.
    pub max_draft: usize,
    /// Suffix match length from which a lookup pass may go deep.
    pub min_match: usize,
}

/// Pure parser over the raw environment values (`None` = unset). `None` result = flag off. Invalid values of the
/// flag itself turn it off with one warning; an invalid min-match falls back to the default with one warning.
pub fn parse_deep_verify_config(
    max_draft: Option<&str>,
    min_match: Option<&str>,
) -> (Option<DeepVerifyConfig>, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = max_draft.map(str::trim).filter(|s| !s.is_empty()) else {
        return (None, warnings);
    };
    let max_draft = match raw.parse::<usize>() {
        Ok(value) if (DEEP_VERIFY_MIN_DRAFT..=DEEP_VERIFY_MAX_DRAFT).contains(&value) => value,
        _ => {
            warnings.push(format!(
                "[prompt-lookup] ignoring invalid {LOOKUP_DEEP_VERIFY_ENV}={raw:?} (expected an integer in \
                 {DEEP_VERIFY_MIN_DRAFT}..={DEEP_VERIFY_MAX_DRAFT}); deep verify disabled"
            ));
            return (None, warnings);
        },
    };
    let min_match = match min_match.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_DEEP_MIN_MATCH,
        Some(raw) => match raw.parse::<usize>() {
            Ok(value) if (1..=MAX_CONFIG_VALUE).contains(&value) => value,
            _ => {
                warnings.push(format!(
                    "[prompt-lookup] ignoring invalid {LOOKUP_DEEP_MIN_MATCH_ENV}={raw:?} (expected an integer in \
                     1..={MAX_CONFIG_VALUE}); using {DEFAULT_DEEP_MIN_MATCH}"
                ));
                DEFAULT_DEEP_MIN_MATCH
            },
        },
    };
    (
        Some(DeepVerifyConfig {
            max_draft,
            min_match,
        }),
        warnings,
    )
}

// Packed state: 0 = unset, else bit 0 = initialised, bits 8..16 = max_draft (0 = off), bits 16..48 = min_match.
static DEEP_CONFIG: AtomicU64 = AtomicU64::new(0);

fn pack_deep(config: Option<DeepVerifyConfig>) -> u64 {
    INITIALISED_BIT | config.map_or(0, |config| ((config.max_draft as u64) << 8) | ((config.min_match as u64) << 16))
}

fn unpack_deep(bits: u64) -> Option<DeepVerifyConfig> {
    let max_draft = ((bits >> 8) & 0xff) as usize;
    (max_draft != 0).then_some(DeepVerifyConfig {
        max_draft,
        min_match: ((bits >> 16) & 0xffff_ffff) as usize,
    })
}

/// Sets the process-wide deep-verify configuration, overriding the environment. `None` turns it off.
pub fn set_deep_verify_config(config: Option<DeepVerifyConfig>) {
    DEEP_CONFIG.store(pack_deep(config), Ordering::SeqCst);
}

/// Effective process-wide deep-verify configuration. Until [`set_deep_verify_config`] is called it is read once from
/// the `UZU_LOOKUP_DEEP_*` environment (invalid values warn once).
pub fn deep_verify_config() -> Option<DeepVerifyConfig> {
    let bits = DEEP_CONFIG.load(Ordering::SeqCst);
    if bits != 0 {
        return unpack_deep(bits);
    }
    let var = |name: &str| std::env::var(name).ok();
    let (config, warnings) =
        parse_deep_verify_config(var(LOOKUP_DEEP_VERIFY_ENV).as_deref(), var(LOOKUP_DEEP_MIN_MATCH_ENV).as_deref());
    match DEEP_CONFIG.compare_exchange(0, pack_deep(config), Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            config
        },
        Err(current) => unpack_deep(current),
    }
}

/// `UZU_LOOKUP_DEEP_ADAPTIVE=1`: when set to a truthy value and deep verify is on, the deep cap starts at
/// [`DEEP_ADAPTIVE_START_DRAFT`] and grows `c -> 2c + 1` (7, 15, 31, 63, 127) after each lookup pass that drafted at
/// least the cap and had every draft token accepted, never above `UZU_LOOKUP_DEEP_VERIFY`; any other pass resets it.
/// Default off; no effect without `UZU_LOOKUP_DEEP_VERIFY`. Recommended pairing (ADR-017, M4 Pro gate8):
/// `UZU_LOOKUP_DEEP_VERIFY=63 UZU_LOOKUP_DEEP_ADAPTIVE=1`.
pub const LOOKUP_DEEP_ADAPTIVE_ENV: &str = "UZU_LOOKUP_DEEP_ADAPTIVE";
/// Initial (and reset) deep cap of the adaptive ramp.
pub const DEEP_ADAPTIVE_START_DRAFT: usize = 7;

/// Pure parser of [`LOOKUP_DEEP_ADAPTIVE_ENV`]. Unset or empty = off; `1/true/on/yes` and `0/false/off/no`
/// (trimmed, case-insensitive); anything else is off with one warning.
pub fn parse_deep_adaptive(raw: Option<&str>) -> (bool, Vec<String>) {
    let mut warnings = Vec::new();
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (false, warnings);
    };
    let enabled = match raw.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => true,
        "0" | "false" | "off" | "no" => false,
        _ => {
            warnings.push(format!(
                "[prompt-lookup] ignoring invalid {LOOKUP_DEEP_ADAPTIVE_ENV}={raw:?} (expected 1/true/on/yes or \
                 0/false/off/no); adaptive deep cap disabled"
            ));
            false
        },
    };
    (enabled, warnings)
}

// Process-wide adaptive flag: 0 = unset, 1 = off, 2 = on.
static DEEP_ADAPTIVE: AtomicU64 = AtomicU64::new(0);

/// Sets the process-wide adaptive deep-cap flag, overriding the environment.
pub fn set_deep_verify_adaptive(enabled: bool) {
    DEEP_ADAPTIVE.store(
        if enabled {
            2
        } else {
            1
        },
        Ordering::SeqCst,
    );
}

/// Effective process-wide adaptive deep-cap flag. Until [`set_deep_verify_adaptive`] is called it is read once from
/// the environment (an invalid value warns once).
pub fn deep_verify_adaptive() -> bool {
    let state = DEEP_ADAPTIVE.load(Ordering::SeqCst);
    if state != 0 {
        return state == 2;
    }
    let (enabled, warnings) = parse_deep_adaptive(std::env::var(LOOKUP_DEEP_ADAPTIVE_ENV).ok().as_deref());
    match DEEP_ADAPTIVE.compare_exchange(
        0,
        if enabled {
            2
        } else {
            1
        },
        Ordering::SeqCst,
        Ordering::SeqCst,
    ) {
        Ok(_) => {
            for warning in warnings {
                eprintln!("{warning}");
            }
            enabled
        },
        Err(current) => current == 2,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../unit/engine/prompt_lookup_config_test.rs"]
mod tests;
