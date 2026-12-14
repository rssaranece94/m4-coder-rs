use uzu_engine_macros::uzu_config;

use crate::config::normalization::NormalizationConfig;

/// Configuration for Qwen4-style Multi-Token Prediction (`blk.40`, `K=3`) speculative head.
#[uzu_config(super::SpeculatorConfig)]
pub struct MtpSpeculatorConfig {
    #[serde(default = "default_num_draft_tokens")]
    pub num_draft_tokens: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub vocab_size: u32,
    pub combine_norm_config: NormalizationConfig,
    pub output_norm_config: NormalizationConfig,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

fn default_num_draft_tokens() -> u32 {
    3
}

fn default_rope_theta() -> f32 {
    1_000_000.0
}
