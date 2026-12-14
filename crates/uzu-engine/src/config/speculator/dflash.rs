use uzu_engine_macros::uzu_config;

use crate::config::{
    AnyDraftAdapterConfig, confidence_head::ConfidenceHeadConfig, dflash::DFlashDraftConfig, linear::LinearConfig,
};

#[uzu_config]
pub struct DFlashCandidateSelectorConfig {
    pub rank: u32,
    pub top_k: u32,
    pub vocab_size: u32,
    pub hidden_projection_config: LinearConfig,
}

#[uzu_config(super::SpeculatorConfig)]
pub struct DFlashSpeculatorConfig {
    pub draft_config: DFlashDraftConfig,
    pub adapter_config: Option<AnyDraftAdapterConfig>,
    #[serde(default)]
    pub confidence_head_config: Option<ConfidenceHeadConfig>,
    #[serde(default)]
    pub candidate_selector_config: Option<DFlashCandidateSelectorConfig>,
}
