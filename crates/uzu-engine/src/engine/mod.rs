use std::{path::Path, sync::Arc};

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Context,
        capture_matcher::{CAPTURE_MATCHER, CaptureError, CaptureMatcherSpan},
    },
    config::{model::AnyModelConfig, token_mixer::AnyTokenMixerConfig},
    encodable_block::sampling::SamplingMethod,
    engine::governor::{MemoryGovernor, MemoryGovernorConfig},
};

pub mod batched_decode;
pub mod classifier_model;
pub mod decision_model;
pub mod governor;
pub mod kernel_check_config;
pub mod kernel_choice;
pub mod kv_page_pool;
pub mod language_model;
pub mod moe_load_transient;
pub mod power_source;
pub mod ple_lookup_config;
pub mod ple_prewarm_config;
pub mod prewarm_config;
pub mod prompt_lookup_config;
pub mod radix_cache;
pub mod restore_point_config;
pub mod screened_head_config;
pub mod sequence_slot;
pub mod sidecar_routing;
pub mod spec_depth_config;

pub struct Engine<B: Backend> {
    _capture_span: Option<CaptureMatcherSpan>,
    context: Arc<B::Context>,
    governor: Arc<MemoryGovernor>,
}

#[derive(Debug, Error)]
pub enum EngineNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Capture error: {0}")]
    Capture(#[from] CaptureError<B>),
}

impl<B: Backend> Engine<B> {
    /// Creates an [`Engine`] using [`MemoryGovernorConfig::from_host_or_default`].
    pub async fn new() -> Result<Arc<Self>, EngineNewError<B>> {
        Self::with_governor_config(MemoryGovernorConfig::from_host_or_default()).await
    }

    /// Creates an [`Engine`] with an explicit [`MemoryGovernorConfig`] and attaches
    /// a live backend memory probe backed by [`Context::current_memory_usage`].
    pub async fn with_governor_config(config: MemoryGovernorConfig) -> Result<Arc<Self>, EngineNewError<B>> {
        let context = <B::Context as Context>::new().await.map_err(EngineNewError::Backend)?;
        let capture_span = CAPTURE_MATCHER.capture::<B>(&context, "")?;
        let governor = if governor::per_engine_governor_requested() {
            MemoryGovernor::new(config)
        } else {
            MemoryGovernor::new_process_shared(config)
        };
        let weak_context = Arc::downgrade(&context);
        governor
            .attach_backend_probe(Arc::new(move || weak_context.upgrade().and_then(|ctx| ctx.current_memory_usage())));

        Ok(Arc::new(Self {
            _capture_span: capture_span,
            context,
            governor,
        }))
    }

    /// Returns the engine's [`MemoryGovernor`].
    ///
    /// Reservation accounting is process-wide (shared with every other [`Engine`]
    /// in the process); the config, stats and [`GpuPriorityArbiter`](governor::GpuPriorityArbiter)
    /// are per engine.
    ///
    /// Kill switch: setting env `UZU_GOVERNOR_PER_ENGINE` to `1` or `true` before creating the
    /// engine makes it use an isolated per-engine governor (the pre-process-wide behaviour).
    /// Unset (default) means process-shared accounting.
    pub fn governor(&self) -> &Arc<MemoryGovernor> {
        &self.governor
    }

    /// Returns the engine's backend execution [`Context`].
    pub fn context(&self) -> &Arc<B::Context> {
        &self.context
    }

    /// Returns peak backend memory usage in bytes, if reported by the context.
    pub fn peak_memory_usage(&self) -> Option<usize> {
        self.context.peak_memory_usage()
    }

    /// Returns current backend memory usage in bytes, if reported by the context.
    pub fn current_memory_usage(&self) -> Option<usize> {
        self.context.current_memory_usage()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    LanguageModel {
        supports_vision: bool,
    },
    Classifier,
    Decision,
}

#[derive(Debug, Error)]
pub enum ResolveModelTypeError {
    #[error("Unable to open model configuration: {0}")]
    UnableToOpenConfig(#[from] std::io::Error),
    #[error("Unable to deserialize model configuration: {0}")]
    UnableToDeserializeConfig(#[from] serde_json::Error),
}

pub fn ollama_manifest_model_type(model_path: &Path) -> std::io::Result<String> {
    let manifest = crate::safetensors_ollama::OllamaManifest::open(model_path, None)?;
    let bytes = manifest.read_json_bytes("config.json")?;
    let val: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(val["model_type"].as_str().unwrap_or_default().to_string())
}

pub async fn resolve_model_type(model_path: &Path) -> Result<ModelType, ResolveModelTypeError> {
    if model_path.is_file() {
        let manifest = crate::safetensors_ollama::OllamaManifest::open(model_path, None)?;
        let bytes = manifest.read_json_bytes("config.json")?;
        let val: serde_json::Value = serde_json::from_slice(&bytes)?;
        let supports_vision = val.get("vision_config").is_some_and(|v| !v.is_null());
        return Ok(ModelType::LanguageModel {
            supports_vision,
        });
    }
    Ok(match read_model_config(model_path).await? {
        AnyModelConfig::LanguageModelConfig(config) => ModelType::LanguageModel {
            supports_vision: config.vision_config.is_some(),
        },
        AnyModelConfig::ClassifierModelConfig(_) => ModelType::Classifier,
        AnyModelConfig::DecisionModelConfig(_) => ModelType::Decision,
    })
}

pub async fn resolve_model_sampling_method(model_path: &Path) -> Result<Option<SamplingMethod>, ResolveModelTypeError> {
    Ok(match read_model_config(model_path).await? {
        AnyModelConfig::LanguageModelConfig(config) => Some(config.generation_config.default_sampling_method()),
        AnyModelConfig::ClassifierModelConfig(_) => None,
        AnyModelConfig::DecisionModelConfig(config) => Some(config.generation_config.default_sampling_method()),
    })
}

pub async fn resolve_model_context_length(model_path: &Path) -> Result<Option<u32>, ResolveModelTypeError> {
    let transformer = match read_model_config(model_path).await? {
        AnyModelConfig::LanguageModelConfig(config) => config.decoder_config.transformer_config,
        AnyModelConfig::ClassifierModelConfig(_) => return Ok(None),
        AnyModelConfig::DecisionModelConfig(config) => config.decoder_config.transformer_config,
    };
    Ok(transformer
        .layer_configs
        .iter()
        .filter(|layer| {
            matches!(
                layer.mixer.body_config,
                AnyTokenMixerConfig::AttentionConfig(_) | AnyTokenMixerConfig::SparseAttentionConfig(_)
            )
        })
        .filter_map(|layer| layer.rope_config.as_ref().map(|rope| *rope.max_sequence_length()))
        .min())
}

async fn read_model_config(model_path: &Path) -> Result<AnyModelConfig, ResolveModelTypeError> {
    let bytes = crate::utils::file::read(model_path.join("config.json")).await?;
    Ok(serde_json::from_slice(&bytes)?)
}
