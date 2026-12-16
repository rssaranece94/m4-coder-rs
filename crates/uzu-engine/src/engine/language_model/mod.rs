use std::{io, path::Path, sync::Arc};

use derive_more::Debug;
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::{
    backends::common::{Backend, Context, DeviceCapabilities, Kernels, kernel::ContextRingUpdateKernel},
    config::{model::language_model::LanguageModelConfig, vision::VisionConfig},
    data_type::DataType,
    encodable_block::{
        decoder::{Decoder, DecoderError},
        sampling::{Sampling, SamplingMethod},
        vision::model::{VisionLoadError, VisionModel},
    },
    engine::{Engine, governor::MemoryReservationGuard},
    safetensors::{ParameterLoader, ParameterLoaderError},
    speculators::dflash_tfm::{DFlashSpeculatorLoadError, DFlashTfmSpeculator},
    utils::file,
};
pub use crate::{config::model::generation::GenerationConfig, utils::strict_serde::Unsupported};

pub mod grammar;
pub mod state;
pub mod stream;

pub struct LanguageModel<B: Backend> {
    engine: Arc<Engine<B>>,
    decoder: Decoder<B>,
    speculator: Option<DFlashTfmSpeculator<B>>,
    sampling: Sampling<B>,
    context_ring_update: <B::Kernels as Kernels>::ContextRingUpdateKernel,
    generation_config: GenerationConfig,
    tokenizer: Arc<Tokenizer>,
    vision_model: Option<VisionModel<B>>,
    vocab_size: usize,
    #[cfg(all(feature = "ane", target_os = "macos"))]
    ane_lfm3: Option<Arc<AneLfm3RuntimeBinding>>,
    _memory_reservations: Vec<MemoryReservationGuard>,
}

#[cfg(all(feature = "ane", target_os = "macos"))]
pub struct AneLfm3RuntimeBinding {
    pub coprocessor: Arc<crate::backends::ane::AneLfm3Coprocessor>,
    pub embed_path: std::path::PathBuf,
    pub embed_offset: u64,
    pub model_dim: usize,
    /// Number of rows in the embedding table; token ids must be `< vocab_size`.
    pub vocab_size: usize,
    pub(crate) prefill_count: std::sync::atomic::AtomicUsize,
}

#[cfg(all(feature = "ane", target_os = "macos"))]
impl AneLfm3RuntimeBinding {
    /// Looks up raw BF16 token embeddings directly from disk via seek-reads (`0` extra RAM)
    /// and runs batched LFM3 prefill (`B >= 32`) on ANE concurrently with GPU coder decode.
    pub fn prefill_tokens(
        &self,
        token_ids: &[u32],
        arbiter: Option<&crate::engine::governor::GpuPriorityArbiter>,
    ) -> Result<crate::backends::ane::AneLfm3PrefillOutput, crate::backends::ane::AneError> {
        use std::os::unix::fs::FileExt;

        use crate::backends::ane::AneError;

        crate::backends::ane::check_prefill_len(token_ids.len(), crate::backends::ane::prefill_max_tokens())?;
        let row_bytes =
            self.model_dim.checked_mul(2).ok_or_else(|| AneError::ShapeMismatch("model_dim overflow".into()))?;
        let total = token_ids
            .len()
            .checked_mul(self.model_dim)
            .ok_or_else(|| AneError::ShapeMismatch("embedding buffer size overflow".into()))?;
        Self::check_token_ids(token_ids, self.vocab_size)?;
        let file = std::fs::File::open(&self.embed_path)?;
        let mut raw_row = vec![0u8; row_bytes];
        let mut embeddings = vec![0.0f32; total];
        for (t, &tok) in token_ids.iter().enumerate() {
            let file_off = (tok as u64)
                .checked_mul(row_bytes as u64)
                .and_then(|off| off.checked_add(self.embed_offset))
                .ok_or_else(|| AneError::ShapeMismatch(format!("embedding offset overflow for token {tok}")))?;
            file.read_exact_at(&mut raw_row, file_off)?;
            let out_row = &mut embeddings[t * self.model_dim..(t + 1) * self.model_dim];
            for (dst, chunk) in out_row.iter_mut().zip(raw_row.chunks_exact(2)) {
                *dst = half::bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        let output = self.coprocessor.prefill_embeddings(&embeddings, token_ids.len() as u32, arbiter)?;
        self.prefill_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(output)
    }

    /// Rejects any token id outside the embedding table (`>= vocab_size`).
    pub(crate) fn check_token_ids(
        token_ids: &[u32],
        vocab_size: usize,
    ) -> Result<(), crate::backends::ane::AneError> {
        match token_ids.iter().position(|&tok| tok as usize >= vocab_size) {
            Some(pos) => Err(crate::backends::ane::AneError::ShapeMismatch(format!(
                "token id {} at position {pos} is outside the embedding table (vocab_size {vocab_size})",
                token_ids[pos]
            ))),
            None => Ok(()),
        }
    }

    pub fn prefill_count(&self) -> usize {
        self.prefill_count.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[derive(Debug, Error)]
pub enum EngineLoadLanguageModelError<B: Backend> {
    #[error("I/O error: {0}")]
    IO(#[from] io::Error),
    #[error("Serde error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("ParameterLoader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Decoder error: {0}")]
    Decoder(#[from] DecoderError<B>),
    #[error("Speculator error: {0}")]
    Speculator(#[from] DFlashSpeculatorLoadError<B>),
    #[error("Tokenizer error: {0}")]
    Tokenizer(#[from] tokenizers::Error),
    #[error("Image prefill does not support decoders with per-layer embeddings")]
    UnsupportedVisionPerLayerEmbedding,
    #[error("Vision error: {0}")]
    Vision(#[from] VisionLoadError<B>),
}

impl<B: Backend> Engine<B> {
    pub async fn load_language_model(
        self: &Arc<Self>,
        model_path: &Path,
    ) -> Result<LanguageModel<B>, EngineLoadLanguageModelError<B>> {
        self.load_language_model_with_drafter(model_path, None).await
    }

    pub async fn load_language_model_with_drafter(
        self: &Arc<Self>,
        model_path: &Path,
        drafter_path: Option<&Path>,
    ) -> Result<LanguageModel<B>, EngineLoadLanguageModelError<B>> {
        self.load_language_model_with_options(model_path, drafter_path, false).await
    }

    pub async fn load_language_model_with_options(
        self: &Arc<Self>,
        model_path: &Path,
        drafter_path: Option<&Path>,
        enable_ane_lfm3: bool,
    ) -> Result<LanguageModel<B>, EngineLoadLanguageModelError<B>> {
        if model_path.is_file() {
            return crate::ollama_model::load_ollama_language_model(self, model_path, drafter_path, enable_ane_lfm3)
                .await;
        }
        if enable_ane_lfm3 {
            eprintln!(
                "[ane] --enable-ane-lfm3 is currently supported for Ollama LFM3 manifests; falling back to Metal"
            );
        }
        let config: LanguageModelConfig = serde_json::from_slice(&file::read(model_path.join("config.json")).await?)?;
        if config.vision_config.is_some() && config.decoder_config.ple_model_config.is_some() {
            return Err(EngineLoadLanguageModelError::UnsupportedVisionPerLayerEmbedding);
        }

        let weight_loader = ParameterLoader::new(model_path.join("model.safetensors"), &*self.context).await?;
        let main_weight_bytes = std::fs::metadata(model_path.join("model.safetensors"))
            .map(|metadata| metadata.len() as usize)
            .map_err(EngineLoadLanguageModelError::IO)?;
        let main_weight_reservation = self
            .governor
            .try_reserve(
                &format!("language-model:{}", model_path.display()),
                crate::engine::governor::ModelRole::MainCoder,
                main_weight_bytes,
            )
            .map_err(|e| EngineLoadLanguageModelError::IO(io::Error::other(e.to_string())))?;
        let mut memory_reservations = vec![main_weight_reservation];

        let resolved_speculator = match drafter_path {
            Some(path) if path.join("shapes.json").exists() => {
                DFlashTfmSpeculator::<B>::resolve(path, &*self.context).await?
            },
            Some(path) => {
                return Err(EngineLoadLanguageModelError::IO(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "directory model with external drafter {} requires shapes.json DFlash speculator format",
                        path.display()
                    ),
                )));
            },
            None => {
                let speculator_path = model_path.join("speculator");
                if file::exists(&speculator_path).await {
                    DFlashTfmSpeculator::<B>::resolve(&speculator_path, &*self.context).await?
                } else {
                    None
                }
            },
        };

        if let Some(ref resolved) = resolved_speculator
            && let Some(meta_dir) = drafter_path
            && let Ok(meta) = std::fs::metadata(meta_dir.join("model.safetensors"))
        {
            memory_reservations.push(
                self.governor
                    .try_reserve(
                        &format!("drafter:{}", resolved.hidden_feature_indices().len()),
                        crate::engine::governor::ModelRole::SpeculativeDrafter,
                        meta.len() as usize,
                    )
                    .map_err(|e| EngineLoadLanguageModelError::IO(io::Error::other(e.to_string())))?,
            );
        }

        let tokenizer = Arc::new(Tokenizer::from_bytes(file::read(model_path.join("tokenizer.json")).await?)?);

        let data_type = DataType::BF16;

        // Holds the peak transient MoE repack bytes until the decoder is built (released on error too).
        let moe_load_transient = crate::engine::moe_load_transient::MoeLoadTransientReservation::reserve_for_decoder(
            &self.governor,
            &model_path.display().to_string(),
            &config.decoder_config,
            self.context.repacks_moe_experts(),
        )
        .map_err(|e| EngineLoadLanguageModelError::IO(io::Error::other(e.to_string())))?;
        let decoder = Decoder::new(
            data_type,
            &config.decoder_config,
            resolved_speculator.as_ref().map(|spec| spec.tree_budget()),
            resolved_speculator.as_ref().map(|spec| spec.hidden_feature_indices()),
            &weight_loader.tree().subtree("decoder"),
            self.context.as_ref(),
        )
        .await?;
        drop(moe_load_transient);

        assert!(
            resolved_speculator.is_none() || decoder.speculation_supported(),
            "attempted to load speculator for a model that doesn't support one"
        );

        let speculator = match resolved_speculator {
            Some(resolved) => {
                Some(DFlashTfmSpeculator::load(resolved, decoder.embedding(), self.context.clone()).await?)
            },
            None => None,
        };

        let sampling = Sampling::new(config.decoder_config.vocab_size, data_type);

        let context_ring_update = <B::Kernels as Kernels>::ContextRingUpdateKernel::new(&self.context)
            .map_err(EngineLoadLanguageModelError::Backend)?;

        let vision_model = if let Some(vision_config) = config.vision_config {
            Some(
                VisionModel::new(
                    data_type,
                    vision_config,
                    &weight_loader.tree().subtree("vision_encoder"),
                    decoder.embedding().model_dim(),
                    self.context.as_ref(),
                )
                .await?,
            )
        } else {
            None
        };

        weight_loader.assert_all_tensors_read()?;

        let generation_config = config.generation_config;
        let vocab_size = config.decoder_config.vocab_size as usize;

        Ok(LanguageModel {
            engine: self.clone(),
            decoder,
            speculator,
            sampling,
            context_ring_update,
            generation_config,
            tokenizer,
            vision_model,
            vocab_size,
            #[cfg(all(feature = "ane", target_os = "macos"))]
            ane_lfm3: None,
            _memory_reservations: memory_reservations,
        })
    }
}

impl<B: Backend> LanguageModel<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        engine: Arc<Engine<B>>,
        decoder: Decoder<B>,
        speculator: Option<DFlashTfmSpeculator<B>>,
        sampling: Sampling<B>,
        context_ring_update: <B::Kernels as Kernels>::ContextRingUpdateKernel,
        generation_config: GenerationConfig,
        tokenizer: Arc<Tokenizer>,
        vision_model: Option<VisionModel<B>>,
        vocab_size: usize,
        #[cfg(all(feature = "ane", target_os = "macos"))] ane_lfm3: Option<Arc<AneLfm3RuntimeBinding>>,
        _memory_reservations: Vec<MemoryReservationGuard>,
    ) -> Self {
        Self {
            engine,
            decoder,
            speculator,
            sampling,
            context_ring_update,
            generation_config,
            tokenizer,
            vision_model,
            vocab_size,
            #[cfg(all(feature = "ane", target_os = "macos"))]
            ane_lfm3,
            _memory_reservations,
        }
    }

    pub fn has_ane_lfm3(&self) -> bool {
        #[cfg(all(feature = "ane", target_os = "macos"))]
        {
            self.ane_lfm3.is_some()
        }
        #[cfg(not(all(feature = "ane", target_os = "macos")))]
        {
            false
        }
    }

    #[cfg(all(feature = "ane", target_os = "macos"))]
    pub fn ane_lfm3_binding(&self) -> Option<&Arc<AneLfm3RuntimeBinding>> {
        self.ane_lfm3.as_ref()
    }

    pub fn decoder(&self) -> &Decoder<B> {
        &self.decoder
    }

    pub fn engine(&self) -> &Arc<Engine<B>> {
        &self.engine
    }

    pub fn max_context_length(&self) -> Option<u32> {
        let decoder_limit = self.decoder.max_context_length();
        let speculator_limit = self.speculator.as_ref().map(DFlashTfmSpeculator::max_context_length);
        match (decoder_limit, speculator_limit) {
            (Some(decoder_limit), Some(speculator_limit)) => Some(decoder_limit.min(speculator_limit)),
            (limit, None) | (None, limit) => limit,
        }
    }

    pub fn recommended_context_length(&self) -> Option<u32> {
        let max_context_length = self.max_context_length();

        // TODO: This is not the correct way to do it, there should be a real memory model
        if self.engine.context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
            // We just assume that all mixers use sparse if it's available to make max context free until it's actually used
            // Currenlty true for all mixers in uzu:
            // - full attention uses sparse if it's available to make max context free until it's actually used
            // - sliding window attention is bound, usually well below the recommended max context size on non-sparse (but can be made to use sparse if we care about it enough)
            // - short conv/delta net are constant state size
            max_context_length
        } else if let Some(max_context_length) = max_context_length {
            // If sparse buffers aren't supported and model has finite maximum context length we assume that kv cache is expensive enough that we should probably clamp it to
            // something reasonable-ish for the platform. This is very primitive but works I guess...
            let platform_recommended_context_length = if cfg!(target_os = "ios") {
                8192
            } else {
                16384
            };

            Some(u32::min(max_context_length, platform_recommended_context_length))
        } else {
            // We just assume that unlimited context means constant state size on all mixers and is thus free
            None
        }
    }

    pub fn speculation_supported(&self) -> bool {
        self.decoder.speculation_supported()
    }

    pub fn default_sampling_method(&self) -> SamplingMethod {
        self.generation_config.default_sampling_method()
    }

    pub fn generation_config(&self) -> &GenerationConfig {
        &self.generation_config
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision_model.as_ref().map(|vision_model| &vision_model.config)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../../../unit/engine/language_model/logits_test.rs"]
mod tests;

#[cfg(all(test, feature = "ane", target_os = "macos"))]
mod ane_binding_tests {
    use super::AneLfm3RuntimeBinding;
    use crate::backends::ane::AneError;

    #[uzu_engine_macros::uzu_test]
    fn token_ids_are_bounds_checked_against_vocab() {
        assert!(AneLfm3RuntimeBinding::check_token_ids(&[0, 1, 99], 100).is_ok());
        assert!(AneLfm3RuntimeBinding::check_token_ids(&[], 0).is_ok());
        let err = AneLfm3RuntimeBinding::check_token_ids(&[3, 100, 5], 100).unwrap_err();
        assert!(
            matches!(&err, AneError::ShapeMismatch(m) if m.contains("token id 100") && m.contains("position 1")),
            "{err}"
        );
        assert!(AneLfm3RuntimeBinding::check_token_ids(&[u32::MAX], 100).is_err());
    }
}
