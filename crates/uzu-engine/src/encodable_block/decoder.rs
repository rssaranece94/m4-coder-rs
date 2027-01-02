use std::range::Range;

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{Backend, BufferRef, CommandBuffer, kernel::delta_net_tree_verify::GDN_MAX_TREE_SIZE},
    config::{decoder::DecoderConfig, token_mixer::AnyTokenMixerConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        embedding::{Embedding, EmbeddingError},
        mixer::{MixerNewError, delta_net::DeltaNetNewError},
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        per_layer_embedding::{PerLayerEmbedding, PerLayerEmbeddingError},
        transformer::{
            NGramRead, Transformer, TransformerEncodeError, TransformerNewError, TransformerPass, TransformerState,
        },
        transformer_layer::TransformerLayerError,
    },
    safetensors::ParameterTree,
};

#[derive(Debug, Error)]
pub enum DecoderError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Embedding error: {0}")]
    EmbeddingError(#[from] EmbeddingError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("Per-layer embedding error: {0}")]
    PerLayerEmbedding(#[from] PerLayerEmbeddingError<B>),
    #[error("Transformer error: {0}")]
    Transformer(#[from] TransformerNewError<B>),
    #[error("Transformer encoding error: {0}")]
    TransformerEncode(#[from] TransformerEncodeError<B>),
}

pub struct Decoder<B: Backend> {
    embedding: Embedding<B>,
    embedding_norm: Option<Normalization<B>>,
    per_layer_embedding: Option<PerLayerEmbedding<B>>,
    transformer: Transformer<B>,
    /// False when the load-time check (`UZU_KERNEL_CHECK`) found the chunked GDN chain verify differing from separate
    /// 16-row verifies: deep prompt-lookup verify is then capped at 15 drafted tokens (ADR-022 phase 2).
    chain_verify_allowed: bool,
}

pub struct DecoderEncodeOutput<B: Backend> {
    pub logits: Option<B::ScratchBuffer>,
    pub hidden_features: Box<[B::ScratchBuffer]>,
    pub final_hidden: Option<B::ScratchBuffer>,
}

/// See [`Decoder::begin`].
pub struct DecoderPass<B: Backend> {
    transformer: TransformerPass<B>,
    per_layer_inputs: Option<B::ScratchBuffer>,
}

impl<B: Backend> Decoder<B> {
    pub(crate) fn embedding(&self) -> &Embedding<B> {
        &self.embedding
    }

    #[allow(dead_code)]
    pub(crate) fn embedding_norm(&self) -> Option<&Normalization<B>> {
        self.embedding_norm.as_ref()
    }

    #[allow(dead_code)]
    pub(crate) fn per_layer_embedding(&self) -> Option<&PerLayerEmbedding<B>> {
        self.per_layer_embedding.as_ref()
    }

    pub async fn new(
        data_type: DataType,
        config: &DecoderConfig,
        tree_budget: Option<u32>,
        hidden_feature_indices: Option<&[u32]>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DecoderError<B>> {
        if let Some(budget) = tree_budget
            && budget > GDN_MAX_TREE_SIZE
            && let Some(layer_index) = config
                .transformer_config
                .layer_configs
                .iter()
                .position(|layer| matches!(layer.mixer.body_config, AnyTokenMixerConfig::DeltaNetConfig(_)))
        {
            let error = DeltaNetNewError::UnsupportedConfiguration(format!(
                "selected tree budget of {budget} exceeds the GDN verifier limit of {GDN_MAX_TREE_SIZE} nodes"
            ));
            let layer_error = TransformerLayerError::Mixer(MixerNewError::DeltaNet(error));
            return Err(TransformerNewError::Layer {
                layer_index: layer_index as u32,
                source: layer_error,
            }
            .into());
        }

        let (mut embedding, readout_input_hadamard_factors) = Embedding::new(
            config.vocab_size,
            config.transformer_config.model_dim,
            data_type,
            &config.embedding_config,
            &parameter_tree.subtree("embedding"),
            context,
        )
        .await?;
        embedding.enable_screened_head(&config.embedding_config, &parameter_tree.subtree("embedding"), context).await;

        let embedding_norm = if let Some(norm_config) = &config.embedding_norm_config {
            Some(
                Normalization::new(
                    config.transformer_config.model_dim,
                    data_type,
                    data_type,
                    None,
                    ShortcutMode::None,
                    norm_config,
                    &parameter_tree.subtree("embedding_norm"),
                    context,
                )
                .await?,
            )
        } else {
            None
        };

        let per_layer_embedding = if let Some(ple_config) = &config.ple_model_config {
            assert_eq!(
                ple_config.num_layers,
                config.transformer_config.layer_configs.len() as u32,
                "per-layer embedding num_layers must match transformer layer count"
            );
            Some(
                PerLayerEmbedding::new(
                    config.transformer_config.model_dim,
                    data_type,
                    ple_config,
                    &parameter_tree.subtree("per_layer_embedding"),
                    context,
                )
                .await?,
            )
        } else {
            None
        };

        let transformer = Transformer::new(
            data_type,
            data_type,
            readout_input_hadamard_factors,
            &config.transformer_config,
            hidden_feature_indices,
            &parameter_tree.subtree("transformer"),
            context,
        )
        .await?;
        let chain_verify_allowed = check_chain_verify_at_load(&transformer, context).await;

        Ok(Self {
            embedding,
            embedding_norm,
            per_layer_embedding,
            transformer,
            chain_verify_allowed,
        })
    }

    /// Whether deep prompt-lookup verify may send chains over 16 rows to the chunked GDN verify (false only after a
    /// failed load-time check).
    pub fn chain_verify_allowed(&self) -> bool {
        self.chain_verify_allowed
    }

    pub fn speculation_supported(&self) -> bool {
        self.transformer.speculation_supported()
    }

    pub fn max_context_length(&self) -> Option<u32> {
        self.transformer.max_context_length()
    }

    pub fn prefill_cache_skips_trailing_layers(&self) -> bool {
        self.transformer.prefill_cache_skips_trailing_layers()
    }

    pub fn transformer(&self) -> &Transformer<B> {
        &self.transformer
    }

    pub fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<TransformerState<B>, B::Error> {
        self.transformer.create_empty_state(max_context_length, context)
    }

    #[cfg(all(feature = "ane", target_os = "macos"))]
    pub fn import_ane_lfm3_prefill_state(
        &self,
        state: &mut TransformerState<B>,
        ane_layers: &[crate::backends::ane::AneLfm3LayerPrefillState],
        sequence_length: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        self.transformer.import_ane_lfm3_prefill_state(state, ane_layers, sequence_length, command_buffer)
    }

    #[cfg(all(feature = "ane", target_os = "macos"))]
    pub fn readout_ane_prefill_hidden(
        &self,
        hidden: impl BufferRef<Backend = B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, DecoderError<B>> {
        Ok(self.embedding.encode_readout(
            hidden,
            1,
            self.embedding.vocab_size(),
            None::<&B::ScratchBuffer>,
            true,
            command_buffer,
        )?)
    }

    pub fn begin(
        &self,
        token_ids: impl BufferRef<Backend = B>,
        batch_dim: &BatchTopology<B>,
        output_range: Option<Range<u32>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DecoderPass<B>, DecoderError<B>> {
        let embedded = self.embedding.encode_lookup(token_ids, batch_dim.size(), command_buffer)?;
        let embedded = if let Some(embedding_norm) = &self.embedding_norm {
            embedding_norm
                .encode(&embedded, 0, batch_dim.size(), None::<&mut B::ScratchBuffer>, command_buffer)
                .map_err(DecoderError::Backend)?
        } else {
            embedded
        };

        let per_layer_inputs = if let Some(per_layer_embedding) = &self.per_layer_embedding {
            Some(per_layer_embedding.encode(token_ids, &embedded, batch_dim.size(), command_buffer)?)
        } else {
            None
        };

        let transformer = self.transformer.begin(embedded, batch_dim, output_range, command_buffer)?;

        Ok(DecoderPass {
            transformer,
            per_layer_inputs,
        })
    }

    /// See [`Transformer::encode_pre_ngram`].
    pub fn encode_pre_ngram(
        &self,
        pass: DecoderPass<B>,
        batch_dim: &BatchTopology<B>,
        state: &mut TransformerState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DecoderPass<B>, DecoderError<B>> {
        let DecoderPass {
            transformer,
            per_layer_inputs,
        } = pass;
        let transformer = self.transformer.encode_pre_ngram(
            transformer,
            per_layer_inputs.as_ref(),
            batch_dim,
            Some(state),
            command_buffer,
        )?;

        Ok(DecoderPass {
            transformer,
            per_layer_inputs,
        })
    }

    pub fn finish(
        &self,
        pass: DecoderPass<B>,
        batch_dim: &BatchTopology<B>,
        state: &mut TransformerState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DecoderEncodeOutput<B>, DecoderError<B>> {
        self.finish_with_readout(pass, batch_dim, state, false, command_buffer)
    }

    /// Like [`Self::finish`]. With `screened` the readout is the exact greedy-only screened readout (pruned vocabulary
    /// rows are `-inf`; see [`crate::encodable_block::screened_head`]); it falls back to the full readout when the
    /// model has no screen, when the output rows are not covered by it (more than one row, unless the head is an
    /// untied microfloat head and there are at most eight; see `Embedding::screened_head_supports_rows`), or when there
    /// are more rows than `UZU_SCREENED_HEAD_MAX_ROWS` allows (default 1). Only pass `true` when the logits feed a plain
    /// greedy argmax.
    pub fn finish_with_readout(
        &self,
        pass: DecoderPass<B>,
        batch_dim: &BatchTopology<B>,
        state: &mut TransformerState<B>,
        screened: bool,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DecoderEncodeOutput<B>, DecoderError<B>> {
        let DecoderPass {
            transformer,
            per_layer_inputs,
        } = pass;
        let output_range = transformer.output_range();
        let transformer_output =
            self.transformer.finish(transformer, per_layer_inputs.as_ref(), batch_dim, Some(state), command_buffer)?;

        let logits = if let Some(output_range) = output_range {
            let output = transformer_output.output.as_ref().expect("decoder output range requires transformer output");
            let rows = output_range.end - output_range.start;
            // The screen is exact only when the full readout and the gathered rescore share one kernel configuration:
            // one row, or 2..=8 rows on an untied microfloat head (shared-list gathered GEMV, same tiling). It is used
            // only up to `UZU_SCREENED_HEAD_MAX_ROWS` rows (default 1): 8-row screened readouts measured slower than the
            // full head (ADR-020).
            use crate::engine::screened_head_config::{screened_head_max_rows, screened_rows_allowed};
            if screened
                && screened_rows_allowed(rows, screened_head_max_rows())
                && self.embedding.screened_head_supports_rows(rows)
            {
                Some(self.embedding.encode_readout_screened(output, rows, command_buffer)?)
            } else {
                Some(self.embedding.encode_readout(
                    output,
                    rows,
                    self.embedding.vocab_size(),
                    None::<&B::ScratchBuffer>,
                    true,
                    command_buffer,
                )?)
            }
        } else {
            None
        };

        Ok(DecoderEncodeOutput {
            logits,
            hidden_features: transformer_output.hidden_features,
            final_hidden: transformer_output.output,
        })
    }

    /// Test-facing: empties the in-process PLE row caches (packed and decoded); the OS page cache is untouched.
    #[allow(dead_code)]
    pub(crate) fn clear_ple_row_caches(&self) {
        self.transformer.clear_ple_row_caches();
    }

    pub fn has_ngram_embeddings(&self) -> bool {
        self.transformer.has_ngram_embeddings()
    }

    pub fn has_pre_ngram_steps(&self) -> bool {
        self.transformer.has_pre_ngram_steps()
    }

    pub fn start_ngram_read<'a>(
        &'a self,
        state: &mut TransformerState<B>,
        token_ids: &[u32],
        parents: Option<&[i32]>,
        ahead: Option<NGramRead<'a>>,
    ) -> NGramRead<'a> {
        self.transformer.start_ngram_read(state, token_ids, parents, ahead)
    }

    pub fn finish_ngram_read(
        &self,
        state: &mut TransformerState<B>,
        read: NGramRead<'_>,
    ) -> std::io::Result<()> {
        self.transformer.finish_ngram_read(state, read)
    }

    pub fn prepare_ngram_rows(
        &self,
        state: &mut TransformerState<B>,
        token_ids: &[u32],
        parents: Option<&[i32]>,
    ) -> std::io::Result<()> {
        self.transformer.prepare_ngram_rows(state, token_ids, parents)
    }
}

/// Runs the chunked GDN chain verify check when `UZU_KERNEL_CHECK` is on and deep verify drafts more than 15 tokens.
/// Returns false (cap deep verify at 15) only when the check ran and found a difference or an error.
async fn check_chain_verify_at_load<B: Backend>(
    transformer: &Transformer<B>,
    context: &B::Context,
) -> bool {
    use crate::{
        encodable_block::mixer::delta_net::chain_check::chain_check_lengths,
        engine::{
            kernel_check_config::kernel_check_mode,
            prompt_lookup_config::{DEEP_VERIFY_TREE_MAX_DRAFT, deep_verify_config},
        },
    };

    if !kernel_check_mode().checks() {
        return true;
    }
    let Some(deep) = deep_verify_config() else {
        return true;
    };
    let lengths = chain_check_lengths(deep.max_draft);
    if lengths.is_empty() {
        return true;
    }
    let started = std::time::Instant::now();
    let Some(tally) = transformer.check_chain_verify(context, &lengths).await else {
        eprintln!("[kernel-check] gdn-chain: no DeltaNet layer verifies speculative rows, skipped");
        return true;
    };
    eprintln!("{}", tally.log_line());
    let passed = tally.passed();
    if !passed {
        eprintln!(
            "[kernel-check] gdn-chain: deep verify capped at {DEEP_VERIFY_TREE_MAX_DRAFT} drafted tokens (16-row tree path)"
        );
    }
    eprintln!("[kernel-check] gdn-chain: chain lengths {lengths:?} checked in {:.2} s", started.elapsed().as_secs_f64());
    passed
}
