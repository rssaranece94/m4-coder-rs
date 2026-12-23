use std::sync::Arc;

use derive_more::Debug;
use parking_lot::Mutex;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        kernel::{
            LogitTransformKernel,
            matmul::{MatmulA, MatmulArguments, MatmulDOps, MatmulGather, MatmulKernel, MatmulOutput},
        },
    },
    config::{
        embedding::AnyEmbeddingConfig,
        weight_matrix::{
            AnyWeightMatrixSpec,
            hybrid_spec::{AnyIncoherenceProcessorSpec, IncoherenceProcessingMode},
        },
    },
    data_type::DataType,
    encodable_block::{
        embedding_table::{EmbeddingTable, EmbeddingTableError},
        linear::{
            InputAccess, InputPreparationMode, LinearBlockError, LinearEncodeError, OutputBasis, OutputRows,
            OutputStack,
        },
        screened_head::{HeadReadError, ScreenedHead, ScreenedHeadError, read_head_source},
        screened_head_check,
        weight_matrix::WeightMatrix,
    },
    safetensors::{ParameterLoaderError, ParameterTree},
};

#[derive(Debug, Error)]
pub enum EmbeddingError<B: Backend> {
    #[error("Backend error: {0}")]
    BackendError(#[source] B::Error),
    #[error("Matmul error: {0}")]
    Matmul(#[source] <<B::Kernels as Kernels>::MatmulKernel as MatmulKernel>::Error),
    #[error("Parameter loading error: {0}")]
    ParameterError(#[from] ParameterLoaderError<B>),
    #[error("Embedding table error: {0}")]
    EmbeddingTable(#[from] EmbeddingTableError<B>),
    #[error(transparent)]
    LinearBlock(#[from] LinearBlockError<B>),
    #[error("Linear encoding error: {0}")]
    LinearEncode(#[from] LinearEncodeError<B>),
}

enum EmbeddingTying<B: Backend> {
    Tied {
        table: EmbeddingTable<B>,
        matrix: Arc<WeightMatrix<B>>,
        readout: Mutex<<B::Kernels as Kernels>::MatmulKernel>,
    },
    Untied {
        input_table: EmbeddingTable<B>,
        output: OutputStack<B>,
    },
}

pub struct Embedding<B: Backend> {
    tying: EmbeddingTying<B>,
    input_scale: f32,
    data_type: DataType,
    logit_transform: Option<LogitTransform<B>>,
    /// NVFP4 screen of the head, built at load when `UZU_SCREENED_HEAD` is on and the head is eligible.
    screened: Option<ScreenedHead<B>>,
    /// Row counts the screen may serve, bit `r` = `r` rows; narrowed by the load-time kernel check (ADR-022).
    screened_rows_allowed: u32,
    vocab_size: u32,
    model_dim: u32,
}

struct LogitTransform<B: Backend> {
    scale: f32,
    soft_cap: Option<f32>,
    kernel: <B::Kernels as Kernels>::LogitTransformKernel,
}

impl<B: Backend> Embedding<B> {
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    pub fn model_dim(&self) -> u32 {
        self.model_dim
    }

    pub fn readout_input_hadamard_factors(&self) -> Option<Arc<B::GlobalGpuBuffer>> {
        match &self.tying {
            EmbeddingTying::Tied {
                table,
                ..
            } => table.readout_input_hadamard_factors(),
            EmbeddingTying::Untied {
                ..
            } => None,
        }
    }

    pub async fn new(
        vocab_size: u32,
        model_dim: u32,
        data_type: DataType,
        embedding_config: &AnyEmbeddingConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Self, Option<Arc<B::GlobalGpuBuffer>>), EmbeddingError<B>> {
        let tying = match embedding_config {
            AnyEmbeddingConfig::TiedEmbeddingConfig(_) => {
                let embedding_tree = parameter_tree.subtree("embedding");
                let (table, matrix) =
                    EmbeddingTable::load_tied(vocab_size, model_dim, data_type, &embedding_tree, context).await?;
                EmbeddingTying::Tied {
                    table,
                    matrix,
                    readout: Mutex::new(
                        <B::Kernels as Kernels>::MatmulKernel::new(context, data_type, data_type, data_type)
                            .map_err(EmbeddingError::Matmul)?,
                    ),
                }
            },
            AnyEmbeddingConfig::UntiedEmbeddingConfig(_) => {
                let input_embedding_tree = parameter_tree.subtree("input_embedding");
                let input_table =
                    EmbeddingTable::load(vocab_size, model_dim, data_type, &input_embedding_tree, context).await?;
                let output_embedding_tree = parameter_tree.subtree("output_embedding");
                let output_embedding_spec = output_embedding_tree.metadata("spec")?;
                if let AnyWeightMatrixSpec::HybridSpec(hybrid) = &output_embedding_spec {
                    let unsupported = match &hybrid.incoherence_spec {
                        Some(AnyIncoherenceProcessorSpec::HadamardSpec(p))
                            if p.processing_mode == IncoherenceProcessingMode::InputOutput =>
                        {
                            Some("readout supports input-only Hadamard transforms")
                        },
                        _ => None,
                    };
                    if let Some(message) = unsupported {
                        return Err(LinearBlockError::UnsupportedConfiguration(message.into()).into());
                    }
                }
                let (output, _) = OutputStack::load(
                    model_dim,
                    vocab_size,
                    data_type,
                    data_type,
                    data_type,
                    output_embedding_spec,
                    &output_embedding_tree,
                    None,
                    InputPreparationMode::InLinear,
                    InputAccess::Preserve,
                    OutputBasis::Original,
                    context,
                )
                .await?;
                EmbeddingTying::Untied {
                    input_table,
                    output,
                }
            },
        };

        let input_scale = embedding_config.input_scale().unwrap_or(1.0);
        let logit_scale = embedding_config.logit_scale().unwrap_or(1.0);
        let logit_soft_cap = *embedding_config.logit_soft_cap();
        let logit_transform = if logit_scale != 1.0 || logit_soft_cap.is_some() {
            let kernel =
                <B::Kernels as Kernels>::LogitTransformKernel::new(context, data_type, logit_soft_cap.is_some())
                    .map_err(EmbeddingError::BackendError)?;
            Some(LogitTransform {
                scale: logit_scale,
                soft_cap: logit_soft_cap,
                kernel,
            })
        } else {
            None
        };

        let embedding = Self {
            tying,
            input_scale,
            data_type,
            logit_transform,
            screened: None,
            screened_rows_allowed: screened_head_check::ALL_ROWS_ALLOWED,
            vocab_size,
            model_dim,
        };
        let signs = embedding.readout_input_hadamard_factors();
        Ok((embedding, signs))
    }

    /// Builds the exact screen of the head if `UZU_SCREENED_HEAD` is on, or logs once to stderr why the head is not
    /// eligible. Separate from [`Self::new`] so that only the decoder's embedding pays for it. `parameter_tree` is the
    /// same tree that was passed to [`Self::new`].
    pub async fn enable_screened_head(
        &mut self,
        embedding_config: &AnyEmbeddingConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) {
        if !crate::engine::screened_head_config::screened_head_enabled() {
            return;
        }
        self.build_screened_head(embedding_config, parameter_tree, context).await;
    }

    /// [`Self::enable_screened_head`] without consulting the process-wide flag.
    pub(crate) async fn build_screened_head(
        &mut self,
        embedding_config: &AnyEmbeddingConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) {
        let mode = crate::engine::kernel_check_config::kernel_check_mode();
        let built = Self::build_screen(
            &self.tying,
            self.logit_transform.is_some(),
            self.vocab_size,
            self.model_dim,
            self.data_type,
            embedding_config,
            parameter_tree,
            context,
            mode.checks(),
        )
        .await;
        self.screened_rows_allowed = screened_head_check::ALL_ROWS_ALLOWED;
        let Some((screen, probes)) = built else {
            self.screened = None;
            return;
        };
        self.screened = Some(screen);
        if let Some(probes) = probes {
            let started = std::time::Instant::now();
            let max_rows = crate::engine::screened_head_config::screened_head_max_rows();
            let allowed =
                screened_head_check::check_screened_head(self, context, &probes, self.data_type, mode, max_rows).await;
            self.apply_screened_rows_allowed(allowed);
            eprintln!("[kernel-check] screened-head: checked in {:.2}s", started.elapsed().as_secs_f64());
        }
    }

    /// Narrows the row counts the screen may serve to `allowed` (bit `r` = `r` rows); with no row count left the
    /// screen is dropped and every readout uses the full head.
    pub(crate) fn apply_screened_rows_allowed(
        &mut self,
        allowed: u32,
    ) {
        let allowed = allowed & screened_head_check::ALL_ROWS_ALLOWED;
        self.screened_rows_allowed = allowed;
        if allowed == 0 {
            if self.screened.take().is_some() {
                eprintln!("[kernel-check] screened-head: no row count passed -> dropped the screen, the full head serves");
            }
            return;
        }
        let rows: Vec<String> =
            (1..=screened_head_check::MAX_CHECKED_ROWS).filter(|r| allowed & (1 << r) != 0).map(|r| r.to_string()).collect();
        eprintln!("[kernel-check] screened-head: the screen may serve {} row(s)", rows.join(","));
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_screen(
        tying: &EmbeddingTying<B>,
        has_logit_transform: bool,
        vocab_size: u32,
        model_dim: u32,
        data_type: DataType,
        embedding_config: &AnyEmbeddingConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
        with_probes: bool,
    ) -> Option<(ScreenedHead<B>, Option<Vec<Vec<f32>>>)> {
        let skip = |reason: String| {
            eprintln!("[screened-head] not building the screen: {reason}");
            None
        };
        if has_logit_transform {
            return skip("the head has a logit transform (scale or soft cap)".into());
        }
        let (tree, tied) = match (tying, embedding_config) {
            (
                EmbeddingTying::Tied {
                    table,
                    ..
                },
                AnyEmbeddingConfig::TiedEmbeddingConfig(_),
            ) => {
                if table.readout_input_hadamard_factors().is_some() {
                    return skip("the readout input is Hadamard-transformed".into());
                }
                (parameter_tree.subtree("embedding"), true)
            },
            (
                EmbeddingTying::Untied {
                    ..
                },
                _,
            ) => (parameter_tree.subtree("output_embedding"), false),
            _ => return skip("unexpected embedding configuration".into()),
        };
        let spec = match tree.metadata::<AnyWeightMatrixSpec>("spec") {
            Ok(spec) => spec,
            Err(error) => return skip(format!("cannot read the head spec: {error}")),
        };
        if let AnyWeightMatrixSpec::OutputStackSpec(stack) = &spec
            && stack.has_row_positions
            && !tied
        {
            return skip("untied output stack with row positions".into());
        }
        let head = match read_head_source(&tree, spec, vocab_size, model_dim, data_type, tied).await {
            Ok(head) => head,
            Err(HeadReadError::Ineligible(reason)) => return skip(reason),
            Err(HeadReadError::Load(error)) => return skip(format!("cannot read the head: {error}")),
        };
        let started = std::time::Instant::now();
        match ScreenedHead::build(&head, 0, data_type, context) {
            Ok(screen) => {
                eprintln!(
                    "[screened-head] built NVFP4 screen for {vocab_size} rows x {model_dim} in {:.1}s",
                    started.elapsed().as_secs_f64()
                );
                let probes = with_probes.then(|| screened_head_check::build_probes(&head));
                Some((screen, probes))
            },
            Err(error) => skip(format!("cannot build the screen: {error}")),
        }
    }

    /// Whether a screen was built at load (the caller still decides per pass whether to use it).
    pub fn has_screened_head(&self) -> bool {
        self.screened.is_some()
    }

    /// Whether a readout of `rows` rows may use the screen: one row for any screened head, 2..=8 rows only for an untied
    /// head of plain microfloat parts (see [`ScreenedHead::supports_rows`]).
    pub fn screened_head_supports_rows(
        &self,
        rows: u32,
    ) -> bool {
        self.screened.is_some()
            && rows < u32::BITS
            && self.screened_rows_allowed & (1 << rows) != 0
            && ScreenedHead::<B>::supports_rows(rows, self.shared_gather_exact())
    }

    /// An untied head whose parts all read through the microfloat GEMV, so the shared-list gathered readout is
    /// bitwise equal to the full readout for 1..=8 rows.
    fn shared_gather_exact(&self) -> bool {
        matches!(&self.tying, EmbeddingTying::Untied { output, .. } if output.supports_shared_gather())
    }

    /// Exact greedy-only readout over the full vocabulary: pruned rows are `-inf`, every other row holds its exact
    /// logit, so the greedy argmax equals the full readout's. Falls back to [`Self::encode_readout`] without a screen.
    /// See [`crate::encodable_block::screened_head`].
    pub fn encode_readout_screened(
        &self,
        input_buffer: impl BufferRef<Backend = B>,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, EmbeddingError<B>> {
        // Exactness needs the full readout and the gathered rescore to share one kernel configuration: always for one
        // row, and for 2..=8 rows only through the shared-list microfloat GEMV (see `screened_head_supports_rows`).
        let screen = self.screened.as_ref().filter(|_| self.screened_head_supports_rows(batch_dim));
        let Some(screen) = screen else {
            return self.encode_readout(
                input_buffer,
                batch_dim,
                self.vocab_size,
                None::<&B::ScratchBuffer>,
                true,
                command_buffer,
            );
        };
        assert!(batch_dim > 0, "invalid embedding readout dimensions");
        let command_buffer = &mut *command_buffer.debug_group("embedding readout (screened)");
        let convert = |error| match error {
            ScreenedHeadError::Backend(error) => EmbeddingError::BackendError(error),
            ScreenedHeadError::Matmul(error) => EmbeddingError::Matmul(error),
            ScreenedHeadError::Ineligible(reason) => {
                unreachable!("ineligible heads never build a screen: {reason}")
            },
        };
        let survivors = screen.encode_survivors(input_buffer, batch_dim, command_buffer).map_err(convert)?;
        // Positional gather in stored row order: survivors land at their own position, pruned rows stay unwritten.
        let mut packed = self.project_rows(
            input_buffer,
            batch_dim,
            self.vocab_size,
            Some(&survivors),
            self.shared_gather_exact(),
            command_buffer,
        )?;
        screen.encode_fill(&mut packed, &survivors, batch_dim, command_buffer);
        match &self.tying {
            EmbeddingTying::Tied {
                table,
                ..
            } => match table.row_positions.as_ref() {
                Some(positions) => positions
                    .gather_logits(&packed, batch_dim, self.vocab_size, self.data_type, command_buffer)
                    .map_err(EmbeddingError::BackendError),
                None => Ok(packed),
            },
            EmbeddingTying::Untied {
                ..
            } => Ok(packed),
        }
    }

    pub fn encode_lookup(
        &self,
        token_ids: impl BufferRef<Backend = B>,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, EmbeddingError<B>> {
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, self.model_dim], self.data_type)
            .map_err(EmbeddingError::BackendError)?;

        let table = match &self.tying {
            EmbeddingTying::Tied {
                table,
                ..
            } => table,
            EmbeddingTying::Untied {
                input_table,
                ..
            } => input_table,
        };
        table
            .encode_lookup(token_ids, &mut output, batch_dim, self.input_scale, command_buffer)
            .map_err(EmbeddingError::BackendError)?;

        Ok(output)
    }

    pub fn encode_readout(
        &self,
        input_buffer: impl BufferRef<Backend = B>,
        batch_dim: u32,
        output_dim: u32,
        gather_indices: Option<impl BufferRef<Backend = B>>,
        apply_logit_transform: bool,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, EmbeddingError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("embedding readout");

        assert!(
            batch_dim > 0 && output_dim > 0 && (gather_indices.is_some() || output_dim <= self.vocab_size),
            "invalid embedding readout dimensions"
        );
        let tied_positions = match &self.tying {
            EmbeddingTying::Tied {
                table,
                ..
            } => table.row_positions.as_ref(),
            EmbeddingTying::Untied {
                ..
            } => None,
        };
        let mut output_buffer = match (tied_positions, gather_indices) {
            (Some(positions), Some(ids)) => {
                let rows = positions
                    .map_ids(ids, batch_dim * output_dim, command_buffer)
                    .map_err(EmbeddingError::BackendError)?;
                self.project_rows(input_buffer, batch_dim, output_dim, Some(&rows), false, command_buffer)?
            },
            (Some(positions), None) => {
                let packed = self.project_rows(
                    input_buffer,
                    batch_dim,
                    self.vocab_size,
                    None::<&B::ScratchBuffer>,
                    false,
                    command_buffer,
                )?;
                positions
                    .gather_logits(&packed, batch_dim, output_dim, self.data_type, command_buffer)
                    .map_err(EmbeddingError::BackendError)?
            },
            (None, rows) => self.project_rows(input_buffer, batch_dim, output_dim, rows, false, command_buffer)?,
        };
        if apply_logit_transform && let Some(logit_transform) = &self.logit_transform {
            let length = batch_dim * output_dim;
            logit_transform.kernel.encode(
                &mut output_buffer,
                length,
                logit_transform.scale,
                logit_transform.soft_cap.unwrap_or(0.0),
                command_buffer,
            );
        }

        Ok(output_buffer)
    }

    fn project_rows(
        &self,
        input_buffer: impl BufferRef<Backend = B>,
        batch_dim: u32,
        output_dim: u32,
        gather_indices: Option<impl BufferRef<Backend = B>>,
        shared_gather: bool,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, EmbeddingError<B>> {
        match &self.tying {
            EmbeddingTying::Untied {
                output,
                ..
            } => {
                let rows = match gather_indices {
                    Some(indices) if shared_gather => OutputRows::GatherShared {
                        indices,
                        count: output_dim,
                    },
                    Some(indices) => OutputRows::Gather {
                        indices,
                        count: output_dim,
                    },
                    None => OutputRows::Prefix(output_dim),
                };
                Ok(output.encode_input(MatmulA::full_precision(input_buffer), batch_dim, rows, command_buffer)?)
            },
            EmbeddingTying::Tied {
                matrix,
                readout,
                ..
            } => {
                let mut output = command_buffer
                    .allocate_scratch_for_shape(&[batch_dim, output_dim], self.data_type)
                    .map_err(EmbeddingError::BackendError)?;
                let arguments = MatmulArguments {
                    a: MatmulA::FullPrecision {
                        values: input_buffer,
                        offset: 0,
                    },
                    b: matrix.matmul_b(),
                    b_leading_dimension: None,
                    b_transpose: true,
                    output: MatmulOutput::new(&mut output, MatmulDOps::none()),
                    gather: gather_indices.map(|indices| MatmulGather {
                        indices,
                        first_row: 0,
                        row_count: self.vocab_size,
                        shared: false,
                    }),
                    m: batch_dim,
                    n: output_dim,
                    k: self.model_dim,
                };
                readout.lock().encode(arguments, command_buffer).map_err(EmbeddingError::Matmul)?;
                Ok(output)
            },
        }
    }
}

#[cfg(test)]
#[path = "../../unit/encodable_block/embedding_vocabulary_test.rs"]
mod tests;
