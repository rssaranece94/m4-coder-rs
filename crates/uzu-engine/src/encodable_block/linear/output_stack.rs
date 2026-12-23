use std::ops::Range;

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBuffer, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels,
        gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
        kernel::{
            ActivationTransform, GatherVocabularyLogitsKernel, MapTokenIdsKernel,
            matmul::{ActivationFormat, MatmulA, MatmulGather},
        },
    },
    config::weight_matrix::{
        AnyWeightMatrixSpec,
        hybrid_spec::{AnyIncoherenceProcessorSpec, HybridSpec, IncoherenceProcessingMode},
    },
    data_type::DataType,
    encodable_block::linear::{
        InputAccess, InputPreparationMode, InputRhtParameters, Linear, LinearBlockError, LinearEncodeError,
        LinearInput, LinearInputPreparation, LinearMatmul, Mxfp8LinearPart, OutputBasis,
        input_preparation::{InputPreparation, ScalarPreparation, TrellisPreparation},
    },
    safetensors::{ParameterLoaderError, ParameterTree},
};

struct Part<B: Backend> {
    matrix: LinearMatmul<B>,
    rows: Range<u32>,
    preparation: InputPreparation<B>,
    rotation: Option<usize>,
}

pub enum OutputRows<I> {
    Prefix(u32),
    Gather {
        indices: I,
        count: u32,
    },
    /// Like `Gather`, but `indices` is ONE list `[count]` shared by every batch row. Each part runs the same kernel
    /// configuration the `Prefix` readout of the same batch size uses (bitwise-equal logits); requires microfloat parts
    /// (or a single batch row) and no row positions.
    GatherShared {
        indices: I,
        count: u32,
    },
}

pub struct OutputStack<B: Backend> {
    parts: Box<[Part<B>]>,
    row_positions: Option<RowPositions<B>>,
    data_type: DataType,
    output_dim: u32,
    output_rotation: Option<(ActivationTransform<B>, B::GlobalGpuBuffer)>,
}

impl<B: Backend> OutputStack<B> {
    pub async fn load(
        input_dim: u32,
        output_dim: u32,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
        spec: AnyWeightMatrixSpec,
        tree: &ParameterTree<'_, B>,
        bias_tree: Option<&ParameterTree<'_, B>>,
        mode: InputPreparationMode,
        input_access: InputAccess,
        output_basis: OutputBasis,
        context: &B::Context,
    ) -> Result<(Self, Option<LinearInputPreparation<B>>), LinearBlockError<B>> {
        let keep_rotated = matches!(output_basis, OutputBasis::Rotated);
        if keep_rotated
            && !matches!(&spec,
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(hadamard)), ..
            }) if hadamard.processing_mode == IncoherenceProcessingMode::InputOutput)
        {
            return Err(LinearBlockError::UnsupportedConfiguration("expected input-output Hadamard transform".into()));
        }
        let mut loaded_rotations = Vec::new();
        let mut loaded_kronecker = Vec::new();
        let mut shared_rotation = None;
        let mut kronecker = None;
        let mut output_factors = None;
        let mut quantized_tree = None;
        let spec = match spec {
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::KroneckerSpec(processor)),
                ..
            }) if processor.processing_mode == IncoherenceProcessingMode::Input => {
                kronecker = Some(
                    TrellisPreparation::load(
                        input_dim,
                        weights_data_type,
                        input_data_type,
                        output_data_type,
                        bias_tree.is_some(),
                        &quantization_spec,
                        tree,
                        &mut loaded_kronecker,
                        context,
                    )
                    .await?,
                );
                quantized_tree = Some(tree.subtree("quantized"));
                *quantization_spec
            },
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(hadamard)),
                ..
            }) if matches!(
                hadamard.processing_mode,
                IncoherenceProcessingMode::Input | IncoherenceProcessingMode::InputOutput
            ) =>
            {
                let size = hadamard.block_size;
                if hadamard.processing_mode == IncoherenceProcessingMode::InputOutput {
                    if size != HADAMARD_TRANSFORM_BLOCK_SIZE {
                        return Err(LinearBlockError::UnsupportedConfiguration(format!(
                            "Hadamard block size {size} for input dimension {input_dim}"
                        )));
                    }
                    if keep_rotated {
                        tree.ignore("incoherence_signs.output_signs", &[output_dim], DataType::I32)?;
                    } else {
                        output_factors = Some(
                            tree.read_buffer("incoherence_signs.output_signs", &[output_dim], DataType::I32).await?,
                        );
                    }
                }
                shared_rotation =
                    Some(InputRhtParameters::load(input_dim, size, tree, &mut loaded_rotations, context).await?);
                quantized_tree = Some(tree.subtree("quantized"));
                *quantization_spec
            },
            spec => spec,
        };
        let tree = quantized_tree.as_ref().unwrap_or(tree);
        let row_positions = if matches!(&spec, AnyWeightMatrixSpec::OutputStackSpec(stack) if stack.has_row_positions) {
            let rows = RowPositions::<B>::read(tree, output_dim).await?;
            Some(RowPositions::new(&rows, output_data_type, context)?)
        } else {
            None
        };
        let (specs, stacked) = match spec {
            AnyWeightMatrixSpec::OutputStackSpec(stack) => (stack.into_parts(output_dim)?, true),
            spec => (vec![(0..output_dim, spec)], false),
        };
        if stacked && bias_tree.is_some() {
            return Err(LinearBlockError::UnsupportedConfiguration("stacked linear biases".into()));
        }
        let output_rotation = if stacked {
            output_factors
                .take()
                .map(|signs| {
                    ActivationTransform::output_rht(
                        context,
                        output_data_type,
                        None,
                        HADAMARD_TRANSFORM_BLOCK_SIZE,
                        true,
                    )
                    .map(|kernel| (kernel, signs))
                })
                .transpose()
                .map_err(LinearBlockError::Backend)?
        } else {
            None
        };
        let mode = if stacked {
            InputPreparationMode::InLinear
        } else {
            mode
        };
        let mut input_preparation = None;
        let mut parts = Vec::with_capacity(specs.len());
        for (index, (rows, spec)) in specs.into_iter().enumerate() {
            let part_tree = stacked.then(|| tree.subtree(&format!("parts.{index}")));
            let tree = part_tree.as_ref().unwrap_or(tree);
            let (spec, hadamard_size, part_kronecker) = match spec {
                AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                    quantization_spec,
                    incoherence_spec: Some(AnyIncoherenceProcessorSpec::HadamardSpec(hadamard)),
                    ..
                }) if hadamard.processing_mode == IncoherenceProcessingMode::Input => {
                    (*quantization_spec, Some(hadamard.block_size), None)
                },
                AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                    quantization_spec,
                    incoherence_spec: Some(AnyIncoherenceProcessorSpec::KroneckerSpec(processor)),
                    ..
                }) if processor.processing_mode == IncoherenceProcessingMode::Input => {
                    if shared_rotation.is_some() {
                        return Err(LinearBlockError::UnsupportedConfiguration(
                            "part Kronecker rotation cannot be combined with shared rotation".into(),
                        ));
                    }
                    let preparation = TrellisPreparation::load(
                        input_dim,
                        weights_data_type,
                        input_data_type,
                        output_data_type,
                        bias_tree.is_some(),
                        &quantization_spec,
                        tree,
                        &mut loaded_kronecker,
                        context,
                    )
                    .await?;
                    (*quantization_spec, None, Some(preparation))
                },
                spec => (spec, None, None),
            };
            let has_quantized_tree = hadamard_size.is_some() || part_kronecker.is_some();
            let kronecker = part_kronecker.or_else(|| kronecker.clone());
            if matches!(spec, AnyWeightMatrixSpec::QtipGaussianSpec(_)) && kronecker.is_none() {
                return Err(LinearBlockError::UnsupportedConfiguration(
                    "Trellis weights require Kronecker input preparation".into(),
                ));
            }
            let rotation = if let Some(size) = hadamard_size {
                if shared_rotation.is_some() {
                    return Err(LinearBlockError::UnsupportedConfiguration(
                        "part input Hadamard cannot be combined with shared rotation".into(),
                    ));
                }
                Some(InputRhtParameters::load(input_dim, size, tree, &mut loaded_rotations, context).await?)
            } else {
                shared_rotation
            };
            let rht = rotation.map(|index| &loaded_rotations[index].0);
            let quantized_tree = has_quantized_tree.then(|| tree.subtree("quantized"));
            let tree = quantized_tree.as_ref().unwrap_or(tree);
            let mut matrix = LinearMatmul::load(
                input_dim,
                rows.end - rows.start,
                weights_data_type,
                input_data_type,
                output_data_type,
                spec,
                output_factors.take(),
                tree,
                bias_tree,
                context,
            )
            .await?;
            let format = matrix.prepare_activation(context).map_err(LinearBlockError::Backend)?;
            let use_external = rht.is_some()
                && matches!(mode,
                    InputPreparationMode::AllowExternal { allow_quantized_activations }
                        if allow_quantized_activations || format == ActivationFormat::Bf16);
            if use_external || matches!(mode, InputPreparationMode::InLinearWithMetadata) {
                input_preparation = rht.map(|rht| LinearInputPreparation {
                    rht: InputRhtParameters {
                        hadamard_size: rht.hadamard_size,
                        signs: rht.signs.clone(),
                    },
                    activation_format: format,
                });
            }
            let (rht, format) = if use_external {
                (None, ActivationFormat::Bf16)
            } else {
                (rht, format)
            };
            let preparation = if let Some(trellis) = kronecker {
                InputPreparation::Trellis(trellis)
            } else {
                ScalarPreparation::new(
                    input_dim,
                    input_data_type,
                    rht,
                    format,
                    !stacked && matches!(input_access, InputAccess::MayOverwrite),
                    context,
                )
                .map(InputPreparation::Scalar)
                .map_err(LinearBlockError::Backend)?
            };
            parts.push(Part {
                matrix,
                rows,
                preparation,
                rotation,
            });
        }
        Ok((
            Self {
                parts: parts.into_boxed_slice(),
                row_positions,
                data_type: output_data_type,
                output_dim,
                output_rotation,
            },
            input_preparation,
        ))
    }
}

impl<B: Backend> OutputStack<B> {
    /// Whether `OutputRows::GatherShared` is bitwise-exact against the `Prefix` readout for 2..=8 batch rows: every part
    /// is a plain microfloat matrix read as is (no input preparation, row positions or output rotation).
    pub fn supports_shared_gather(&self) -> bool {
        self.row_positions.is_none()
            && self.output_rotation.is_none()
            && self.parts.iter().all(|part| part.preparation.is_identity() && part.matrix.is_plain_microfloat())
    }

    pub fn encode_input(
        &self,
        input: MatmulA<impl BufferRef<Backend = B>>,
        batch_dim: u32,
        rows: OutputRows<impl BufferRef<Backend = B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        if self.output_rotation.is_some() && !matches!(rows, OutputRows::Prefix(count) if count == self.output_dim) {
            return Err(LinearEncodeError::UnsupportedInput("output rotation requires full, ordered output"));
        }
        let command_buffer = &mut *command_buffer.debug_group("linear projection");
        let mut output = match (&self.row_positions, rows) {
            (Some(positions), OutputRows::Prefix(count)) => {
                let packed = self.project(
                    input,
                    batch_dim,
                    OutputRows::<&B::ScratchBuffer>::Prefix(self.output_dim),
                    command_buffer,
                )?;
                positions
                    .gather_logits(&packed, batch_dim, count, self.data_type, command_buffer)
                    .map_err(LinearEncodeError::Backend)?
            },
            (
                Some(positions),
                OutputRows::Gather {
                    indices,
                    count,
                },
            ) => {
                let ids = positions
                    .map_ids(indices, batch_dim * count, command_buffer)
                    .map_err(LinearEncodeError::Backend)?;
                self.project(
                    input,
                    batch_dim,
                    OutputRows::Gather {
                        indices: &ids,
                        count,
                    },
                    command_buffer,
                )?
            },
            (
                Some(_),
                OutputRows::GatherShared {
                    ..
                },
            ) => {
                return Err(LinearEncodeError::UnsupportedInput("shared gather lists do not support row positions"));
            },
            (None, rows) => self.project(input, batch_dim, rows, command_buffer)?,
        };
        self.rotate_output(&mut output, batch_dim, command_buffer);
        Ok(output)
    }

    fn project(
        &self,
        input: MatmulA<impl BufferRef<Backend = B>>,
        batch_dim: u32,
        rows: OutputRows<impl BufferRef<Backend = B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        let output_dim = match rows {
            OutputRows::Prefix(count)
            | OutputRows::Gather {
                count,
                ..
            }
            | OutputRows::GatherShared {
                count,
                ..
            } => count,
        };
        let mut output = command_buffer
            .allocate_scratch_for_shape(&[batch_dim, output_dim], self.data_type)
            .map_err(LinearEncodeError::Backend)?;
        let mut prepared: Vec<(&InputPreparation<B>, Option<usize>, ActivationFormat, LinearInput<B>)> = Vec::new();
        for part in &self.parts {
            let (column, column_count, gather) = match rows {
                OutputRows::Gather {
                    indices,
                    ..
                } => (
                    0,
                    output_dim,
                    Some(MatmulGather {
                        indices,
                        first_row: part.rows.start,
                        row_count: part.rows.end - part.rows.start,
                        shared: false,
                    }),
                ),
                OutputRows::GatherShared {
                    indices,
                    ..
                } => (
                    0,
                    output_dim,
                    Some(MatmulGather {
                        indices,
                        first_row: part.rows.start,
                        row_count: part.rows.end - part.rows.start,
                        shared: true,
                    }),
                ),
                OutputRows::Prefix(_) if part.rows.start < output_dim => {
                    (part.rows.start, part.rows.end.min(output_dim) - part.rows.start, None)
                },
                OutputRows::Prefix(_) => break,
            };
            let format = part.preparation.select_format(ActivationFormat::Trellis, || {
                if gather.is_none() && !part.preparation.is_identity() && matches!(input, MatmulA::FullPrecision { .. })
                {
                    part.matrix.select_activation_format(batch_dim, Some(column_count), command_buffer.context())
                } else {
                    ActivationFormat::Bf16
                }
            });
            let index = if let MatmulA::FullPrecision {
                values,
                offset,
            } = input
            {
                if let Some(index) = prepared.iter().position(|(preparation, rotation, f, _)| {
                    preparation.shares_input(&part.preparation) && *rotation == part.rotation && *f == format
                }) {
                    Some(index)
                } else if let Some(values) = part
                    .preparation
                    .prepare(values.subrange(offset..), batch_dim, format, command_buffer)
                    .map_err(LinearEncodeError::Backend)?
                {
                    prepared.push((&part.preparation, part.rotation, format, values));
                    Some(prepared.len() - 1)
                } else {
                    None
                }
            } else if part.preparation.requires_full_precision() {
                return Err(LinearEncodeError::UnsupportedInput(
                    "stacked input rotations require full-precision input",
                ));
            } else {
                None
            };
            if let Some(index) = index {
                part.matrix.encode_columns(
                    prepared[index].3.as_ref(),
                    batch_dim,
                    &mut output,
                    column,
                    column_count,
                    output_dim,
                    gather,
                    command_buffer,
                )?;
            } else {
                part.matrix.encode_columns(
                    input,
                    batch_dim,
                    &mut output,
                    column,
                    column_count,
                    output_dim,
                    gather,
                    command_buffer,
                )?;
            }
        }
        Ok(output)
    }

    fn rotate_output(
        &self,
        output: &mut B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        if let Some((transform, signs)) = &self.output_rotation {
            transform.encode_fp_in_place(output, Some(signs), None, batch_dim, self.output_dim, command_buffer);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_encode_gated_residual_down_inject_mxfp8(
        &self,
        normalized: &B::ScratchBuffer,
        injection: &Self,
        out_low_rank: &mut B::ScratchBuffer,
        out_injection: &mut B::ScratchBuffer,
        in_vec_size: u32,
        low_rank_dim: u32,
        stream_count: u32,
        batch_size: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, LinearEncodeError<B>> {
        let Some(down_part) = self.mxfp8_single_part() else {
            return Ok(false);
        };
        let Some(inj_part) = injection.mxfp8_single_part() else {
            return Ok(false);
        };
        if down_part.input_dim != in_vec_size
            || down_part.output_dim != low_rank_dim
            || inj_part.input_dim != in_vec_size
            || inj_part.output_dim != stream_count
        {
            return Ok(false);
        }
        self.parts[0].matrix.try_encode_gated_residual_down_inject_mxfp8(
            normalized,
            down_part.codes,
            down_part.scales,
            inj_part.codes,
            inj_part.scales,
            out_low_rank,
            out_injection,
            in_vec_size,
            low_rank_dim,
            stream_count,
            batch_size,
            command_buffer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_encode_gated_residual_up_mix_mxfp8(
        &self,
        normalized: &B::ScratchBuffer,
        act_low_rank: &B::ScratchBuffer,
        up: &dyn Linear<B>,
        output: &mut B::ScratchBuffer,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        batch_size: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, LinearEncodeError<B>> {
        if self.parts.is_empty() {
            return Ok(false);
        }
        let Some(up_part) = up.mxfp8_single_part() else {
            return Ok(false);
        };
        if up_part.input_dim != low_rank_dim || up_part.output_dim != stream_count * model_dim {
            return Ok(false);
        }
        self.parts[0].matrix.try_encode_gated_residual_up_mix_mxfp8(
            normalized,
            act_low_rank,
            up_part.codes,
            up_part.scales,
            output,
            model_dim,
            stream_count,
            low_rank_dim,
            batch_size,
            command_buffer,
        )
    }

    fn try_encode_multi_part_prefix(
        &self,
        input: &B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Option<B::ScratchBuffer>, LinearEncodeError<B>> {
        if self.data_type != DataType::BF16 || self.row_positions.is_some() || self.output_rotation.is_some() {
            return Ok(None);
        }
        for p in &*self.parts {
            if !p.preparation.is_identity() || p.rotation.is_some() {
                return Ok(None);
            }
        }
        match &*self.parts {
            [p0, p1, p2, p3] => {
                if p0.rows.start != 0
                    || p0.rows.end != p1.rows.start
                    || p1.rows.end != p2.rows.start
                    || p2.rows.end != p3.rows.start
                    || p3.rows.end != self.output_dim
                {
                    return Ok(None);
                }
                let (Some(m0), Some(m1), Some((w2, in2, _)), Some((w3, in3, _))) = (
                    p0.matrix.mxfp8_part(),
                    p1.matrix.mxfp8_part(),
                    p2.matrix.bf16_weights(),
                    p3.matrix.bf16_weights(),
                ) else {
                    return Ok(None);
                };
                let k = m0.input_dim;
                if m1.input_dim != k || in2 != k || in3 != k || !k.is_multiple_of(32) {
                    return Ok(None);
                }
                let mut output = command_buffer
                    .allocate_scratch_for_shape(&[batch_dim, self.output_dim], self.data_type)
                    .map_err(LinearEncodeError::Backend)?;
                if p0.matrix.try_encode_stack_2mxfp8_2bf16(
                    input,
                    m0.codes,
                    m0.scales,
                    m1.codes,
                    m1.scales,
                    w2,
                    w3,
                    &mut output,
                    k,
                    p0.rows.end,
                    p1.rows.end,
                    p2.rows.end,
                    p3.rows.end,
                    batch_dim,
                    command_buffer,
                )? {
                    return Ok(Some(output));
                }
                Ok(None)
            },
            [p0, p1, p2, p3, p4] => {
                if p0.rows.start != 0
                    || p0.rows.end != p1.rows.start
                    || p1.rows.end != p2.rows.start
                    || p2.rows.end != p3.rows.start
                    || p3.rows.end != p4.rows.start
                    || p4.rows.end != self.output_dim
                {
                    return Ok(None);
                }
                let (
                    Some((w0, in0, _)),
                    Some((w1, in1, _)),
                    Some((w2, in2, _)),
                    Some((w3, in3, _)),
                    Some((w4, in4, _)),
                ) = (
                    p0.matrix.bf16_weights(),
                    p1.matrix.bf16_weights(),
                    p2.matrix.bf16_weights(),
                    p3.matrix.bf16_weights(),
                    p4.matrix.bf16_weights(),
                )
                else {
                    return Ok(None);
                };
                if in1 != in0 || in2 != in0 || in3 != in0 || in4 != in0 || !in0.is_multiple_of(16) {
                    return Ok(None);
                }
                let mut output = command_buffer
                    .allocate_scratch_for_shape(&[batch_dim, self.output_dim], self.data_type)
                    .map_err(LinearEncodeError::Backend)?;
                if p0.matrix.try_encode_stack_5bf16(
                    input,
                    w0,
                    w1,
                    w2,
                    w3,
                    w4,
                    &mut output,
                    in0,
                    p0.rows.end,
                    p1.rows.end,
                    p2.rows.end,
                    p3.rows.end,
                    p4.rows.end,
                    batch_dim,
                    command_buffer,
                )? {
                    return Ok(Some(output));
                }
                Ok(None)
            },
            _ => Ok(None),
        }
    }
}

impl<B: Backend> Linear<B> for OutputStack<B> {
    fn encode_input(
        &self,
        input: LinearInput<B>,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, LinearEncodeError<B>> {
        if let [part] = &*self.parts
            && self.row_positions.is_none()
            && part.preparation.supports_owned_input()
        {
            let command_buffer = &mut *command_buffer.debug_group("linear projection");
            let input = match input {
                MatmulA::FullPrecision {
                    values,
                    offset,
                } if !part.preparation.is_identity() => {
                    let format = part.preparation.select_format(ActivationFormat::Trellis, || {
                        part.matrix.select_activation_format(batch_dim, None, command_buffer.context())
                    });
                    part.preparation
                        .prepare_owned(values, offset, batch_dim, format, command_buffer)
                        .map_err(LinearEncodeError::Backend)?
                },
                input => input,
            };
            let mut output = part.matrix.encode_input(input, batch_dim, command_buffer)?;
            self.rotate_output(&mut output, batch_dim, command_buffer);
            Ok(output)
        } else {
            if (1..=8).contains(&batch_dim)
                && let MatmulA::FullPrecision {
                    values,
                    offset: 0,
                } = &input
                && let Some(output) = self.try_encode_multi_part_prefix(values, batch_dim, command_buffer)?
            {
                return Ok(output);
            }
            OutputStack::encode_input(
                self,
                input.as_ref(),
                batch_dim,
                OutputRows::<&B::ScratchBuffer>::Prefix(self.output_dim),
                command_buffer,
            )
        }
    }

    fn select_activation_format(
        &self,
        batch_dim: u32,
        output_dim: Option<u32>,
        context: &B::Context,
    ) -> ActivationFormat {
        match &*self.parts {
            [part] => part.preparation.select_format(ActivationFormat::Bf16, || {
                part.matrix.select_activation_format(batch_dim, output_dim, context)
            }),
            _ => ActivationFormat::Bf16,
        }
    }

    fn mxfp8_single_part(&self) -> Option<Mxfp8LinearPart<'_, B>> {
        if self.row_positions.is_some() || self.output_rotation.is_some() {
            return None;
        }
        let [part] = &*self.parts else {
            return None;
        };
        if !part.preparation.is_identity() || part.rotation.is_some() {
            return None;
        }
        part.matrix.mxfp8_part()
    }

    fn mxfp8_two_parts(&self) -> Option<[Mxfp8LinearPart<'_, B>; 2]> {
        if self.row_positions.is_some() || self.output_rotation.is_some() {
            return None;
        }
        let [part0, part1] = &*self.parts else {
            return None;
        };
        if !part0.preparation.is_identity()
            || !part1.preparation.is_identity()
            || part0.rotation.is_some()
            || part1.rotation.is_some()
        {
            return None;
        }
        Some([part0.matrix.mxfp8_part()?, part1.matrix.mxfp8_part()?])
    }

    fn bf16_dense_weights(&self) -> Option<(&B::GlobalGpuBuffer, u32, u32)> {
        if self.row_positions.is_some() || self.output_rotation.is_some() {
            return None;
        }
        let [part] = &*self.parts else {
            return None;
        };
        if !part.preparation.is_identity() || part.rotation.is_some() {
            return None;
        }
        part.matrix.bf16_weights()
    }
}

#[derive(derive_more::Debug, thiserror::Error)]
pub enum RowPositionsError<B: Backend> {
    #[error("row_positions must be a permutation of the stack rows")]
    InvalidPermutation,
    #[error(transparent)]
    Parameter(#[from] ParameterLoaderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
}

pub struct RowPositions<B: Backend> {
    pub row_positions: B::GlobalGpuBuffer,
    pub size: u32,
    map: <B::Kernels as Kernels>::MapTokenIdsKernel,
    gather: <B::Kernels as Kernels>::GatherVocabularyLogitsKernel,
}

impl<B: Backend> RowPositions<B> {
    pub async fn read(
        tree: &ParameterTree<'_, B>,
        size: u32,
    ) -> Result<Box<[u32]>, RowPositionsError<B>> {
        let rows = tree.read_slice::<u32>("row_positions", &[size]).await?;
        let mut seen = vec![false; rows.len()];
        for &row in &rows {
            let Some(used) = seen.get_mut(row as usize) else {
                return Err(RowPositionsError::InvalidPermutation);
            };
            if std::mem::replace(used, true) {
                return Err(RowPositionsError::InvalidPermutation);
            }
        }
        Ok(rows)
    }

    pub fn new(
        rows: &[u32],
        data_type: DataType,
        context: &B::Context,
    ) -> Result<Self, RowPositionsError<B>> {
        let mut positions = context.create_buffer_cpu_gpu(size_of_val(rows)).map_err(RowPositionsError::Backend)?;
        positions.copyin(rows);
        Ok(Self {
            row_positions: positions.handoff().map_err(RowPositionsError::Backend)?,
            size: rows.len() as u32,
            map: <B::Kernels as Kernels>::MapTokenIdsKernel::new(context).map_err(RowPositionsError::Backend)?,
            gather: <B::Kernels as Kernels>::GatherVocabularyLogitsKernel::new(context, data_type)
                .map_err(RowPositionsError::Backend)?,
        })
    }

    pub fn map_ids(
        &self,
        ids: impl BufferRef<Backend = B>,
        count: u32,
        cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        assert!(ids.size() >= count as usize * size_of::<u32>());
        let mut mapped = cb.allocate_scratch_for_shape(&[count], DataType::U32)?;
        self.map.encode(ids, &self.row_positions, &mut mapped, count, self.size, cb);
        Ok(mapped)
    }

    pub fn gather_logits(
        &self,
        packed: &B::ScratchBuffer,
        batch: u32,
        columns: u32,
        data_type: DataType,
        cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut logits = cb.allocate_scratch_for_shape(&[batch, columns], data_type)?;
        self.gather.encode(packed, &self.row_positions, &mut logits, self.size, columns, batch, cb);
        Ok(logits)
    }
}
