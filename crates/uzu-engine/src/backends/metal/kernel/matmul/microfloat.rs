use std::collections::{HashMap, hash_map::Entry};

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::{
                gemm::GemmDTransform, hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE, microfloat::MicrofloatFormat,
            },
            kernel::matmul::{MatmulA, MatmulArguments, MatmulB, MatmulOutput},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                GatedResidualDownInjectMxfp8MetalKernel, GatedResidualUpMixMxfp8MetalKernel, MicrofloatGemmMetalKernel,
                MicrofloatGemvMetalKernel, MicrofloatGemvTinyNMetalKernel, Stack2Mxfp82Bf16MetalKernel,
                Stack5Bf16MetalKernel, matmul::MatmulMetalError,
            },
        },
    },
    data_type::DataType,
};

const MICROFLOAT_GEMV_MAX_BATCH: u32 = 8;
const METAL_BUFFER_ALIGNMENT_BYTES: usize = 16;

fn validate_microfloat_host_layout(
    format: MicrofloatFormat,
    in_vec_size: u32,
    offsets: impl Iterator<Item = usize>,
) -> Result<(), MatmulMetalError> {
    let required_multiple = match format {
        MicrofloatFormat::Nvfp4 => 16,
        MicrofloatFormat::Mxfp4 | MicrofloatFormat::Mxfp8 => 32,
    };
    if !in_vec_size.is_multiple_of(required_multiple) {
        return Err(MatmulMetalError::InvalidHostLayout {
            path: "Microfloat",
            reason: "in_vec_size is not divisible by the format group alignment",
        });
    }
    if offsets.into_iter().any(|offset| !offset.is_multiple_of(METAL_BUFFER_ALIGNMENT_BYTES)) {
        return Err(MatmulMetalError::InvalidHostLayout {
            path: "Microfloat",
            reason: "buffer offset is not 16-byte aligned",
        });
    }
    Ok(())
}

fn fused_batch_bucket(batch_size: u32) -> Option<(usize, u32)> {
    match batch_size {
        1 => Some((0, 1)),
        2..=4 => Some((1, 4)),
        5..=8 => Some((2, 8)),
        _ => None,
    }
}

/// Metal 4 microfloat dense matmul dispatcher (`MicrofloatGemv` for small M / gather, `MicrofloatGemm` for large M).
pub struct MicrofloatKernel {
    weights_data_type: DataType,
    input_data_type: DataType,
    output_data_type: DataType,
    gemv_pipelines: HashMap<(MicrofloatFormat, u32, u32, GemmDTransform, bool, bool, bool), MicrofloatGemvMetalKernel>,
    tiny_n_pipelines: HashMap<(MicrofloatFormat, GemmDTransform, bool), MicrofloatGemvTinyNMetalKernel>,
    gemm_pipelines: HashMap<(MicrofloatFormat, GemmDTransform), MicrofloatGemmMetalKernel>,
    gated_residual_down_inject: [Option<GatedResidualDownInjectMxfp8MetalKernel>; 3],
    gated_residual_up_mix: [Option<GatedResidualUpMixMxfp8MetalKernel>; 3],
    stack_2mxfp8_2bf16: [Option<Stack2Mxfp82Bf16MetalKernel>; 3],
    stack_5bf16: [Option<Stack5Bf16MetalKernel>; 3],
}

impl MicrofloatKernel {
    pub fn new(
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Self {
        Self {
            weights_data_type,
            input_data_type,
            output_data_type,
            gemv_pipelines: HashMap::new(),
            tiny_n_pipelines: HashMap::new(),
            gemm_pipelines: HashMap::new(),
            gated_residual_down_inject: [None, None, None],
            gated_residual_up_mix: [None, None, None],
            stack_2mxfp8_2bf16: [None, None, None],
            stack_5bf16: [None, None, None],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_gated_residual_down_inject_mxfp8(
        &mut self,
        normalized: &<Metal as Backend>::ScratchBuffer,
        down_codes: &<Metal as Backend>::GlobalGpuBuffer,
        down_scales: &<Metal as Backend>::GlobalGpuBuffer,
        inj_codes: &<Metal as Backend>::GlobalGpuBuffer,
        inj_scales: &<Metal as Backend>::GlobalGpuBuffer,
        out_low_rank: &mut <Metal as Backend>::ScratchBuffer,
        out_injection: &mut <Metal as Backend>::ScratchBuffer,
        in_vec_size: u32,
        low_rank_dim: u32,
        stream_count: u32,
        batch_size: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<bool, MatmulMetalError> {
        let Some((bucket_idx, max_batch)) = fused_batch_bucket(batch_size) else {
            return Ok(false);
        };
        if self.input_data_type != DataType::BF16
            || self.output_data_type != DataType::BF16
            || !in_vec_size.is_multiple_of(64)
        {
            return Ok(false);
        }
        let kernel = match &self.gated_residual_down_inject[bucket_idx] {
            Some(k) => k,
            None => self.gated_residual_down_inject[bucket_idx]
                .insert(GatedResidualDownInjectMxfp8MetalKernel::new(command_buffer.context(), max_batch)?),
        };
        kernel.encode(
            normalized,
            down_codes,
            down_scales,
            inj_codes,
            inj_scales,
            out_low_rank,
            out_injection,
            in_vec_size,
            low_rank_dim,
            stream_count,
            batch_size,
            command_buffer,
        );
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_gated_residual_up_mix_mxfp8(
        &mut self,
        normalized: &<Metal as Backend>::ScratchBuffer,
        act_low_rank: &<Metal as Backend>::ScratchBuffer,
        up_codes: &<Metal as Backend>::GlobalGpuBuffer,
        up_scales: &<Metal as Backend>::GlobalGpuBuffer,
        output: &mut <Metal as Backend>::ScratchBuffer,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        batch_size: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<bool, MatmulMetalError> {
        let Some((bucket_idx, max_batch)) = fused_batch_bucket(batch_size) else {
            return Ok(false);
        };
        if self.input_data_type != DataType::BF16
            || self.output_data_type != DataType::BF16
            || !low_rank_dim.is_multiple_of(32)
            || low_rank_dim > 1024
            || stream_count > 8
        {
            return Ok(false);
        }
        let kernel = match &self.gated_residual_up_mix[bucket_idx] {
            Some(k) => k,
            None => self.gated_residual_up_mix[bucket_idx]
                .insert(GatedResidualUpMixMxfp8MetalKernel::new(command_buffer.context(), max_batch)?),
        };
        kernel.encode(
            normalized,
            act_low_rank,
            up_codes,
            up_scales,
            output,
            model_dim,
            stream_count,
            low_rank_dim,
            batch_size,
            command_buffer,
        );
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_stack_2mxfp8_2bf16(
        &mut self,
        input: &<Metal as Backend>::ScratchBuffer,
        codes0: &<Metal as Backend>::GlobalGpuBuffer,
        scales0: &<Metal as Backend>::GlobalGpuBuffer,
        codes1: &<Metal as Backend>::GlobalGpuBuffer,
        scales1: &<Metal as Backend>::GlobalGpuBuffer,
        weights2: &<Metal as Backend>::GlobalGpuBuffer,
        weights3: &<Metal as Backend>::GlobalGpuBuffer,
        output: &mut <Metal as Backend>::ScratchBuffer,
        in_vec_size: u32,
        end0: u32,
        end1: u32,
        end2: u32,
        end3: u32,
        batch_size: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<bool, MatmulMetalError> {
        let Some((bucket_idx, max_batch)) = fused_batch_bucket(batch_size) else {
            return Ok(false);
        };
        if self.input_data_type != DataType::BF16
            || self.output_data_type != DataType::BF16
            || !in_vec_size.is_multiple_of(32)
        {
            return Ok(false);
        }
        let kernel = match &self.stack_2mxfp8_2bf16[bucket_idx] {
            Some(k) => k,
            None => self.stack_2mxfp8_2bf16[bucket_idx]
                .insert(Stack2Mxfp82Bf16MetalKernel::new(command_buffer.context(), max_batch)?),
        };
        kernel.encode(
            input,
            codes0,
            scales0,
            codes1,
            scales1,
            weights2,
            weights3,
            output,
            in_vec_size,
            end0,
            end1,
            end2,
            end3,
            batch_size,
            command_buffer,
        );
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_stack_5bf16(
        &mut self,
        input: &<Metal as Backend>::ScratchBuffer,
        w0: &<Metal as Backend>::GlobalGpuBuffer,
        w1: &<Metal as Backend>::GlobalGpuBuffer,
        w2: &<Metal as Backend>::GlobalGpuBuffer,
        w3: &<Metal as Backend>::GlobalGpuBuffer,
        w4: &<Metal as Backend>::GlobalGpuBuffer,
        output: &mut <Metal as Backend>::ScratchBuffer,
        in_vec_size: u32,
        end0: u32,
        end1: u32,
        end2: u32,
        end3: u32,
        end4: u32,
        batch_size: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<bool, MatmulMetalError> {
        let Some((bucket_idx, max_batch)) = fused_batch_bucket(batch_size) else {
            return Ok(false);
        };
        if self.input_data_type != DataType::BF16
            || self.output_data_type != DataType::BF16
            || !in_vec_size.is_multiple_of(16)
        {
            return Ok(false);
        }
        let kernel = match &self.stack_5bf16[bucket_idx] {
            Some(k) => k,
            None => {
                self.stack_5bf16[bucket_idx].insert(Stack5Bf16MetalKernel::new(command_buffer.context(), max_batch)?)
            },
        };
        kernel.encode(
            input,
            w0,
            w1,
            w2,
            w3,
            w4,
            output,
            in_vec_size,
            end0,
            end1,
            end2,
            end3,
            end4,
            batch_size,
            command_buffer,
        );
        Ok(true)
    }

    fn get_or_create_gemv(
        &mut self,
        context: &MetalContext,
        format: MicrofloatFormat,
        input_row_tile: u32,
        rows_per_sg: u32,
        output_transform: GemmDTransform,
        gathered: bool,
        gather_shared: bool,
        use_half_dot: bool,
    ) -> Result<&MicrofloatGemvMetalKernel, MetalError> {
        match self.gemv_pipelines.entry((
            format,
            input_row_tile,
            rows_per_sg,
            output_transform,
            gathered,
            gather_shared,
            use_half_dot,
        )) {
            Entry::Occupied(entry) => Ok(entry.into_mut()),
            Entry::Vacant(entry) => {
                let kernel = MicrofloatGemvMetalKernel::new(
                    context,
                    self.input_data_type,
                    self.weights_data_type,
                    self.output_data_type,
                    format,
                    input_row_tile,
                    rows_per_sg,
                    output_transform,
                    gathered,
                    gather_shared,
                    use_half_dot,
                )?;
                Ok(entry.insert(kernel))
            },
        }
    }

    fn get_or_create_tiny_n(
        &mut self,
        context: &MetalContext,
        format: MicrofloatFormat,
        output_transform: GemmDTransform,
        use_half_dot: bool,
    ) -> Result<&MicrofloatGemvTinyNMetalKernel, MetalError> {
        match self.tiny_n_pipelines.entry((format, output_transform, use_half_dot)) {
            Entry::Occupied(entry) => Ok(entry.into_mut()),
            Entry::Vacant(entry) => {
                let kernel = MicrofloatGemvTinyNMetalKernel::new(context, format, output_transform, use_half_dot)?;
                Ok(entry.insert(kernel))
            },
        }
    }

    fn get_or_create_gemm(
        &mut self,
        context: &MetalContext,
        format: MicrofloatFormat,
        output_transform: GemmDTransform,
    ) -> Result<&MicrofloatGemmMetalKernel, MetalError> {
        match self.gemm_pipelines.entry((format, output_transform)) {
            Entry::Occupied(entry) => Ok(entry.into_mut()),
            Entry::Vacant(entry) => {
                let kernel = MicrofloatGemmMetalKernel::new(
                    context,
                    self.input_data_type,
                    self.weights_data_type,
                    self.output_data_type,
                    format,
                    output_transform,
                )?;
                Ok(entry.insert(kernel))
            },
        }
    }

    pub fn encode(
        &mut self,
        arguments: MatmulArguments<
            '_,
            Metal,
            impl BufferRef<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
            impl BufferMut<Backend = Metal>,
            impl BufferRef<Backend = Metal>,
        >,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MatmulMetalError> {
        let MatmulArguments {
            a,
            b,
            b_leading_dimension,
            b_transpose,
            output,
            gather,
            m,
            n,
            k,
        } = arguments;

        let MatmulB::Microfloat(microfloat) = b else {
            return Err(MatmulMetalError::UnsupportedLayout {
                path: "Microfloat",
            });
        };
        let MatmulA::FullPrecision {
            values: a_values,
            offset: a_offset,
        } = a
        else {
            return Err(MatmulMetalError::IncompatibleA {
                path: "Microfloat",
                reason: "microfloat matmul requires full-precision activations",
            });
        };
        if !b_transpose || b_leading_dimension.is_some() {
            return Err(MatmulMetalError::UnsupportedLayout {
                path: "Microfloat",
            });
        }
        let valid_format = match microfloat.format {
            MicrofloatFormat::Nvfp4 => microfloat.group_size == 16 && microfloat.global_scale.is_some(),
            MicrofloatFormat::Mxfp4 | MicrofloatFormat::Mxfp8 => {
                microfloat.group_size == 32 && microfloat.global_scale.is_none()
            },
        };
        if !valid_format {
            return Err(MatmulMetalError::UnsupportedLayout {
                path: "Microfloat",
            });
        }

        let output_row_stride = output.checked_row_stride(n)?;
        let MatmulOutput {
            values: mut d,
            ops,
            ..
        } = output;
        let output_transform = ops.mask();
        if ops.rht_factors.is_some() && !n.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE) {
            return Err(MatmulMetalError::UnsupportedLayout {
                path: "Microfloat output RHT",
            });
        }

        let a_sub = a_values.subrange(a_offset..);
        let mut offsets = [0usize; 4];
        offsets[0] = a_sub.parts().1.start;
        offsets[1] = microfloat.codes.parts().1.start;
        offsets[2] = microfloat.scales.parts().1.start;
        let offset_count = if let Some(global_scale) = microfloat.global_scale {
            offsets[3] = global_scale.parts().1.start;
            4
        } else {
            3
        };
        validate_microfloat_host_layout(microfloat.format, k, offsets[..offset_count].iter().copied())?;
        let context = command_buffer.context();

        let gather_shared = gather.as_ref().is_some_and(|gather| gather.shared);
        if gather_shared && m > MICROFLOAT_GEMV_MAX_BATCH {
            // Shared lists exist to reproduce the non-gathered GEMV tiling; the GEMM has a different reduction.
            return Err(MatmulMetalError::UnsupportedGather {
                m,
                n,
            });
        }
        if m <= MICROFLOAT_GEMV_MAX_BATCH || gather.is_some() {
            let gathered = gather.is_some();
            // Shared mode picks the tile exactly as the non-gathered path does for this `m`, so every computed logit
            // goes through the same accumulation loop as the full readout. Per-row lists always use one input row.
            let input_row_tile = if gathered && !gather_shared {
                1
            } else if m > 4 && !output_transform.contains(GemmDTransform::RHT) {
                8
            } else {
                m.max(1).min(4)
            };
            let bf16_io = self.input_data_type == DataType::BF16 && self.output_data_type == DataType::BF16;
            let use_half_dot = bf16_io && input_row_tile == 1 && matches!(microfloat.format, MicrofloatFormat::Nvfp4);
            if bf16_io
                && m == 1
                && !gathered
                && !output_transform.contains(GemmDTransform::RHT)
                && n <= 16
                && microfloat.format != MicrofloatFormat::Mxfp4
            {
                let pipeline = self.get_or_create_tiny_n(context, microfloat.format, output_transform, use_half_dot)?;
                pipeline.encode(
                    microfloat.codes,
                    microfloat.scales,
                    microfloat.global_scale,
                    a_sub,
                    d.reborrow(),
                    ops.bias,
                    k,
                    n,
                    ops.ab_scale,
                    ops.soft_cap,
                    command_buffer,
                );
            } else {
                // Shared mode mirrors the non-gathered choice, which sees only this part's rows (`row_count`).
                let rule_n = if gather_shared {
                    gather.map_or(n, |g| g.row_count)
                } else {
                    n
                };
                let rows_per_sg = if bf16_io
                    && (!gathered || gather_shared)
                    && !output_transform.contains(GemmDTransform::RHT)
                    && rule_n <= 8192
                {
                    1
                } else {
                    4
                };
                let pipeline = self.get_or_create_gemv(
                    context,
                    microfloat.format,
                    input_row_tile,
                    rows_per_sg,
                    output_transform,
                    gathered,
                    gather_shared,
                    use_half_dot,
                )?;
                pipeline.encode(
                    microfloat.codes,
                    microfloat.scales,
                    microfloat.global_scale,
                    a_sub,
                    d.reborrow(),
                    ops.bias,
                    ops.rht_factors,
                    gather.map(|g| g.indices),
                    k,
                    n,
                    output_row_stride,
                    m,
                    ops.ab_scale,
                    ops.soft_cap,
                    gather.map(|g| g.first_row),
                    gather.map(|g| g.row_count),
                    command_buffer,
                );
            }
        } else {
            let pipeline = self.get_or_create_gemm(context, microfloat.format, output_transform)?;
            pipeline.encode(
                microfloat.codes,
                microfloat.scales,
                microfloat.global_scale,
                a_sub,
                d.reborrow(),
                ops.bias,
                ops.rht_factors,
                m,
                n,
                k,
                output_row_stride,
                ops.ab_scale,
                ops.soft_cap,
                command_buffer,
            );
        }

        Ok(())
    }
}

#[cfg(test)]
mod host_layout_tests {
    use super::validate_microfloat_host_layout;
    use crate::backends::common::gpu_types::microfloat::MicrofloatFormat;

    #[uzu_engine_macros::uzu_test]
    fn microfloat_host_layout_rejects_invalid_size_and_offsets() {
        assert!(validate_microfloat_host_layout(MicrofloatFormat::Nvfp4, 15, [0].into_iter()).is_err());
        assert!(validate_microfloat_host_layout(MicrofloatFormat::Mxfp8, 31, [0].into_iter()).is_err());
        assert!(validate_microfloat_host_layout(MicrofloatFormat::Nvfp4, 16, [1].into_iter()).is_err());
        assert!(validate_microfloat_host_layout(MicrofloatFormat::Mxfp8, 32, [16].into_iter()).is_ok());
    }
}
