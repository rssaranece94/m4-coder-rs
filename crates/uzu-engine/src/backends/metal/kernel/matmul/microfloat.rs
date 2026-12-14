use std::collections::{HashMap, hash_map::Entry};

use crate::{
    backends::{
        common::{
            BufferMut, BufferRef, CommandBufferEncoding,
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
                MicrofloatGemmMetalKernel, MicrofloatGemvMetalKernel,
                matmul::MatmulMetalError,
            },
        },
    },
    data_type::DataType,
};

const MICROFLOAT_GEMV_MAX_BATCH: u32 = 8;

/// Metal 4 microfloat dense matmul dispatcher (`MicrofloatGemv` for small M / gather, `MicrofloatGemm` for large M).
pub struct MicrofloatKernel {
    weights_data_type: DataType,
    input_data_type: DataType,
    output_data_type: DataType,
    gemv_pipelines: HashMap<(MicrofloatFormat, u32, GemmDTransform, bool), MicrofloatGemvMetalKernel>,
    gemm_pipelines: HashMap<(MicrofloatFormat, GemmDTransform), MicrofloatGemmMetalKernel>,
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
            gemm_pipelines: HashMap::new(),
        }
    }

    fn get_or_create_gemv(
        &mut self,
        context: &MetalContext,
        format: MicrofloatFormat,
        input_row_tile: u32,
        output_transform: GemmDTransform,
        gathered: bool,
    ) -> Result<&MicrofloatGemvMetalKernel, MetalError> {
        match self.gemv_pipelines.entry((format, input_row_tile, output_transform, gathered)) {
            Entry::Occupied(entry) => Ok(entry.into_mut()),
            Entry::Vacant(entry) => {
                let kernel = MicrofloatGemvMetalKernel::new(
                    context,
                    self.input_data_type,
                    self.weights_data_type,
                    self.output_data_type,
                    format,
                    input_row_tile,
                    output_transform,
                    gathered,
                )?;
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
        let context = command_buffer.context();

        if m <= MICROFLOAT_GEMV_MAX_BATCH || gather.is_some() {
            let gathered = gather.is_some();
            let input_row_tile = if gathered {
                1
            } else {
                m.max(1).min(4)
            };
            let pipeline = self.get_or_create_gemv(
                context,
                microfloat.format,
                input_row_tile,
                output_transform,
                gathered,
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
