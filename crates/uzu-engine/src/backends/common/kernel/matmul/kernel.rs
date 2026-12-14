use std::error::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, Kernels,
        kernel::{
            ActivationQuantization,
            matmul::{
                arguments::MatmulArguments,
                routing::{ActivationFormat, MatmulShape},
            },
        },
    },
    data_type::DataType,
};

pub trait MatmulKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<MatmulKernel = Self>>;
    type Error: Error + Send + 'static;
    type WeightsLayout: Copy + Default + PartialEq + Send + Sync;

    fn new(
        context: &<Self::Backend as Backend>::Context,
        weights_data_type: DataType,
        input_data_type: DataType,
        output_data_type: DataType,
    ) -> Result<Self, Self::Error>;

    fn encode(
        &mut self,
        arguments: MatmulArguments<
            '_,
            Self::Backend,
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
            impl BufferMut<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
        >,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), Self::Error>;

    fn select_activation_quantization(
        &self,
        _candidate: &MatmulShape,
        _context: &<Self::Backend as Backend>::Context,
    ) -> Option<ActivationQuantization> {
        None
    }

    fn activation_preparation(
        &self,
        _shape: &MatmulShape,
        _weights_layout: Self::WeightsLayout,
        _context: &<Self::Backend as Backend>::Context,
    ) -> ActivationFormat {
        ActivationFormat::Bf16
    }

    fn select_activation_format(
        &self,
        _bf16_shape: &MatmulShape,
        _weights_layout: Self::WeightsLayout,
        _prepared: ActivationFormat,
        _context: &<Self::Backend as Backend>::Context,
    ) -> ActivationFormat {
        ActivationFormat::Bf16
    }

    fn optimize_weights_layout(
        &self,
        a8_shape: &MatmulShape,
        _weights: &mut <Self::Backend as Backend>::GlobalGpuBuffer,
        _context: &<Self::Backend as Backend>::Context,
    ) -> Result<(Self::WeightsLayout, bool), <Self::Backend as Backend>::Error> {
        Ok((Self::WeightsLayout::default(), a8_shape.signed_codes))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_encode_gated_residual_down_inject_mxfp8(
        &mut self,
        _normalized: &<Self::Backend as Backend>::ScratchBuffer,
        _down_codes: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _down_scales: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _inj_codes: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _inj_scales: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _out_low_rank: &mut <Self::Backend as Backend>::ScratchBuffer,
        _out_injection: &mut <Self::Backend as Backend>::ScratchBuffer,
        _in_vec_size: u32,
        _low_rank_dim: u32,
        _stream_count: u32,
        _batch_size: u32,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_encode_gated_residual_up_mix_mxfp8(
        &mut self,
        _normalized: &<Self::Backend as Backend>::ScratchBuffer,
        _act_low_rank: &<Self::Backend as Backend>::ScratchBuffer,
        _up_codes: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _up_scales: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _output: &mut <Self::Backend as Backend>::ScratchBuffer,
        _model_dim: u32,
        _stream_count: u32,
        _low_rank_dim: u32,
        _batch_size: u32,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_encode_stack_2mxfp8_2bf16(
        &mut self,
        _input: &<Self::Backend as Backend>::ScratchBuffer,
        _codes0: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _scales0: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _codes1: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _scales1: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _weights2: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _weights3: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _output: &mut <Self::Backend as Backend>::ScratchBuffer,
        _in_vec_size: u32,
        _end0: u32,
        _end1: u32,
        _end2: u32,
        _end3: u32,
        _batch_size: u32,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_encode_stack_5bf16(
        &mut self,
        _input: &<Self::Backend as Backend>::ScratchBuffer,
        _w0: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _w1: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _w2: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _w3: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _w4: &<Self::Backend as Backend>::GlobalGpuBuffer,
        _output: &mut <Self::Backend as Backend>::ScratchBuffer,
        _in_vec_size: u32,
        _end0: u32,
        _end1: u32,
        _end2: u32,
        _end3: u32,
        _end4: u32,
        _batch_size: u32,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<bool, Self::Error> {
        Ok(false)
    }
}
