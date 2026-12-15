pub mod icb;
mod mega;
mod staged;

use parking_lot::Mutex;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, CommandBufferEncoding,
            gpu_types::{
                hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE,
                moe::{MoeExpertFormat, MoeRoutingMode, MoeWeights},
            },
            kernel::moe::{MoeExpertActivation, MoeKernel},
        },
        metal::{
            Metal,
            buffer::MetalBufferExt,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                MoeSharedDownAddMxfp8MetalKernel, MoeSharedUpGateActMxfp8MetalKernel,
                moe::{mega::MoeMega, staged::MoeStaged},
            },
        },
    },
    data_type::DataType,
};

const MEGA_MAX_BATCH: u32 = 32;
const METAL_BUFFER_ALIGNMENT_BYTES: usize = 16;

fn validate_mxfp8_host_layout(
    model_dim: u32,
    offsets: impl Iterator<Item = usize>,
) -> Result<(), MetalError> {
    if !model_dim.is_multiple_of(32) {
        return Err(MetalError::InvalidArgument("MXFP8 MoE model_dim is not divisible by 32".to_owned()));
    }
    if offsets.into_iter().any(|offset| !offset.is_multiple_of(METAL_BUFFER_ALIGNMENT_BYTES)) {
        return Err(MetalError::InvalidArgument("MXFP8 MoE buffer offset is not 16-byte aligned".to_owned()));
    }
    Ok(())
}

fn fused_shared_batch_bucket(batch_dim: u32) -> Option<(usize, u32)> {
    match batch_dim {
        1 => Some((0, 1)),
        2..=4 => Some((1, 4)),
        5..=8 => Some((2, 8)),
        _ => None,
    }
}

struct FusedSharedMxfp8Pair {
    up_gate_act: MoeSharedUpGateActMxfp8MetalKernel,
    down_add: MoeSharedDownAddMxfp8MetalKernel,
}

pub struct MetalMoeKernel {
    shape: MoeShape,
    mega: Option<MoeMega>,
    staged: MoeStaged,
    fused_shared_mxfp8: [[Mutex<Option<FusedSharedMxfp8Pair>>; 3]; 2],
}

type GlobalGpuBuffer = <Metal as Backend>::GlobalGpuBuffer;
type ScratchBuffer = <Metal as Backend>::ScratchBuffer;

struct MoeIntermediates<ExpertIds> {
    expert_ids: ExpertIds,
    expert_scores: ScratchBuffer,
    hidden_output: ScratchBuffer,
}

struct MoeShape {
    model_dim: u32,
    hidden_dim: u32,
    num_shared_experts: u32,
    num_routed_total_experts: u32,
    num_routed_active_experts: u32,
    has_shared_gate: bool,
    has_router_bias: bool,
    routing_mode: MoeRoutingMode,
    weight_scale: f32,
    activation: MoeExpertActivation,
    expert_format: MoeExpertFormat,
}

impl MoeShape {
    fn routing_shape(
        &self,
        batch: u32,
    ) -> [u32; 2] {
        assert!(batch <= 4096);
        [batch, self.num_active_experts()]
    }

    fn num_active_experts(&self) -> u32 {
        self.num_shared_experts + self.num_routed_active_experts
    }
}

impl MoeKernel for MetalMoeKernel {
    type Backend = Metal;

    fn new(
        context: &MetalContext,
        model_dim: u32,
        hidden_dim: u32,
        num_shared_experts: u32,
        num_routed_total_experts: u32,
        num_routed_active_experts: u32,
        has_shared_gate: bool,
        has_router_bias: bool,
        routing_mode: MoeRoutingMode,
        weight_scale: f32,
        activation: MoeExpertActivation,
        expert_format: MoeExpertFormat,
    ) -> Result<Self, MetalError> {
        assert!(model_dim > 256);
        assert!(num_routed_total_experts > 0);
        assert!(num_shared_experts + num_routed_total_experts > 1);
        assert!(model_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE));
        assert!(hidden_dim.is_multiple_of(HADAMARD_TRANSFORM_BLOCK_SIZE));
        assert!(num_shared_experts + num_routed_active_experts <= 256);
        assert!(!has_shared_gate || num_shared_experts > 0);
        // Trellis experts decode 64-column groups behind power-of-two Kronecker rotations H_(K/32) x H_32 (<= 2048).
        let trellis = expert_format == MoeExpertFormat::MiraiS;
        assert!(
            !trellis
                || (model_dim.is_power_of_two()
                    && hidden_dim.is_power_of_two()
                    && (64..=2048).contains(&model_dim)
                    && (64..=1024).contains(&hidden_dim))
        );
        let shape = MoeShape {
            model_dim,
            hidden_dim,
            num_shared_experts,
            num_routed_total_experts,
            num_routed_active_experts,
            has_shared_gate,
            has_router_bias,
            routing_mode,
            weight_scale,
            activation,
            expert_format,
        };
        let mega = context.supports_dynamic_caching.then(MoeMega::default);
        let staged = MoeStaged::new(context, &shape, mega.is_none())?;
        Ok(Self {
            shape,
            mega,
            staged,
            fused_shared_mxfp8: [
                [Mutex::new(None), Mutex::new(None), Mutex::new(None)],
                [Mutex::new(None), Mutex::new(None), Mutex::new(None)],
            ],
        })
    }

    async fn prepare_weights(
        &self,
        router: &mut GlobalGpuBuffer,
        routed_up: &mut GlobalGpuBuffer,
        routed_down: &mut GlobalGpuBuffer,
        shared_up: Option<&mut GlobalGpuBuffer>,
        shared_down: Option<&mut GlobalGpuBuffer>,
        context: &MetalContext,
    ) -> Result<(), MetalError> {
        MoeMega::prepare_weights(&self.shape, router, routed_up, routed_down, shared_up, shared_down, context).await
    }

    fn encode(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let mut expert_ids =
            command_buffer.allocate_scratch_for_shape(&self.shape.routing_shape(batch_dim), DataType::U32)?;
        self.encode_inner(input, weights, output, batch_dim, &mut expert_ids, command_buffer)
    }

    fn encode_add_gated_shared(
        &self,
        routed_output: &mut ScratchBuffer,
        shared_output: &ScratchBuffer,
        gate_logits: Option<&ScratchBuffer>,
        batch_dim: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        self.staged.encode_add_gated_shared(routed_output, shared_output, gate_logits, batch_dim, command_buffer);
        Ok(())
    }

    fn try_encode_fused_shared_mxfp8(
        &self,
        input: &ScratchBuffer,
        up_codes: &GlobalGpuBuffer,
        up_scales: &GlobalGpuBuffer,
        gate_codes: &GlobalGpuBuffer,
        gate_scales: &GlobalGpuBuffer,
        down_codes: &GlobalGpuBuffer,
        down_scales: &GlobalGpuBuffer,
        shared_gate_weights: Option<&GlobalGpuBuffer>,
        routed_output: &mut ScratchBuffer,
        model_dim: u32,
        hidden_dim: u32,
        batch_dim: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<bool, MetalError> {
        let Some((bucket_idx, max_batch)) = fused_shared_batch_bucket(batch_dim) else {
            return Ok(false);
        };
        let offsets = [
            input.downcast().1,
            up_codes.downcast().1,
            up_scales.downcast().1,
            gate_codes.downcast().1,
            gate_scales.downcast().1,
            down_codes.downcast().1,
            down_scales.downcast().1,
            routed_output.downcast().1,
        ];
        validate_mxfp8_host_layout(model_dim, offsets.iter().copied())?;
        if !model_dim.is_multiple_of(32) || !hidden_dim.is_multiple_of(32) || (max_batch == 1 && hidden_dim > 2048) {
            return Ok(false);
        }

        let has_shared_gate = shared_gate_weights.is_some();
        let mut hidden = command_buffer.allocate_scratch_for_shape(&[batch_dim, hidden_dim], DataType::BF16)?;
        let mut gate_scale = if has_shared_gate {
            Some(command_buffer.allocate_scratch_for_shape(&[batch_dim], DataType::F32)?)
        } else {
            None
        };
        let mut guard = self.fused_shared_mxfp8[usize::from(has_shared_gate)][bucket_idx].lock();
        if guard.is_none() {
            let ctx = command_buffer.context();
            *guard = Some(FusedSharedMxfp8Pair {
                up_gate_act: MoeSharedUpGateActMxfp8MetalKernel::new(ctx, max_batch, has_shared_gate)?,
                down_add: MoeSharedDownAddMxfp8MetalKernel::new(ctx, max_batch, has_shared_gate)?,
            });
        }
        let pair = guard.as_ref().expect("initialized fused shared MXFP8 kernels");
        pair.up_gate_act.encode(
            input,
            up_codes,
            up_scales,
            gate_codes,
            gate_scales,
            shared_gate_weights,
            &mut hidden,
            gate_scale.as_mut(),
            model_dim,
            hidden_dim,
            batch_dim,
            command_buffer,
        );
        pair.down_add.encode(
            &hidden,
            down_codes,
            down_scales,
            gate_scale.as_ref(),
            routed_output,
            model_dim,
            hidden_dim,
            batch_dim,
            command_buffer,
        );
        Ok(true)
    }
}

#[cfg(test)]
mod host_layout_tests {
    use super::validate_mxfp8_host_layout;

    #[uzu_engine_macros::uzu_test]
    fn mxfp8_moe_host_layout_rejects_invalid_size_and_offsets() {
        assert!(validate_mxfp8_host_layout(31, [0].into_iter()).is_err());
        assert!(validate_mxfp8_host_layout(32, [15].into_iter()).is_err());
        assert!(validate_mxfp8_host_layout(32, [16].into_iter()).is_ok());
    }
}

impl MetalMoeKernel {
    pub(crate) fn encode_inner(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        expert_ids: impl BufferMut<Backend = Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routing_shape @ [_, num_active_experts] = self.shape.routing_shape(batch_dim);
        assert!(expert_ids.size() >= batch_dim as usize * num_active_experts as usize * size_of::<u32>());
        let intermediates = MoeIntermediates {
            expert_ids,
            expert_scores: command_buffer.allocate_scratch_for_shape(&routing_shape, DataType::F32)?,
            hidden_output: command_buffer
                .allocate_scratch_for_shape(&[batch_dim, num_active_experts, self.shape.hidden_dim], DataType::BF16)?,
        };

        if let Some(mega) = &self.mega
            && batch_dim <= MEGA_MAX_BATCH
        {
            mega.encode(&self.shape, input, weights, output, batch_dim, intermediates, command_buffer)
        } else {
            self.staged.encode(&self.shape, input, weights, output, batch_dim, intermediates, command_buffer)
        }
    }

    #[cfg(test)]
    pub(crate) fn encode_staged_for_bench(
        &self,
        input: &ScratchBuffer,
        weights: MoeWeights<'_, Metal>,
        output: &mut ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let routing_shape @ [_, num_active_experts] = self.shape.routing_shape(batch_dim);
        let mut expert_ids = command_buffer.allocate_scratch_for_shape(&routing_shape, DataType::U32)?;
        let intermediates = MoeIntermediates {
            expert_ids: &mut expert_ids,
            expert_scores: command_buffer.allocate_scratch_for_shape(&routing_shape, DataType::F32)?,
            hidden_output: command_buffer
                .allocate_scratch_for_shape(&[batch_dim, num_active_experts, self.shape.hidden_dim], DataType::BF16)?,
        };
        self.staged.encode(&self.shape, input, weights, output, batch_dim, intermediates, command_buffer)
    }
}
