#![allow(dead_code)]

use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use metal::{
    MTL4CommandAllocator, MTL4CommandAllocatorExt, MTL4CommandBuffer, MTL4CommandEncoder,
    MTL4CommandQueue, MTL4CommandQueueDescriptor, MTL4CommandQueueExt, MTL4CommitFeedbackExt,
    MTL4CommitFeedbackHandler, MTL4CommitOptions, MTL4ComputeCommandEncoderExt, MTLAllocation,
    MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice, MTLDeviceExt, MTLEvent,
    MTLEventExt, MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor,
    MTLIndirectCommandBufferExt, MTLIndirectCommandType, MTLIndirectComputeCommand, MTLLibraryExt,
    MTLPipelineOption, MTLResidencySet, MTLResidencySetDescriptor, MTLResidencySetExt,
    MTLResourceOptions, MTLSize,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use parking_lot::Mutex;

use crate::backends::{
    common::{Backend, Context, CpuBuffer},
    metal::{Metal, buffer::MetalBufferExt, context::MetalContext, error::MetalError},
};

/// Descriptor for a grouped MoE expert work chunk.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LptChunkTask {
    pub expert_idx: u32,
    pub pair_start: u32,
    pub count: u32,
    pub reserved: u32,
}

/// Telemetry from a 4-queue Metal ICB MoE dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Icb4QueueDispatchStats {
    pub total_chunks: usize,
    pub per_queue_chunks: [usize; 4],
    pub per_queue_tokens: [u32; 4],
    pub elapsed_ns: u64,
}

/// Sorts MoE chunks by descending token count (Longest Processing Time first),
/// breaking ties by ascending expert index for deterministic cache locality.
pub fn lpt_sort_chunks(chunks: &mut [LptChunkTask]) {
    chunks.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.expert_idx.cmp(&b.expert_idx)));
}

/// Partitions LPT-sorted MoE chunks across 4 concurrent GPU queues using greedy makespan balancing.
pub fn lpt_partition_4_queues(chunks: &[LptChunkTask]) -> [Vec<LptChunkTask>; 4] {
    let mut sorted = chunks.to_vec();
    lpt_sort_chunks(&mut sorted);

    let mut bins: [Vec<LptChunkTask>; 4] = std::array::from_fn(|_| Vec::new());
    let mut loads = [0u64; 4];

    for chunk in sorted {
        let mut min_q = 0usize;
        for q in 1..4 {
            if loads[q] < loads[min_q] {
                min_q = q;
            }
        }
        loads[min_q] += chunk.count.max(1) as u64;
        bins[min_q].push(chunk);
    }

    bins
}

const ICB_EXPERT_KERNEL_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct LptChunkTask {
    uint expert_idx;
    uint pair_start;
    uint count;
    uint hidden_dim;
};

struct ChunkDims {
    uint model_dim;
    uint hidden_dim;
};

// Computes SwiGLU(x * W_gate_up) * W_down into `output` for a single LPT chunk
// dispatched indirectly via `MTLIndirectCommandBuffer`.
kernel void moe_icb_chunk_ffn(
    device const float* input       [[buffer(0)]],
    device const float* w_gate      [[buffer(1)]],
    device const float* w_up        [[buffer(2)]],
    device const float* w_down      [[buffer(3)]],
    device const LptChunkTask& task [[buffer(4)]],
    constant const ChunkDims& dims  [[buffer(5)]],
    device atomic_float* output     [[buffer(6)]],
    uint tid                        [[thread_position_in_grid]]
) {
    uint m_idx = tid % dims.model_dim;
    uint t_rel = tid / dims.model_dim;
    if (t_rel >= task.count) {
        return;
    }

    uint token = task.pair_start + t_rel;
    device const float* x_row = input + size_t(token) * dims.model_dim;
    size_t expert_gu_base = size_t(task.expert_idx) * dims.hidden_dim * dims.model_dim;
    size_t expert_down_base = size_t(task.expert_idx) * dims.model_dim * dims.hidden_dim;

    float acc = 0.0f;
    for (uint h = 0; h < dims.hidden_dim; ++h) {
        device const float* wg = w_gate + expert_gu_base + size_t(h) * dims.model_dim;
        device const float* wu = w_up + expert_gu_base + size_t(h) * dims.model_dim;
        float gate_sum = 0.0f;
        float up_sum = 0.0f;
        for (uint k = 0; k < dims.model_dim; ++k) {
            float xv = x_row[k];
            gate_sum += xv * wg[k];
            up_sum += xv * wu[k];
        }
        float silu = gate_sum / (1.0f + exp(-gate_sum));
        acc += (silu * up_sum) * w_down[expert_down_base + size_t(m_idx) * dims.hidden_dim + h];
    }
    atomic_fetch_add_explicit(
        output + size_t(token) * dims.model_dim + m_idx,
        acc,
        memory_order_relaxed
    );
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct ChunkDimsGpu {
    model_dim: u32,
    hidden_dim: u32,
}

/// 4-queue Metal Indirect Command Buffer (`MTLIndirectCommandBuffer`) dispatcher for LPT-sorted MoE chunks.
pub struct MoeIcb4QueueDispatcher {
    context: Arc<MetalContext>,
    queues: [Retained<ProtocolObject<dyn MTL4CommandQueue>>; 4],
    allocators: [Mutex<Retained<ProtocolObject<dyn MTL4CommandAllocator>>>; 4],
    residency_set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    sync_events: [Retained<ProtocolObject<dyn MTLEvent>>; 4],
    event_counter: AtomicU64,
    icb: Mutex<Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    max_commands: usize,
}

impl MoeIcb4QueueDispatcher {
    /// Creates a 4-queue Metal 4 ICB dispatcher with `max_commands` indirect slots.
    pub fn new(
        context: Arc<MetalContext>,
        max_commands: usize,
    ) -> Result<Self, MetalError> {
        let max_commands = max_commands.max(16);

        let residency_desc = MTLResidencySetDescriptor::new();
        residency_desc.set_initial_capacity(1024);
        let residency_set = context
            .device
            .new_residency_set_with_descriptor(&residency_desc)
            .map_err(|e| MetalError::CannotCreateResidencySet(e.to_string()))?;

        let mut queue_vec = Vec::with_capacity(4);
        for q in 0..4 {
            let desc = MTL4CommandQueueDescriptor::new();
            desc.set_label(Some(&format!("moe icb queue {q}")));
            let queue = context
                .device
                .new_mtl4_command_queue_with_descriptor(&desc)
                .map_err(|_| MetalError::CannotCreateCommandQueue)?;
            queue.add_residency_set(&residency_set);
            queue.add_residency_set(&context.residency_set);
            queue_vec.push(queue);
        }
        let queues: [Retained<ProtocolObject<dyn MTL4CommandQueue>>; 4] =
            queue_vec.try_into().ok().expect("exact 4 queues");

        let mut alloc_vec = Vec::with_capacity(4);
        for _ in 0..4 {
            let alloc = context
                .device
                .new_command_allocator()
                .ok_or(MetalError::CannotCreateCommandBuffer)?;
            alloc_vec.push(Mutex::new(alloc));
        }
        let allocators: [Mutex<Retained<ProtocolObject<dyn MTL4CommandAllocator>>>; 4] =
            alloc_vec.try_into().ok().expect("exact 4 allocators");

        let mut event_vec = Vec::with_capacity(4);
        for q in 0..4 {
            let ev = context.device.new_event().ok_or(MetalError::CannotCreateEvent)?;
            ev.set_label(Some(&format!("moe icb done {q}")));
            event_vec.push(ev);
        }
        let sync_events: [Retained<ProtocolObject<dyn MTLEvent>>; 4] =
            event_vec.try_into().ok().expect("exact 4 events");

        let library = context
            .device
            .new_library_with_source(ICB_EXPERT_KERNEL_MSL, None)
            .map_err(|e| MetalError::CannotCreateLibrary(e.to_string()))?;
        let function = (&*library)
            .new_function("moe_icb_chunk_ffn")
            .ok_or_else(|| MetalError::CannotCreateFunction("moe_icb_chunk_ffn".to_owned()))?;

        let pso_desc = MTLComputePipelineDescriptor::new();
        pso_desc.set_compute_function(Some(&function));
        pso_desc.set_support_indirect_command_buffers(true);
        pso_desc.set_label(Some("moe_icb_chunk_ffn"));
        let (pipeline, _) = context
            .device
            .new_compute_pipeline_state_with_descriptor_options(&pso_desc, MTLPipelineOption::NONE)
            .map_err(|e| MetalError::CannotCreatePipelineState {
                function_name: "moe_icb_chunk_ffn".to_owned(),
                error: e.to_string(),
            })?;

        let icb_desc = MTLIndirectCommandBufferDescriptor::new();
        icb_desc.set_command_types(MTLIndirectCommandType::CONCURRENT_DISPATCH);
        icb_desc.set_inherit_pipeline_state(false);
        icb_desc.set_inherit_buffers(false);
        icb_desc.set_max_kernel_buffer_bind_count(8);
        let icb = context
            .device
            .new_indirect_command_buffer_with_descriptor(
                &icb_desc,
                max_commands,
                MTLResourceOptions::STORAGE_MODE_SHARED,
            )
            .ok_or(MetalError::CannotCreateCommandBuffer)?;

        let icb_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*icb);
        let pso_alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*pipeline);
        residency_set.add_allocation(icb_alloc);
        residency_set.add_allocation(pso_alloc);
        residency_set.commit();

        Ok(Self {
            context,
            queues,
            allocators,
            residency_set,
            sync_events,
            event_counter: AtomicU64::new(1),
            icb: Mutex::new(icb),
            pipeline,
            max_commands,
        })
    }

    /// Populates `MTLIndirectCommandBuffer` with LPT-balanced chunk commands and executes across all 4 Metal queues.
    pub fn dispatch_lpt_4_queues(
        &self,
        input: &<Metal as Backend>::GlobalGpuBuffer,
        w_gate: &<Metal as Backend>::GlobalGpuBuffer,
        w_up: &<Metal as Backend>::GlobalGpuBuffer,
        w_down: &<Metal as Backend>::GlobalGpuBuffer,
        output: &mut <Metal as Backend>::GlobalGpuBuffer,
        chunks: &[LptChunkTask],
        model_dim: u32,
        hidden_dim: u32,
    ) -> Result<Icb4QueueDispatchStats, MetalError> {
        let active_chunks: Vec<LptChunkTask> = chunks.iter().copied().filter(|c| c.count > 0).collect();
        if active_chunks.is_empty() {
            return Ok(Icb4QueueDispatchStats {
                total_chunks: 0,
                per_queue_chunks: [0; 4],
                per_queue_tokens: [0; 4],
                elapsed_ns: 0,
            });
        }
        assert!(
            active_chunks.len() <= self.max_commands,
            "chunk count {} exceeds ICB capacity {}",
            active_chunks.len(),
            self.max_commands
        );

        let bins = lpt_partition_4_queues(&active_chunks);
        let flat_tasks: Vec<LptChunkTask> = bins.iter().flat_map(|b| b.iter().copied()).collect();
        let total_chunks = flat_tasks.len();

        let task_buf = self
            .context
            .create_buffer_gpu(total_chunks * std::mem::size_of::<LptChunkTask>())?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                flat_tasks.as_ptr(),
                task_buf.cpu_ptr().as_ptr().cast::<LptChunkTask>(),
                total_chunks,
            );
        }
        let dims_buf = self
            .context
            .create_buffer_gpu(std::mem::size_of::<ChunkDimsGpu>())?;
        let dims_val = ChunkDimsGpu {
            model_dim,
            hidden_dim,
        };
        unsafe {
            std::ptr::write(dims_buf.cpu_ptr().as_ptr().cast::<ChunkDimsGpu>(), dims_val);
        }

        let (in_mtl, in_off) = input.downcast();
        let (wg_mtl, wg_off) = w_gate.downcast();
        let (wu_mtl, wu_off) = w_up.downcast();
        let (wd_mtl, wd_off) = w_down.downcast();
        let (task_mtl, task_off) = task_buf.downcast();
        let (dims_mtl, dims_off) = dims_buf.downcast();
        let (out_mtl, out_off) = output.downcast();

        // Ensure dynamic argument buffers for this dispatch are resident on all 4 queues.
        for buf in [in_mtl, wg_mtl, wu_mtl, wd_mtl, task_mtl, dims_mtl, out_mtl] {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&**buf);
            self.residency_set.add_allocation(alloc);
        }
        self.residency_set.commit();

        let mut queue_ranges: [Range<usize>; 4] = std::array::from_fn(|_| 0..0);
        let mut per_queue_chunks = [0usize; 4];
        let mut per_queue_tokens = [0u32; 4];
        let mut cursor = 0usize;
        for q in 0..4 {
            let len = bins[q].len();
            queue_ranges[q] = cursor..cursor + len;
            per_queue_chunks[q] = len;
            per_queue_tokens[q] = bins[q].iter().map(|c| c.count).sum();
            cursor += len;
        }

        let start_time = Instant::now();
        let icb_guard = self.icb.lock();
        icb_guard.reset(0..total_chunks);
        let tpg_size = 64usize;
        for (idx, task) in flat_tasks.iter().enumerate() {
            let cmd = icb_guard.indirect_compute_command(idx);
            cmd.set_compute_pipeline_state(&self.pipeline);
            cmd.set_kernel_buffer(in_mtl, in_off, 0);
            cmd.set_kernel_buffer(wg_mtl, wg_off, 1);
            cmd.set_kernel_buffer(wu_mtl, wu_off, 2);
            cmd.set_kernel_buffer(wd_mtl, wd_off, 3);
            cmd.set_kernel_buffer(
                task_mtl,
                task_off + idx * std::mem::size_of::<LptChunkTask>(),
                4,
            );
            cmd.set_kernel_buffer(dims_mtl, dims_off, 5);
            cmd.set_kernel_buffer(out_mtl, out_off, 6);

            let total_threads = (task.count as usize) * (model_dim as usize);
            let num_tgs = total_threads.div_ceil(tpg_size).max(1);
            cmd.concurrent_dispatch_threadgroups(
                MTLSize::new(num_tgs, 1, 1),
                MTLSize::new(tpg_size, 1, 1),
            );
        }

        let mut receivers = Vec::with_capacity(4);
        let mut kept_cbs = Vec::with_capacity(4);
        let signal_val = self.event_counter.fetch_add(1, Ordering::Relaxed);
        for q in 0..4 {
            let range = queue_ranges[q].clone();
            if range.is_empty() {
                continue;
            }
            let alloc = self.allocators[q].lock();
            alloc.reset();
            let cb = self
                .context
                .device
                .new_mtl4_command_buffer()
                .ok_or(MetalError::CannotCreateCommandBuffer)?;
            cb.begin_command_buffer(&*alloc);
            let enc = cb.compute_command_encoder().ok_or(MetalError::CannotCreateCommandBuffer)?;
            enc.barrier_after_queue_stages_before_stages(
                metal::MTLStages::Dispatch | metal::MTLStages::ResourceState,
                metal::MTLStages::Dispatch,
                metal::MTL4VisibilityOptions::Device,
            );
            enc.execute_commands_in_buffer(&*icb_guard, range);
            enc.end_encoding();
            cb.end_command_buffer();

            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
            let options = MTL4CommitOptions::new();
            let handler = MTL4CommitFeedbackHandler::new(move |feedback| {
                let msg = feedback.error().map(|e| e.to_string()).map_or(Ok(()), Err);
                let _ = tx.send(msg);
            });
            options.add_feedback_handler(&handler);
            self.queues[q].commit_with_options(&[&cb], &options);
            self.queues[q].signal_event(&self.sync_events[q], signal_val);
            receivers.push(rx);
            kept_cbs.push(cb);
        }

        // Ensure main queue observes completion of all 4 worker queues and await all GPU work.
        for q in 0..4 {
            if per_queue_chunks[q] > 0 {
                self.context.command_queue.wait_for_event(&self.sync_events[q], signal_val);
            }
        }
        for rx in receivers {
            if let Ok(Err(err)) = rx.recv() {
                return Err(MetalError::CommandBufferExecution(err));
            }
        }
        drop(kept_cbs);
        drop(task_buf);
        drop(dims_buf);

        let elapsed_ns = start_time.elapsed().as_nanos() as u64;
        Ok(Icb4QueueDispatchStats {
            total_chunks,
            per_queue_chunks,
            per_queue_tokens,
            elapsed_ns,
        })
    }
}

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/moe_lpt_icb_test.rs"]
mod tests;
