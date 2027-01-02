//! Phase 3B Metal wrappers for batched 1-token-per-sequence decode (`N = 2..=4`) over a shared
//! `KvPagePool` using explicit logical-to-physical `page_table` indirection and `BatchedSeqMeta`.
#![allow(dead_code)]

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::{
                kv_page_layout::BatchedSeqMeta,
                qkv_norm::QKVNormParams,
                rope::RoPEKind,
            },
            kernel::kv_page_layout::{KVQuantFormat, PagedAttentionConfig},
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            kernel::{
                PagedAttentionDecodeBatchedV2MetalKernel, PagedKVPrepareBatchedV2MetalKernel,
                PagedSplitKCombineV2MetalKernel,
            },
        },
    },
    data_type::DataType,
};

fn metal_kv_mode(format: KVQuantFormat) -> Result<u32, MetalError> {
    format.metal_kv_mode().ok_or_else(|| {
        MetalError::CannotCreateFunction(format!("KV format {format:?} is not supported by paged_kv.metal"))
    })
}

/// Pre-compiled batched decode attention kernels for `N = 2..=4` concurrent sequences.
pub struct PagedBatchedDecodeMetal {
    config: PagedAttentionConfig,
    prepare: PagedKVPrepareBatchedV2MetalKernel,
    decode_q1_direct: [PagedAttentionDecodeBatchedV2MetalKernel; 2],
    decode_q1_split: [PagedAttentionDecodeBatchedV2MetalKernel; 2],
    decode_q2_direct: [PagedAttentionDecodeBatchedV2MetalKernel; 2],
    decode_q2_split: [PagedAttentionDecodeBatchedV2MetalKernel; 2],
    combine: PagedSplitKCombineV2MetalKernel,
}

impl PagedBatchedDecodeMetal {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        context: &MetalContext,
        config: PagedAttentionConfig,
        rope_kind: RoPEKind,
        has_query_norm_scales: bool,
        has_key_norm_scales: bool,
        has_value_norm_scales: bool,
        has_gate: bool,
        per_head_gate: bool,
    ) -> Result<Self, MetalError> {
        let kv_mode = metal_kv_mode(config.layout.format)?;
        let head_dim = config.layout.head_dim;
        let prepare = PagedKVPrepareBatchedV2MetalKernel::new(
            context,
            config.data_type,
            head_dim,
            kv_mode,
            rope_kind,
            config.layout.num_kv_heads,
            has_query_norm_scales,
            has_key_norm_scales,
            has_value_norm_scales,
        )?;
        let make_decode = |q_per_sg: u32, is_sparse: bool, is_split: bool| {
            PagedAttentionDecodeBatchedV2MetalKernel::new(
                context,
                head_dim,
                kv_mode,
                q_per_sg,
                is_sparse,
                is_split,
                !is_split && has_gate,
                !is_split && has_gate && per_head_gate,
                !is_split && config.has_sinks,
            )
        };
        let decode_q1_direct = [make_decode(1, false, false)?, make_decode(1, true, false)?];
        let decode_q1_split = [make_decode(1, false, true)?, make_decode(1, true, true)?];
        let decode_q2_direct = [make_decode(2, false, false)?, make_decode(2, true, false)?];
        let decode_q2_split = [make_decode(2, false, true)?, make_decode(2, true, true)?];
        let combine = PagedSplitKCombineV2MetalKernel::new(
            context,
            head_dim,
            kv_mode,
            config.has_sinks,
            has_gate,
            has_gate && per_head_gate,
            false,
        )?;
        Ok(Self {
            config,
            prepare,
            decode_q1_direct,
            decode_q1_split,
            decode_q2_direct,
            decode_q2_split,
            combine,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_prepare(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        q_out: impl BufferMut<Backend = Metal>,
        kv_pages: impl BufferMut<Backend = Metal>,
        page_table: impl BufferRef<Backend = Metal>,
        seq_meta: impl BufferRef<Backend = Metal>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        query_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        value_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        norm_params: QKVNormParams,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        input_row_stride: u32,
        num_seqs: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        let meta = self.config.layout.unified_page_meta();
        self.prepare.encode(
            qkvg,
            q_out,
            kv_pages,
            page_table,
            seq_meta,
            rope_inverse_frequencies,
            query_norm_scales,
            key_norm_scales,
            value_norm_scales,
            norm_params,
            meta,
            self.config.num_q_heads,
            rope_dim,
            rope_scale,
            input_row_stride,
            num_seqs,
            command_buffer,
        );
    }

    /// Packs `seq_meta` and `page_table` into the command buffer's `.storageModeShared` constant ring
    /// and dispatches batched decode attention (direct or split-K + `PagedSplitKCombineV2`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_decode(
        &self,
        q_prepared: impl BufferRef<Backend = Metal>,
        kv_pages: impl BufferRef<Backend = Metal>,
        page_table: impl BufferRef<Backend = Metal>,
        seq_meta: impl BufferRef<Backend = Metal>,
        selected_blocks: Option<(impl BufferRef<Backend = Metal>, u32)>,
        sinks: Option<impl BufferRef<Backend = Metal>>,
        gate: Option<impl BufferRef<Backend = Metal>>,
        gate_row_stride: Option<u32>,
        num_seqs: u32,
        num_splits: u32,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<<Metal as Backend>::ScratchBuffer, MetalError> {
        let layout = self.config.layout;
        let head_dim = layout.head_dim;
        let num_q_heads = self.config.num_q_heads;
        let num_kv_heads = layout.num_kv_heads;
        let gqa_factor = num_q_heads / num_kv_heads;
        let is_sparse = selected_blocks.is_some();
        let q_per_sg = if gqa_factor <= 4 {
            1u32
        } else {
            2u32
        };
        let rows_per_tg = 4 * q_per_sg;
        let q_tiles_per_kv = gqa_factor.div_ceil(rows_per_tg);
        let attn_scale = self.config.scale.unwrap_or(1.0 / (head_dim as f32).sqrt());
        let meta = layout.unified_page_meta();
        let (blocks_buf, blocks_per_query) = match selected_blocks {
            Some((buf, bpq)) => (Some(buf), Some(bpq)),
            None => (None, None),
        };
        let variant = usize::from(is_sparse);
        let mut output = command_buffer.allocate_scratch_for_shape(&[num_seqs, num_q_heads, head_dim], DataType::BF16)?;

        if num_splits <= 1 {
            let decode = if q_per_sg == 1 {
                &self.decode_q1_direct[variant]
            } else {
                &self.decode_q2_direct[variant]
            };
            decode.encode(
                q_prepared,
                kv_pages,
                page_table,
                seq_meta,
                blocks_buf,
                gate,
                sinks,
                &mut output,
                None::<&mut <Metal as Backend>::ScratchBuffer>,
                None::<&mut <Metal as Backend>::ScratchBuffer>,
                meta,
                num_q_heads,
                num_kv_heads,
                num_seqs,
                q_tiles_per_kv,
                1,
                attn_scale,
                blocks_per_query,
                gate_row_stride,
                command_buffer,
            );
            return Ok(output);
        }

        let q_rows = num_q_heads * num_seqs;
        let partial_rows = num_splits * q_rows;
        let mut partial_out = command_buffer.allocate_scratch_for_shape(&[partial_rows, head_dim], DataType::BF16)?;
        let mut partial_maxs = command_buffer.allocate_scratch_for_shape(&[partial_rows], DataType::F32)?;
        let mut partial_sums = command_buffer.allocate_scratch_for_shape(&[partial_rows], DataType::F32)?;
        let decode = if q_per_sg == 1 {
            &self.decode_q1_split[variant]
        } else {
            &self.decode_q2_split[variant]
        };
        decode.encode(
            q_prepared,
            kv_pages,
            page_table,
            seq_meta,
            blocks_buf,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            &mut partial_out,
            Some(&mut partial_maxs),
            Some(&mut partial_sums),
            meta,
            num_q_heads,
            num_kv_heads,
            num_seqs,
            q_tiles_per_kv,
            num_splits,
            attn_scale,
            blocks_per_query,
            None,
            command_buffer,
        );
        self.combine.encode(
            &partial_out,
            &partial_maxs,
            &partial_sums,
            &mut output,
            sinks,
            gate,
            None::<&<Metal as Backend>::GlobalGpuBuffer>,
            num_q_heads,
            num_seqs,
            num_splits,
            gate_row_stride,
            command_buffer,
        );
        Ok(output)
    }

    /// Convenience helper allocating `BatchedSeqMeta` and flat `page_table` in the command buffer's
    /// constant ring (`.storageModeShared`).
    pub fn upload_step_metadata(
        seq_meta: &[BatchedSeqMeta],
        flat_page_table: &[u32],
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(<Metal as Backend>::ConstantBuffer, <Metal as Backend>::ConstantBuffer), MetalError> {
        let meta_buf = command_buffer.allocate_constant_from_slice(seq_meta)?;
        let pt_buf = if flat_page_table.is_empty() {
            command_buffer.allocate_constant_from_slice(&[0u32])?
        } else {
            command_buffer.allocate_constant_from_slice(flat_page_table)?
        };
        Ok((meta_buf, pt_buf))
    }
}

#[cfg(test)]
#[path = "../../../../../unit/backends/metal/kernel/attention/batched_decode_test.rs"]
mod tests;
