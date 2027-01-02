use std::any::Any;

use crate::{
    backends::common::{
        Backend, Buffer, CommandBuffer, CommandBufferEncoding, Context, DeviceCapabilities, GlobalGpuBuffer, GpuBuffer,
        Kernels, SparseBuffer,
        gpu_types::{kv_cache_update::Copy, ring::RingParams},
        kernel::{
            AttentionKernel, KVCacheUpdateKernel,
            kv_layout::KVLayout,
            kv_page_layout::{PageBlockedHeadMajorLayout, SPARSE_PAGE_BYTES},
        },
    },
    encodable_block::{
        batch_topology::BatchTopology,
        mixer::{
            LayerStateSnapshot, Mixer, MixerState, SwaRingSnapshot,
            attention::{Attention, indexer::IndexerCache},
        },
    },
};

#[cfg(all(test, feature = "metal", feature = "ane", target_os = "macos"))]
use crate::backends::common::{BufferMut, BufferRef};
use crate::backends::common::GlobalBufferCpuGpu;

pub const ATTENTION_SUFFIX_CAPACITY: u32 = 4096; // TODO: remove hardcoded suffix capacity
/// Maximum decoder prefill chunk. Sliding-window caches only reserve this many
/// suffix rows, while full-attention caches retain the larger maximum above.
pub const ATTENTION_PREFILL_CHUNK_SIZE: u32 = 256;

const fn suffix_capacity(ring_capacity: Option<u32>) -> u32 {
    if ring_capacity.is_some() {
        ATTENTION_PREFILL_CHUNK_SIZE
    } else {
        ATTENTION_SUFFIX_CAPACITY
    }
}

const fn max_cache_elements(
    prefix_capacity: u32,
    suffix_capacity: u32,
) -> u32 {
    prefix_capacity + suffix_capacity
}

#[allow(dead_code)]
pub(super) fn ane_import_ranges(
    sequence_length: u32,
    ring_capacity: Option<u32>,
) -> Vec<std::ops::Range<u32>> {
    if let Some(capacity) = ring_capacity {
        let start = sequence_length.saturating_sub(capacity);
        vec![start..sequence_length]
    } else {
        (0..sequence_length)
            .step_by(ATTENTION_SUFFIX_CAPACITY as usize)
            .map(|start| start..start + (sequence_length - start).min(ATTENTION_SUFFIX_CAPACITY))
            .collect()
    }
}

#[derive(Clone, Copy)]
pub struct KVCacheState {
    context_length: u32,
    ring_capacity: Option<u32>,
    rope_position: u32,
}

impl KVCacheState {
    pub fn new(
        context_length: u32,
        ring_capacity: Option<u32>,
    ) -> Self {
        assert!(ring_capacity != Some(0), "zero ring capacity");
        Self {
            context_length,
            ring_capacity,
            rope_position: context_length,
        }
    }

    pub fn context_length(self) -> u32 {
        self.context_length
    }

    pub fn rope_position(self) -> u32 {
        self.rope_position
    }

    pub fn prefix_len(self) -> u32 {
        self.required_prefix_len(self.context_length)
    }

    pub fn ring_params(self) -> Option<RingParams> {
        let ring_length = self.prefix_len();
        // Rows are written round-robin, so once the ring is full the oldest one is the next to be overwritten.
        self.ring_capacity.map(|capacity| RingParams {
            ring_offset: (self.context_length - ring_length) % capacity,
            ring_length,
        })
    }

    fn required_prefix_len(
        self,
        context_length: u32,
    ) -> u32 {
        self.ring_capacity.map_or(context_length, |capacity| context_length.min(capacity))
    }

    fn accept(
        &mut self,
        accepted_indices: &[u32],
        rope_advance: u32,
    ) -> Vec<Copy> {
        assert!(accepted_indices.is_sorted_by(|a, b| a < b), "unsorted accept");
        let suffix_base = self.prefix_len();
        let count = accepted_indices.len() as u32;

        let mut copies = Vec::with_capacity(accepted_indices.len());
        for (index, accepted_index) in accepted_indices.iter().copied().enumerate() {
            let source = suffix_base + accepted_index;
            let destination = self.ring_capacity.map_or(self.context_length, |capacity| self.context_length % capacity);
            // A copy is dead when a later accept in the same batch overwrites its
            // destination; emitting it would alias in a single kernel dispatch.
            let is_dead = self.ring_capacity.is_some_and(|capacity| index as u32 + capacity < count);
            if !is_dead && source != destination {
                copies.push(Copy {
                    source,
                    destination,
                });
            }
            self.context_length += 1;
        }

        self.rope_position += rope_advance;
        copies
    }
}

pub struct KVCache<B: Backend> {
    pub layout: KVLayout,
    pub paged_layout: Option<PageBlockedHeadMajorLayout>,
    #[allow(dead_code)]
    pub sliding_window_size: Option<u32>,
    pub k_codes: Box<dyn GpuBuffer<Backend = B>>,
    pub v_codes: Box<dyn GpuBuffer<Backend = B>>,
    pub k_scales: Box<dyn GpuBuffer<Backend = B>>,
    pub v_scales: Box<dyn GpuBuffer<Backend = B>>,
    #[allow(dead_code)]
    pub bf16_sinks: Option<B::GlobalGpuBuffer>,
    #[allow(dead_code)]
    pub k_mean: Option<B::GlobalGpuBuffer>,
}

#[cfg(all(test, feature = "metal", feature = "ane", target_os = "macos"))]
pub struct KVCacheReadback<B: Backend> {
    pub k_codes: B::GlobalGpuBuffer,
    pub v_codes: B::GlobalGpuBuffer,
    pub k_scales: B::GlobalGpuBuffer,
    pub v_scales: B::GlobalGpuBuffer,
    #[allow(dead_code)]
    pub bf16_sinks: Option<B::GlobalGpuBuffer>,
    #[allow(dead_code)]
    pub paged_layout: Option<PageBlockedHeadMajorLayout>,
    #[allow(dead_code)]
    pub active_pages: Option<std::ops::Range<u32>>,
    pub code_bytes: usize,
    pub scale_bytes: usize,
    pub layout: KVLayout,
}

impl<B: Backend> KVCache<B> {
    pub fn allocate_scratch(
        layout: KVLayout,
        max_elements: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Self, B::Error> {
        Ok(Self {
            paged_layout: None,
            sliding_window_size: None,
            k_codes: Box::new(command_buffer.allocate_scratch(layout.code_bytes(max_elements))?),
            v_codes: Box::new(command_buffer.allocate_scratch(layout.code_bytes(max_elements))?),
            k_scales: Box::new(command_buffer.allocate_scratch(layout.scale_bytes(max_elements))?),
            v_scales: Box::new(command_buffer.allocate_scratch(layout.scale_bytes(max_elements))?),
            bf16_sinks: None,
            k_mean: None,
            layout,
        })
    }
}

pub struct DiskAttentionSnapshot<B: Backend> {
    pub is_paged: bool,
    pub context_length: u32,
    pub rope_position: u32,
    pub k_mean_ready: bool,
    pub paged_tpp: u32,
    pub paged_num_kv_heads: u32,
    pub paged_end_page: u32,
    pub k_codes: Option<B::GlobalGpuBuffer>,
    pub v_codes: Option<B::GlobalGpuBuffer>,
    pub k_scales: Option<B::GlobalGpuBuffer>,
    pub v_scales: Option<B::GlobalGpuBuffer>,
    pub bf16_sinks: Vec<u8>,
    pub k_mean: Vec<u8>,
    pub idx_unpooled_keys: Vec<u8>,
    pub idx_unpooled_rope: Vec<u8>,
    pub idx_block_codes: Vec<u8>,
    pub idx_block_scales: Vec<u8>,
}

pub struct AttentionState<B: Backend> {
    pub indexer: Option<IndexerCache<B>>,
    cache: KVCacheState,
    suffix_capacity: u32,
    pub kv: KVCache<B>,
    pub k_mean_ready: bool,
    kv_cache_update: <B::Kernels as Kernels>::KVCacheUpdateKernel,
    paged_kv_update: Option<<<B::Kernels as Kernels>::AttentionKernel as AttentionKernel>::PagedKVCacheUpdate>,
    #[cfg(all(test, feature = "ane", target_os = "macos"))]
    pub(crate) capture_qkvg_for_test: bool,
    #[cfg(all(test, feature = "ane", target_os = "macos"))]
    pub(crate) qkvg_readback_for_test: Option<B::GlobalGpuBuffer>,
}

impl<B: Backend> AttentionState<B> {
    #[allow(dead_code)]
    pub(crate) fn set_context_for_import(
        &mut self,
        context_length: u32,
    ) {
        self.cache = KVCacheState::new(context_length, self.cache.ring_capacity);
    }

    pub fn cache(&self) -> KVCacheState {
        self.cache
    }

    /// Stable descriptor string for disk radix cache fingerprinting.
    pub fn disk_layer_kind(&self) -> String {
        if let Some(paged) = self.kv.paged_layout {
            format!("paged:{:?}:{}:{}", paged.format, paged.num_kv_heads, paged.head_dim)
        } else {
            format!(
                "dense:{}:{}:{}:{}",
                self.kv.layout.num_kv_heads,
                self.kv.layout.head_dim,
                self.kv.layout.key_alignment,
                self.kv.layout.backend_opaque_layout
            )
        }
    }

    /// Encodes GPU-to-shared staging copies of active KV pages (paged sparse or non-paged)
    /// plus sidecars and indexer state for persistent disk caching.
    pub fn encode_disk_snapshot(
        &self,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DiskAttentionSnapshot<B>, B::Error> {
        use crate::backends::common::{BufferMut, BufferRef};
        let prefix_len = self.cache.prefix_len();
        let (k_codes, v_codes, k_scales, v_scales, is_paged, paged_tpp, paged_num_kv_heads, paged_end_page) =
            if let Some(paged) = self.kv.paged_layout {
                let tpp = paged.unified_page_offsets().tokens_per_page;
                let end_page = if prefix_len == 0 {
                    0
                } else {
                    prefix_len.div_ceil(tpp).min(paged.max_pages_per_head)
                };
                let bytes_per_head = end_page as usize * SPARSE_PAGE_BYTES;
                let total_bytes = paged.num_kv_heads as usize * bytes_per_head;
                let k_buf = if total_bytes > 0 {
                    let mut buf = command_buffer.context().create_buffer_cpu_gpu(total_bytes)?.handoff()?;
                    for head in 0..paged.num_kv_heads {
                        let src_start = head as usize * paged.head_stride_bytes();
                        let dst_start = head as usize * bytes_per_head;
                        command_buffer.encode_copy(
                            self.kv.k_codes.as_ref().subrange(src_start..src_start + bytes_per_head),
                            buf.subrange_mut(dst_start..dst_start + bytes_per_head),
                        );
                    }
                    Some(buf)
                } else {
                    None
                };
                (k_buf, None, None, None, true, tpp, paged.num_kv_heads, end_page)
            } else {
                let code_bytes = self.kv.layout.code_bytes(prefix_len);
                let scale_bytes = self.kv.layout.scale_bytes(prefix_len);
                let k_buf = if code_bytes > 0 {
                    let mut b = command_buffer.context().create_buffer_cpu_gpu(code_bytes)?.handoff()?;
                    command_buffer.encode_copy(self.kv.k_codes.as_ref().subrange(..code_bytes), &mut b);
                    Some(b)
                } else {
                    None
                };
                let v_buf = if code_bytes > 0 {
                    let mut b = command_buffer.context().create_buffer_cpu_gpu(code_bytes)?.handoff()?;
                    command_buffer.encode_copy(self.kv.v_codes.as_ref().subrange(..code_bytes), &mut b);
                    Some(b)
                } else {
                    None
                };
                let ks_buf = if scale_bytes > 0 {
                    let mut b = command_buffer.context().create_buffer_cpu_gpu(scale_bytes)?.handoff()?;
                    command_buffer.encode_copy(self.kv.k_scales.as_ref().subrange(..scale_bytes), &mut b);
                    Some(b)
                } else {
                    None
                };
                let vs_buf = if scale_bytes > 0 {
                    let mut b = command_buffer.context().create_buffer_cpu_gpu(scale_bytes)?.handoff()?;
                    command_buffer.encode_copy(self.kv.v_scales.as_ref().subrange(..scale_bytes), &mut b);
                    Some(b)
                } else {
                    None
                };
                (k_buf, v_buf, ks_buf, vs_buf, false, 0, 0, 0)
            };

        let bf16_sinks = self
            .kv
            .bf16_sinks
            .as_ref()
            .and_then(|src| src.cpu_bytes().map(|b| b.to_vec()))
            .unwrap_or_default();
        let k_mean = self
            .kv
            .k_mean
            .as_ref()
            .and_then(|src| src.cpu_bytes().map(|b| b.to_vec()))
            .unwrap_or_default();
        let (idx_unpooled_keys, idx_unpooled_rope, idx_block_codes, idx_block_scales) = self
            .indexer
            .as_ref()
            .map(|idx| idx.snapshot_disk_bytes(prefix_len))
            .unwrap_or_default();

        Ok(DiskAttentionSnapshot {
            is_paged,
            context_length: self.cache.context_length,
            rope_position: self.cache.rope_position,
            k_mean_ready: self.k_mean_ready,
            paged_tpp,
            paged_num_kv_heads,
            paged_end_page,
            k_codes,
            v_codes,
            k_scales,
            v_scales,
            bf16_sinks,
            k_mean,
            idx_unpooled_keys,
            idx_unpooled_rope,
            idx_block_codes,
            idx_block_scales,
        })
    }

    /// Maps required sparse pages and encodes staging-to-GPU copies to restore KV, sidecars,
    /// and indexer state from disk bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_disk_restore(
        &mut self,
        context_length: u32,
        rope_position: u32,
        k_mean_ready: bool,
        paged_end_page: u32,
        k_codes_bytes: &[u8],
        v_codes_bytes: &[u8],
        k_scales_bytes: &[u8],
        v_scales_bytes: &[u8],
        bf16_sinks_bytes: &[u8],
        k_mean_bytes: &[u8],
        idx_unpooled_keys: &[u8],
        idx_unpooled_rope: &[u8],
        idx_block_codes: &[u8],
        idx_block_scales: &[u8],
        staging_out: &mut Vec<B::GlobalGpuBuffer>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        use crate::backends::common::{BufferMut, BufferRef, CpuBuffer};
        if let Some(paged) = self.kv.paged_layout {
            if paged_end_page > 0 && !k_codes_bytes.is_empty() {
                let bytes_per_head = paged_end_page as usize * SPARSE_PAGE_BYTES;
                if let Some(sparse) = (self.kv.k_codes.as_mut() as &mut dyn Any).downcast_mut::<B::SparseBuffer>() {
                    for head in 0..paged.num_kv_heads {
                        let base = head as usize * paged.head_stride_bytes();
                        sparse.map_range(base..base + bytes_per_head)?;
                    }
                }
                let mut stage = command_buffer.context().create_buffer_cpu_gpu(k_codes_bytes.len())?;
                stage.copyin(k_codes_bytes);
                let stage = stage.handoff()?;
                for head in 0..paged.num_kv_heads {
                    let src_start = head as usize * bytes_per_head;
                    let dst_start = head as usize * paged.head_stride_bytes();
                    command_buffer.encode_copy(
                        stage.subrange(src_start..src_start + bytes_per_head),
                        self.kv.k_codes.as_mut().subrange_mut(dst_start..dst_start + bytes_per_head),
                    );
                }
                staging_out.push(stage);
            }
        } else {
            let copy_buf = |dst: &mut dyn GpuBuffer<Backend = B>,
                            bytes: &[u8],
                            staging_out: &mut Vec<B::GlobalGpuBuffer>,
                            cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding|
             -> Result<(), B::Error> {
                if bytes.is_empty() {
                    return Ok(());
                }
                if let Some(sparse) = (dst as &mut dyn Any).downcast_mut::<B::SparseBuffer>() {
                    sparse.map_range(0..bytes.len())?;
                }
                let mut stage = cb.context().create_buffer_cpu_gpu(bytes.len())?;
                stage.copyin(bytes);
                let stage = stage.handoff()?;
                cb.encode_copy(&stage, dst.subrange_mut(0..bytes.len()));
                staging_out.push(stage);
                Ok(())
            };
            copy_buf(self.kv.k_codes.as_mut(), k_codes_bytes, staging_out, command_buffer)?;
            copy_buf(self.kv.v_codes.as_mut(), v_codes_bytes, staging_out, command_buffer)?;
            copy_buf(self.kv.k_scales.as_mut(), k_scales_bytes, staging_out, command_buffer)?;
            copy_buf(self.kv.v_scales.as_mut(), v_scales_bytes, staging_out, command_buffer)?;
        }

        if !bf16_sinks_bytes.is_empty()
            && let Some(buf) = self.kv.bf16_sinks.as_mut()
            && let Some(dst) = buf.cpu_bytes_mut()
        {
            dst[..bf16_sinks_bytes.len()].copy_from_slice(bf16_sinks_bytes);
        }
        if !k_mean_bytes.is_empty()
            && let Some(buf) = self.kv.k_mean.as_mut()
            && let Some(dst) = buf.cpu_bytes_mut()
        {
            dst[..k_mean_bytes.len()].copy_from_slice(k_mean_bytes);
        }
        self.k_mean_ready = k_mean_ready;
        self.cache.context_length = context_length;
        self.cache.rope_position = rope_position;
        if let Some(indexer) = &mut self.indexer {
            indexer.restore_disk_bytes(idx_unpooled_keys, idx_unpooled_rope, idx_block_codes, idx_block_scales);
        }
        Ok(())
    }

    #[cfg(all(test, feature = "metal", feature = "ane", target_os = "macos"))]
    pub fn encode_kv_readback_for_test(
        &self,
        sequence_length: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Option<KVCacheReadback<B>>, B::Error> {
        let context = command_buffer.context();
        if let Some(paged) = self.kv.paged_layout {
            let tpp = paged.unified_page_offsets().tokens_per_page;
            let end_page = if sequence_length == 0 {
                0
            } else {
                sequence_length.div_ceil(tpp).min(paged.max_pages_per_head)
            };
            let bytes_per_head = end_page as usize * SPARSE_PAGE_BYTES;
            let total_bytes = (paged.num_kv_heads as usize * bytes_per_head).max(1);
            let mut k_codes = context.create_buffer_cpu_gpu(total_bytes)?.handoff()?;
            let v_codes = context.create_buffer_cpu_gpu(1)?.handoff()?;
            let k_scales = context.create_buffer_cpu_gpu(1)?.handoff()?;
            let v_scales = context.create_buffer_cpu_gpu(1)?.handoff()?;
            let mut bf16_sinks = self
                .kv
                .bf16_sinks
                .as_ref()
                .map(|src| context.create_buffer_cpu_gpu(Buffer::size(src))?.handoff())
                .transpose()?;
            if end_page > 0 {
                for head in 0..paged.num_kv_heads {
                    let src_start = head as usize * paged.head_stride_bytes();
                    let dst_start = head as usize * bytes_per_head;
                    command_buffer.encode_copy(
                        self.kv.k_codes.as_ref().subrange(src_start..src_start + bytes_per_head),
                        (&mut k_codes).subrange_mut(dst_start..dst_start + bytes_per_head),
                    );
                }
            }
            if let (Some(src), Some(dst)) = (self.kv.bf16_sinks.as_ref(), bf16_sinks.as_mut()) {
                command_buffer.encode_copy(src, dst);
            }
            return Ok(Some(KVCacheReadback {
                k_codes,
                v_codes,
                k_scales,
                v_scales,
                bf16_sinks,
                paged_layout: Some(paged),
                active_pages: Some(0..end_page),
                code_bytes: paged.num_kv_heads as usize * bytes_per_head,
                scale_bytes: 0,
                layout: self.kv.layout,
            }));
        }

        let code_bytes = self.kv.layout.code_bytes(sequence_length);
        let scale_bytes = self.kv.layout.scale_bytes(sequence_length);
        let mut k_codes = context.create_buffer_cpu_gpu(code_bytes)?.handoff()?;
        let mut v_codes = context.create_buffer_cpu_gpu(code_bytes)?.handoff()?;
        let mut k_scales = context.create_buffer_cpu_gpu(scale_bytes)?.handoff()?;
        let mut v_scales = context.create_buffer_cpu_gpu(scale_bytes)?.handoff()?;
        command_buffer.encode_copy(self.kv.k_codes.as_ref().subrange(..code_bytes), &mut k_codes);
        command_buffer.encode_copy(self.kv.v_codes.as_ref().subrange(..code_bytes), &mut v_codes);
        command_buffer.encode_copy(self.kv.k_scales.as_ref().subrange(..scale_bytes), &mut k_scales);
        command_buffer.encode_copy(self.kv.v_scales.as_ref().subrange(..scale_bytes), &mut v_scales);
        Ok(Some(KVCacheReadback {
            k_codes,
            v_codes,
            k_scales,
            v_scales,
            bf16_sinks: None,
            paged_layout: None,
            active_pages: None,
            code_bytes,
            scale_bytes,
            layout: self.kv.layout,
        }))
    }

    /// Advances past `length` positions that are never read, leaving their keys and values unwritten.
    pub fn skip(
        &mut self,
        length: u32,
    ) {
        self.cache.context_length += length;
        self.cache.rope_position += length;
    }

    /// Clears `k_mean_ready` and zeros CPU-accessible `k_mean` / `bf16_sinks` sidecars on full reset.
    fn reset_paged_sidecars(&mut self) {
        self.k_mean_ready = false;
        if let Some(buf) = self.kv.k_mean.as_mut()
            && let Some(bytes) = buf.cpu_bytes_mut()
        {
            bytes.fill(0);
        }
        if let Some(buf) = self.kv.bf16_sinks.as_mut()
            && let Some(bytes) = buf.cpu_bytes_mut()
        {
            bytes.fill(0);
        }
    }

    fn unmap_sparse_beyond(
        &mut self,
        target_context_length: u32,
    ) -> Result<usize, B::Error> {
        if let Some(layout) = self.kv.paged_layout {
            let tpp = layout.unified_page_offsets().tokens_per_page;
            let end_page = if target_context_length == 0 {
                0
            } else {
                target_context_length.div_ceil(tpp).min(layout.max_pages_per_head)
            };
            let mut reclaimed_bytes = 0usize;
            if let Some(sparse) = (self.kv.k_codes.as_mut() as &mut dyn Any).downcast_mut::<B::SparseBuffer>() {
                for head in 0..layout.num_kv_heads {
                    let base = head as usize * layout.head_stride_bytes();
                    let keep_end = base + end_page as usize * SPARSE_PAGE_BYTES;
                    let head_end = base + layout.head_stride_bytes();
                    if keep_end < head_end {
                        let before = sparse.mapped_page_count();
                        sparse.unmap_range(keep_end..head_end)?;
                        let after = sparse.mapped_page_count();
                        reclaimed_bytes += before.saturating_sub(after) * sparse.page_size();
                    }
                }
            }
            return Ok(reclaimed_bytes);
        }

        let elements_required = self.cache.required_prefix_len(target_context_length) + self.suffix_capacity;
        let code_bytes = self.kv.layout.code_bytes(elements_required);
        let scale_bytes = self.kv.layout.scale_bytes(elements_required);

        let mut reclaimed_bytes = 0usize;
        let mut unmap = |buffer: &mut dyn GpuBuffer<Backend = B>, keep_bytes: usize| -> Result<(), B::Error> {
            let Some(sparse) = (buffer as &mut dyn Any).downcast_mut::<B::SparseBuffer>() else {
                return Ok(());
            };
            let page_size = sparse.page_size();
            let keep_end = keep_bytes.next_multiple_of(page_size);
            let current_capacity = Buffer::size(sparse).next_multiple_of(page_size);
            if keep_end < current_capacity {
                let pages_before = sparse.mapped_page_count();
                sparse.unmap_range(keep_end..current_capacity)?;
                let pages_after = sparse.mapped_page_count();
                reclaimed_bytes += pages_before.saturating_sub(pages_after) * page_size;
            }
            Ok(())
        };

        unmap(self.kv.k_codes.as_mut(), code_bytes)?;
        unmap(self.kv.v_codes.as_mut(), code_bytes)?;
        unmap(self.kv.k_scales.as_mut(), scale_bytes)?;
        unmap(self.kv.v_scales.as_mut(), scale_bytes)?;
        Ok(reclaimed_bytes)
    }

    pub fn create_empty(
        attention: &Attention<B>,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Self, B::Error> {
        let max_rope_length = attention.max_context_length();
        if let Some(max_context_length) = max_context_length {
            assert!(
                max_rope_length.is_none_or(|max_rope_length| max_context_length <= max_rope_length),
                "context exceeds RoPE length"
            );
        }

        let max_prefix_elements = attention.ring_capacity.unwrap_or_else(|| {
            max_context_length
                .or(max_rope_length)
                .expect("Cannot create full attention state with unlimited length for with no RoPE")
        });

        let paged_layout = attention.kernel.paged_kv_layout();
        let cache = KVCacheState::new(
            0,
            if paged_layout.is_some() {
                None
            } else {
                attention.ring_capacity
            },
        );

        let num_kv_heads = attention.num_kv_heads.unwrap();
        let head_dim = attention.head_dim;
        let layout = attention.kernel.kv_layout();
        let suffix_capacity = suffix_capacity(attention.ring_capacity);
        let max_elements = max_cache_elements(max_prefix_elements, suffix_capacity);
        let code_bytes = layout.code_bytes(max_elements);
        let scale_bytes = layout.scale_bytes(max_elements);
        let allocate = |bytes| -> Result<Box<dyn GpuBuffer<Backend = B>>, B::Error> {
            Ok(if context.device_capabilities().contains(DeviceCapabilities::SPARSE_BUFFERS) {
                Box::new(context.create_sparse_buffer(bytes)?)
            } else {
                Box::new(context.create_buffer_gpu(bytes)?)
            })
        };
        let allocate_dense = |bytes| -> Result<Box<dyn GpuBuffer<Backend = B>>, B::Error> {
            Ok(Box::new(context.create_buffer_gpu(bytes)?))
        };
        // Unified v2 paged KV: single sparse `k_codes` buffer + 1-byte dense dummies for `v_codes`/scales.
        let (k_codes, v_codes, k_scales, v_scales) = if let Some(paged) = paged_layout {
            let _ = paged.unified_page_offsets();
            (
                allocate(paged.total_buffer_bytes())?,
                allocate_dense(1)?,
                allocate_dense(1)?,
                allocate_dense(1)?,
            )
        } else if attention.ring_capacity.is_some() {
            // Non-paged sliding-window rings are small fixed-size buffers (e.g. 256 + 256 tokens
            // for LFM3) and need CPU-accessible storage so `snapshot_cpu`/`restore_cpu` can
            // capture and restore overwritten rings instead of failing rewind after wraparound.
            (
                allocate_dense(code_bytes)?,
                allocate_dense(code_bytes)?,
                allocate_dense(scale_bytes)?,
                allocate_dense(scale_bytes)?,
            )
        } else {
            (allocate(code_bytes)?, allocate(code_bytes)?, allocate(scale_bytes)?, allocate(scale_bytes)?)
        };
        let bf16_sinks = paged_layout
            .filter(|paged| paged.format.uses_bf16_sinks())
            .map(|paged| {
                let mut buf = context.create_buffer_cpu_gpu(paged.bf16_sink_buffer_bytes())?.handoff()?;
                if let Some(bytes) = buf.cpu_bytes_mut() {
                    bytes.fill(0);
                }
                Ok::<_, B::Error>(buf)
            })
            .transpose()?;
        let k_mean = paged_layout
            .filter(|paged| paged.format.uses_k_mean())
            .map(|paged| {
                let mut buf = context.create_buffer_cpu_gpu(paged.k_mean_buffer_bytes())?.handoff()?;
                if let Some(bytes) = buf.cpu_bytes_mut() {
                    bytes.fill(0);
                }
                Ok::<_, B::Error>(buf)
            })
            .transpose()?;
        let kv = KVCache {
            k_codes,
            v_codes,
            k_scales,
            v_scales,
            bf16_sinks,
            k_mean,
            layout,
            paged_layout,
            sliding_window_size: attention.ring_capacity,
        };
        let kv_cache_update = <B::Kernels as Kernels>::KVCacheUpdateKernel::new(
            context,
            head_dim,
            num_kv_heads,
            layout.backend_opaque_layout,
            false,
        )?;
        let paged_kv_update = paged_layout
            .map(|paged| {
                <<B::Kernels as Kernels>::AttentionKernel as AttentionKernel>::create_paged_kv_update(context, paged)
            })
            .transpose()?
            .flatten();

        Ok(Self {
            indexer: if let Some(indexer) = &attention.indexer {
                Some(IndexerCache::new(
                    &indexer.config,
                    attention.rope.as_ref().expect("sparse attention requires RoPE").kind(),
                    max_prefix_elements,
                    context,
                )?)
            } else {
                None
            },
            cache,
            suffix_capacity,
            kv,
            k_mean_ready: false,
            kv_cache_update,
            paged_kv_update,
            #[cfg(all(test, feature = "ane", target_os = "macos"))]
            capture_qkvg_for_test: false,
            #[cfg(all(test, feature = "ane", target_os = "macos"))]
            qkvg_readback_for_test: None,
        })
    }
}

impl<B: Backend> MixerState<B> for AttentionState<B> {
    fn prepare(
        &mut self,
        context_length: u32,
        suffix_length: u32,
    ) -> Result<(), B::Error> {
        assert!(suffix_length <= self.suffix_capacity, "suffix exceeds allocated capacity");

        if let Some(layout) = self.kv.paged_layout {
            let tpp = layout.unified_page_offsets().tokens_per_page;
            let total = context_length.saturating_add(suffix_length);
            let end_page = if total == 0 {
                0
            } else {
                total.div_ceil(tpp).min(layout.max_pages_per_head)
            };
            if let Some(sparse) = (self.kv.k_codes.as_mut() as &mut dyn Any).downcast_mut::<B::SparseBuffer>() {
                for head in 0..layout.num_kv_heads {
                    let start = head as usize * layout.head_stride_bytes();
                    let end = start + end_page as usize * SPARSE_PAGE_BYTES;
                    if start < end {
                        sparse.map_range(start..end)?;
                    }
                }
            }
            return Ok(());
        }

        let map = |buffer: &mut dyn GpuBuffer<Backend = B>, bytes: usize| -> Result<(), B::Error> {
            match (buffer as &mut dyn Any).downcast_mut::<B::SparseBuffer>() {
                Some(sparse) => sparse.map(bytes),
                None => Ok(()),
            }
        };
        let elements_required = self.cache.required_prefix_len(context_length) + suffix_length;
        let code_bytes = self.kv.layout.code_bytes(elements_required);
        let scale_bytes = self.kv.layout.scale_bytes(elements_required);
        map(self.kv.k_codes.as_mut(), code_bytes)?;
        map(self.kv.v_codes.as_mut(), code_bytes)?;
        map(self.kv.k_scales.as_mut(), scale_bytes)?;
        map(self.kv.v_scales.as_mut(), scale_bytes)
    }

    fn encode_accept(
        &mut self,
        batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        if let Some(indexer) = &mut self.indexer {
            indexer.encode_accept(self.cache.prefix_len(), accepted_indices, command_buffer);
        }
        let rope_advance = batch_dim.position_advance(accepted_indices.len() as u32);
        let copies = self.cache.accept(accepted_indices, rope_advance);
        assert!(
            copies
                .iter()
                .try_fold(0, |written, copy| (copy.source >= written).then(|| written.max(copy.destination + 1)))
                .is_some(),
            "copy reads a row an earlier copy wrote"
        );

        if !copies.is_empty() {
            if let Some(paged_layout) = self.kv.paged_layout {
                let updater = self
                    .paged_kv_update
                    .as_ref()
                    .expect("paged KV layout requires a pre-compiled PagedKVCacheUpdateV2 kernel");
                <<B::Kernels as Kernels>::AttentionKernel as AttentionKernel>::encode_paged_kv_update(
                    updater,
                    self.kv.k_codes.as_mut(),
                    self.kv.bf16_sinks.as_mut(),
                    &copies,
                    paged_layout,
                    command_buffer,
                );
                return Ok(());
            }
            // New rows are written after the ring, no overlap in copy.
            let copies_per_group = if self.cache.ring_capacity.is_some_and(|capacity| copies[0].source >= capacity) {
                4 // tuned on M5 Max
            } else {
                copies.len() as u32
            };
            self.kv_cache_update.encode(
                self.kv.k_codes.as_mut(),
                Some(self.kv.v_codes.as_mut()),
                self.kv.k_scales.as_mut(),
                Some(self.kv.v_scales.as_mut()),
                &copies,
                copies.len() as u32,
                copies_per_group,
                command_buffer,
            );
        }

        Ok(())
    }

    fn snapshot_cpu(&self) -> Result<LayerStateSnapshot, B::Error> {
        let context_length = self.cache.context_length();
        let rope_position = self.cache.rope_position();

        let swa_ring = if let Some(ring_params) = self.cache.ring_params() {
            let k_codes_buf = (self.kv.k_codes.as_ref() as &dyn Any).downcast_ref::<B::GlobalGpuBuffer>();
            let v_codes_buf = (self.kv.v_codes.as_ref() as &dyn Any).downcast_ref::<B::GlobalGpuBuffer>();
            let k_scales_buf = (self.kv.k_scales.as_ref() as &dyn Any).downcast_ref::<B::GlobalGpuBuffer>();
            let v_scales_buf = (self.kv.v_scales.as_ref() as &dyn Any).downcast_ref::<B::GlobalGpuBuffer>();

            if let (Some(kc), Some(vc), Some(ks), Some(vs)) = (k_codes_buf, v_codes_buf, k_scales_buf, v_scales_buf)
                && let (Some(kc), Some(vc), Some(ks), Some(vs)) =
                    (kc.cpu_bytes(), vc.cpu_bytes(), ks.cpu_bytes(), vs.cpu_bytes())
            {
                let code_bytes = if ring_params.ring_length == 0 {
                    0
                } else {
                    self.kv.layout.code_bytes(ring_params.ring_length)
                };
                let scale_bytes = if ring_params.ring_length == 0 {
                    0
                } else {
                    self.kv.layout.scale_bytes(ring_params.ring_length)
                };
                Some(SwaRingSnapshot {
                    ring_offset: ring_params.ring_offset,
                    ring_length: ring_params.ring_length,
                    k_codes: kc[..code_bytes].to_vec(),
                    v_codes: vc[..code_bytes].to_vec(),
                    k_scales: ks[..scale_bytes].to_vec(),
                    v_scales: vs[..scale_bytes].to_vec(),
                })
            } else {
                None
            }
        } else {
            None
        };

        let (indexer_unpooled_keys, indexer_unpooled_rope) = match &self.indexer {
            Some(indexer) => indexer.snapshot_cpu(self.cache.prefix_len()),
            None => (None, None),
        };
        let k_mean = if self.k_mean_ready {
            self.kv.k_mean.as_ref().and_then(|buf| buf.cpu_bytes().map(|b| b.to_vec()))
        } else {
            None
        };
        let bf16_sinks = if context_length > 0 {
            self.kv.bf16_sinks.as_ref().and_then(|buf| buf.cpu_bytes().map(|b| b.to_vec()))
        } else {
            None
        };

        Ok(LayerStateSnapshot::Attention {
            context_length,
            rope_position,
            swa_ring,
            indexer_unpooled_keys,
            indexer_unpooled_rope,
            k_mean,
            k_mean_ready: self.k_mean_ready,
            bf16_sinks,
        })
    }

    fn try_restore_cpu(
        &mut self,
        snapshot: &LayerStateSnapshot,
    ) -> Result<bool, B::Error> {
        let LayerStateSnapshot::Attention {
            context_length,
            rope_position,
            swa_ring,
            indexer_unpooled_keys,
            indexer_unpooled_rope,
            k_mean,
            k_mean_ready,
            bf16_sinks,
        } = snapshot
        else {
            panic!("mismatched snapshot type for AttentionState");
        };

        if let Some(ring) = swa_ring {
            assert!(self.cache.ring_capacity.is_some(), "SWA ring snapshot restored into non-ring AttentionState");
            let k_codes_buf = (self.kv.k_codes.as_mut() as &mut dyn Any).downcast_mut::<B::GlobalGpuBuffer>();
            let v_codes_buf = (self.kv.v_codes.as_mut() as &mut dyn Any).downcast_mut::<B::GlobalGpuBuffer>();
            let k_scales_buf = (self.kv.k_scales.as_mut() as &mut dyn Any).downcast_mut::<B::GlobalGpuBuffer>();
            let v_scales_buf = (self.kv.v_scales.as_mut() as &mut dyn Any).downcast_mut::<B::GlobalGpuBuffer>();

            if let (Some(kc), Some(vc), Some(ks), Some(vs)) = (k_codes_buf, v_codes_buf, k_scales_buf, v_scales_buf)
                && let (Some(kc), Some(vc), Some(ks), Some(vs)) =
                    (kc.cpu_bytes_mut(), vc.cpu_bytes_mut(), ks.cpu_bytes_mut(), vs.cpu_bytes_mut())
            {
                kc[..ring.k_codes.len()].copy_from_slice(&ring.k_codes);
                vc[..ring.v_codes.len()].copy_from_slice(&ring.v_codes);
                ks[..ring.k_scales.len()].copy_from_slice(&ring.k_scales);
                vs[..ring.v_scales.len()].copy_from_slice(&ring.v_scales);
                self.cache.context_length = *context_length;
                self.cache.rope_position = *rope_position;
                if let Some(indexer) = &mut self.indexer {
                    indexer.restore_cpu(indexer_unpooled_keys.as_deref(), indexer_unpooled_rope.as_deref());
                }
                return Ok(true);
            }
        }

        // A reset to context_length == 0 needs no surviving ring tokens.
        if *context_length == 0 {
            self.cache.context_length = 0;
            self.cache.rope_position = *rope_position;
            self.reset_paged_sidecars();
            if let Some(indexer) = &mut self.indexer {
                indexer.restore_cpu(indexer_unpooled_keys.as_deref(), indexer_unpooled_rope.as_deref());
            }
            return Ok(true);
        }

        // Full attention or SparseBuffer (STORAGE_MODE_PRIVATE): only rewind when target <= current
        // and (for SWA) no live prefix rows were overwritten.
        if *context_length > self.cache.context_length {
            return Ok(false);
        }
        if let Some(capacity) = self.cache.ring_capacity
            && self.cache.context_length > (*context_length).max(capacity)
        {
            return Ok(false);
        }
        self.cache.context_length = *context_length;
        self.cache.rope_position = *rope_position;
        if let Some(src) = k_mean
            && let Some(buf) = self.kv.k_mean.as_mut()
            && let Some(dst) = buf.cpu_bytes_mut()
        {
            dst[..src.len()].copy_from_slice(src);
        }
        self.k_mean_ready = *k_mean_ready;
        if let Some(src) = bf16_sinks
            && let Some(buf) = self.kv.bf16_sinks.as_mut()
            && let Some(dst) = buf.cpu_bytes_mut()
        {
            dst[..src.len()].copy_from_slice(src);
        }
        if let Some(indexer) = &mut self.indexer {
            indexer.restore_cpu(indexer_unpooled_keys.as_deref(), indexer_unpooled_rope.as_deref());
        }
        Ok(true)
    }

    fn restore_cpu(
        &mut self,
        snapshot: &LayerStateSnapshot,
    ) -> Result<(), B::Error> {
        if !self.try_restore_cpu(snapshot)? {
            let LayerStateSnapshot::Attention {
                context_length,
                ..
            } = snapshot
            else {
                unreachable!();
            };
            panic!(
                "cannot restore AttentionState from {} to {} without full KV/SWA ring snapshot (ring capacity {:?})",
                self.cache.context_length, context_length, self.cache.ring_capacity,
            );
        }
        Ok(())
    }

    fn try_rewind_kv(
        &mut self,
        mut target_context_length: u32,
        mut target_rope_position: u32,
        unmap_freed_sparse: bool,
    ) -> Result<Option<usize>, B::Error> {
        if target_context_length > 0 {
            if target_context_length > self.cache.context_length {
                return Ok(None);
            }
            if let Some(capacity) = self.cache.ring_capacity
                && self.cache.context_length > target_context_length.max(capacity)
            {
                return Ok(None);
            }
        }
        let target_prefix = self.cache.required_prefix_len(target_context_length);
        if let Some(indexer) = &mut self.indexer {
            let removed_suffix = indexer.rewind(target_prefix);
            target_context_length = target_context_length.saturating_sub(removed_suffix);
            target_rope_position = target_rope_position.saturating_sub(removed_suffix);
        }
        self.cache.context_length = target_context_length;
        self.cache.rope_position = target_rope_position;
        if target_context_length == 0 {
            self.reset_paged_sidecars();
        }
        let reclaimed = if unmap_freed_sparse {
            self.unmap_sparse_beyond(target_context_length)?
        } else {
            0
        };
        Ok(Some(reclaimed))
    }

    fn rewind_kv(
        &mut self,
        target_context_length: u32,
        target_rope_position: u32,
        unmap_freed_sparse: bool,
    ) -> Result<usize, B::Error> {
        match self.try_rewind_kv(target_context_length, target_rope_position, unmap_freed_sparse)? {
            Some(reclaimed) => Ok(reclaimed),
            None => panic!(
                "cannot rewind AttentionState from {} to {} without ring snapshot (ring capacity {:?})",
                self.cache.context_length, target_context_length, self.cache.ring_capacity,
            ),
        }
    }
}

#[cfg(test)]
#[path = "../../../../unit/encodable_block/kv_cache_state_test.rs"]
mod tests;
