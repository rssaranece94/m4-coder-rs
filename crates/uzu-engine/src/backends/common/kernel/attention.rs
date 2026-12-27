use std::error::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, Kernels,
        gpu_types::{
            kv_cache_update::Copy as KVCacheCopy,
            qkv_norm::QKVNormParams,
            rope::{RoPEGridParams, RoPEKind},
        },
        kernel::{
            kv_layout::KVLayout,
            kv_page_layout::{PageBlockedHeadMajorLayout, PagedAttentionConfig},
        },
    },
    data_type::DataType,
    encodable_block::mixer::attention::KVCacheState,
};

pub trait AttentionKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<AttentionKernel = Self>>;
    type Error: Error + Send + 'static;
    type PagedKVCacheUpdate: Send + Sync;

    fn new(
        context: &<Self::Backend as Backend>::Context,
        config: AttentionKernelConfig,
    ) -> Result<Self, Self::Error>;

    fn kv_layout(&self) -> KVLayout;

    fn paged_kv_layout(&self) -> Option<PageBlockedHeadMajorLayout> {
        None
    }

    fn configure_paged_prepare(
        &mut self,
        _context: &<Self::Backend as Backend>::Context,
        _rope_kind: RoPEKind,
        _has_query_norm_scales: bool,
        _has_key_norm_scales: bool,
        _has_value_norm_scales: bool,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn protect_paged_boundary_k8v4(
        &mut self,
        _context: &<Self::Backend as Backend>::Context,
    ) -> Result<(), <Self::Backend as Backend>::Error> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_paged_k_mean_compute(
        &self,
        _qkvg: impl BufferRef<Backend = Self::Backend>,
        _k_mean: impl BufferMut<Backend = Self::Backend>,
        _rope_inverse_frequencies: Option<impl BufferRef<Backend = Self::Backend>>,
        _rope_grid: Option<RoPEGridParams>,
        _key_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _norm_params: QKVNormParams,
        _rope_dim: Option<u32>,
        _rope_scale: Option<f32>,
        _rope_position_offset: Option<u32>,
        _input_row_stride: u32,
        _suffix_length: u32,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error> {
        Ok(())
    }

    fn create_paged_kv_update(
        _context: &<Self::Backend as Backend>::Context,
        _layout: PageBlockedHeadMajorLayout,
    ) -> Result<Option<Self::PagedKVCacheUpdate>, <Self::Backend as Backend>::Error> {
        Ok(None)
    }

    fn encode_paged_kv_update(
        _updater: &Self::PagedKVCacheUpdate,
        _kv_pages: impl BufferMut<Backend = Self::Backend>,
        _bf16_sinks: Option<impl BufferMut<Backend = Self::Backend>>,
        _copies: &[KVCacheCopy],
        _layout: PageBlockedHeadMajorLayout,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        panic!("paged KV cache update is unsupported by this attention backend")
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_paged_v2(
        &self,
        _qkvg: impl BufferRef<Backend = Self::Backend>,
        _q_out: Option<impl BufferMut<Backend = Self::Backend>>,
        _kv_pages: Option<impl BufferMut<Backend = Self::Backend>>,
        _bf16_sinks: Option<impl BufferMut<Backend = Self::Backend>>,
        _k_mean: Option<impl BufferRef<Backend = Self::Backend>>,
        _rope_inverse_frequencies: Option<impl BufferRef<Backend = Self::Backend>>,
        _rope_grid: Option<RoPEGridParams>,
        _trie: Option<impl BufferRef<Backend = Self::Backend>>,
        _query_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _key_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _value_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _norm_params: QKVNormParams,
        _rope_dim: Option<u32>,
        _rope_scale: Option<f32>,
        _rope_position_offset: Option<u32>,
        _kv_token_offset: u32,
        _input_row_stride: u32,
        _suffix_length: u32,
        _append_kv: bool,
        _has_queries: bool,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error> {
        panic!("paged KV prepare v2 is unsupported by this attention backend")
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_paged(
        &self,
        _config: PagedAttentionConfig,
        _rope_kind: RoPEKind,
        _append_kv: bool,
        _has_queries: bool,
        _has_query_norm_scales: bool,
        _has_key_norm_scales: bool,
        _has_value_norm_scales: bool,
        _qkvg: impl BufferRef<Backend = Self::Backend>,
        _q_out: Option<impl BufferMut<Backend = Self::Backend>>,
        _k_pages: Option<impl BufferMut<Backend = Self::Backend>>,
        _v_pages: Option<impl BufferMut<Backend = Self::Backend>>,
        _rope_inverse_frequencies: Option<impl BufferRef<Backend = Self::Backend>>,
        _query_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _key_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _value_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _norm_params: QKVNormParams,
        _rope_dim: Option<u32>,
        _rope_scale: Option<f32>,
        _rope_position_offset: Option<u32>,
        _kv_token_offset: u32,
        _input_row_stride: u32,
        _suffix_length: u32,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error> {
        panic!("paged KV prepare is unsupported by this attention backend")
    }

    fn encode(
        &self,
        input: AttentionInput<
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
        >,
        arguments: AttentionArguments<
            '_,
            Self::Backend,
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
            impl BufferRef<Backend = Self::Backend>,
        >,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<<Self::Backend as Backend>::ScratchBuffer, Self::Error>;
}

#[derive(Clone, Copy)]
pub struct AttentionKernelConfig {
    pub head_dim: u32,
    pub num_groups: u32,
    pub num_kv_heads: u32,
    pub num_q_heads: u32,
    pub max_context_length: Option<u32>,
    pub has_sinks: bool,
    pub gate_row_stride: Option<u32>,
    pub per_head_gate: bool,
    pub is_kv_cache_ring: bool,
    pub is_causal: bool,
    pub sliding_window_size: Option<u32>,
    pub scale: Option<f32>,
    pub data_type: DataType,
    pub sparse_compression_ratio: Option<u32>,
}

pub struct AttentionArguments<
    'a,
    B: Backend,
    TT: BufferRef<Backend = B>,
    GT: BufferRef<Backend = B>,
    ST: BufferRef<Backend = B>,
> {
    pub suffix_length: u32,
    pub trie: Option<TT>,
    pub key_blocks: Option<KeyBlocks<ST>>,
    pub sinks: Option<&'a B::GlobalGpuBuffer>,
    pub cache: KVCacheState,
    pub gate: Option<GT>,
}

pub struct KeyBlocks<ST> {
    pub query_blocks: ST,
    pub blocks_per_query: u32,
}

#[derive(Clone, Copy)]
pub struct AttentionInput<QT: BufferRef, KT: BufferRef, VT: BufferRef> {
    pub query_codes: QT,
    pub query_scales: QT,
    pub k_codes: KT,
    pub k_scales: KT,
    pub v_codes: VT,
    pub v_scales: VT,
}
