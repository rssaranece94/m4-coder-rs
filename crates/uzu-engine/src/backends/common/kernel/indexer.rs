#[cfg(any(backend = "cpu", backend = "webgpu"))]
use crate::backends::common::kernel::Unsupported;
use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, Kernels,
        gpu_types::{
            qkv_norm::QKVNormParams,
            rope::{RoPEGridParams, RoPEKind},
        },
        kernel::attention::KeyBlocks,
    },
    data_type::DataType,
};

/// Quantization precision used by the QSA sparse attention indexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexerPrecision {
    Int8,
    Fp8E4M3,
}

pub trait IndexerKernel: Sized + Send + Sync {
    type Backend: Backend<Kernels: Kernels<IndexerKernel = Self>>;

    fn is_supported(context: &<Self::Backend as Backend>::Context) -> bool;

    /// Returns the default indexer precision supported for `head_dim` on this backend.
    fn default_precision(
        _context: &<Self::Backend as Backend>::Context,
        _head_dim: u32,
    ) -> IndexerPrecision {
        IndexerPrecision::Int8
    }

    fn new(
        context: &<Self::Backend as Backend>::Context,
        num_heads: u32,
        head_dim: u32,
        compression_ratio: u32,
    ) -> Result<Self, <Self::Backend as Backend>::Error>;

    /// Constructs an indexer kernel configured for the requested [`IndexerPrecision`].
    fn new_with_precision(
        context: &<Self::Backend as Backend>::Context,
        num_heads: u32,
        head_dim: u32,
        compression_ratio: u32,
        precision: IndexerPrecision,
    ) -> Result<Self, <Self::Backend as Backend>::Error> {
        assert_eq!(precision, IndexerPrecision::Int8, "FP8 indexer is only supported on Metal");
        Self::new(context, num_heads, head_dim, compression_ratio)
    }

    /// Constructs a lightweight kernel handle for updating FP8 indexer block caches on accept.
    fn new_fp8_cache_updater(
        _context: &<Self::Backend as Backend>::Context,
        _head_dim: u32,
        _compression_ratio: u32,
        _has_rope_coordinates: bool,
    ) -> Result<Self, <Self::Backend as Backend>::Error> {
        unreachable!("FP8 indexer cache updater is only supported on Metal")
    }

    /// Returns the active [`IndexerPrecision`] of this kernel instance.
    fn precision(&self) -> IndexerPrecision {
        IndexerPrecision::Int8
    }

    fn prepare_draft_blocks(
        &self,
        trie: Option<impl BufferRef<Backend = Self::Backend>>,
        rows: u32,
        prefix: u32,
        block_token_rows: impl BufferMut<Backend = Self::Backend>,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    );

    fn select_blocks(
        &self,
        query_codes: impl BufferRef<Backend = Self::Backend>,
        query_scales: impl BufferRef<Backend = Self::Backend>,
        key_codes: impl BufferRef<Backend = Self::Backend>,
        key_scales: impl BufferRef<Backend = Self::Backend>,
        rows: u32,
        prefix_len: u32,
        cached_block_row: u32,
        candidates: u32,
        selected: KeyBlocks<impl BufferMut<Backend = Self::Backend>>,
        trie: Option<impl BufferRef<Backend = Self::Backend>>,
        command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error>;

    /// Prepares scale-free FP8 (F8E4M3) indexer queries and pooled block keys.
    #[allow(clippy::too_many_arguments)]
    fn prepare_fp8(
        &self,
        _qkvg: impl BufferRef<Backend = Self::Backend>,
        _q_fp8: Option<impl BufferMut<Backend = Self::Backend>>,
        _k_fp8: impl BufferMut<Backend = Self::Backend>,
        _rope_inverse_frequencies: Option<impl BufferRef<Backend = Self::Backend>>,
        _query_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _key_norm_scales: Option<impl BufferRef<Backend = Self::Backend>>,
        _block_token_rows: impl BufferRef<Backend = Self::Backend>,
        _raw_keys: impl BufferMut<Backend = Self::Backend>,
        _norm_params: QKVNormParams,
        _num_q_heads: u32,
        _rope_kind: RoPEKind,
        _rope_dim: Option<u32>,
        _rope_scale: Option<f32>,
        _rope_position_offset: Option<u32>,
        _rope_grid: Option<RoPEGridParams>,
        _kv_token_offset: u32,
        _input_row_stride: u32,
        _suffix_length: u32,
        _prefix_tokens: u32,
        _trie: Option<impl BufferRef<Backend = Self::Backend>>,
        _raw_rope_coordinates: Option<impl BufferMut<Backend = Self::Backend>>,
        _data_type: DataType,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        unreachable!("FP8 indexer prepare is only supported on Metal")
    }

    /// Scores scale-free FP8 (F8E4M3) indexer queries against candidate block keys and selects top-K.
    #[allow(clippy::too_many_arguments)]
    fn select_blocks_fp8(
        &self,
        _query_fp8: impl BufferRef<Backend = Self::Backend>,
        _key_fp8: impl BufferRef<Backend = Self::Backend>,
        _rows: u32,
        _prefix_len: u32,
        _cached_block_row: u32,
        _candidates: u32,
        _selected: KeyBlocks<impl BufferMut<Backend = Self::Backend>>,
        _trie: Option<impl BufferRef<Backend = Self::Backend>>,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), <Self::Backend as Backend>::Error> {
        unreachable!("FP8 indexer block selection is only supported on Metal")
    }

    /// Copies accepted FP8 block keys and unpooled tail keys into persistent cache slots.
    #[allow(clippy::too_many_arguments)]
    fn cache_update_fp8(
        &self,
        _block_fp8: impl BufferMut<Backend = Self::Backend>,
        _unpooled_keys: impl BufferMut<Backend = Self::Backend>,
        _accepted_indices: &[u32],
        _accepted_count: u32,
        _prefix_tokens: u32,
        _cached_block_row: u32,
        _unpooled_rope_coordinates: Option<impl BufferMut<Backend = Self::Backend>>,
        _command_buffer: &mut <<Self::Backend as Backend>::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        unreachable!("FP8 indexer cache update is only supported on Metal")
    }
}

#[cfg(any(backend = "cpu", backend = "webgpu"))]
impl<B: Backend<Kernels: Kernels<IndexerKernel = Unsupported<B>>>> IndexerKernel for Unsupported<B> {
    type Backend = B;

    fn is_supported(_context: &B::Context) -> bool {
        false
    }

    fn new(
        _context: &B::Context,
        _num_heads: u32,
        _head_dim: u32,
        _compression_ratio: u32,
    ) -> Result<Self, B::Error> {
        unreachable!("unsupported indexer should not be constructed")
    }

    fn prepare_draft_blocks(
        &self,
        _trie: Option<impl BufferRef<Backend = B>>,
        _rows: u32,
        _prefix: u32,
        _block_token_rows: impl BufferMut<Backend = B>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        unreachable!("unsupported indexer cannot encode")
    }

    fn select_blocks(
        &self,
        _query_codes: impl BufferRef<Backend = B>,
        _query_scales: impl BufferRef<Backend = B>,
        _key_codes: impl BufferRef<Backend = B>,
        _key_scales: impl BufferRef<Backend = B>,
        _rows: u32,
        _prefix_len: u32,
        _cached_block_row: u32,
        _candidates: u32,
        _selected: KeyBlocks<impl BufferMut<Backend = B>>,
        _trie: Option<impl BufferRef<Backend = B>>,
        _command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        unreachable!("unsupported indexer cannot encode")
    }
}
