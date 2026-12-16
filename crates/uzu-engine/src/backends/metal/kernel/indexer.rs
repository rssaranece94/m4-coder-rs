use std::sync::OnceLock;

use crate::{
    backends::{
        common::{
            Backend, BufferMut, BufferRef, CommandBufferEncoding,
            gpu_types::{
                qkv_norm::QKVNormParams,
                rope::{RoPEGridParams, RoPEKind},
            },
            kernel::{
                attention::KeyBlocks,
                indexer::{IndexerKernel, IndexerPrecision},
            },
        },
        metal::{
            Metal,
            command_buffer::MetalCommandBufferEncoding,
            context::MetalContext,
            error::MetalError,
            gpu_types::kv_layout,
            kernel::{
                AttentionBlockScoreMetalKernel, IndexerCacheUpdateFp8MetalKernel, IndexerPrepareFp8MetalKernel,
                IndexerScoreReduceFp8MetalKernel, IndexerScoreSplitKFp8MetalKernel, PrepareDraftBlocksMetalKernel,
                RadixTopKSmallMetalKernel,
            },
        },
    },
    data_type::DataType,
};

type PrepareFp8Cache = Box<[[[[[[OnceLock<IndexerPrepareFp8MetalKernel>; 2]; 2]; 2]; 2]; 4]; 2]>;

/// Scale-free FP8 (`F8E4M3`) Metal QSA indexer kernel pipeline suite.
pub struct IndexerFp8MetalKernel {
    num_heads: u32,
    #[allow(dead_code)]
    head_dim: u32,
    compression_ratio: u32,
    prepare_draft: [PrepareDraftBlocksMetalKernel; 2],
    prepare_cache: PrepareFp8Cache,
    scorers_direct: [[IndexerScoreSplitKFp8MetalKernel; 2]; 2],
    scorers_split_k: [[IndexerScoreSplitKFp8MetalKernel; 2]; 2],
    reducers: [IndexerScoreReduceFp8MetalKernel; 2],
    top_k: RadixTopKSmallMetalKernel,
    cache_update: [OnceLock<IndexerCacheUpdateFp8MetalKernel>; 2],
}

impl IndexerFp8MetalKernel {
    /// Creates an FP8 (`F8E4M3`) indexer kernel suite for `head_dim == 128` and `num_heads == 4`.
    pub fn new(
        context: &MetalContext,
        num_heads: u32,
        #[allow(dead_code)] head_dim: u32,
        compression_ratio: u32,
    ) -> Result<Self, MetalError> {
        assert_eq!(num_heads, 4, "FP8 indexer requires 4 query heads");
        assert_eq!(head_dim, 128, "FP8 indexer requires head_dim == 128");
        let make_scorer = |row_tile, k_splits, is_trie| {
            IndexerScoreSplitKFp8MetalKernel::new(
                context,
                num_heads,
                head_dim,
                row_tile,
                k_splits,
                compression_ratio,
                is_trie,
            )
        };
        let make_reducer = |is_trie| IndexerScoreReduceFp8MetalKernel::new(context, 4, compression_ratio, is_trie);
        Ok(Self {
            num_heads,
            head_dim,
            compression_ratio,
            prepare_draft: [
                PrepareDraftBlocksMetalKernel::new(context, false)?,
                PrepareDraftBlocksMetalKernel::new(context, true)?,
            ],
            prepare_cache: Box::new(std::array::from_fn(|_| Default::default())),
            scorers_direct: [
                [make_scorer(1, 1, false)?, make_scorer(1, 1, true)?],
                [make_scorer(4, 1, false)?, make_scorer(4, 1, true)?],
            ],
            scorers_split_k: [
                [make_scorer(1, 4, false)?, make_scorer(1, 4, true)?],
                [make_scorer(4, 4, false)?, make_scorer(4, 4, true)?],
            ],
            reducers: [make_reducer(false)?, make_reducer(true)?],
            top_k: RadixTopKSmallMetalKernel::new(context, DataType::F16, false, false, false, false)?,
            cache_update: Default::default(),
        })
    }

    /// Prepares draft block token rows for suffix key pooling.
    pub fn prepare_draft_blocks(
        &self,
        trie: Option<impl BufferRef<Backend = Metal>>,
        rows: u32,
        prefix: u32,
        block_token_rows: impl BufferMut<Backend = Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        self.prepare_draft[usize::from(trie.is_some())].encode(
            trie,
            block_token_rows,
            rows,
            prefix,
            self.compression_ratio,
            command_buffer,
        );
    }

    /// Runs `IndexerPrepareFp8` to RMSNorm, RoPE/MRoPE, pool, Hadamard-rotate, and quantize Q/K directly to `F8E4M3`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_fp8(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        q_fp8: Option<impl BufferMut<Backend = Metal>>,
        k_fp8: impl BufferMut<Backend = Metal>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        query_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        block_token_rows: impl BufferRef<Backend = Metal>,
        raw_keys: impl BufferMut<Backend = Metal>,
        norm_params: QKVNormParams,
        num_q_heads: u32,
        rope_kind: RoPEKind,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        rope_grid: Option<RoPEGridParams>,
        kv_token_offset: u32,
        input_row_stride: u32,
        suffix_length: u32,
        prefix_tokens: u32,
        trie: Option<impl BufferRef<Backend = Metal>>,
        raw_rope_coordinates: Option<impl BufferMut<Backend = Metal>>,
        data_type: DataType,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        let dt_idx = match data_type {
            DataType::BF16 => 0,
            DataType::F32 => 1,
            other => panic!("IndexerPrepareFp8 only supports BF16/F32, got {other:?}"),
        };
        let rope_idx = match rope_kind {
            RoPEKind::None => 0,
            RoPEKind::Sequential => 1,
            RoPEKind::ContiguousGrid => 2,
            RoPEKind::InterleavedGrid => 3,
        };
        let has_queries = q_fp8.is_some();
        let has_q_norm = query_norm_scales.is_some();
        let has_k_norm = key_norm_scales.is_some();
        let has_trie = trie.is_some();
        if has_queries {
            assert_eq!(num_q_heads, self.num_heads);
        }
        let kernel = self.prepare_cache[dt_idx][rope_idx][usize::from(has_queries)][usize::from(has_q_norm)]
            [usize::from(has_k_norm)][usize::from(has_trie)]
        .get_or_init(|| {
            IndexerPrepareFp8MetalKernel::new(
                command_buffer.context(),
                data_type,
                self.head_dim,
                rope_kind,
                has_queries,
                has_q_norm,
                has_k_norm,
                self.compression_ratio,
                has_trie,
            )
            .expect("Failed to compile IndexerPrepareFp8MetalKernel")
        });
        kernel.encode(
            qkvg,
            q_fp8,
            k_fp8,
            rope_inverse_frequencies,
            query_norm_scales,
            key_norm_scales,
            block_token_rows,
            raw_keys,
            norm_params,
            num_q_heads,
            rope_dim,
            rope_scale,
            rope_position_offset,
            rope_grid,
            kv_token_offset,
            input_row_stride,
            suffix_length,
            prefix_tokens,
            trie,
            raw_rope_coordinates,
            command_buffer,
        );
    }

    /// Scores FP8 (`F8E4M3`) query and block key buffers into `[row_count, candidates]` `half` scores.
    ///
    /// Supports `k_splits == 1` (single-pass direct score write) and `k_splits == 4`
    /// (`IndexerScoreSplitKFp8` + `IndexerScoreReduceFp8`).
    #[allow(clippy::too_many_arguments)]
    pub fn score_fp8(
        &self,
        query_fp8: impl BufferRef<Backend = Metal>,
        key_fp8: impl BufferRef<Backend = Metal>,
        scores: impl BufferMut<Backend = Metal>,
        first_row: u32,
        row_count: u32,
        query_rows: u32,
        prefix_len: u32,
        cached_block_row: u32,
        blocks_per_group: u32,
        candidates: u32,
        k_splits: u32,
        trie: Option<impl BufferRef<Backend = Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let row_tile_idx = usize::from(row_count > 1);
        let trie_idx = usize::from(trie.is_some());
        match k_splits {
            1 => {
                self.scorers_direct[row_tile_idx][trie_idx].encode(
                    query_fp8,
                    key_fp8,
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    Some(scores),
                    first_row,
                    row_count,
                    query_rows,
                    prefix_len,
                    cached_block_row,
                    blocks_per_group,
                    candidates,
                    trie,
                    command_buffer,
                );
            },
            4 => {
                let mut partial_dots = command_buffer
                    .allocate_scratch(4 * row_count as usize * candidates as usize * 4 * size_of::<f32>())?;
                self.scorers_split_k[row_tile_idx][trie_idx].encode(
                    query_fp8,
                    key_fp8,
                    Some(&mut partial_dots),
                    None::<&mut <Metal as Backend>::ScratchBuffer>,
                    first_row,
                    row_count,
                    query_rows,
                    prefix_len,
                    cached_block_row,
                    blocks_per_group,
                    candidates,
                    trie,
                    command_buffer,
                );
                self.reducers[trie_idx].encode(
                    &partial_dots,
                    scores,
                    first_row,
                    row_count,
                    prefix_len,
                    candidates,
                    trie,
                    command_buffer,
                );
            },
            other => panic!("Unsupported FP8 indexer k_splits={other}; expected 1 or 4"),
        }
        Ok(())
    }

    /// Scores FP8 queries against candidate FP8 block keys and selects top-K block IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn select_blocks_fp8(
        &self,
        query_fp8: impl BufferRef<Backend = Metal>,
        key_fp8: impl BufferRef<Backend = Metal>,
        rows: u32,
        prefix_len: u32,
        cached_block_row: u32,
        candidates: u32,
        selected: KeyBlocks<impl BufferMut<Backend = Metal>>,
        trie: Option<impl BufferRef<Backend = Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let blocks = selected.blocks_per_query;
        assert!(rows > 0 && blocks > 0 && blocks <= candidates);
        assert!(blocks <= crate::backends::common::kernel::radix_top_k_small::MAX_K);

        let mut scores =
            command_buffer.allocate_scratch(rows as usize * candidates as usize * size_of::<half::f16>())?;
        let row_tile = if rows > 1 {
            4
        } else {
            1
        };
        let blocks_per_group = if candidates <= 512 {
            32
        } else {
            64
        };
        let work_groups = rows.div_ceil(row_tile) * candidates.div_ceil(blocks_per_group);
        let cores = command_buffer.context().gpu_core_count.max(1);
        let k_splits = if work_groups < cores * 2 && candidates >= 64 {
            4
        } else {
            1
        };

        self.score_fp8(
            query_fp8,
            key_fp8,
            &mut scores,
            0,
            rows,
            rows,
            prefix_len,
            cached_block_row,
            blocks_per_group,
            candidates,
            k_splits,
            trie,
            command_buffer,
        )?;

        let id_bytes = rows as usize * blocks as usize * size_of::<u32>();
        self.top_k.encode(
            &scores,
            selected.query_blocks.subrange_mut(..id_bytes),
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            rows,
            candidates,
            blocks,
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            None::<&<Metal as Backend>::ScratchBuffer>,
            1,
            command_buffer,
        );
        Ok(())
    }

    /// Updates persistent FP8 block keys and unpooled tail keys for accepted tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn cache_update_fp8(
        &self,
        block_fp8: impl BufferMut<Backend = Metal>,
        unpooled_keys: impl BufferMut<Backend = Metal>,
        accepted_indices: &[u32],
        accepted_count: u32,
        prefix_tokens: u32,
        cached_block_row: u32,
        unpooled_rope_coordinates: Option<impl BufferMut<Backend = Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        let has_rope_coordinates = unpooled_rope_coordinates.is_some();
        let kernel = self.cache_update[usize::from(has_rope_coordinates)].get_or_init(|| {
            IndexerCacheUpdateFp8MetalKernel::new(
                command_buffer.context(),
                self.head_dim,
                self.compression_ratio,
                has_rope_coordinates,
            )
            .expect("Failed to compile IndexerCacheUpdateFp8MetalKernel")
        });
        kernel.encode(
            block_fp8,
            unpooled_keys,
            accepted_indices,
            accepted_count,
            prefix_tokens,
            cached_block_row,
            unpooled_rope_coordinates,
            command_buffer,
        );
    }
}

pub struct IndexerMetalKernel {
    #[allow(dead_code)]
    head_dim: u32,
    compression_ratio: u32,
    use_mxu: bool,
    precision: IndexerPrecision,
    prepare_draft: Option<[PrepareDraftBlocksMetalKernel; 2]>,
    int8_scorers: Option<[AttentionBlockScoreMetalKernel; 2]>,
    fp8: Option<IndexerFp8MetalKernel>,
    top_k: Option<RadixTopKSmallMetalKernel>,
    fp8_cache_update: Option<IndexerCacheUpdateFp8MetalKernel>,
}

impl IndexerMetalKernel {
    pub fn new(
        context: &MetalContext,
        num_heads: u32,
        #[allow(dead_code)] head_dim: u32,
        compression_ratio: u32,
        use_mxu: bool,
    ) -> Result<Self, MetalError> {
        Self::new_with_precision(context, num_heads, head_dim, compression_ratio, use_mxu, IndexerPrecision::Int8)
    }

    /// Creates a Metal indexer kernel configured with `precision` (`Int8` or `Fp8E4M3`).
    pub fn new_with_precision(
        context: &MetalContext,
        num_heads: u32,
        #[allow(dead_code)] head_dim: u32,
        compression_ratio: u32,
        use_mxu: bool,
        precision: IndexerPrecision,
    ) -> Result<Self, MetalError> {
        match precision {
            IndexerPrecision::Int8 => {
                let scorer = |is_trie| {
                    AttentionBlockScoreMetalKernel::new(
                        context,
                        num_heads,
                        head_dim,
                        use_mxu,
                        compression_ratio,
                        is_trie,
                    )
                };
                Ok(Self {
                    head_dim,
                    compression_ratio,
                    use_mxu,
                    precision,
                    prepare_draft: Some([
                        PrepareDraftBlocksMetalKernel::new(context, false)?,
                        PrepareDraftBlocksMetalKernel::new(context, true)?,
                    ]),
                    int8_scorers: Some([scorer(false)?, scorer(true)?]),
                    fp8: None,
                    top_k: Some(RadixTopKSmallMetalKernel::new(context, DataType::F16, false, false, false, false)?),
                    fp8_cache_update: None,
                })
            },
            IndexerPrecision::Fp8E4M3 => Ok(Self {
                head_dim,
                compression_ratio,
                use_mxu,
                precision,
                prepare_draft: None,
                int8_scorers: None,
                fp8: Some(IndexerFp8MetalKernel::new(context, num_heads, head_dim, compression_ratio)?),
                top_k: None,
                fp8_cache_update: None,
            }),
        }
    }

    #[allow(dead_code)]
    pub fn precision(&self) -> IndexerPrecision {
        self.precision
    }

    #[allow(dead_code)]
    pub fn fp8(&self) -> Option<&IndexerFp8MetalKernel> {
        self.fp8.as_ref()
    }
}

impl IndexerKernel for IndexerMetalKernel {
    type Backend = Metal;

    fn is_supported(_context: &MetalContext) -> bool {
        true
    }

    fn default_precision(
        _context: &MetalContext,
        #[allow(dead_code)] head_dim: u32,
    ) -> IndexerPrecision {
        if head_dim == 128 {
            IndexerPrecision::Fp8E4M3
        } else {
            IndexerPrecision::Int8
        }
    }

    fn new(
        context: &MetalContext,
        num_heads: u32,
        #[allow(dead_code)] head_dim: u32,
        compression_ratio: u32,
    ) -> Result<Self, MetalError> {
        Self::new(context, num_heads, head_dim, compression_ratio, context.supports_mxu)
    }

    fn new_with_precision(
        context: &MetalContext,
        num_heads: u32,
        #[allow(dead_code)] head_dim: u32,
        compression_ratio: u32,
        precision: IndexerPrecision,
    ) -> Result<Self, MetalError> {
        Self::new_with_precision(context, num_heads, head_dim, compression_ratio, context.supports_mxu, precision)
    }

    fn new_fp8_cache_updater(
        context: &MetalContext,
        #[allow(dead_code)] head_dim: u32,
        compression_ratio: u32,
        has_rope_coordinates: bool,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            head_dim,
            compression_ratio,
            use_mxu: false,
            precision: IndexerPrecision::Fp8E4M3,
            prepare_draft: None,
            int8_scorers: None,
            fp8: None,
            top_k: None,
            fp8_cache_update: Some(IndexerCacheUpdateFp8MetalKernel::new(
                context,
                head_dim,
                compression_ratio,
                has_rope_coordinates,
            )?),
        })
    }

    fn precision(&self) -> IndexerPrecision {
        self.precision
    }

    fn prepare_draft_blocks(
        &self,
        trie: Option<impl BufferRef<Backend = Metal>>,
        rows: u32,
        prefix: u32,
        block_token_rows: impl BufferMut<Backend = Metal>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        if let Some(fp8) = &self.fp8 {
            fp8.prepare_draft_blocks(trie, rows, prefix, block_token_rows, command_buffer);
        } else {
            self.prepare_draft.as_ref().expect("missing prepare_draft")[usize::from(trie.is_some())].encode(
                trie,
                block_token_rows,
                rows,
                prefix,
                self.compression_ratio,
                command_buffer,
            );
        }
    }

    fn select_blocks(
        &self,
        query_codes: impl BufferRef<Backend = Metal>,
        query_scales: impl BufferRef<Backend = Metal>,
        key_codes: impl BufferRef<Backend = Metal>,
        key_scales: impl BufferRef<Backend = Metal>,
        rows: u32,
        prefix_len: u32,
        cached_block_row: u32,
        candidates: u32,
        selected: KeyBlocks<impl BufferMut<Backend = Metal>>,
        trie: Option<impl BufferRef<Backend = Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        let scorers = self.int8_scorers.as_ref().expect("select_blocks requires Int8 IndexerMetalKernel");
        let top_k = self.top_k.as_ref().expect("missing top_k");
        let blocks = selected.blocks_per_query;
        assert!(rows > 0 && blocks > 0 && blocks <= candidates);
        assert!(blocks <= crate::backends::common::kernel::radix_top_k_small::MAX_K);
        let mut scores =
            command_buffer.allocate_scratch(rows as usize * candidates as usize * size_of::<half::f16>())?;
        let id_bytes = rows as usize * blocks as usize * size_of::<u32>();
        let (rows_per_group, blocks_per_group) = score_tiling(self.use_mxu, rows);
        scorers[usize::from(trie.is_some())].encode(
            query_codes,
            query_scales,
            key_codes,
            key_scales,
            &mut scores,
            0,
            rows,
            rows,
            prefix_len,
            cached_block_row,
            rows_per_group,
            blocks_per_group,
            candidates,
            trie,
            command_buffer,
        );
        top_k.encode(
            &scores,
            selected.query_blocks.subrange_mut(..id_bytes),
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            rows,
            candidates,
            blocks,
            None::<&mut <Metal as Backend>::ScratchBuffer>,
            None::<&<Metal as Backend>::ScratchBuffer>,
            1,
            command_buffer,
        );
        Ok(())
    }

    fn prepare_fp8(
        &self,
        qkvg: impl BufferRef<Backend = Metal>,
        q_fp8: Option<impl BufferMut<Backend = Metal>>,
        k_fp8: impl BufferMut<Backend = Metal>,
        rope_inverse_frequencies: Option<impl BufferRef<Backend = Metal>>,
        query_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        key_norm_scales: Option<impl BufferRef<Backend = Metal>>,
        block_token_rows: impl BufferRef<Backend = Metal>,
        raw_keys: impl BufferMut<Backend = Metal>,
        norm_params: QKVNormParams,
        num_q_heads: u32,
        rope_kind: RoPEKind,
        rope_dim: Option<u32>,
        rope_scale: Option<f32>,
        rope_position_offset: Option<u32>,
        rope_grid: Option<RoPEGridParams>,
        kv_token_offset: u32,
        input_row_stride: u32,
        suffix_length: u32,
        prefix_tokens: u32,
        trie: Option<impl BufferRef<Backend = Metal>>,
        raw_rope_coordinates: Option<impl BufferMut<Backend = Metal>>,
        data_type: DataType,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        self.fp8.as_ref().expect("prepare_fp8 requires Fp8E4M3 IndexerMetalKernel").prepare_fp8(
            qkvg,
            q_fp8,
            k_fp8,
            rope_inverse_frequencies,
            query_norm_scales,
            key_norm_scales,
            block_token_rows,
            raw_keys,
            norm_params,
            num_q_heads,
            rope_kind,
            rope_dim,
            rope_scale,
            rope_position_offset,
            rope_grid,
            kv_token_offset,
            input_row_stride,
            suffix_length,
            prefix_tokens,
            trie,
            raw_rope_coordinates,
            data_type,
            command_buffer,
        );
    }

    fn select_blocks_fp8(
        &self,
        query_fp8: impl BufferRef<Backend = Metal>,
        key_fp8: impl BufferRef<Backend = Metal>,
        rows: u32,
        prefix_len: u32,
        cached_block_row: u32,
        candidates: u32,
        selected: KeyBlocks<impl BufferMut<Backend = Metal>>,
        trie: Option<impl BufferRef<Backend = Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) -> Result<(), MetalError> {
        self.fp8.as_ref().expect("select_blocks_fp8 requires Fp8E4M3 IndexerMetalKernel").select_blocks_fp8(
            query_fp8,
            key_fp8,
            rows,
            prefix_len,
            cached_block_row,
            candidates,
            selected,
            trie,
            command_buffer,
        )
    }

    fn cache_update_fp8(
        &self,
        block_fp8: impl BufferMut<Backend = Metal>,
        unpooled_keys: impl BufferMut<Backend = Metal>,
        accepted_indices: &[u32],
        accepted_count: u32,
        prefix_tokens: u32,
        cached_block_row: u32,
        unpooled_rope_coordinates: Option<impl BufferMut<Backend = Metal>>,
        command_buffer: &mut MetalCommandBufferEncoding,
    ) {
        if let Some(kernel) = &self.fp8_cache_update {
            kernel.encode(
                block_fp8,
                unpooled_keys,
                accepted_indices,
                accepted_count,
                prefix_tokens,
                cached_block_row,
                unpooled_rope_coordinates,
                command_buffer,
            );
        } else if let Some(fp8) = &self.fp8 {
            fp8.cache_update_fp8(
                block_fp8,
                unpooled_keys,
                accepted_indices,
                accepted_count,
                prefix_tokens,
                cached_block_row,
                unpooled_rope_coordinates,
                command_buffer,
            );
        } else {
            panic!("cache_update_fp8 requires Fp8E4M3 IndexerMetalKernel");
        }
    }
}

const SIMD_FRAGMENT_ROWS: u32 = 8;
const SCORE_MAX_QUERY_FRAGMENTS: u32 = 4;
const SCORE_BLOCKS_PER_GROUP: u32 = 128;

fn score_tiling(
    use_mxu: bool,
    rows: u32,
) -> (u32, u32) {
    let fragment_rows = if use_mxu {
        kv_layout::TILE_DIMS
    } else {
        SIMD_FRAGMENT_ROWS
    };
    let rows_per_group = rows.next_power_of_two().clamp(fragment_rows, SCORE_MAX_QUERY_FRAGMENTS * fragment_rows);
    (rows_per_group, SCORE_BLOCKS_PER_GROUP)
}
