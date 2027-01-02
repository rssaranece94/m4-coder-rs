#![allow(dead_code)]

use std::ops::Range;

use half::bf16;

use crate::{
    backends::common::gpu_types::kv_page_layout::UnifiedPageMeta,
    data_type::DataType,
};

/// Hardware sparse page size on Apple Silicon (256 KiB).
pub const SPARSE_PAGE_BYTES: usize = 262_144;

/// Number of tokens in one QSA compressed block.
pub const QSA_BLOCK_TOKENS: u32 = 4;

/// Byte alignment required for each region inside a unified 256 KiB page (128-bit `uint4`).
pub const PAGE_REGION_ALIGN: usize = 16;

/// Number of leading exact BF16 sink tokens mirrored in the sidecar for `Nvfp4Wht`.
pub const PAGED_BF16_SINK_TOKENS: u32 = 4;

/// KV cache quantization format stored inside `PageBlockedHeadMajorLayout` pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KVQuantFormat {
    /// Symmetric per-token Int8 with Walsh-Hadamard rotation.
    Int8Wht,
    /// NVFP4 (E2M1 4-bit codes + F8E4M3 group-16 scales), no rotation.
    Nvfp4,
    /// K-mean smoothed + WHT rotated + Four-Over-Six NVFP4 + 4 BF16 sink tokens.
    Nvfp4Wht,
    /// Lossless raw BF16 K and V inside unified 256 KiB pages (no WHT, no scales).
    Bf16,
    /// Asymmetric WHT-rotated KV: K uses Q8_0 (`k_bits == 8`), V uses unsigned Q3/Q4/Q8 (`v_bits in {3, 4, 8}`).
    AsymmetricWht {
        k_bits: u8,
        v_bits: u8,
    },
}

/// Region offsets (in bytes from the start of a 256 KiB page) for the unified single-buffer layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnifiedPageOffsets {
    pub tokens_per_page: u32,
    pub k_code_off: usize,
    pub v_code_off: usize,
    pub k_scale_off: usize,
    pub v_scale_off: usize,
    pub used_bytes: usize,
}

impl KVQuantFormat {
    /// Returns the Metal `KV_MODE` specialization constant for formats implemented in `paged_kv.metal`.
    /// Metal specializations are NVFP4 (0), K8V4 (1), K8V3 (2), Int8Wht (3), Nvfp4Wht (4), and Bf16 (5).
    /// K8V8 remains unsupported by the paged shader.
    pub const fn metal_kv_mode(&self) -> Option<u32> {
        match *self {
            Self::Nvfp4 => Some(0),
            Self::AsymmetricWht {
                k_bits: 8,
                v_bits: 4,
            } => Some(1),
            Self::AsymmetricWht {
                k_bits: 8,
                v_bits: 3,
            } => Some(2),
            Self::Int8Wht => Some(3),
            Self::Nvfp4Wht => Some(4),
            Self::Bf16 => Some(5),
            _ => None,
        }
    }

    /// Whether this format applies Walsh-Hadamard + sign rotation on Q/K/V/O.
    pub const fn uses_wht(&self) -> bool {
        matches!(self, Self::Int8Wht | Self::Nvfp4Wht | Self::AsymmetricWht { .. })
    }

    /// Whether this format allocates the leading BF16 K/V sink sidecar buffer.
    pub const fn uses_bf16_sinks(&self) -> bool {
        matches!(self, Self::Nvfp4Wht)
    }

    /// Whether this format allocates the per-head FP32 K-mean smoothing sidecar buffer.
    pub const fn uses_k_mean(&self) -> bool {
        matches!(self, Self::Nvfp4Wht)
    }
}

/// Page-blocked head-major KV cache layout: `[kv_head][page_256kb][tok_in_page][packed_dim]`.
///
/// Each 256 KiB sparse page belongs to a single `kv_head` and holds `tokens_per_page()` tokens
/// (always rounded down to a multiple of 4 so 4-token QSA blocks never cross page boundaries).
/// Codes occupy the lower portion of the page and per-token scales (plus zero/min for asymmetric V)
/// occupy the upper portion of the same 256 KiB page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PageBlockedHeadMajorLayout {
    pub head_dim: u32,
    pub num_kv_heads: u32,
    pub max_pages_per_head: u32,
    pub format: KVQuantFormat,
    pub rolling_window_pages: Option<u32>,
}

impl PageBlockedHeadMajorLayout {
    /// Constructs and validates a `PageBlockedHeadMajorLayout`.
    pub fn new(
        head_dim: u32,
        num_kv_heads: u32,
        max_pages_per_head: u32,
        format: KVQuantFormat,
        rolling_window_pages: Option<u32>,
    ) -> Self {
        assert!(head_dim > 0 && head_dim.is_multiple_of(32), "head_dim must be a positive multiple of 32");
        assert!(num_kv_heads > 0, "num_kv_heads must be positive");
        assert!(max_pages_per_head > 0, "max_pages_per_head must be positive");
        if let KVQuantFormat::AsymmetricWht {
            k_bits,
            v_bits,
        } = format
        {
            assert_eq!(k_bits, 8, "AsymmetricWht requires k_bits == 8");
            assert!(matches!(v_bits, 3 | 4 | 8), "AsymmetricWht requires v_bits in {{3, 4, 8}}");
        }
        Self {
            head_dim,
            num_kv_heads,
            max_pages_per_head,
            format,
            rolling_window_pages,
        }
    }

    /// Bytes of packed K codes per token.
    pub const fn k_code_bytes_per_token(&self) -> usize {
        let dim = self.head_dim as usize;
        match self.format {
            KVQuantFormat::Int8Wht => dim,
            KVQuantFormat::Nvfp4 | KVQuantFormat::Nvfp4Wht => dim / 2,
            KVQuantFormat::Bf16 => dim * size_of::<bf16>(),
            KVQuantFormat::AsymmetricWht {
                k_bits,
                ..
            } => (dim * k_bits as usize) / 8,
        }
    }

    /// Bytes of K scales per token.
    pub const fn k_scale_bytes_per_token(&self) -> usize {
        match self.format {
            KVQuantFormat::Int8Wht
            | KVQuantFormat::AsymmetricWht {
                ..
            } => size_of::<bf16>(),
            KVQuantFormat::Nvfp4 | KVQuantFormat::Nvfp4Wht => self.head_dim as usize / 16,
            KVQuantFormat::Bf16 => 0,
        }
    }

    /// Total bytes per token for K (codes + scales).
    pub const fn k_bytes_per_token(&self) -> usize {
        self.k_code_bytes_per_token() + self.k_scale_bytes_per_token()
    }

    /// Bytes of packed V codes per token.
    pub const fn v_code_bytes_per_token(&self) -> usize {
        let dim = self.head_dim as usize;
        match self.format {
            KVQuantFormat::Int8Wht => dim,
            KVQuantFormat::Nvfp4 | KVQuantFormat::Nvfp4Wht => dim / 2,
            KVQuantFormat::Bf16 => dim * size_of::<bf16>(),
            KVQuantFormat::AsymmetricWht {
                v_bits,
                ..
            } => (dim * v_bits as usize) / 8,
        }
    }

    /// Bytes of V scales (+ zero/min for asymmetric modes) per token.
    pub const fn v_scale_bytes_per_token(&self) -> usize {
        match self.format {
            KVQuantFormat::Int8Wht => size_of::<bf16>(),
            KVQuantFormat::Nvfp4 | KVQuantFormat::Nvfp4Wht => self.head_dim as usize / 16,
            KVQuantFormat::Bf16 => 0,
            KVQuantFormat::AsymmetricWht {
                ..
            } => 2 * size_of::<bf16>(),
        }
    }

    /// Total bytes per token for V (codes + scales/zeros).
    pub const fn v_bytes_per_token(&self) -> usize {
        self.v_code_bytes_per_token() + self.v_scale_bytes_per_token()
    }

    /// Computes 16-byte-aligned region offsets packing K codes, V codes, K scales, and V scales
    /// into a single unified 256 KiB page per `(kv_head, page_idx)`.
    ///
    /// `tokens_per_page` is always rounded down to a multiple of [`QSA_BLOCK_TOKENS`] so 4-token
    /// QSA blocks never straddle page boundaries.
    pub fn unified_page_offsets(&self) -> UnifiedPageOffsets {
        let align16 = |x: usize| (x + PAGE_REGION_ALIGN - 1) & !(PAGE_REGION_ALIGN - 1);
        let kc = self.k_code_bytes_per_token();
        let vc = self.v_code_bytes_per_token();
        let ks = self.k_scale_bytes_per_token();
        let vs = self.v_scale_bytes_per_token();
        let raw_tot = kc + vc + ks + vs;
        let mut tpp = ((SPARSE_PAGE_BYTES / raw_tot) as u32) & !(QSA_BLOCK_TOKENS - 1);
        while tpp > 0 {
            let k_code_off = 0;
            let v_code_off = align16(k_code_off + tpp as usize * kc);
            let k_scale_off = align16(v_code_off + tpp as usize * vc);
            let v_scale_off = align16(k_scale_off + tpp as usize * ks);
            let used_bytes = v_scale_off + tpp as usize * vs;
            if used_bytes <= SPARSE_PAGE_BYTES {
                return UnifiedPageOffsets {
                    tokens_per_page: tpp,
                    k_code_off,
                    v_code_off,
                    k_scale_off,
                    v_scale_off,
                    used_bytes,
                };
            }
            tpp -= QSA_BLOCK_TOKENS;
        }
        panic!("head_dim {} too large for 256 KiB unified page", self.head_dim);
    }

    /// Builds the GPU-facing [`UnifiedPageMeta`] descriptor matching `paged_kv.metal`.
    pub fn unified_page_meta(&self) -> UnifiedPageMeta {
        let offsets = self.unified_page_offsets();
        UnifiedPageMeta {
            tokens_per_page: offsets.tokens_per_page,
            blocks_per_page: offsets.tokens_per_page / QSA_BLOCK_TOKENS,
            max_pages_per_head: self.max_pages_per_head,
            k_code_off: offsets.k_code_off as u32,
            v_code_off: offsets.v_code_off as u32,
            k_scale_off: offsets.k_scale_off as u32,
            v_scale_off: offsets.v_scale_off as u32,
            k_code_bytes_tok: self.k_code_bytes_per_token() as u32,
            v_code_bytes_tok: self.v_code_bytes_per_token() as u32,
            k_scale_bytes_tok: self.k_scale_bytes_per_token() as u32,
            v_scale_bytes_tok: self.v_scale_bytes_per_token() as u32,
        }
    }

    /// Size in bytes of the BF16 sink sidecar: `[num_kv_heads, 4 tokens, 2 (K,V), head_dim]` in BF16.
    pub const fn bf16_sink_buffer_bytes(&self) -> usize {
        self.num_kv_heads as usize * PAGED_BF16_SINK_TOKENS as usize * 2 * self.head_dim as usize * size_of::<bf16>()
    }

    /// Size in bytes of the FP32 K-mean smoothing sidecar: `[num_kv_heads, head_dim]` in F32.
    pub const fn k_mean_buffer_bytes(&self) -> usize {
        self.num_kv_heads as usize * self.head_dim as usize * size_of::<f32>()
    }

    /// Number of tokens stored in one 256 KiB page per head (always a multiple of 4).
    pub fn tokens_per_page(&self) -> u32 {
        let max_token_bytes = self.k_bytes_per_token().max(self.v_bytes_per_token());
        ((SPARSE_PAGE_BYTES / max_token_bytes) as u32) & !(QSA_BLOCK_TOKENS - 1)
    }

    /// Number of 4-token QSA blocks stored in one 256 KiB page.
    pub fn blocks_per_page(&self) -> u32 {
        self.tokens_per_page() / QSA_BLOCK_TOKENS
    }

    /// Byte offset within a K page where per-token K scales begin.
    pub fn k_scales_page_offset(&self) -> usize {
        self.tokens_per_page() as usize * self.k_code_bytes_per_token()
    }

    /// Byte offset within a V page where per-token V scales begin.
    pub fn v_scales_page_offset(&self) -> usize {
        self.tokens_per_page() as usize * self.v_code_bytes_per_token()
    }

    /// Virtual byte stride reserved per `kv_head`.
    pub const fn head_stride_bytes(&self) -> usize {
        self.max_pages_per_head as usize * SPARSE_PAGE_BYTES
    }

    /// Total virtual buffer size in bytes across all `num_kv_heads`.
    pub const fn total_buffer_bytes(&self) -> usize {
        self.num_kv_heads as usize * self.head_stride_bytes()
    }

    /// Byte offset of `token_idx`'s K codes inside the head-major paged K buffer.
    pub fn k_page_offset(
        &self,
        kv_head: u32,
        token_idx: u32,
    ) -> usize {
        let tpp = self.tokens_per_page();
        let page = token_idx / tpp;
        let tok_in_page = token_idx % tpp;
        assert!(kv_head < self.num_kv_heads, "kv_head {} out of bounds", kv_head);
        assert!(page < self.max_pages_per_head, "page {} >= max_pages_per_head {}", page, self.max_pages_per_head);
        kv_head as usize * self.head_stride_bytes()
            + page as usize * SPARSE_PAGE_BYTES
            + tok_in_page as usize * self.k_code_bytes_per_token()
    }

    /// Byte offset of `token_idx`'s K scale(s) inside the head-major paged K buffer.
    pub fn k_scale_offset(
        &self,
        kv_head: u32,
        token_idx: u32,
    ) -> usize {
        let tpp = self.tokens_per_page();
        let page = token_idx / tpp;
        let tok_in_page = token_idx % tpp;
        assert!(kv_head < self.num_kv_heads, "kv_head {} out of bounds", kv_head);
        assert!(page < self.max_pages_per_head, "page {} >= max_pages_per_head {}", page, self.max_pages_per_head);
        kv_head as usize * self.head_stride_bytes()
            + page as usize * SPARSE_PAGE_BYTES
            + self.k_scales_page_offset()
            + tok_in_page as usize * self.k_scale_bytes_per_token()
    }

    /// Byte offset of `token_idx`'s V codes inside the head-major paged V buffer.
    pub fn v_page_offset(
        &self,
        kv_head: u32,
        token_idx: u32,
    ) -> usize {
        let tpp = self.tokens_per_page();
        let page = token_idx / tpp;
        let tok_in_page = token_idx % tpp;
        assert!(kv_head < self.num_kv_heads, "kv_head {} out of bounds", kv_head);
        assert!(page < self.max_pages_per_head, "page {} >= max_pages_per_head {}", page, self.max_pages_per_head);
        kv_head as usize * self.head_stride_bytes()
            + page as usize * SPARSE_PAGE_BYTES
            + tok_in_page as usize * self.v_code_bytes_per_token()
    }

    /// Byte offset of `token_idx`'s V scale(s) inside the head-major paged V buffer.
    pub fn v_scale_offset(
        &self,
        kv_head: u32,
        token_idx: u32,
    ) -> usize {
        let tpp = self.tokens_per_page();
        let page = token_idx / tpp;
        let tok_in_page = token_idx % tpp;
        assert!(kv_head < self.num_kv_heads, "kv_head {} out of bounds", kv_head);
        assert!(page < self.max_pages_per_head, "page {} >= max_pages_per_head {}", page, self.max_pages_per_head);
        kv_head as usize * self.head_stride_bytes()
            + page as usize * SPARSE_PAGE_BYTES
            + self.v_scales_page_offset()
            + tok_in_page as usize * self.v_scale_bytes_per_token()
    }

    /// Returns the half-open page index range `[first_active, end_active)` needed for `(prefix_len, suffix_len, window)`.
    pub fn active_page_indices(
        &self,
        prefix_len: u32,
        suffix_len: u32,
        window: Option<u32>,
    ) -> Range<u32> {
        let total = prefix_len + suffix_len;
        if total == 0 {
            return 0..0;
        }
        let tpp = self.tokens_per_page();
        let end_page = (total - 1) / tpp + 1;
        assert!(
            end_page <= self.max_pages_per_head,
            "active end_page {} exceeds max_pages_per_head {}",
            end_page,
            self.max_pages_per_head
        );
        let oldest_visible = match window {
            Some(w) if w > 0 => prefix_len.saturating_sub(w - 1),
            Some(_) => prefix_len,
            None => 0,
        };
        let mut first_page = oldest_visible / tpp;
        if let Some(max_pages) = self.rolling_window_pages
            && max_pages > 0
        {
            first_page = first_page.max(end_page.saturating_sub(max_pages));
        }
        first_page..end_page
    }

    /// Virtual byte range of currently active pages for `kv_head`.
    pub fn active_page_range_for_head(
        &self,
        kv_head: u32,
        prefix_len: u32,
        suffix_len: u32,
        window: Option<u32>,
    ) -> Range<usize> {
        assert!(kv_head < self.num_kv_heads, "kv_head {} out of bounds", kv_head);
        let pages = self.active_page_indices(prefix_len, suffix_len, window);
        let head_base = kv_head as usize * self.head_stride_bytes();
        (head_base + pages.start as usize * SPARSE_PAGE_BYTES)..(head_base + pages.end as usize * SPARSE_PAGE_BYTES)
    }

    /// Virtual byte range of retired pages for `kv_head` that can be unmapped via `SparseBuffer::unmap_range`.
    pub fn retired_page_range_for_head(
        &self,
        kv_head: u32,
        prefix_len: u32,
        suffix_len: u32,
        window: Option<u32>,
    ) -> Range<usize> {
        assert!(kv_head < self.num_kv_heads, "kv_head {} out of bounds", kv_head);
        let pages = self.active_page_indices(prefix_len, suffix_len, window);
        let head_base = kv_head as usize * self.head_stride_bytes();
        head_base..(head_base + pages.start as usize * SPARSE_PAGE_BYTES)
    }
}

/// Configuration for `PagedKVPrepare` and `PagedSplitKAttention` kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PagedAttentionConfig {
    pub layout: PageBlockedHeadMajorLayout,
    pub num_q_heads: u32,
    pub data_type: DataType,
    pub is_causal: bool,
    pub sliding_window_size: Option<u32>,
    pub scale: Option<f32>,
    pub has_sinks: bool,
}
