#![allow(dead_code)]

use std::ops::Range;

use half::bf16;

use crate::data_type::DataType;

/// Hardware sparse page size on Apple Silicon (256 KiB).
pub const SPARSE_PAGE_BYTES: usize = 262_144;

/// Number of tokens in one QSA compressed block.
pub const QSA_BLOCK_TOKENS: u32 = 4;

/// KV cache quantization format stored inside `PageBlockedHeadMajorLayout` pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KVQuantFormat {
    /// Symmetric per-token Int8 with Walsh-Hadamard rotation.
    Int8Wht,
    /// NVFP4 (E2M1 4-bit codes + F8E4M3 group-16 scales), no rotation.
    Nvfp4,
    /// Asymmetric WHT-rotated KV: K uses Q8_0 (`k_bits == 8`), V uses unsigned Q3/Q4/Q8 (`v_bits in {3, 4, 8}`).
    AsymmetricWht {
        k_bits: u8,
        v_bits: u8,
    },
}

impl KVQuantFormat {
    /// Returns the Metal `KV_MODE` specialization constant for formats implemented in `paged_kv.metal`.
    /// Metal specializations are NVFP4, K8V4, K8V3, and Int8Wht. K8V8 remains
    /// unsupported by the paged shader.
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
            _ => None,
        }
    }

    /// Whether this format applies Walsh-Hadamard + sign rotation on Q/K/V/O.
    pub const fn uses_wht(&self) -> bool {
        matches!(self, Self::Int8Wht | Self::AsymmetricWht { .. })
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
            KVQuantFormat::Nvfp4 => dim / 2,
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
            KVQuantFormat::Nvfp4 => self.head_dim as usize / 16,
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
            KVQuantFormat::Nvfp4 => dim / 2,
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
            KVQuantFormat::Nvfp4 => self.head_dim as usize / 16,
            KVQuantFormat::AsymmetricWht {
                ..
            } => 2 * size_of::<bf16>(),
        }
    }

    /// Total bytes per token for V (codes + scales/zeros).
    pub const fn v_bytes_per_token(&self) -> usize {
        self.v_code_bytes_per_token() + self.v_scale_bytes_per_token()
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
