use bytemuck::{AnyBitPattern, NoUninit};

/// Byte layout metadata for a unified 256 KiB page shared between Rust and Metal kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, NoUninit)]
#[repr(C)]
pub struct UnifiedPageMeta {
    pub tokens_per_page: u32,
    pub blocks_per_page: u32,
    pub max_pages_per_head: u32,
    pub k_code_off: u32,
    pub v_code_off: u32,
    pub k_scale_off: u32,
    pub v_scale_off: u32,
    pub k_code_bytes_tok: u32,
    pub v_code_bytes_tok: u32,
    pub k_scale_bytes_tok: u32,
    pub v_scale_bytes_tok: u32,
}

/// Per-sequence metadata packed into the `.storageModeShared` constant ring for batched decode (`N = 2..=4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, NoUninit, AnyBitPattern)]
#[repr(C)]
pub struct BatchedSeqMeta {
    pub seq_id: u32,
    pub rope_pos: u32,
    /// Prefix length already stored in KV before the current decode token.
    pub kv_len: u32,
    /// Base index into the flat logical-to-physical `page_table` buffer for this sequence.
    pub page_table_offset: u32,
    pub gdn_slot_idx: u32,
    pub ngram_slot_idx: u32,
    /// Base index into `selected_blocks` for sparse QSA attention (when `kv_len > 2048`).
    pub sparse_blocks_offset: u32,
    pub _pad: u32,
}
