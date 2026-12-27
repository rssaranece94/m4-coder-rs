use bytemuck::NoUninit;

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
