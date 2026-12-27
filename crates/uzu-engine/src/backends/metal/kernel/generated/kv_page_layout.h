// Auto-generated from gpu_types/kv_page_layout - do not edit manually
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace uzu::kv_page_layout {
// Byte layout metadata for a unified 256 KiB page shared between Rust and Metal kernels.
typedef struct {
  uint32_t tokens_per_page;
  uint32_t blocks_per_page;
  uint32_t max_pages_per_head;
  uint32_t k_code_off;
  uint32_t v_code_off;
  uint32_t k_scale_off;
  uint32_t v_scale_off;
  uint32_t k_code_bytes_tok;
  uint32_t v_code_bytes_tok;
  uint32_t k_scale_bytes_tok;
  uint32_t v_scale_bytes_tok;
} UnifiedPageMeta;
} // namespace uzu::kv_page_layout
