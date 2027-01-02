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

// Per-sequence metadata packed into the `.storageModeShared` constant ring for batched decode (`N = 2..=4`).
typedef struct {
  uint32_t seq_id;
  uint32_t rope_pos;
  // Prefix length already stored in KV before the current decode token.
  uint32_t kv_len;
  // Base index into the flat logical-to-physical `page_table` buffer for this sequence.
  uint32_t page_table_offset;
  uint32_t gdn_slot_idx;
  uint32_t ngram_slot_idx;
  // Base index into `selected_blocks` for sparse QSA attention (when `kv_len > 2048`).
  uint32_t sparse_blocks_offset;
  uint32_t _pad;
} BatchedSeqMeta;
} // namespace uzu::kv_page_layout
