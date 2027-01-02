#include <metal_stdlib>
#include "../activation/activations.h"
#include "../common/dsl.h"
#include "../generated/kv_page_layout.h"

using namespace metal;

// Single-token causal conv1d with SiLU, in-place.
template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(DeltaNetConvUpdate)(
    device const float* conv_weight,
    device const float* bias OPTIONAL(has_bias),
    device T* in_out,
    device float* state,
    constant const uint& kernel_size,
    constant const uint& conv_dim,
    constant const uint& state_stride,
    const bool has_bias SPECIALIZE,
    const uint channel_idx AXIS(conv_dim, 256)
) {
  const uint tap_count = kernel_size - 1;
  const uint state_offset = channel_idx * state_stride;
  const device float* weight_row = conv_weight + channel_idx * kernel_size;

  float x = float(in_out[channel_idx]);

  float acc = has_bias ? float(bias[channel_idx]) : 0.0f;

  for (uint tap = 0; tap < tap_count; ++tap) {
    acc += float(weight_row[tap]) * float(state[state_offset + tap]);
  }
  acc += float(weight_row[tap_count]) * x;

  in_out[channel_idx] = static_cast<T>(activate_silu(acc));

  for (uint tap = 0; tap + 1 < tap_count; ++tap) {
    state[state_offset + tap] = state[state_offset + tap + 1];
  }
  state[state_offset + tap_count - 1] = x;
}

// Batched 1-token-per-sequence causal conv1d with SiLU, in-place, indexing per-slot state
// via `seq_meta[seq_idx].gdn_slot_idx` inside a contiguous `[MAX_SLOTS, conv_dim, state_stride]` pool.
template <typename T>
VARIANTS(T, float, bfloat)
KERNEL(DeltaNetConvUpdateBatched)(
    device const float* conv_weight,
    device const float* bias OPTIONAL(has_bias),
    device T* in_out,
    device float* state_pool,
    const device uzu::kv_page_layout::BatchedSeqMeta* seq_meta,
    constant const uint& kernel_size,
    constant const uint& conv_dim,
    constant const uint& state_stride,
    constant const uint& in_out_row_stride,
    constant const uint& num_seqs,
    const bool has_bias SPECIALIZE,
    const uint channel_idx AXIS(conv_dim, 256),
    const uint seq_idx AXIS(num_seqs, 1)
) {
  const uint tap_count = kernel_size - 1;
  const uint slot_idx = seq_meta[seq_idx].gdn_slot_idx;
  const size_t slot_base = size_t(slot_idx) * size_t(conv_dim) * size_t(state_stride);
  const size_t state_offset = slot_base + size_t(channel_idx) * size_t(state_stride);
  const size_t io_idx = size_t(seq_idx) * size_t(in_out_row_stride) + size_t(channel_idx);
  const device float* weight_row = conv_weight + size_t(channel_idx) * size_t(kernel_size);

  float x = float(in_out[io_idx]);
  float acc = has_bias ? float(bias[channel_idx]) : 0.0f;

  for (uint tap = 0; tap < tap_count; ++tap) {
    acc += float(weight_row[tap]) * float(state_pool[state_offset + tap]);
  }
  acc += float(weight_row[tap_count]) * x;

  in_out[io_idx] = static_cast<T>(activate_silu(acc));

  for (uint tap = 0; tap + 1 < tap_count; ++tap) {
    state_pool[state_offset + tap] = state_pool[state_offset + tap + 1];
  }
  state_pool[state_offset + tap_count - 1] = x;
}
