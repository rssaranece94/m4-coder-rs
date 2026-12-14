#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/microfloat.h"
#include "../common/thread_context.h"
#include "../hadamard_transform/hadamard_transform.h"
#include "kv_layout.h"
#include "rope.h"
#include "../generated/qkv_norm.h"
#include "../generated/rope.h"
#include "../generated/trie.h"
#include "../vision/patch_grid.h"

using namespace metal;
namespace kv_layout = uzu::kv_layout;
using uzu::rope::RoPEKind;

#define FP8_SCORE_THREADS_PER_TG 256
UZU_CONST uint FP8_SCORE_SIMDGROUPS = FP8_SCORE_THREADS_PER_TG / METAL_SIMD_SIZE;

namespace uzu {

// Pure ALU float -> OCP F8E4M3 (bias=7, clamp to [-448.0, 448.0], exact RNE subnormal + normal rounding).
METAL_FUNC uchar float_to_e4m3(float v) {
  const uint bits = as_type<uint>(v);
  const uint sign = (bits >> 24) & 0x80u;
  const uint abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u) {
    return uchar(sign | 0x7Fu);
  }
  if (abs_bits >= 0x43E00000u) {
    return uchar(sign | 0x7Eu);
  }
  uint mag;
  if (abs_bits < 0x3C800000u) {
    mag = as_type<uint>(as_type<float>(abs_bits) + 16384.0f) - 0x46800000u;
  } else {
    const uint shifted = abs_bits - (120u << 23);
    const uint lsb = (shifted >> 20) & 1u;
    mag = (shifted + 0x7FFFFu + lsb) >> 20;
  }
  return uchar(sign | mag);
}

// Vectorized 4-element float4 -> packed F8E4M3x4 uint.
METAL_FUNC uint float4_to_e4m3x4(float4 v) {
  const uint4 bits = as_type<uint4>(v);
  const uint4 sign = (bits >> 24) & 0x80u;
  const uint4 abs_bits = bits & 0x7FFFFFFFu;
  const uint4 subnorm_mag = as_type<uint4>(as_type<float4>(abs_bits) + 16384.0f) - 0x46800000u;
  const uint4 shifted = abs_bits - (120u << 23);
  const uint4 norm_mag = (shifted + 0x7FFFFu + ((shifted >> 20) & 1u)) >> 20;
  uint4 mag = select(norm_mag, subnorm_mag, abs_bits < 0x3C800000u);
  mag = select(mag, uint4(0x7Eu), abs_bits >= 0x43E00000u);
  mag = select(mag, uint4(0x7Fu), abs_bits > 0x7F800000u);
  const uint4 bytes = sign | mag;
  return bytes.x | (bytes.y << 8) | (bytes.z << 16) | (bytes.w << 24);
}

} // namespace uzu

template <typename T>
METAL_FUNC T fp8_prepare_norm(
    T value,
    uint channel,
    float row_scale,
    const device float* scales,
    bool has_scales,
    bool enabled,
    bool full_layer,
    float scale_offset
) {
  if (!enabled) {
    return value;
  }
  const float normalized = float(value) * row_scale;
  if (!has_scales) {
    return T(normalized);
  }
  const float scale = scales[channel] + scale_offset;
  if (full_layer) {
    return T(normalized * scale);
  }
  return T(T(normalized) * T(scale));
}

template <typename ElementT, uint HEAD_DIM>
VARIANTS(ElementT, bfloat, float)
VARIANTS(HEAD_DIM, 128)
KERNEL(IndexerPrepareFp8)(
    const device ElementT* qkvg, // [token, input_row_stride]
    device uint8_t* q_fp8 OPTIONAL(has_queries),
    device uint8_t* k_fp8,
    const device float* rope_inverse_frequencies OPTIONAL(rope_kind != RoPEKind::None),
    const device float* query_norm_scales OPTIONAL(has_query_norm_scales),
    const device float* key_norm_scales OPTIONAL(has_key_norm_scales),
    const device int* block_token_rows,
    device ElementT* raw_keys,
    const constant uzu::qkv_norm::QKVNormParams& norm_params,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& rope_dim OPTIONAL(rope_kind != RoPEKind::None),
    const constant float& rope_scale OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& rope_position_offset OPTIONAL(rope_kind != RoPEKind::None),
    const constant uzu::rope::RoPEGridParams& rope_grid
        OPTIONAL(rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid),
    const constant uint32_t& kv_token_offset,
    const constant uint32_t& input_row_stride,
    const constant uint32_t& suffix_length,
    const constant uint32_t& prefix_tokens,
    const device uzu::trie::TrieNode* trie OPTIONAL(has_trie),
    device uint* raw_rope_coordinates
        OPTIONAL(rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid),
    const RoPEKind rope_kind SPECIALIZE,
    const bool has_queries SPECIALIZE,
    const bool has_query_norm_scales SPECIALIZE,
    const bool has_key_norm_scales SPECIALIZE,
    const uint32_t compression_ratio SPECIALIZE,
    const bool has_trie SPECIALIZE,
    threadgroup float pooled_key[HEAD_DIM],
    const uint32_t token_idx GROUPS(suffix_length),
    const uint32_t head_idx GROUPS(num_q_heads + 1),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const ushort lane_index = ushort(lane);
  const bool is_query = has_queries && head_idx < num_q_heads;
  const bool is_key = !is_query;
  const size_t query_row = is_query ? size_t(head_idx) * suffix_length + token_idx : 0;

  const uint token_height = has_trie ? trie[token_idx].height : token_idx;
  const device ElementT* head = qkvg + size_t(token_idx) * input_row_stride + size_t(head_idx) * HEAD_DIM;
  const uint norm_index = is_query ? 0 : 1;
  const uint32_t norm_op = norm_params.op[norm_index];
  const bool norm_enabled = norm_op != uint32_t(uzu::qkv_norm::QKVL2Op::None);
  const bool norm_full_layer = norm_params.full_layer[norm_index];
  const float norm_scale_offset = norm_params.scale_offset[norm_index];
  const bool has_scales = is_query ? has_query_norm_scales : has_key_norm_scales;
  const device float* norm_scales = nullptr;
  if (has_scales) {
    norm_scales = is_query ? query_norm_scales : key_norm_scales;
  }
  const bool has_mrope = rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid;

  if (is_key) {
    const uint tail_rows = compression_ratio - 1;
    if (has_mrope && lane == 0) {
      const uint3 coordinates = mrope_coordinates(rope_grid, rope_position_offset, token_height);
      for (uint axis = 0; axis < 3; ++axis) {
        raw_rope_coordinates[(tail_rows + token_idx) * 3 + axis] = coordinates[axis];
      }
    }
    const uint block_start = prefix_tokens - prefix_tokens % compression_ratio;
    const uint position = prefix_tokens + token_height;
    const bool completes_block = (position + 1) % compression_ratio == 0;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const uint channel = lane * VALUES_PER_LANE + v;
      raw_keys[size_t(tail_rows + token_idx) * HEAD_DIM + channel] = head[channel];
      if (!completes_block) {
        k_fp8[size_t(kv_token_offset + token_idx) * HEAD_DIM + channel] = 0;
      }
    }
    if (!completes_block) {
      return;
    }
    float sums[VALUES_PER_LANE] = {};
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < compression_ratio; ++i) {
      const uint slot = uint(block_token_rows[token_idx * compression_ratio + i]);
      const device ElementT* row =
          slot >= prefix_tokens ? qkvg + size_t(slot - prefix_tokens) * input_row_stride + size_t(head_idx) * HEAD_DIM
                                : raw_keys + size_t(slot - block_start) * HEAD_DIM;
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
        sums[v] += float(row[lane * VALUES_PER_LANE + v]);
      }
    }
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      pooled_key[lane * VALUES_PER_LANE + v] = float(ElementT(sums[v] / compression_ratio));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const auto input = [&](uint channel) { return is_key ? ElementT(pooled_key[channel]) : head[channel]; };
  float row_scale = 1.0f;
  if (norm_enabled) {
    float sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint base = lane * 4; base < HEAD_DIM; base += METAL_SIMD_SIZE * 4) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < 4; ++i) {
        const float value = float(input(base + i));
        sum += value * value;
      }
    }
    const float sum_sq = simd_sum(sum);
    const float epsilon = norm_params.epsilon[norm_index];
    row_scale = norm_op == uint32_t(uzu::qkv_norm::QKVL2Op::Clip)
                    ? min(1.0f, norm_params.clip_threshold[norm_index] / (sqrt(sum_sq) + epsilon))
                    : rsqrt(sum_sq / float(HEAD_DIM) + epsilon);
  }

  const bool has_rope = rope_kind != RoPEKind::None;
  uint32_t rope_position = !has_rope ? 0
                           : is_key
                               ? max(prefix_tokens + token_height + 1, compression_ratio) - compression_ratio
                               : rope_position_offset + token_height;
  uint32_t grid_row = 0;
  uint32_t grid_column = 0;
  if (has_mrope) {
    const bool is_cached_block_start = is_key && rope_position < prefix_tokens;
    const uint3 coordinates = is_cached_block_start
                                  ? uint3(raw_rope_coordinates[0], raw_rope_coordinates[1], raw_rope_coordinates[2])
                                  : mrope_coordinates(
                                        rope_grid,
                                        rope_position_offset,
                                        is_key ? rope_position - prefix_tokens : token_height
                                    );
    rope_position = coordinates.x;
    grid_column = coordinates.y;
    grid_row = coordinates.z;
  }

  float values[VALUES_PER_LANE];
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    const uint32_t channel = value_index * METAL_SIMD_SIZE + lane_index;
    ElementT element = fp8_prepare_norm(
        input(channel),
        channel,
        row_scale,
        norm_scales,
        has_scales,
        norm_enabled,
        norm_full_layer,
        norm_scale_offset
    );
    if (has_rope && channel < rope_dim) {
      const uint half_dim = rope_dim / 2;
      const uint paired_channel = channel < half_dim ? channel + half_dim : channel - half_dim;
      const float paired = float(fp8_prepare_norm(
          input(paired_channel),
          paired_channel,
          row_scale,
          norm_scales,
          has_scales,
          norm_enabled,
          norm_full_layer,
          norm_scale_offset
      ));

      uint32_t position = rope_position;
      if (has_mrope) {
        position += mrope_axis_offset(
            channel % half_dim,
            half_dim,
            grid_row,
            grid_column,
            rope_grid.height_pairs,
            rope_grid.width_pairs,
            rope_kind == RoPEKind::InterleavedGrid
        );
      }
      element = ElementT(
          rope_rotate(float(element), paired, rope_inverse_frequencies, rope_scale, position, channel, rope_dim)
      );
    }
    values[value_index] = float(element);
  }

  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    values[value_index] *= kv_layout::rotation_sign(value_index * METAL_SIMD_SIZE + lane_index);
  }
  hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane_index, values);

  const size_t out_row = is_query ? query_row : size_t(kv_token_offset + token_idx);
  device uint8_t* out = (is_query ? q_fp8 : k_fp8) + out_row * HEAD_DIM;
  METAL_PRAGMA_UNROLL
  for (ushort value_index = 0; value_index < VALUES_PER_LANE; ++value_index) {
    const uint32_t channel = value_index * METAL_SIMD_SIZE + lane_index;
    out[channel] = uzu::float_to_e4m3(values[value_index]);
  }
}

METAL_FUNC bool fp8_candidate_visible(
    uint key,
    uint query,
    uint prefix_tokens,
    uint cached_blocks,
    uint compression_ratio,
    bool is_trie,
    const device uzu::trie::TrieNode* trie
) {
  if (is_trie && key >= cached_blocks) {
    const auto node = trie[key - cached_blocks];
    return (prefix_tokens + node.height + 1) % compression_ratio == 0 && query >= node.trie_start &&
           query <= node.trie_end;
  }
  return key < (prefix_tokens + query + 1) / compression_ratio;
}

template <uint NUM_HEADS, uint HEAD_DIM, uint ROW_TILE, uint K_SPLITS>
VARIANTS(NUM_HEADS, 4)
VARIANTS(HEAD_DIM, 128)
VARIANTS(ROW_TILE, 1, 4)
VARIANTS(K_SPLITS, 1, 4)
KERNEL(IndexerScoreSplitKFp8)(
    const device uint8_t* query_fp8,
    const device uint8_t* key_fp8,
    device float4* partial_dots OPTIONAL(K_SPLITS > 1),
    device half* scores OPTIONAL(K_SPLITS == 1),
    const constant uint& first_row,
    const constant uint& row_count,
    const constant uint& query_rows,
    const constant uint& prefix_tokens,
    const constant uint& cached_block_row,
    const constant uint& blocks_per_group,
    const constant uint& candidate_blocks,
    const device uzu::trie::TrieNode* trie OPTIONAL(is_trie),
    const uint compression_ratio SPECIALIZE,
    const bool is_trie SPECIALIZE,
    threadgroup uint4 q_shared OPTIONAL(ROW_TILE > 1)[ROW_TILE * NUM_HEADS * (HEAD_DIM / 16)],
    const ThreadContext thread_context,
    const uint row_group_index GROUPS(row_count.div_ceil(ROW_TILE)),
    const uint block_group_index GROUPS(candidate_blocks.div_ceil(blocks_per_group)),
    const uint k_split_index GROUPS(K_SPLITS),
    const uint thread_index THREADS(FP8_SCORE_THREADS_PER_TG)
) {
  static_assert(NUM_HEADS == 4, "float4 head accumulator assumes 4 indexer heads");
  static_assert(HEAD_DIM % 16 == 0, "HEAD_DIM must be a multiple of 16 bytes for uint4 loads");
  constexpr uint CHUNKS = HEAD_DIM / 16;
  static_assert(CHUNKS % K_SPLITS == 0, "K_SPLITS must divide HEAD_DIM / 16");
  constexpr uint CHUNKS_PER_SPLIT = CHUNKS / K_SPLITS;
  constexpr uint KEYS_PER_STEP = METAL_SIMD_SIZE / CHUNKS_PER_SPLIT;

  const uint q_row_base = row_group_index * ROW_TILE;
  if (q_row_base >= row_count) {
    return;
  }

  const uint chunk_in_split = thread_context.simd_lane_id & (CHUNKS_PER_SPLIT - 1);
  const uint key_in_step = thread_context.simd_lane_id / CHUNKS_PER_SPLIT;
  const uint chunk = k_split_index * CHUNKS_PER_SPLIT + chunk_in_split;

  half4 q_reg[ROW_TILE == 1 ? NUM_HEADS : 1][4];
  if constexpr (ROW_TILE == 1) {
    METAL_PRAGMA_UNROLL
    for (ushort h = 0; h < NUM_HEADS; ++h) {
      const size_t head_row = size_t(h) * query_rows + first_row + q_row_base;
      const uint4 q_packed = *reinterpret_cast<const device uint4*>(query_fp8 + head_row * HEAD_DIM + chunk * 16);
      uzu::unpack_fp8_x16(q_packed, q_reg[h]);
    }
  } else {
    constexpr uint TOTAL_U4 = ROW_TILE * NUM_HEADS * CHUNKS;
    for (uint idx = thread_index; idx < TOTAL_U4; idx += FP8_SCORE_THREADS_PER_TG) {
      const uint c = idx % CHUNKS;
      const uint h = (idx / CHUNKS) % NUM_HEADS;
      const uint r = idx / (CHUNKS * NUM_HEADS);
      const uint q_row = min(q_row_base + r, row_count - 1);
      const size_t head_row = size_t(h) * query_rows + first_row + q_row;
      q_shared[idx] = *reinterpret_cast<const device uint4*>(query_fp8 + head_row * HEAD_DIM + c * 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint cached_blocks = prefix_tokens / compression_ratio;
  const auto key_slot = [&](uint candidate_block) {
    return candidate_block < cached_blocks ? cached_block_row + candidate_block
           : is_trie                       ? candidate_block - cached_blocks
                                           : (candidate_block + 1) * compression_ratio - 1 - prefix_tokens;
  };

  const uint group_key_base = block_group_index * blocks_per_group;
  const uint group_key_end = min(group_key_base + blocks_per_group, candidate_blocks);
  for (uint step_base = group_key_base + thread_context.simdgroup_index * KEYS_PER_STEP; step_base < group_key_end;
       step_base += FP8_SCORE_SIMDGROUPS * KEYS_PER_STEP) {
    const uint key = step_base + key_in_step;
    const uint slot = key_slot(min(key, candidate_blocks - 1));
    const uint4 k_packed = *reinterpret_cast<const device uint4*>(key_fp8 + size_t(slot) * HEAD_DIM + chunk * 16);
    half4 k_h[4];
    uzu::unpack_fp8_x16(k_packed, k_h);
    const float4 k_f0 = float4(k_h[0]);
    const float4 k_f1 = float4(k_h[1]);
    const float4 k_f2 = float4(k_h[2]);
    const float4 k_f3 = float4(k_h[3]);

    float4 dots[ROW_TILE];
    METAL_PRAGMA_UNROLL
    for (ushort r = 0; r < ROW_TILE; ++r) {
      dots[r] = float4(0.0f);
      METAL_PRAGMA_UNROLL
      for (ushort h = 0; h < NUM_HEADS; ++h) {
        half4 q_h[4];
        if constexpr (ROW_TILE == 1) {
          METAL_PRAGMA_UNROLL
          for (ushort j = 0; j < 4; ++j) {
            q_h[j] = q_reg[h][j];
          }
        } else {
          const uint4 q_u4 = q_shared[(size_t(r) * NUM_HEADS + h) * CHUNKS + chunk];
          uzu::unpack_fp8_x16(q_u4, q_h);
        }
        float d = dot(float4(q_h[0]), k_f0);
        d += dot(float4(q_h[1]), k_f1);
        d += dot(float4(q_h[2]), k_f2);
        d += dot(float4(q_h[3]), k_f3);
        dots[r][h] = d;
      }
      METAL_PRAGMA_UNROLL
      for (uint stride = CHUNKS_PER_SPLIT / 2; stride > 0; stride >>= 1) {
        dots[r] += simd_shuffle_xor(dots[r], stride);
      }
    }

    if (chunk_in_split == 0 && key < group_key_end) {
      METAL_PRAGMA_UNROLL
      for (ushort r = 0; r < ROW_TILE; ++r) {
        const uint q_row = q_row_base + r;
        if (q_row >= row_count) {
          continue;
        }
        const size_t cell = size_t(q_row) * candidate_blocks + key;
        if constexpr (K_SPLITS == 1) {
          const bool visible = fp8_candidate_visible(
              key,
              first_row + q_row,
              prefix_tokens,
              cached_blocks,
              compression_ratio,
              is_trie,
              trie
          );
          const float relu_sum =
              max(dots[r].x, 0.0f) + max(dots[r].y, 0.0f) + max(dots[r].z, 0.0f) + max(dots[r].w, 0.0f);
          scores[cell] = half(visible ? relu_sum : -INFINITY);
        } else {
          const size_t stride = size_t(row_count) * candidate_blocks;
          partial_dots[size_t(k_split_index) * stride + cell] = dots[r];
        }
      }
    }
  }
}

template <uint K_SPLITS>
VARIANTS(K_SPLITS, 4)
KERNEL(IndexerScoreReduceFp8)(
    const device float4* partial_dots,
    device half* scores,
    const constant uint& first_row,
    const constant uint& row_count,
    const constant uint& prefix_tokens,
    const constant uint& candidate_blocks,
    const device uzu::trie::TrieNode* trie OPTIONAL(is_trie),
    const uint compression_ratio SPECIALIZE,
    const bool is_trie SPECIALIZE,
    const uint element AXIS(row_count * candidate_blocks, 256)
) {
  const uint q_row = element / candidate_blocks;
  const uint key = element % candidate_blocks;
  const size_t cell = size_t(q_row) * candidate_blocks + key;
  const uint cached_blocks = prefix_tokens / compression_ratio;
  if (!fp8_candidate_visible(key, first_row + q_row, prefix_tokens, cached_blocks, compression_ratio, is_trie, trie)) {
    scores[cell] = half(-INFINITY);
    return;
  }
  const size_t stride = size_t(row_count) * candidate_blocks;
  float4 total = float4(0.0f);
  METAL_PRAGMA_UNROLL
  for (uint split = 0; split < K_SPLITS; ++split) {
    total += partial_dots[size_t(split) * stride + cell];
  }
  const float relu_sum = max(total.x, 0.0f) + max(total.y, 0.0f) + max(total.z, 0.0f) + max(total.w, 0.0f);
  scores[cell] = half(relu_sum);
}

KERNEL(IndexerCacheUpdateFp8)(
    device uint8_t* block_fp8,
    device bfloat* unpooled_keys,
    const constant uint* accepted_indices,
    const constant uint& accepted_count,
    const constant uint& prefix_tokens,
    const constant uint& cached_block_row,
    device uint* unpooled_rope_coordinates OPTIONAL(has_rope_coordinates),
    const uint head_dim SPECIALIZE,
    const uint compression_ratio SPECIALIZE,
    const bool has_rope_coordinates SPECIALIZE,
    const uint element AXIS(accepted_count * head_dim, 256)
) {
  const uint accepted_index = element / head_dim;
  const uint channel = element % head_dim;
  const uint draft_node = accepted_indices[accepted_index];
  const uint token_position = prefix_tokens + accepted_index;

  if ((token_position + 1) % compression_ratio == 0) {
    const uint block_row = cached_block_row + token_position / compression_ratio;
    block_fp8[size_t(block_row) * head_dim + channel] = block_fp8[size_t(draft_node) * head_dim + channel];
  }

  const uint partial_block_start = (prefix_tokens + accepted_count) / compression_ratio * compression_ratio;
  if (token_position >= partial_block_start) {
    const uint tail_row = token_position % compression_ratio;
    const uint draft_row = compression_ratio - 1 + draft_node;
    unpooled_keys[size_t(tail_row) * head_dim + channel] = unpooled_keys[size_t(draft_row) * head_dim + channel];
    if (has_rope_coordinates && channel < 3) {
      unpooled_rope_coordinates[tail_row * 3 + channel] = unpooled_rope_coordinates[draft_row * 3 + channel];
    }
  }
}
