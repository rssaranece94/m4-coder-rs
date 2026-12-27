#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/microfloat.h"
#include "../hadamard_transform/hadamard_transform.h"
#include "kv_layout.h"
#include "rope.h"
#include "../generated/kv_cache_update.h"
#include "../generated/kv_page_layout.h"
#include "../generated/qkv_norm.h"
#include "../generated/rope.h"
#include "../generated/trie.h"
#include "../common/sigmoid.h"

using namespace metal;
using uzu::rope::RoPEKind;

template <typename T>
VARIANTS(T, bfloat, float)
KERNEL(PagedApplyGate)(
    const device T* gate,
    device T* output,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& suffix_length,
    const constant uint32_t& head_dim,
    const constant uint32_t& gate_row_stride,
    const constant bool& per_head_gate,
    const uint32_t position AXIS(num_q_heads * suffix_length * head_dim, 256)
) {
  const uint32_t channel = position % head_dim;
  const uint32_t query = position / head_dim;
  const uint32_t q_head = query % num_q_heads;
  const uint32_t q_tok = query / num_q_heads;
  const uint32_t gate_channel = per_head_gate ? q_head : q_head * head_dim + channel;
  const size_t gate_offset = size_t(q_tok) * gate_row_stride + gate_channel;
  output[position] = T(sigmoid_gate(float(output[position]), float(gate[gate_offset])));
}

namespace {

constexpr constant size_t PAGE_BYTES = 262144ul;
constexpr constant uint QSA_BLOCK_TOKENS = 4u;
constexpr constant float SPARSE_V_EPS = 1e-4f;
constexpr constant float Q8_MAX = 127.0f;

template <typename T>
METAL_FUNC T paged_prepare_norm(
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

// Encode a positive float scale into OCP F8E4M3 (clamp nonzero to >= 0x01 so nonzero groups never collapse).
METAL_FUNC uchar float_to_e4m3_scale(float v) {
  if (!(v > 0.0f)) {
    return 0u;
  }
  v = min(v, 448.0f);
  if (v < (1.0f / 64.0f)) {
    const uint m = uint(rint(v * 512.0f));
    return uchar(clamp(m, 1u, 8u));
  }
  const uint bits = as_type<uint>(v);
  int exp = int((bits >> 23) & 0xFFu) - 127 + 7;
  const uint man_bits = bits & 0x007FFFFFu;
  const uint round_bit = 1u << 19;
  const uint lsb = (man_bits >> 20) & 1u;
  uint man = (man_bits + round_bit - 1u + lsb) >> 20;
  if (man >= 8u) {
    man = 0u;
    exp += 1;
  }
  if (exp >= 15) {
    exp = 15;
    man = min(man, 6u);
  }
  return uchar((exp << 3) | int(man));
}

// Encode normalized scalar into 4-bit E2M1 nibble.
METAL_FUNC uchar float_to_e2m1(float v) {
  const uchar sign = v < 0.0f ? 8u : 0u;
  const float a = fabs(v);
  uchar mag;
  if (a < 0.25f) {
    mag = 0u;
  } else if (a < 0.75f) {
    mag = 1u;
  } else if (a < 1.25f) {
    mag = 2u;
  } else if (a < 1.75f) {
    mag = 3u;
  } else if (a < 2.5f) {
    mag = 4u;
  } else if (a < 3.5f) {
    mag = 5u;
  } else if (a < 5.0f) {
    mag = 6u;
  } else {
    mag = 7u;
  }
  return sign | mag;
}

template <uint HEAD_DIM, uint KV_MODE, uint VALUES_PER_LANE>
METAL_FUNC void dequantize_nvfp4_lane(
    const device uchar* codes,
    const device uchar* scales,
    ushort lane,
    thread float (&out)[VALUES_PER_LANE]
) {
  constexpr ushort LANES_PER_G16 = 16u / VALUES_PER_LANE;
  const float s = float(uzu::e4m3_to_half(scales[lane / LANES_PER_G16]));
  if constexpr (VALUES_PER_LANE == 4) {
    const ushort packed = *reinterpret_cast<const device ushort*>(codes + lane * 2u);
    const ushort4 nibbles(packed & 0xFu, (packed >> 4) & 0xFu, (packed >> 8) & 0xFu, (packed >> 12) & 0xFu);
    const float4 vals = float4(uzu::fp4_to_half4(nibbles)) * s;
    out[0] = vals.x;
    out[1] = vals.y;
    out[2] = vals.z;
    out[3] = vals.w;
  } else {
    const uint packed = *reinterpret_cast<const device uint*>(codes + lane * 4u);
    half4 h0, h1;
    uzu::unpack_fp4_x8(packed, h0, h1);
    const float4 v0 = float4(h0) * s;
    const float4 v1 = float4(h1) * s;
    out[0] = v0.x;
    out[1] = v0.y;
    out[2] = v0.z;
    out[3] = v0.w;
    out[4] = v1.x;
    out[5] = v1.y;
    out[6] = v1.z;
    out[7] = v1.w;
  }
}

template <uint HEAD_DIM, uint KV_MODE, uint VALUES_PER_LANE>
METAL_FUNC void load_k_lane(
    const device uchar* k_pages,
    size_t head_page_base,
    uint tok_in_page,
    uint tokens_per_page,
    ushort lane,
    thread float (&k_vals)[VALUES_PER_LANE]
) {
  if constexpr (KV_MODE == 0) {
    constexpr size_t CODE_BYTES = HEAD_DIM / 2;
    constexpr size_t SCALE_BYTES = HEAD_DIM / 16;
    const device uchar* codes = k_pages + head_page_base + size_t(tok_in_page) * CODE_BYTES;
    const device uchar* scales =
        k_pages + head_page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * SCALE_BYTES;
    dequantize_nvfp4_lane<HEAD_DIM, KV_MODE, VALUES_PER_LANE>(codes, scales, lane, k_vals);
  } else {
    constexpr size_t CODE_BYTES = HEAD_DIM;
    const device int8_t* codes =
        reinterpret_cast<const device int8_t*>(k_pages + head_page_base + size_t(tok_in_page) * CODE_BYTES);
    const device bfloat* scale_ptr = reinterpret_cast<const device bfloat*>(
        k_pages + head_page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * sizeof(bfloat)
    );
    const float s = float(*scale_ptr);
    if constexpr (VALUES_PER_LANE == 4) {
      const char4 c = *reinterpret_cast<const device char4*>(codes + lane * 4u);
      const float4 v = float4(c) * s;
      k_vals[0] = v.x;
      k_vals[1] = v.y;
      k_vals[2] = v.z;
      k_vals[3] = v.w;
    } else {
      const char4 c0 = *reinterpret_cast<const device char4*>(codes + lane * 8u);
      const char4 c1 = *reinterpret_cast<const device char4*>(codes + lane * 8u + 4u);
      const float4 v0 = float4(c0) * s;
      const float4 v1 = float4(c1) * s;
      k_vals[0] = v0.x;
      k_vals[1] = v0.y;
      k_vals[2] = v0.z;
      k_vals[3] = v0.w;
      k_vals[4] = v1.x;
      k_vals[5] = v1.y;
      k_vals[6] = v1.z;
      k_vals[7] = v1.w;
    }
  }
}

template <uint HEAD_DIM, uint KV_MODE, uint VALUES_PER_LANE>
METAL_FUNC void accumulate_v_lane(
    const device uchar* v_pages,
    size_t head_page_base,
    uint tok_in_page,
    uint tokens_per_page,
    ushort lane,
    float prob,
    thread float (&acc)[VALUES_PER_LANE]
) {
  if constexpr (KV_MODE == 0) {
    constexpr size_t CODE_BYTES = HEAD_DIM / 2;
    constexpr size_t SCALE_BYTES = HEAD_DIM / 16;
    const device uchar* codes = v_pages + head_page_base + size_t(tok_in_page) * CODE_BYTES;
    const device uchar* scales =
        v_pages + head_page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * SCALE_BYTES;
    float v_vals[VALUES_PER_LANE];
    dequantize_nvfp4_lane<HEAD_DIM, KV_MODE, VALUES_PER_LANE>(codes, scales, lane, v_vals);
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      acc[v] = fma(prob, v_vals[v], acc[v]);
    }
  } else if constexpr (KV_MODE == 1) {
    constexpr size_t CODE_BYTES = HEAD_DIM / 2;
    const device uchar* codes = v_pages + head_page_base + size_t(tok_in_page) * CODE_BYTES;
    const device bfloat* scale_ptr = reinterpret_cast<const device bfloat*>(
        v_pages + head_page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * 4ul
    );
    const float s = float(scale_ptr[0]);
    const float z = float(scale_ptr[1]);
    if constexpr (VALUES_PER_LANE == 4) {
      const ushort packed = *reinterpret_cast<const device ushort*>(codes + lane * 2u);
      const float4 v_vals = z + s * float4(
                                        float(packed & 0xFu),
                                        float((packed >> 4) & 0xFu),
                                        float((packed >> 8) & 0xFu),
                                        float((packed >> 12) & 0xFu)
                                    );
      acc[0] = fma(prob, v_vals.x, acc[0]);
      acc[1] = fma(prob, v_vals.y, acc[1]);
      acc[2] = fma(prob, v_vals.z, acc[2]);
      acc[3] = fma(prob, v_vals.w, acc[3]);
    } else {
      const uint packed = *reinterpret_cast<const device uint*>(codes + lane * 4u);
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < 8; ++v) {
        const float q = float((packed >> (4u * v)) & 0xFu);
        acc[v] = fma(prob, fma(s, q, z), acc[v]);
      }
    }
  } else if constexpr (KV_MODE == 3) {
    constexpr size_t CODE_BYTES = HEAD_DIM;
    const device int8_t* codes =
        reinterpret_cast<const device int8_t*>(v_pages + head_page_base + size_t(tok_in_page) * CODE_BYTES);
    const device bfloat* scale_ptr = reinterpret_cast<const device bfloat*>(
        v_pages + head_page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * sizeof(bfloat)
    );
    const float s = float(*scale_ptr);
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      acc[v] = fma(prob, float(codes[lane * VALUES_PER_LANE + v]) * s, acc[v]);
    }
  } else {
    constexpr size_t CODE_BYTES = (HEAD_DIM * 3) / 8;
    const device uchar* codes = v_pages + head_page_base + size_t(tok_in_page) * CODE_BYTES;
    const device bfloat* scale_ptr = reinterpret_cast<const device bfloat*>(
        v_pages + head_page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * 4ul
    );
    const float s = float(scale_ptr[0]);
    const float z = float(scale_ptr[1]);
    if constexpr (VALUES_PER_LANE == 4) {
      const uint grp = lane >> 1u;
      const uint b0 = codes[grp * 3u + 0u];
      const uint b1 = codes[grp * 3u + 1u];
      const uint b2 = codes[grp * 3u + 2u];
      const uint p = b0 | (b1 << 8u) | (b2 << 16u);
      const uint shift_base = (lane & 1u) * 12u;
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < 4; ++v) {
        const float q = float((p >> (shift_base + 3u * v)) & 7u);
        acc[v] = fma(prob, fma(s, q, z), acc[v]);
      }
    } else {
      const uint b0 = codes[lane * 3u + 0u];
      const uint b1 = codes[lane * 3u + 1u];
      const uint b2 = codes[lane * 3u + 2u];
      const uint p = b0 | (b1 << 8u) | (b2 << 16u);
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < 8; ++v) {
        const float q = float((p >> (3u * v)) & 7u);
        acc[v] = fma(prob, fma(s, q, z), acc[v]);
      }
    }
  }
}

METAL_FUNC float4 simd_sum_float4(float4 v) {
  METAL_PRAGMA_UNROLL
  for (ushort offset = 1; offset < METAL_SIMD_SIZE; offset <<= 1) {
    v += simd_shuffle_xor(v, offset);
  }
  return v;
}

} // namespace

template <typename ElementT, uint HEAD_DIM, uint KV_MODE>
VARIANTS(ElementT, bfloat, float)
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3)
KERNEL(PagedKVPrepare)(
    const device ElementT* qkvg,
    device bfloat* q_out OPTIONAL(has_queries),
    device uchar* k_pages OPTIONAL(append_kv),
    device uchar* v_pages OPTIONAL(append_kv),
    const device float* rope_inverse_frequencies OPTIONAL(rope_kind != RoPEKind::None),
    const device float* query_norm_scales OPTIONAL(has_query_norm_scales),
    const device float* key_norm_scales OPTIONAL(has_key_norm_scales),
    const device float* value_norm_scales OPTIONAL(has_value_norm_scales),
    const constant uzu::qkv_norm::QKVNormParams& norm_params,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& rope_dim OPTIONAL(rope_kind != RoPEKind::None),
    const constant float& rope_scale OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& rope_position_offset OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& kv_token_offset,
    const constant uint32_t& input_row_stride,
    const constant uint32_t& suffix_length,
    const constant uint32_t& tokens_per_page,
    const constant uint32_t& max_pages_per_head,
    const RoPEKind rope_kind SPECIALIZE,
    const uint32_t num_kv_heads SPECIALIZE,
    const bool append_kv SPECIALIZE,
    const bool has_queries SPECIALIZE,
    const bool has_query_norm_scales SPECIALIZE,
    const bool has_key_norm_scales SPECIALIZE,
    const bool has_value_norm_scales SPECIALIZE,
    threadgroup float tg_scratch[HEAD_DIM],
    const uint32_t token_idx GROUPS(suffix_length),
    const uint32_t head_idx GROUPS(num_q_heads + num_kv_heads * 2),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const ushort lane_index = ushort(lane);
  const bool is_query = head_idx < num_q_heads;
  if ((is_query && !has_queries) || (!is_query && !append_kv)) {
    return;
  }
  const bool is_key = !is_query && head_idx < num_q_heads + num_kv_heads;
  const uint32_t kv_head = is_query ? 0u : (is_key ? head_idx - num_q_heads : head_idx - num_q_heads - num_kv_heads);

  const device ElementT* head = qkvg + size_t(token_idx) * input_row_stride + size_t(head_idx) * HEAD_DIM;
  const uint norm_index = is_query ? 0u : is_key ? 1u : 2u;
  const uint32_t norm_op = norm_params.op[norm_index];
  const bool norm_enabled = norm_op != uint32_t(uzu::qkv_norm::QKVL2Op::None);
  const bool norm_full_layer = norm_params.full_layer[norm_index] != 0u;
  const float norm_scale_offset = norm_params.scale_offset[norm_index];
  const bool has_scales = is_query ? has_query_norm_scales : is_key ? has_key_norm_scales : has_value_norm_scales;
  const device float* norm_scales = has_scales ? (is_query ? query_norm_scales
                                                  : is_key ? key_norm_scales
                                                           : value_norm_scales)
                                               : nullptr;

  float row_scale = 1.0f;
  if (norm_enabled) {
    float sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint base = lane * 4u; base < HEAD_DIM; base += METAL_SIMD_SIZE * 4u) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < 4; ++i) {
        const float value = float(head[base + i]);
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
  const uint32_t rope_position = has_rope ? (rope_position_offset + token_idx) : 0u;

  float values[VALUES_PER_LANE];
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    const uint32_t channel = uint32_t(v) * METAL_SIMD_SIZE + lane_index;
    ElementT element = paged_prepare_norm(
        head[channel],
        channel,
        row_scale,
        norm_scales,
        has_scales,
        norm_enabled,
        norm_full_layer,
        norm_scale_offset
    );
    if (has_rope && (is_query || is_key) && channel < rope_dim) {
      const uint half_dim = rope_dim / 2u;
      const uint paired_channel = channel < half_dim ? channel + half_dim : channel - half_dim;
      const float paired = float(paged_prepare_norm(
          head[paired_channel],
          paired_channel,
          row_scale,
          norm_scales,
          has_scales,
          norm_enabled,
          norm_full_layer,
          norm_scale_offset
      ));
      element = ElementT(
          rope_rotate(float(element), paired, rope_inverse_frequencies, rope_scale, rope_position, channel, rope_dim)
      );
    }
    values[v] = float(element);
  }

  if constexpr (KV_MODE != 0) {
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      values[v] *= uzu::kv_layout::rotation_sign(uint(v) * METAL_SIMD_SIZE + lane_index);
    }
    hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane_index, values);
  }

  // Transpose strided (v * 32 + lane) -> contiguous (lane * VALUES_PER_LANE + v).
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    tg_scratch[uint(v) * METAL_SIMD_SIZE + lane_index] = values[v];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    values[v] = tg_scratch[uint(lane_index) * VALUES_PER_LANE + v];
  }

  if (is_query) {
    const size_t q_row = size_t(head_idx) * suffix_length + token_idx;
    device bfloat* dst = q_out + q_row * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      dst[v] = bfloat(values[v]);
    }
    return;
  }

  const uint32_t abs_tok = kv_token_offset + token_idx;
  const uint32_t page_idx = abs_tok / tokens_per_page;
  const uint32_t tok_in_page = abs_tok % tokens_per_page;
  const size_t page_base = (size_t(kv_head) * max_pages_per_head + page_idx) * PAGE_BYTES;

  if constexpr (KV_MODE == 0) {
    constexpr size_t CODE_BYTES = HEAD_DIM / 2;
    constexpr size_t SCALE_BYTES = HEAD_DIM / 16;
    constexpr ushort LANES_PER_G16 = 16u / VALUES_PER_LANE;
    device uchar* page_ptr = is_key ? k_pages : v_pages;
    device uchar* dst_codes = page_ptr + page_base + size_t(tok_in_page) * CODE_BYTES;
    device uchar* dst_scales =
        page_ptr + page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * SCALE_BYTES;

    float g_max = 0.0f;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      g_max = max(g_max, fabs(values[v]));
    }
    g_max = max(g_max, simd_shuffle_xor(g_max, 1));
    if constexpr (LANES_PER_G16 == 4) {
      g_max = max(g_max, simd_shuffle_xor(g_max, 2));
    }
    const uchar scale_e4m3 = float_to_e4m3_scale(g_max / 6.0f);
    const float q_scale = float(uzu::e4m3_to_half(scale_e4m3));
    const float inv_scale = q_scale > 0.0f ? (1.0f / q_scale) : 0.0f;

    METAL_PRAGMA_UNROLL
    for (ushort b = 0; b < VALUES_PER_LANE / 2; ++b) {
      const uchar c0 = float_to_e2m1(values[2 * b] * inv_scale);
      const uchar c1 = float_to_e2m1(values[2 * b + 1] * inv_scale);
      dst_codes[uint(lane_index) * (VALUES_PER_LANE / 2) + b] = c0 | (c1 << 4u);
    }
    if (lane_index % LANES_PER_G16 == 0) {
      dst_scales[lane_index / LANES_PER_G16] = scale_e4m3;
    }
  } else if (is_key) {
    constexpr size_t CODE_BYTES = HEAD_DIM;
    device int8_t* dst_codes = reinterpret_cast<device int8_t*>(k_pages + page_base + size_t(tok_in_page) * CODE_BYTES);
    device bfloat* dst_scale = reinterpret_cast<device bfloat*>(
        k_pages + page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * sizeof(bfloat)
    );
    float abs_max = 0.0f;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      abs_max = max(abs_max, fabs(values[v]));
    }
    abs_max = simd_max(abs_max);
    const bfloat scale = bfloat(abs_max > 0.0f ? metal::precise::divide(abs_max, Q8_MAX) : 1.0f);
    const float scale_f = float(scale);
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const int code = int(clamp(rint(metal::precise::divide(values[v], scale_f)), -Q8_MAX, Q8_MAX));
      dst_codes[uint(lane_index) * VALUES_PER_LANE + v] = int8_t(code);
    }
    if (lane_index == 0) {
      *dst_scale = scale;
    }
  } else if constexpr (KV_MODE == 3) {
    constexpr size_t CODE_BYTES = HEAD_DIM;
    device int8_t* dst_codes = reinterpret_cast<device int8_t*>(v_pages + page_base + size_t(tok_in_page) * CODE_BYTES);
    device bfloat* dst_scale = reinterpret_cast<device bfloat*>(
        v_pages + page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * sizeof(bfloat)
    );
    float abs_max = 0.0f;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      abs_max = max(abs_max, fabs(values[v]));
    }
    abs_max = simd_max(abs_max);
    const bfloat scale = bfloat(abs_max > 0.0f ? metal::precise::divide(abs_max, Q8_MAX) : 1.0f);
    const float scale_f = float(scale);
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const int code = int(clamp(rint(metal::precise::divide(values[v], scale_f)), -Q8_MAX, Q8_MAX));
      dst_codes[uint(lane_index) * VALUES_PER_LANE + v] = int8_t(code);
    }
    if (lane_index == 0) {
      *dst_scale = scale;
    }
  } else {
    float l_min = values[0];
    float l_max = values[0];
    METAL_PRAGMA_UNROLL
    for (ushort v = 1; v < VALUES_PER_LANE; ++v) {
      l_min = min(l_min, values[v]);
      l_max = max(l_max, values[v]);
    }
    const float v_min = simd_min(l_min);
    const float v_max = simd_max(l_max);
    constexpr float Q_MAX = (KV_MODE == 1) ? 15.0f : 7.0f;
    const float range = v_max - v_min;
    const bfloat scale = bfloat(range > 0.0f ? metal::precise::divide(range, Q_MAX) : 1.0f);
    const bfloat zero = bfloat(v_min);
    const float scale_f = float(scale);
    const float zero_f = float(zero);

    uint q[VALUES_PER_LANE];
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      q[v] = uint(clamp(rint(metal::precise::divide(values[v] - zero_f, scale_f)), 0.0f, Q_MAX));
    }

    if constexpr (KV_MODE == 1) {
      constexpr size_t CODE_BYTES = HEAD_DIM / 2;
      device uchar* dst_codes = v_pages + page_base + size_t(tok_in_page) * CODE_BYTES;
      device bfloat* dst_scale = reinterpret_cast<device bfloat*>(
          v_pages + page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * 4ul
      );
      METAL_PRAGMA_UNROLL
      for (ushort b = 0; b < VALUES_PER_LANE / 2; ++b) {
        dst_codes[uint(lane_index) * (VALUES_PER_LANE / 2) + b] = uchar(q[2 * b] | (q[2 * b + 1] << 4u));
      }
      if (lane_index == 0) {
        dst_scale[0] = scale;
        dst_scale[1] = zero;
      }
    } else {
      constexpr size_t CODE_BYTES = (HEAD_DIM * 3) / 8;
      device uchar* dst_codes = v_pages + page_base + size_t(tok_in_page) * CODE_BYTES;
      device bfloat* dst_scale = reinterpret_cast<device bfloat*>(
          v_pages + page_base + size_t(tokens_per_page) * CODE_BYTES + size_t(tok_in_page) * 4ul
      );
      if constexpr (VALUES_PER_LANE == 8) {
        const uint p = q[0] | (q[1] << 3u) | (q[2] << 6u) | (q[3] << 9u) | (q[4] << 12u) | (q[5] << 15u) |
                       (q[6] << 18u) | (q[7] << 21u);
        dst_codes[uint(lane_index) * 3u + 0u] = uchar(p & 0xFFu);
        dst_codes[uint(lane_index) * 3u + 1u] = uchar((p >> 8u) & 0xFFu);
        dst_codes[uint(lane_index) * 3u + 2u] = uchar((p >> 16u) & 0xFFu);
      } else {
        const uint p12 = q[0] | (q[1] << 3u) | (q[2] << 6u) | (q[3] << 9u);
        const uint partner_p12 = simd_shuffle_xor(p12, 1);
        if ((lane_index & 1u) == 0u) {
          const uint p = p12 | (partner_p12 << 12u);
          const uint out_idx = (uint(lane_index) >> 1u) * 3u;
          dst_codes[out_idx + 0u] = uchar(p & 0xFFu);
          dst_codes[out_idx + 1u] = uchar((p >> 8u) & 0xFFu);
          dst_codes[out_idx + 2u] = uchar((p >> 16u) & 0xFFu);
        }
      }
      if (lane_index == 0) {
        dst_scale[0] = scale;
        dst_scale[1] = zero;
      }
    }
  }
}

template <uint HEAD_DIM, uint KV_MODE>
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3)
KERNEL(PagedSplitKAttention)(
    const device bfloat* q_prepared,
    const device uchar* k_pages,
    const device uchar* v_pages,
    const device int* selected_blocks OPTIONAL(is_sparse),
    device float* partial_out,
    device float* partial_maxs,
    device float* partial_sums,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& num_kv_heads,
    const constant uint32_t& suffix_length,
    const constant uint32_t& prefix_length,
    const constant uint32_t& tokens_per_page,
    const constant uint32_t& max_pages_per_head,
    const constant uint32_t& sliding_window_size OPTIONAL(is_sliding_window),
    const constant uint32_t& blocks_per_query OPTIONAL(is_sparse),
    const constant uint32_t& num_splits,
    const constant float& attn_scale,
    const bool is_causal SPECIALIZE,
    const bool is_sliding_window SPECIALIZE,
    const bool is_sparse SPECIALIZE,
    const uint32_t q_row GROUPS(num_q_heads* suffix_length),
    const uint32_t split GROUPS(num_splits),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const ushort lane_index = ushort(lane);
  const uint32_t q_head = q_row / suffix_length;
  const uint32_t q_tok = q_row % suffix_length;
  const uint32_t gqa_factor = num_q_heads / num_kv_heads;
  const uint32_t kv_head = q_head / gqa_factor;
  const uint32_t q_pos = prefix_length + q_tok;
  const uint32_t total_kv_len = prefix_length + suffix_length;
  const size_t head_base_pages = size_t(kv_head) * max_pages_per_head;

  float q_reg[VALUES_PER_LANE];
  const device bfloat* q_ptr = q_prepared + size_t(q_row) * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    q_reg[v] = float(q_ptr[v]);
  }

  float acc[VALUES_PER_LANE] = {};
  float running_max = -INFINITY;
  float denominator = 0.0f;
  const float log2_scale = attn_scale * M_LOG2E_F;

  const auto attend_quad = [&](const uint4 tok_ids, const bool4 valid_mask) {
    float4 partial_dots = float4(0.0f);
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < 4; ++j) {
      if (valid_mask[j]) {
        const uint32_t tok = tok_ids[j];
        const uint32_t page_idx = tok / tokens_per_page;
        const uint32_t tok_in_page = tok % tokens_per_page;
        const size_t head_page_base = (head_base_pages + page_idx) * PAGE_BYTES;
        float k_vals[VALUES_PER_LANE];
        load_k_lane<HEAD_DIM, KV_MODE, VALUES_PER_LANE>(
            k_pages,
            head_page_base,
            tok_in_page,
            tokens_per_page,
            lane_index,
            k_vals
        );
        float d = 0.0f;
        METAL_PRAGMA_UNROLL
        for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
          d = fma(q_reg[v], k_vals[v], d);
        }
        partial_dots[j] = d;
      }
    }
    float4 scores = simd_sum_float4(partial_dots);
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < 4; ++j) {
      scores[j] = valid_mask[j] ? (scores[j] * log2_scale) : -INFINITY;
    }
    const float tile_max = max(max(scores.x, scores.y), max(scores.z, scores.w));
    const float next_max = max(running_max, tile_max);
    const float correction = (denominator > 0.0f && isfinite(next_max)) ? fast::exp2(running_max - next_max) : 0.0f;
    if (denominator > 0.0f) {
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
        acc[v] *= correction;
      }
      denominator *= correction;
    }
    const float4 raw_probs = isfinite(next_max) ? fast::exp2(scores - next_max) : float4(0.0f);
    const float4 probs = select(float4(0.0f), raw_probs, valid_mask);
    denominator += probs.x + probs.y + probs.z + probs.w;
    running_max = next_max;

    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < 4; ++j) {
      const float p = probs[j];
      if (valid_mask[j] && p >= SPARSE_V_EPS) {
        const uint32_t tok = tok_ids[j];
        const uint32_t page_idx = tok / tokens_per_page;
        const uint32_t tok_in_page = tok % tokens_per_page;
        const size_t head_page_base = (head_base_pages + page_idx) * PAGE_BYTES;
        accumulate_v_lane<HEAD_DIM, KV_MODE, VALUES_PER_LANE>(
            v_pages,
            head_page_base,
            tok_in_page,
            tokens_per_page,
            lane_index,
            p,
            acc
        );
      }
    }
  };

  if (is_sparse) {
    const uint32_t q_visible_limit = is_causal ? min(q_pos + 1u, total_kv_len) : total_kv_len;
    const uint32_t tail_count = is_causal ? (q_visible_limit % QSA_BLOCK_TOKENS) : 0u;
    const uint32_t tail_start = q_visible_limit - tail_count;
    const device int* q_blocks = selected_blocks + size_t(q_tok) * blocks_per_query;
    const uint32_t b_start = (split * blocks_per_query) / num_splits;
    const uint32_t b_end = ((split + 1u) * blocks_per_query) / num_splits;

    for (uint32_t b = b_start; b < b_end; ++b) {
      const int block_id = q_blocks[b];
      if (block_id < 0) {
        continue;
      }
      const uint32_t base_tok = uint32_t(block_id) * QSA_BLOCK_TOKENS;
      if (base_tok >= q_visible_limit) {
        continue;
      }
      const uint4 tok_ids(base_tok, base_tok + 1u, base_tok + 2u, base_tok + 3u);
      const bool4 valid_mask(
          tok_ids.x < q_visible_limit,
          tok_ids.y < q_visible_limit,
          tok_ids.z < q_visible_limit,
          tok_ids.w < q_visible_limit
      );
      attend_quad(tok_ids, valid_mask);
    }

    if (split + 1u == num_splits && tail_count > 0u) {
      const uint4 tok_ids(tail_start, tail_start + 1u, tail_start + 2u, tail_start + 3u);
      const bool4 valid_mask(0u < tail_count, 1u < tail_count, 2u < tail_count, 3u < tail_count);
      attend_quad(tok_ids, valid_mask);
    }
  } else {
    const uint32_t visible_end = is_causal ? min(q_pos + 1u, total_kv_len) : total_kv_len;
    const uint32_t visible_start =
        is_sliding_window
            ? (sliding_window_size > 0u ? (q_pos + 1u > sliding_window_size ? q_pos + 1u - sliding_window_size : 0u)
                                        : visible_end)
            : 0u;
    const uint32_t num_visible = visible_end > visible_start ? (visible_end - visible_start) : 0u;
    const uint32_t k_start = visible_start + (split * num_visible) / num_splits;
    const uint32_t k_end = visible_start + ((split + 1u) * num_visible) / num_splits;

    for (uint32_t k = k_start; k < k_end; k += 4u) {
      const uint4 tok_ids(k, k + 1u, k + 2u, k + 3u);
      const bool4 valid_mask(tok_ids.x < k_end, tok_ids.y < k_end, tok_ids.z < k_end, tok_ids.w < k_end);
      attend_quad(tok_ids, valid_mask);
    }
  }

  const size_t total_q_rows = size_t(num_q_heads) * suffix_length;
  const size_t partial_slot = size_t(split) * total_q_rows + q_row;
  device float* dst = partial_out + partial_slot * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    dst[v] = acc[v];
  }
  if (lane_index == 0) {
    partial_maxs[partial_slot] = running_max;
    partial_sums[partial_slot] = denominator;
  }
}

template <typename OutT, uint HEAD_DIM, uint KV_MODE>
VARIANTS(OutT, bfloat, float)
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3)
KERNEL(PagedSplitKCombine)(
    const device float* partial_out,
    const device float* partial_maxs,
    const device float* partial_sums,
    device OutT* output,
    const device OutT* sinks OPTIONAL(has_sinks),
    const constant uint32_t& num_q_heads,
    const constant uint32_t& suffix_length,
    const constant uint32_t& num_splits,
    const bool has_sinks SPECIALIZE,
    threadgroup float tg_scratch[HEAD_DIM],
    const uint32_t q_row GROUPS(num_q_heads* suffix_length),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const ushort lane_index = ushort(lane);
  const uint32_t q_head = q_row / suffix_length;
  const uint32_t q_tok = q_row % suffix_length;
  const size_t stride_rows = size_t(num_q_heads) * suffix_length;

  const float sink_score = has_sinks ? float(sinks[q_head]) * M_LOG2E_F : -INFINITY;
  float local_max = (has_sinks && lane_index == 0) ? sink_score : -INFINITY;
  for (uint32_t s = lane_index; s < num_splits; s += METAL_SIMD_SIZE) {
    const size_t slot = size_t(s) * stride_rows + q_row;
    if (partial_sums[slot] > 0.0f) {
      local_max = max(local_max, partial_maxs[slot]);
    }
  }
  const float global_max = simd_max(local_max);

  float acc[VALUES_PER_LANE] = {};
  float denominator = (has_sinks && isfinite(global_max)) ? fast::exp2(sink_score - global_max) : 0.0f;

  for (uint32_t s = 0; s < num_splits; ++s) {
    const size_t slot = size_t(s) * stride_rows + q_row;
    const float s_sum = partial_sums[slot];
    if (s_sum > 0.0f) {
      const float weight = fast::exp2(partial_maxs[slot] - global_max);
      denominator += weight * s_sum;
      const device float* src = partial_out + slot * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
        acc[v] = fma(weight, src[v], acc[v]);
      }
    }
  }

  const float inv_denom = denominator > 0.0f ? (1.0f / denominator) : 0.0f;
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    acc[v] *= inv_denom;
  }

  if constexpr (KV_MODE != 0) {
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      tg_scratch[uint(lane_index) * VALUES_PER_LANE + v] = acc[v];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float rotated[VALUES_PER_LANE];
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      rotated[v] = tg_scratch[uint(v) * METAL_SIMD_SIZE + lane_index];
    }
    hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane_index, rotated);
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const uint channel = uint(v) * METAL_SIMD_SIZE + lane_index;
      tg_scratch[channel] = rotated[v] * uzu::kv_layout::rotation_sign(channel);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      acc[v] = tg_scratch[uint(lane_index) * VALUES_PER_LANE + v];
    }
  }

  const size_t out_base = (size_t(q_tok) * num_q_heads + q_head) * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    output[out_base + v] = OutT(acc[v]);
  }
}

namespace {

constexpr constant uint BF16_SINK_COUNT = 4u;

METAL_FUNC void copy_bytes_128t(
    const device uchar* src,
    device uchar* dst,
    uint nbytes,
    uint tid
) {
  const bool aligned16 = ((uintptr_t(src) | uintptr_t(dst)) & 15ul) == 0ul;
  if (aligned16 && nbytes >= 16u) {
    const uint vec_count = nbytes >> 4u;
    const device uint4* src4 = reinterpret_cast<const device uint4*>(src);
    device uint4* dst4 = reinterpret_cast<device uint4*>(dst);
    for (uint c = tid; c < vec_count; c += 128u) {
      dst4[c] = src4[c];
    }
    const uint tail_start = vec_count << 4u;
    for (uint b = tail_start + tid; b < nbytes; b += 128u) {
      dst[b] = src[b];
    }
    return;
  }
  for (uint b = tid; b < nbytes; b += 128u) {
    dst[b] = src[b];
  }
}

METAL_FUNC void copy_bf16_sink(
    device bfloat* bf16_sinks,
    uint kv_head,
    uint src_tok,
    uint dst_tok,
    uint head_dim,
    uint tid
) {
  const uint sink_bytes = 2u * head_dim * uint(sizeof(bfloat));
  const device uchar* src =
      reinterpret_cast<const device uchar*>(bf16_sinks + (size_t(kv_head) * BF16_SINK_COUNT + src_tok) * 2ul * head_dim);
  device uchar* dst =
      reinterpret_cast<device uchar*>(bf16_sinks + (size_t(kv_head) * BF16_SINK_COUNT + dst_tok) * 2ul * head_dim);
  copy_bytes_128t(src, dst, sink_bytes, tid);
}

METAL_FUNC void dequant_nvfp4_to_bf16_sink(
    const device uchar* kv_pages,
    size_t src_p,
    size_t src_t,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    device bfloat* bf16_sinks,
    uint kv_head,
    uint dst_tok,
    uint head_dim,
    uint tid
) {
  const size_t k_codes_off = src_p + size_t(meta.k_code_off) + src_t * size_t(meta.k_code_bytes_tok);
  const size_t v_codes_off = src_p + size_t(meta.v_code_off) + src_t * size_t(meta.v_code_bytes_tok);
  const size_t k_scales_off = src_p + size_t(meta.k_scale_off) + src_t * size_t(meta.k_scale_bytes_tok);
  const size_t v_scales_off = src_p + size_t(meta.v_scale_off) + src_t * size_t(meta.v_scale_bytes_tok);
  const size_t sink_base = (size_t(kv_head) * BF16_SINK_COUNT + dst_tok) * 2ul * head_dim;
  const uint code_bytes = head_dim >> 1u;

  for (uint b = tid; b < code_bytes; b += 128u) {
    const uint g = b >> 3u;
    const uchar kb = kv_pages[k_codes_off + b];
    const float ks = float(uzu::e4m3_to_half(kv_pages[k_scales_off + g]));
    bf16_sinks[sink_base + 2u * b] = bfloat(float(uzu::fp4_to_half(kb & 0xFu)) * ks);
    bf16_sinks[sink_base + 2u * b + 1u] = bfloat(float(uzu::fp4_to_half(kb >> 4u)) * ks);

    const uchar vb = kv_pages[v_codes_off + b];
    const float vs = float(uzu::e4m3_to_half(kv_pages[v_scales_off + g]));
    bf16_sinks[sink_base + head_dim + 2u * b] = bfloat(float(uzu::fp4_to_half(vb & 0xFu)) * vs);
    bf16_sinks[sink_base + head_dim + 2u * b + 1u] = bfloat(float(uzu::fp4_to_half(vb >> 4u)) * vs);
  }
}

template <ushort VALUES_PER_LANE>
METAL_FUNC void quantize_nvfp4_four_over_six_lane(
    const thread float (&values)[VALUES_PER_LANE],
    ushort lane_index,
    device uchar* dst_codes,
    device uchar* dst_scales
) {
  constexpr ushort LANES_PER_G16 = 16u / VALUES_PER_LANE;
  float g_max = 0.0f;
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    g_max = max(g_max, fabs(values[v]));
  }
  g_max = max(g_max, simd_shuffle_xor(g_max, 1));
  if constexpr (LANES_PER_G16 == 4) {
    g_max = max(g_max, simd_shuffle_xor(g_max, 2));
  }

  if (g_max < 1e-12f) {
    METAL_PRAGMA_UNROLL
    for (ushort b = 0; b < VALUES_PER_LANE / 2; ++b) {
      dst_codes[uint(lane_index) * (VALUES_PER_LANE / 2) + b] = 0u;
    }
    if (lane_index % LANES_PER_G16 == 0) {
      dst_scales[lane_index / LANES_PER_G16] = 0u;
    }
    return;
  }

  const uchar s6_e4m3 = float_to_e4m3_scale(g_max / 6.0f);
  const uchar s4_e4m3 = float_to_e4m3_scale(g_max / 4.0f);
  const float s6 = float(uzu::e4m3_to_half(s6_e4m3));
  const float s4 = float(uzu::e4m3_to_half(s4_e4m3));
  const float inv6 = s6 > 0.0f ? (1.0f / s6) : 0.0f;
  const float inv4 = s4 > 0.0f ? (1.0f / s4) : 0.0f;

  float mse6 = 0.0f;
  float mse4 = 0.0f;
  uchar c6[VALUES_PER_LANE];
  uchar c4[VALUES_PER_LANE];
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    c6[v] = float_to_e2m1(values[v] * inv6);
    const float d6 = values[v] - float(uzu::fp4_to_half(c6[v])) * s6;
    mse6 = fma(d6, d6, mse6);

    c4[v] = float_to_e2m1(values[v] * inv4);
    const float d4 = values[v] - float(uzu::fp4_to_half(c4[v])) * s4;
    mse4 = fma(d4, d4, mse4);
  }
  mse6 += simd_shuffle_xor(mse6, 1);
  mse4 += simd_shuffle_xor(mse4, 1);
  if constexpr (LANES_PER_G16 == 4) {
    mse6 += simd_shuffle_xor(mse6, 2);
    mse4 += simd_shuffle_xor(mse4, 2);
  }
  const bool pick4 = (mse4 < mse6);
  METAL_PRAGMA_UNROLL
  for (ushort b = 0; b < VALUES_PER_LANE / 2; ++b) {
    const uchar lo = pick4 ? c4[2 * b] : c6[2 * b];
    const uchar hi = pick4 ? c4[2 * b + 1] : c6[2 * b + 1];
    dst_codes[uint(lane_index) * (VALUES_PER_LANE / 2) + b] = (lo & 0xFu) | ((hi & 0xFu) << 4u);
  }
  if (lane_index % LANES_PER_G16 == 0) {
    dst_scales[lane_index / LANES_PER_G16] = pick4 ? s4_e4m3 : s6_e4m3;
  }
}

} // namespace

// WAR-safe paged compaction kernel: 1 threadgroup (128 threads) per kv_head steps
// sequentially through copies[0..num_copies) with a device-memory barrier between steps.
KERNEL(PagedKVCacheUpdateV2)(
    device uchar* kv_pages,
    device bfloat* bf16_sinks OPTIONAL(has_bf16_sinks),
    const constant uzu::kv_cache_update::Copy* copies,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    const constant uint32_t& num_copies,
    const uint32_t num_kv_heads SPECIALIZE,
    const uint32_t head_dim SPECIALIZE,
    const bool has_bf16_sinks SPECIALIZE,
    const uint32_t kv_head GROUPS(num_kv_heads),
    const uint32_t tid THREADS(128)
) {
  const size_t head_base = size_t(kv_head) * size_t(meta.max_pages_per_head) * PAGE_BYTES;
  for (uint32_t i = 0u; i < num_copies; ++i) {
    const uint32_t src = copies[i].source;
    const uint32_t dst = copies[i].destination;
    if (src == dst) {
      continue;
    }

    const size_t src_p = head_base + size_t(src / meta.tokens_per_page) * PAGE_BYTES;
    const size_t dst_p = head_base + size_t(dst / meta.tokens_per_page) * PAGE_BYTES;
    const size_t src_t = size_t(src % meta.tokens_per_page);
    const size_t dst_t = size_t(dst % meta.tokens_per_page);

    copy_bytes_128t(
        kv_pages + src_p + size_t(meta.k_code_off) + src_t * size_t(meta.k_code_bytes_tok),
        kv_pages + dst_p + size_t(meta.k_code_off) + dst_t * size_t(meta.k_code_bytes_tok),
        meta.k_code_bytes_tok,
        tid
    );
    copy_bytes_128t(
        kv_pages + src_p + size_t(meta.v_code_off) + src_t * size_t(meta.v_code_bytes_tok),
        kv_pages + dst_p + size_t(meta.v_code_off) + dst_t * size_t(meta.v_code_bytes_tok),
        meta.v_code_bytes_tok,
        tid
    );
    copy_bytes_128t(
        kv_pages + src_p + size_t(meta.k_scale_off) + src_t * size_t(meta.k_scale_bytes_tok),
        kv_pages + dst_p + size_t(meta.k_scale_off) + dst_t * size_t(meta.k_scale_bytes_tok),
        meta.k_scale_bytes_tok,
        tid
    );
    copy_bytes_128t(
        kv_pages + src_p + size_t(meta.v_scale_off) + src_t * size_t(meta.v_scale_bytes_tok),
        kv_pages + dst_p + size_t(meta.v_scale_off) + dst_t * size_t(meta.v_scale_bytes_tok),
        meta.v_scale_bytes_tok,
        tid
    );

    if (has_bf16_sinks && dst < BF16_SINK_COUNT) {
      if (src < BF16_SINK_COUNT) {
        copy_bf16_sink(bf16_sinks, kv_head, src, dst, head_dim, tid);
      } else {
        dequant_nvfp4_to_bf16_sink(kv_pages, src_p, src_t, meta, bf16_sinks, kv_head, dst, head_dim, tid);
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}

template <typename ElementT, uint HEAD_DIM, uint KV_MODE>
VARIANTS(ElementT, bfloat, float)
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4)
KERNEL(PagedKVPrepareV2)(
    const device ElementT* qkvg,
    device bfloat* q_out OPTIONAL(has_queries),
    device uchar* kv_pages OPTIONAL(append_kv),
    device bfloat* bf16_sinks OPTIONAL(has_bf16_sinks),
    const device float* k_mean OPTIONAL(has_k_mean),
    const device float* rope_inverse_frequencies OPTIONAL(rope_kind != RoPEKind::None),
    const constant uzu::rope::RoPEGridParams& rope_grid OPTIONAL(has_rope_grid),
    const device uzu::trie::TrieNode* trie OPTIONAL(is_trie),
    const device float* query_norm_scales OPTIONAL(has_query_norm_scales),
    const device float* key_norm_scales OPTIONAL(has_key_norm_scales),
    const device float* value_norm_scales OPTIONAL(has_value_norm_scales),
    const constant uzu::qkv_norm::QKVNormParams& norm_params,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& rope_dim OPTIONAL(rope_kind != RoPEKind::None),
    const constant float& rope_scale OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& rope_position_offset OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& kv_token_offset,
    const constant uint32_t& input_row_stride,
    const constant uint32_t& suffix_length,
    const RoPEKind rope_kind SPECIALIZE,
    const uint32_t num_kv_heads SPECIALIZE,
    const bool append_kv SPECIALIZE,
    const bool has_queries SPECIALIZE,
    const bool has_query_norm_scales SPECIALIZE,
    const bool has_key_norm_scales SPECIALIZE,
    const bool has_value_norm_scales SPECIALIZE,
    const bool is_trie SPECIALIZE,
    const bool has_rope_grid SPECIALIZE,
    const bool has_bf16_sinks SPECIALIZE,
    const bool has_k_mean SPECIALIZE,
    threadgroup float tg_scratch[HEAD_DIM],
    const uint32_t token_idx GROUPS(suffix_length),
    const uint32_t head_idx GROUPS(num_q_heads + num_kv_heads * 2),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const ushort lane_index = ushort(lane);
  const bool is_query = head_idx < num_q_heads;
  if ((is_query && !has_queries) || (!is_query && !append_kv)) {
    return;
  }
  const bool is_key = !is_query && head_idx < num_q_heads + num_kv_heads;
  const uint32_t kv_head = is_query ? 0u : (is_key ? head_idx - num_q_heads : head_idx - num_q_heads - num_kv_heads);

  uint32_t token_height = token_idx;
  if (is_trie) {
    const uzu::trie::TrieNode node = trie[token_idx];
    if (node.trie_start == 0xFFFFFFFFu) {
      if (is_query) {
        const size_t q_row = size_t(head_idx) * suffix_length + token_idx;
        device bfloat* dst = q_out + q_row * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
        METAL_PRAGMA_UNROLL
        for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
          dst[v] = bfloat(0.0f);
        }
      }
      return; // Never write padding-row K/V into kv_pages or bf16_sinks.
    }
    token_height = node.height;
  }

  const device ElementT* head = qkvg + size_t(token_idx) * input_row_stride + size_t(head_idx) * HEAD_DIM;
  const uint norm_index = is_query ? 0u : is_key ? 1u : 2u;
  const uint32_t norm_op = norm_params.op[norm_index];
  const bool norm_enabled = norm_op != uint32_t(uzu::qkv_norm::QKVL2Op::None);
  const bool norm_full_layer = norm_params.full_layer[norm_index] != 0u;
  const float norm_scale_offset = norm_params.scale_offset[norm_index];
  const bool has_scales = is_query ? has_query_norm_scales : is_key ? has_key_norm_scales : has_value_norm_scales;
  const device float* norm_scales = has_scales ? (is_query ? query_norm_scales
                                                  : is_key ? key_norm_scales
                                                           : value_norm_scales)
                                               : nullptr;

  float row_scale = 1.0f;
  if (norm_enabled) {
    float sum = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint base = lane * 4u; base < HEAD_DIM; base += METAL_SIMD_SIZE * 4u) {
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < 4; ++i) {
        const float value = float(head[base + i]);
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
  const bool use_mrope =
      has_rope_grid && (rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid);
  uint32_t rope_position = has_rope ? (rope_position_offset + token_height) : 0u;
  uint32_t grid_row = 0u;
  uint32_t grid_column = 0u;
  if (use_mrope) {
    const uint3 coordinates = mrope_coordinates(rope_grid, rope_position_offset, token_height);
    rope_position = coordinates.x;
    grid_column = coordinates.y;
    grid_row = coordinates.z;
  }

  const uint32_t abs_tok = kv_token_offset + token_idx;
  float values[VALUES_PER_LANE];
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    const uint32_t channel = uint32_t(v) * METAL_SIMD_SIZE + lane_index;
    ElementT element = paged_prepare_norm(
        head[channel],
        channel,
        row_scale,
        norm_scales,
        has_scales,
        norm_enabled,
        norm_full_layer,
        norm_scale_offset
    );
    if (has_rope && (is_query || is_key) && channel < rope_dim) {
      const uint half_dim = rope_dim / 2u;
      const uint paired_channel = channel < half_dim ? channel + half_dim : channel - half_dim;
      const float paired = float(paged_prepare_norm(
          head[paired_channel],
          paired_channel,
          row_scale,
          norm_scales,
          has_scales,
          norm_enabled,
          norm_full_layer,
          norm_scale_offset
      ));
      uint32_t pos = rope_position;
      if (use_mrope) {
        pos += mrope_axis_offset(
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
          rope_rotate(float(element), paired, rope_inverse_frequencies, rope_scale, pos, channel, rope_dim)
      );
    }
    values[v] = float(element);
  }

  // K-mean smoothing before WHT rotation (Nvfp4Wht mode).
  if (has_k_mean && is_key) {
    const size_t mean_base = size_t(kv_head) * HEAD_DIM;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const uint32_t channel = uint32_t(v) * METAL_SIMD_SIZE + lane_index;
      values[v] -= k_mean[mean_base + channel];
    }
  }

  if constexpr (KV_MODE != 0) {
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      values[v] *= uzu::kv_layout::rotation_sign(uint(v) * METAL_SIMD_SIZE + lane_index);
    }
    hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane_index, values);
  }

  // Transpose strided (v * 32 + lane) -> contiguous (lane * VALUES_PER_LANE + v).
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    tg_scratch[uint(v) * METAL_SIMD_SIZE + lane_index] = values[v];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    values[v] = tg_scratch[uint(lane_index) * VALUES_PER_LANE + v];
  }

  if (is_query) {
    const size_t q_row = size_t(head_idx) * suffix_length + token_idx;
    device bfloat* dst = q_out + q_row * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      dst[v] = bfloat(values[v]);
    }
    return;
  }

  // Mirror post-k_mean, post-WHT K and V into bf16_sinks for leading tokens [0..4)
  // immediately before 4-bit NVFP4 quantization so reads need zero extra WHT and preserve
  // softmax shift invariance (-q^T * k_mean) across all keys including sinks.
  if (has_bf16_sinks && !is_query && abs_tok < BF16_SINK_COUNT) {
    const size_t sink_base =
        ((size_t(kv_head) * BF16_SINK_COUNT + abs_tok) * 2ul + (is_key ? 0ul : 1ul)) * HEAD_DIM;
    device bfloat* sink_dst = bf16_sinks + sink_base + uint(lane_index) * VALUES_PER_LANE;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      sink_dst[v] = bfloat(values[v]);
    }
  }

  const uint32_t page_idx = abs_tok / meta.tokens_per_page;
  const uint32_t tok_in_page = abs_tok % meta.tokens_per_page;
  const size_t page_base = (size_t(kv_head) * size_t(meta.max_pages_per_head) + page_idx) * PAGE_BYTES;

  if constexpr (KV_MODE == 0 || KV_MODE == 4) {
    device uchar* dst_codes =
        kv_pages + page_base + (is_key ? size_t(meta.k_code_off) + size_t(tok_in_page) * size_t(meta.k_code_bytes_tok)
                                       : size_t(meta.v_code_off) + size_t(tok_in_page) * size_t(meta.v_code_bytes_tok));
    device uchar* dst_scales = kv_pages + page_base +
                               (is_key ? size_t(meta.k_scale_off) + size_t(tok_in_page) * size_t(meta.k_scale_bytes_tok)
                                       : size_t(meta.v_scale_off) + size_t(tok_in_page) * size_t(meta.v_scale_bytes_tok));
    quantize_nvfp4_four_over_six_lane<VALUES_PER_LANE>(values, lane_index, dst_codes, dst_scales);
  } else if (is_key) {
    device int8_t* dst_codes = reinterpret_cast<device int8_t*>(
        kv_pages + page_base + size_t(meta.k_code_off) + size_t(tok_in_page) * size_t(meta.k_code_bytes_tok)
    );
    device bfloat* dst_scale = reinterpret_cast<device bfloat*>(
        kv_pages + page_base + size_t(meta.k_scale_off) + size_t(tok_in_page) * size_t(meta.k_scale_bytes_tok)
    );
    float abs_max = 0.0f;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      abs_max = max(abs_max, fabs(values[v]));
    }
    abs_max = simd_max(abs_max);
    const bfloat scale = bfloat(abs_max > 0.0f ? metal::precise::divide(abs_max, Q8_MAX) : 1.0f);
    const float scale_f = float(scale);
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const int code = int(clamp(rint(metal::precise::divide(values[v], scale_f)), -Q8_MAX, Q8_MAX));
      dst_codes[uint(lane_index) * VALUES_PER_LANE + v] = int8_t(code);
    }
    if (lane_index == 0) {
      *dst_scale = scale;
    }
  } else if constexpr (KV_MODE == 3) {
    device int8_t* dst_codes = reinterpret_cast<device int8_t*>(
        kv_pages + page_base + size_t(meta.v_code_off) + size_t(tok_in_page) * size_t(meta.v_code_bytes_tok)
    );
    device bfloat* dst_scale = reinterpret_cast<device bfloat*>(
        kv_pages + page_base + size_t(meta.v_scale_off) + size_t(tok_in_page) * size_t(meta.v_scale_bytes_tok)
    );
    float abs_max = 0.0f;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      abs_max = max(abs_max, fabs(values[v]));
    }
    abs_max = simd_max(abs_max);
    const bfloat scale = bfloat(abs_max > 0.0f ? metal::precise::divide(abs_max, Q8_MAX) : 1.0f);
    const float scale_f = float(scale);
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const int code = int(clamp(rint(metal::precise::divide(values[v], scale_f)), -Q8_MAX, Q8_MAX));
      dst_codes[uint(lane_index) * VALUES_PER_LANE + v] = int8_t(code);
    }
    if (lane_index == 0) {
      *dst_scale = scale;
    }
  } else {
    float l_min = values[0];
    float l_max = values[0];
    METAL_PRAGMA_UNROLL
    for (ushort v = 1; v < VALUES_PER_LANE; ++v) {
      l_min = min(l_min, values[v]);
      l_max = max(l_max, values[v]);
    }
    const float v_min = simd_min(l_min);
    const float v_max = simd_max(l_max);
    constexpr float Q_MAX = (KV_MODE == 1) ? 15.0f : 7.0f;
    const float range = v_max - v_min;
    const bfloat scale = bfloat(range > 0.0f ? metal::precise::divide(range, Q_MAX) : 1.0f);
    const bfloat zero = bfloat(v_min);
    const float scale_f = float(scale);
    const float zero_f = float(zero);

    uint q[VALUES_PER_LANE];
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      q[v] = uint(clamp(rint(metal::precise::divide(values[v] - zero_f, scale_f)), 0.0f, Q_MAX));
    }

    device uchar* dst_codes =
        kv_pages + page_base + size_t(meta.v_code_off) + size_t(tok_in_page) * size_t(meta.v_code_bytes_tok);
    device bfloat* dst_scale = reinterpret_cast<device bfloat*>(
        kv_pages + page_base + size_t(meta.v_scale_off) + size_t(tok_in_page) * size_t(meta.v_scale_bytes_tok)
    );
    if constexpr (KV_MODE == 1) {
      METAL_PRAGMA_UNROLL
      for (ushort b = 0; b < VALUES_PER_LANE / 2; ++b) {
        dst_codes[uint(lane_index) * (VALUES_PER_LANE / 2) + b] = uchar(q[2 * b] | (q[2 * b + 1] << 4u));
      }
    } else {
      if constexpr (VALUES_PER_LANE == 8) {
        const uint p = q[0] | (q[1] << 3u) | (q[2] << 6u) | (q[3] << 9u) | (q[4] << 12u) | (q[5] << 15u) |
                       (q[6] << 18u) | (q[7] << 21u);
        dst_codes[uint(lane_index) * 3u + 0u] = uchar(p & 0xFFu);
        dst_codes[uint(lane_index) * 3u + 1u] = uchar((p >> 8u) & 0xFFu);
        dst_codes[uint(lane_index) * 3u + 2u] = uchar((p >> 16u) & 0xFFu);
      } else {
        const uint p12 = q[0] | (q[1] << 3u) | (q[2] << 6u) | (q[3] << 9u);
        const uint partner_p12 = simd_shuffle_xor(p12, 1);
        if ((lane_index & 1u) == 0u) {
          const uint p = p12 | (partner_p12 << 12u);
          const uint out_idx = (uint(lane_index) >> 1u) * 3u;
          dst_codes[out_idx + 0u] = uchar(p & 0xFFu);
          dst_codes[out_idx + 1u] = uchar((p >> 8u) & 0xFFu);
          dst_codes[out_idx + 2u] = uchar((p >> 16u) & 0xFFu);
        }
      }
    }
    if (lane_index == 0) {
      dst_scale[0] = scale;
      dst_scale[1] = zero;
    }
  }
}
