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

namespace {

constexpr constant size_t PAGE_BYTES = 262144ul;
constexpr constant uint QSA_BLOCK_TOKENS = 4u;
constexpr constant uint BF16_SINK_COUNT = 4u;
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

template <uint HEAD_DIM, uint KV_MODE, uint ELEMS_PER_LANE>
METAL_FUNC void dequant_k_ch(
    const device uchar* kv_pages,
    const device bfloat* bf16_sinks,
    uint kv_head,
    uint abs_tok,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    bool has_bf16_sinks,
    uint ch_base,
    thread float (&out)[ELEMS_PER_LANE]
) {
  if (has_bf16_sinks && abs_tok < BF16_SINK_COUNT) {
    const size_t sink_base = (size_t(kv_head) * BF16_SINK_COUNT + abs_tok) * 2ul * HEAD_DIM + ch_base;
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
      out[e] = float(bf16_sinks[sink_base + e]);
    }
    return;
  }
  const uint page = abs_tok / meta.tokens_per_page;
  const size_t tip = size_t(abs_tok % meta.tokens_per_page);
  const size_t pbase = (size_t(kv_head) * size_t(meta.max_pages_per_head) + page) * PAGE_BYTES;

  if constexpr (KV_MODE == 0 || KV_MODE == 4) {
    const device uchar* codes = kv_pages + pbase + size_t(meta.k_code_off) + tip * size_t(meta.k_code_bytes_tok);
    const device uchar* scales = kv_pages + pbase + size_t(meta.k_scale_off) + tip * size_t(meta.k_scale_bytes_tok);
    const float s = float(uzu::e4m3_to_half(scales[ch_base >> 4u]));
    if constexpr (ELEMS_PER_LANE == 2) {
      const uchar byte = codes[ch_base >> 1u];
      out[0] = float(uzu::fp4_to_half(byte & 0xFu)) * s;
      out[1] = float(uzu::fp4_to_half(byte >> 4u)) * s;
    } else {
      const uchar byte = codes[ch_base >> 1u];
      const uchar nibble = (ch_base & 1u) ? (byte >> 4u) : (byte & 0xFu);
      out[0] = float(uzu::fp4_to_half(nibble)) * s;
    }
  } else {
    const device int8_t* codes = reinterpret_cast<const device int8_t*>(
        kv_pages + pbase + size_t(meta.k_code_off) + tip * size_t(meta.k_code_bytes_tok)
    );
    const device bfloat* scale_ptr = reinterpret_cast<const device bfloat*>(
        kv_pages + pbase + size_t(meta.k_scale_off) + tip * size_t(meta.k_scale_bytes_tok)
    );
    const float s = float(*scale_ptr);
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
      out[e] = float(codes[ch_base + e]) * s;
    }
  }
}

template <uint HEAD_DIM, uint KV_MODE, uint ELEMS_PER_LANE>
METAL_FUNC void dequant_v_ch(
    const device uchar* kv_pages,
    const device bfloat* bf16_sinks,
    uint kv_head,
    uint abs_tok,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    bool has_bf16_sinks,
    uint ch_base,
    thread float (&out)[ELEMS_PER_LANE]
) {
  if (has_bf16_sinks && abs_tok < BF16_SINK_COUNT) {
    const size_t sink_base = ((size_t(kv_head) * BF16_SINK_COUNT + abs_tok) * 2ul + 1ul) * HEAD_DIM + ch_base;
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
      out[e] = float(bf16_sinks[sink_base + e]);
    }
    return;
  }
  const uint page = abs_tok / meta.tokens_per_page;
  const size_t tip = size_t(abs_tok % meta.tokens_per_page);
  const size_t pbase = (size_t(kv_head) * size_t(meta.max_pages_per_head) + page) * PAGE_BYTES;

  if constexpr (KV_MODE == 0 || KV_MODE == 4) {
    const device uchar* codes = kv_pages + pbase + size_t(meta.v_code_off) + tip * size_t(meta.v_code_bytes_tok);
    const device uchar* scales = kv_pages + pbase + size_t(meta.v_scale_off) + tip * size_t(meta.v_scale_bytes_tok);
    const float s = float(uzu::e4m3_to_half(scales[ch_base >> 4u]));
    if constexpr (ELEMS_PER_LANE == 2) {
      const uchar byte = codes[ch_base >> 1u];
      out[0] = float(uzu::fp4_to_half(byte & 0xFu)) * s;
      out[1] = float(uzu::fp4_to_half(byte >> 4u)) * s;
    } else {
      const uchar byte = codes[ch_base >> 1u];
      const uchar nibble = (ch_base & 1u) ? (byte >> 4u) : (byte & 0xFu);
      out[0] = float(uzu::fp4_to_half(nibble)) * s;
    }
  } else if constexpr (KV_MODE == 3) {
    const device int8_t* codes = reinterpret_cast<const device int8_t*>(
        kv_pages + pbase + size_t(meta.v_code_off) + tip * size_t(meta.v_code_bytes_tok)
    );
    const device bfloat* scale_ptr = reinterpret_cast<const device bfloat*>(
        kv_pages + pbase + size_t(meta.v_scale_off) + tip * size_t(meta.v_scale_bytes_tok)
    );
    const float s = float(*scale_ptr);
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
      out[e] = float(codes[ch_base + e]) * s;
    }
  } else if constexpr (KV_MODE == 1) {
    const device uchar* codes = kv_pages + pbase + size_t(meta.v_code_off) + tip * size_t(meta.v_code_bytes_tok);
    const device bfloat* scale_ptr = reinterpret_cast<const device bfloat*>(
        kv_pages + pbase + size_t(meta.v_scale_off) + tip * size_t(meta.v_scale_bytes_tok)
    );
    const float s = float(scale_ptr[0]);
    const float z = float(scale_ptr[1]);
    if constexpr (ELEMS_PER_LANE == 2) {
      const uchar byte = codes[ch_base >> 1u];
      out[0] = fma(s, float(byte & 0xFu), z);
      out[1] = fma(s, float(byte >> 4u), z);
    } else {
      const uchar byte = codes[ch_base >> 1u];
      const uchar nibble = (ch_base & 1u) ? (byte >> 4u) : (byte & 0xFu);
      out[0] = fma(s, float(nibble), z);
    }
  } else {
    const device uchar* codes = kv_pages + pbase + size_t(meta.v_code_off) + tip * size_t(meta.v_code_bytes_tok);
    const device bfloat* scale_ptr = reinterpret_cast<const device bfloat*>(
        kv_pages + pbase + size_t(meta.v_scale_off) + tip * size_t(meta.v_scale_bytes_tok)
    );
    const float s = float(scale_ptr[0]);
    const float z = float(scale_ptr[1]);
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
      const uint ch = ch_base + e;
      const uint grp = ch >> 3u;
      const uint p = uint(codes[grp * 3u + 0u]) | (uint(codes[grp * 3u + 1u]) << 8u) |
                     (uint(codes[grp * 3u + 2u]) << 16u);
      const float q = float((p >> ((ch & 7u) * 3u)) & 7u);
      out[e] = fma(s, q, z);
    }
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

// Apple9 GQA-grouped unified-page attention kernel (4 simdgroups = 128 threads, 8 Q rows/TG).
// Register-streamed K/V with 1.5 KiB TG SRAM (sg_dots[8][4][4] + wht_buf[HEAD_DIM]).
// Writes final BF16 directly with fused sinks, inverse WHT, and gate when !is_split,
// or BF16 partials + FP32 LSE stats when is_split.
template <uint HEAD_DIM, uint KV_MODE>
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4)
KERNEL(PagedAttentionGqaV2)(
    const device bfloat* q_prepared,
    const device uchar* kv_pages,
    const device bfloat* bf16_sinks OPTIONAL(has_bf16_sinks),
    const device int* selected_blocks OPTIONAL(is_sparse),
    const device uzu::trie::TrieNode* trie OPTIONAL(is_trie),
    const device bfloat* gate OPTIONAL(!is_split && has_gate),
    const device bfloat* attn_sinks OPTIONAL(!is_split && has_sinks),
    device bfloat* out_or_partial,
    device float* partial_maxs OPTIONAL(is_split),
    device float* partial_sums OPTIONAL(is_split),
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& num_kv_heads,
    const constant uint32_t& suffix_length,
    const constant uint32_t& prefix_length,
    const constant uint32_t& q_tiles_per_kv,
    const constant uint32_t& num_splits,
    const constant float& attn_scale,
    const constant uint32_t& blocks_per_query OPTIONAL(is_sparse),
    const constant uint32_t& gate_row_stride OPTIONAL(!is_split && has_gate),
    const bool is_causal SPECIALIZE,
    const bool is_sparse SPECIALIZE,
    const bool is_trie SPECIALIZE,
    const bool is_split SPECIALIZE,
    const bool has_gate SPECIALIZE,
    const bool per_head_gate SPECIALIZE,
    const bool has_sinks SPECIALIZE,
    const bool has_bf16_sinks SPECIALIZE,
    threadgroup float sg_dots[8][4][4],
    threadgroup float wht_buf[HEAD_DIM],
    const uint32_t kv_head GROUPS(num_kv_heads),
    const uint32_t q_tile GROUPS(q_tiles_per_kv),
    const uint32_t split_idx GROUPS(num_splits),
    const uint32_t tid THREADS(128)
) {
  constexpr uint ELEMS_PER_LANE = HEAD_DIM / 128u;
  constexpr uint Q_ROWS_TILE = 8u;
  const uint lane = tid & 31u;
  const uint sg_id = tid >> 5u;
  const uint ch_base = tid * ELEMS_PER_LANE;

  const uint gqa_factor = num_q_heads / num_kv_heads;
  const uint q_head_groups = (gqa_factor + Q_ROWS_TILE - 1u) / Q_ROWS_TILE;
  const uint q_tok_sparse = q_tile / q_head_groups;

  uint q_tok_r[Q_ROWS_TILE];
  uint q_head_global[Q_ROWS_TILE];
  bool valid_r[Q_ROWS_TILE];
  bool active_r[Q_ROWS_TILE];
  float q_reg[Q_ROWS_TILE][ELEMS_PER_LANE];
  float m_r[Q_ROWS_TILE];
  float l_r[Q_ROWS_TILE];
  float o_r[Q_ROWS_TILE][ELEMS_PER_LANE];

  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < Q_ROWS_TILE; ++r) {
    const uint q_tok = is_sparse ? q_tok_sparse : ((q_tile * Q_ROWS_TILE + r) / gqa_factor);
    const uint q_head_local = is_sparse ? ((q_tile % q_head_groups) * Q_ROWS_TILE + r)
                                        : ((q_tile * Q_ROWS_TILE + r) % gqa_factor);
    const bool in_bounds = (q_tok < suffix_length) && (q_head_local < gqa_factor);
    const bool is_pad = is_trie && in_bounds && (trie[q_tok].trie_start == 0xFFFFFFFFu);

    q_tok_r[r] = q_tok;
    q_head_global[r] = kv_head * gqa_factor + q_head_local;
    valid_r[r] = in_bounds;
    active_r[r] = in_bounds && !is_pad;
    m_r[r] = -INFINITY;
    l_r[r] = 0.0f;

    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
      o_r[r][e] = 0.0f;
      q_reg[r][e] = active_r[r] ? float(q_prepared[(size_t(q_head_global[r]) * suffix_length + q_tok) * HEAD_DIM + ch_base + e])
                                : 0.0f;
    }
  }

  const float log2_scale = attn_scale * M_LOG2E_F;

  const auto attend_block4 = [&](const uint4 tok_ids, const bool4 key_valid, const bool apply_suffix_mask) {
    float k_vals[4][ELEMS_PER_LANE];
    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < 4; ++j) {
      if (key_valid[j]) {
        dequant_k_ch<HEAD_DIM, KV_MODE, ELEMS_PER_LANE>(
            kv_pages, bf16_sinks, kv_head, tok_ids[j], meta, has_bf16_sinks, ch_base, k_vals[j]
        );
      }
    }

    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_ROWS_TILE; ++r) {
      METAL_PRAGMA_UNROLL
      for (uint j = 0; j < 4; ++j) {
        float d = 0.0f;
        if (active_r[r] && key_valid[j]) {
          METAL_PRAGMA_UNROLL
          for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
            d = fma(q_reg[r][e], k_vals[j][e], d);
          }
        }
        const float d_sg = simd_sum(d);
        if (lane == 0u) {
          sg_dots[r][j][sg_id] = d_sg;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Precompute suffix visibility flags from the real trie.h ancestor interval [trie_start, trie_end].
    uint4 key_trie_start(0u);
    uint4 key_trie_end(0u);
    if (apply_suffix_mask && is_trie) {
      METAL_PRAGMA_UNROLL
      for (uint j = 0; j < 4; ++j) {
        if (key_valid[j]) {
          const uzu::trie::TrieNode node = trie[tok_ids[j] - prefix_length];
          key_trie_start[j] = node.trie_start;
          key_trie_end[j] = node.trie_end;
        } else {
          key_trie_start[j] = 0xFFFFFFFFu;
        }
      }
    }

    float probs[Q_ROWS_TILE][4];
    float max_prob[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_ROWS_TILE; ++r) {
      const float4 s_raw = float4(
          sg_dots[r][0][0] + sg_dots[r][0][1] + sg_dots[r][0][2] + sg_dots[r][0][3],
          sg_dots[r][1][0] + sg_dots[r][1][1] + sg_dots[r][1][2] + sg_dots[r][1][3],
          sg_dots[r][2][0] + sg_dots[r][2][1] + sg_dots[r][2][2] + sg_dots[r][2][3],
          sg_dots[r][3][0] + sg_dots[r][3][1] + sg_dots[r][3][2] + sg_dots[r][3][3]
      );
      float4 scores(-INFINITY);
      bool4 row_key_vis(false);
      if (active_r[r]) {
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4; ++j) {
          bool vis = key_valid[j];
          if (vis && apply_suffix_mask) {
            if (is_trie) {
              vis = (key_trie_start[j] != 0xFFFFFFFFu) && (q_tok_r[r] >= key_trie_start[j]) &&
                    (q_tok_r[r] <= key_trie_end[j]);
            } else if (is_causal) {
              vis = (tok_ids[j] - prefix_length) <= q_tok_r[r];
            }
          }
          row_key_vis[j] = vis;
          scores[j] = vis ? (s_raw[j] * log2_scale) : -INFINITY;
        }
        const float tile_max = max(max(scores.x, scores.y), max(scores.z, scores.w));
        const float next_max = max(m_r[r], tile_max);
        if (isfinite(next_max)) {
          const float corr = l_r[r] > 0.0f ? fast::exp2(m_r[r] - next_max) : 0.0f;
          if (l_r[r] > 0.0f) {
            METAL_PRAGMA_UNROLL
            for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
              o_r[r][e] *= corr;
            }
            l_r[r] *= corr;
          }
          const float4 p = select(float4(0.0f), fast::exp2(scores - next_max), row_key_vis);
          l_r[r] += p.x + p.y + p.z + p.w;
          m_r[r] = next_max;
          METAL_PRAGMA_UNROLL
          for (uint j = 0; j < 4; ++j) {
            probs[r][j] = p[j];
            max_prob[j] = max(max_prob[j], p[j]);
          }
        } else {
          METAL_PRAGMA_UNROLL
          for (uint j = 0; j < 4; ++j) {
            probs[r][j] = 0.0f;
          }
        }
      } else {
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4; ++j) {
          probs[r][j] = 0.0f;
        }
      }
    }

    // Ensure every simdgroup finishes reading sg_dots before the next block overwrites it.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    METAL_PRAGMA_UNROLL
    for (uint j = 0; j < 4; ++j) {
      if (key_valid[j] && max_prob[j] >= SPARSE_V_EPS) {
        float v_vals[ELEMS_PER_LANE];
        dequant_v_ch<HEAD_DIM, KV_MODE, ELEMS_PER_LANE>(
            kv_pages, bf16_sinks, kv_head, tok_ids[j], meta, has_bf16_sinks, ch_base, v_vals
        );
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < Q_ROWS_TILE; ++r) {
          const float pr = probs[r][j];
          if (pr >= SPARSE_V_EPS) {
            METAL_PRAGMA_UNROLL
            for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
              o_r[r][e] = fma(pr, v_vals[e], o_r[r][e]);
            }
          }
        }
      }
    }
  };

  // --- PHASE 1: COMMITTED PREFIX [0 .. prefix_length) ---
  if (is_sparse) {
    const uint num_full_blocks = prefix_length / QSA_BLOCK_TOKENS;
    const uint b_per_split = (blocks_per_query + num_splits - 1u) / num_splits;
    const uint b_start = split_idx * b_per_split;
    const uint b_end = min(blocks_per_query, b_start + b_per_split);
    const device int* q_blocks = selected_blocks + size_t(q_tok_sparse) * blocks_per_query;

    for (uint b = b_start; b < b_end; ++b) {
      const int blk_signed = q_blocks[b];
      if (blk_signed < 0 || uint(blk_signed) >= num_full_blocks) {
        continue;
      }
      const uint base_tok = uint(blk_signed) * QSA_BLOCK_TOKENS;
      attend_block4(uint4(base_tok, base_tok + 1u, base_tok + 2u, base_tok + 3u), bool4(true), false);
    }

    if (split_idx == 0u) {
      const uint tail_start = num_full_blocks * QSA_BLOCK_TOKENS;
      if (tail_start < prefix_length) {
        const uint4 tok_ids(tail_start, tail_start + 1u, tail_start + 2u, tail_start + 3u);
        const bool4 valid_mask(
            tok_ids.x < prefix_length,
            tok_ids.y < prefix_length,
            tok_ids.z < prefix_length,
            tok_ids.w < prefix_length
        );
        attend_block4(tok_ids, valid_mask, false);
      }
    }
  } else {
    const uint k_per_split = (prefix_length + num_splits - 1u) / num_splits;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = min(prefix_length, k_start + k_per_split);
    for (uint k = k_start; k < k_end; k += 4u) {
      const uint4 tok_ids(k, k + 1u, k + 2u, k + 3u);
      const bool4 valid_mask(tok_ids.x < k_end, tok_ids.y < k_end, tok_ids.z < k_end, tok_ids.w < k_end);
      attend_block4(tok_ids, valid_mask, false);
    }
  }

  // --- PHASE 2: SUFFIX TOKENS [prefix_length .. prefix_length + suffix_length) ON split_idx == 0 ONLY ---
  if (split_idx == 0u) {
    for (uint k_rel = 0u; k_rel < suffix_length; k_rel += 4u) {
      const uint4 tok_ids(
          prefix_length + k_rel,
          prefix_length + k_rel + 1u,
          prefix_length + k_rel + 2u,
          prefix_length + k_rel + 3u
      );
      const bool4 valid_mask(
          k_rel < suffix_length,
          (k_rel + 1u) < suffix_length,
          (k_rel + 2u) < suffix_length,
          (k_rel + 3u) < suffix_length
      );
      attend_block4(tok_ids, valid_mask, true);
    }
  }

  // --- PHASE 3: EPILOGUE ---
  if (is_split) {
    const size_t total_q_rows = size_t(num_q_heads) * suffix_length;
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_ROWS_TILE; ++r) {
      if (!valid_r[r]) {
        continue;
      }
      const size_t q_row_global = size_t(q_head_global[r]) * suffix_length + q_tok_r[r];
      const size_t partial_slot = size_t(split_idx) * total_q_rows + q_row_global;
      device bfloat* dst = out_or_partial + partial_slot * HEAD_DIM + ch_base;
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
        dst[e] = bfloat(o_r[r][e]);
      }
      if (sg_id == 0u && lane == 0u) {
        partial_maxs[partial_slot] = m_r[r];
        partial_sums[partial_slot] = l_r[r];
      }
    }
    return;
  }

  // !is_split: fused sinks, single inverse WHT, fused gate / per_head_gate -> final BF16 output.
  constexpr ushort WHT_VALS = HEAD_DIM / METAL_SIMD_SIZE;
  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < Q_ROWS_TILE; ++r) {
    if (!valid_r[r]) {
      continue;
    }
    const uint qh = q_head_global[r];
    const uint qt = q_tok_r[r];
    const size_t out_base = (size_t(qt) * num_q_heads + qh) * HEAD_DIM + ch_base;

    if (!active_r[r]) {
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
        out_or_partial[out_base + e] = bfloat(0.0f);
      }
      continue;
    }

    float denom = l_r[r];
    float corr = 1.0f;
    if (has_sinks) {
      const float sink_score = float(attn_sinks[qh]) * M_LOG2E_F;
      const float gmax = max(m_r[r], sink_score);
      if (isfinite(gmax)) {
        corr = denom > 0.0f ? fast::exp2(m_r[r] - gmax) : 0.0f;
        denom = denom * corr + fast::exp2(sink_score - gmax);
      } else {
        corr = 0.0f;
        denom = 0.0f;
      }
    }
    const float inv_denom = denom > 0.0f ? (corr / denom) : 0.0f;

    float vals[ELEMS_PER_LANE];
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
      vals[e] = o_r[r][e] * inv_denom;
    }

    if constexpr (KV_MODE != 0) {
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
        wht_buf[ch_base + e] = vals[e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_id == 0u) {
        float rotated[WHT_VALS];
        METAL_PRAGMA_UNROLL
        for (ushort v = 0; v < WHT_VALS; ++v) {
          rotated[v] = wht_buf[uint(v) * METAL_SIMD_SIZE + lane];
        }
        hadamard::simdgroup_transform<WHT_VALS, METAL_SIMD_SIZE>(ushort(lane), rotated);
        METAL_PRAGMA_UNROLL
        for (ushort v = 0; v < WHT_VALS; ++v) {
          const uint ch = uint(v) * METAL_SIMD_SIZE + lane;
          wht_buf[ch] = rotated[v] * uzu::kv_layout::rotation_sign(ch);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
        vals[e] = wht_buf[ch_base + e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS_PER_LANE; ++e) {
      float out_v = vals[e];
      if (has_gate) {
        const uint gate_ch = per_head_gate ? qh : (qh * HEAD_DIM + ch_base + e);
        const size_t gate_off = size_t(qt) * gate_row_stride + gate_ch;
        out_v = sigmoid_gate(out_v, float(gate[gate_off]));
      }
      out_or_partial[out_base + e] = bfloat(out_v);
    }
  }
}

// Fused Split-K combine: reads BF16 partials + FP32 LSE stats, merges in FP32 with optional
// attention sinks, applies single inverse WHT (KV_MODE != 0), applies fused gate/per_head_gate,
// and writes final BF16 output.
template <uint HEAD_DIM, uint KV_MODE>
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4)
KERNEL(PagedSplitKCombineV2)(
    const device bfloat* partial_out,
    const device float* partial_maxs,
    const device float* partial_sums,
    device bfloat* output,
    const device bfloat* attn_sinks OPTIONAL(has_sinks),
    const device bfloat* gate OPTIONAL(has_gate),
    const device uzu::trie::TrieNode* trie OPTIONAL(is_trie),
    const constant uint32_t& num_q_heads,
    const constant uint32_t& suffix_length,
    const constant uint32_t& num_splits,
    const constant uint32_t& gate_row_stride OPTIONAL(has_gate),
    const bool has_sinks SPECIALIZE,
    const bool has_gate SPECIALIZE,
    const bool per_head_gate SPECIALIZE,
    const bool is_trie SPECIALIZE,
    threadgroup float tg_scratch[HEAD_DIM],
    const uint32_t q_row GROUPS(num_q_heads * suffix_length),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const ushort lane_index = ushort(lane);
  const uint32_t q_head = q_row / suffix_length;
  const uint32_t q_tok = q_row % suffix_length;
  const size_t out_base = (size_t(q_tok) * num_q_heads + q_head) * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;

  if (is_trie && trie[q_tok].trie_start == 0xFFFFFFFFu) {
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      output[out_base + v] = bfloat(0.0f);
    }
    return;
  }

  const size_t stride_rows = size_t(num_q_heads) * suffix_length;
  const float sink_score = has_sinks ? float(attn_sinks[q_head]) * M_LOG2E_F : -INFINITY;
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
      const device bfloat* src = partial_out + slot * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
        acc[v] = fma(weight, float(src[v]), acc[v]);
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

  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    float out_v = acc[v];
    if (has_gate) {
      const uint ch = uint(lane_index) * VALUES_PER_LANE + v;
      const uint gate_ch = per_head_gate ? q_head : (q_head * HEAD_DIM + ch);
      const size_t gate_off = size_t(q_tok) * gate_row_stride + gate_ch;
      out_v = sigmoid_gate(out_v, float(gate[gate_off]));
    }
    output[out_base + v] = bfloat(out_v);
  }
}

// Computes per-head post-norm, post-RoPE channel means k_mean[kv_head, d] over the initial
// linear prefill tokens [4..suffix_length), excluding leading sink tokens [0..4).
template <typename ElementT, uint HEAD_DIM>
VARIANTS(ElementT, bfloat, float)
VARIANTS(HEAD_DIM, 128, 256)
KERNEL(PagedKMeanCompute)(
    const device ElementT* qkvg,
    device float* k_mean,
    const device float* rope_inverse_frequencies OPTIONAL(rope_kind != RoPEKind::None),
    const constant uzu::rope::RoPEGridParams& rope_grid OPTIONAL(has_rope_grid),
    const device float* key_norm_scales OPTIONAL(has_key_norm_scales),
    const constant uzu::qkv_norm::QKVNormParams& norm_params,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& rope_dim OPTIONAL(rope_kind != RoPEKind::None),
    const constant float& rope_scale OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& rope_position_offset OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& input_row_stride,
    const constant uint32_t& suffix_length,
    const RoPEKind rope_kind SPECIALIZE,
    const uint32_t num_kv_heads SPECIALIZE,
    const bool has_key_norm_scales SPECIALIZE,
    const bool has_rope_grid SPECIALIZE,
    const uint32_t kv_head GROUPS(num_kv_heads),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const ushort lane_index = ushort(lane);
  const size_t mean_base = size_t(kv_head) * HEAD_DIM;

  if (suffix_length <= BF16_SINK_COUNT) {
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      k_mean[mean_base + uint(v) * METAL_SIMD_SIZE + lane_index] = 0.0f;
    }
    return;
  }

  constexpr uint NORM_IDX = 1u; // key norm
  const uint32_t norm_op = norm_params.op[NORM_IDX];
  const bool norm_enabled = norm_op != uint32_t(uzu::qkv_norm::QKVL2Op::None);
  const bool norm_full_layer = norm_params.full_layer[NORM_IDX] != 0u;
  const float norm_scale_offset = norm_params.scale_offset[NORM_IDX];
  const bool has_rope = rope_kind != RoPEKind::None;
  const bool use_mrope =
      has_rope_grid && (rope_kind == RoPEKind::ContiguousGrid || rope_kind == RoPEKind::InterleavedGrid);
  const uint32_t head_idx = num_q_heads + kv_head;

  float acc[VALUES_PER_LANE] = {};
  for (uint32_t tok = BF16_SINK_COUNT; tok < suffix_length; ++tok) {
    const device ElementT* head = qkvg + size_t(tok) * input_row_stride + size_t(head_idx) * HEAD_DIM;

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
      const float epsilon = norm_params.epsilon[NORM_IDX];
      row_scale = norm_op == uint32_t(uzu::qkv_norm::QKVL2Op::Clip)
                      ? min(1.0f, norm_params.clip_threshold[NORM_IDX] / (sqrt(sum_sq) + epsilon))
                      : rsqrt(sum_sq / float(HEAD_DIM) + epsilon);
    }

    uint32_t rope_position = has_rope ? (rope_position_offset + tok) : 0u;
    uint32_t grid_row = 0u;
    uint32_t grid_column = 0u;
    if (use_mrope) {
      const uint3 coordinates = mrope_coordinates(rope_grid, rope_position_offset, tok);
      rope_position = coordinates.x;
      grid_column = coordinates.y;
      grid_row = coordinates.z;
    }

    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const uint32_t channel = uint32_t(v) * METAL_SIMD_SIZE + lane_index;
      ElementT element = paged_prepare_norm(
          head[channel],
          channel,
          row_scale,
          key_norm_scales,
          has_key_norm_scales,
          norm_enabled,
          norm_full_layer,
          norm_scale_offset
      );
      if (has_rope && channel < rope_dim) {
        const uint half_dim = rope_dim / 2u;
        const uint paired_channel = channel < half_dim ? channel + half_dim : channel - half_dim;
        const float paired = float(paged_prepare_norm(
            head[paired_channel],
            paired_channel,
            row_scale,
            key_norm_scales,
            has_key_norm_scales,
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
      acc[v] += float(element);
    }
  }

  const float inv_count = 1.0f / float(suffix_length - BF16_SINK_COUNT);
  METAL_PRAGMA_UNROLL
  for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
    k_mean[mean_base + uint(v) * METAL_SIMD_SIZE + lane_index] = acc[v] * inv_count;
  }
}
