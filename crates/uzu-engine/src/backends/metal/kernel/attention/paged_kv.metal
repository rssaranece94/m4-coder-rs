#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/microfloat.h"
#include "../hadamard_transform/hadamard_transform.h"
#include "../matmul/common/fragment.h"
#include "../matmul/common/simdgroup_fragment_ops.h"
#include "kv_layout.h"
#include "rope.h"
#include "../generated/kv_cache_update.h"
#include "../generated/kv_page_layout.h"
#include "../generated/qkv_norm.h"
#include "../generated/rope.h"
#include "../generated/trie.h"
#include "../common/sigmoid.h"

using namespace metal;
using namespace uzu::matmul;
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

// Vectorized full-HEAD_DIM K loader for 32-lane simdgroup (page math hoisted by caller).
// ELEMS = HEAD_DIM / 32 (4 for D=128, 8 for D=256).
template <uint HEAD_DIM, uint KV_MODE, uint ELEMS>
METAL_FUNC void load_k_vec_sg(
    const device uchar* k_codes_base,
    const device uchar* k_scales_base,
    const device bfloat* bf16_sinks,
    uint kv_head,
    uint abs_tok,
    uint tip,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    bool has_bf16_sinks,
    uint ch,
    thread float (&out)[ELEMS],
    thread float& out_scale
) {
  if (has_bf16_sinks && abs_tok < BF16_SINK_COUNT) {
    const size_t sink_base = (size_t(kv_head) * BF16_SINK_COUNT + abs_tok) * 2ul * HEAD_DIM + ch;
    const bfloat4 v0 = *reinterpret_cast<const device bfloat4*>(bf16_sinks + sink_base);
    out[0] = float(v0[0]);
    out[1] = float(v0[1]);
    out[2] = float(v0[2]);
    out[3] = float(v0[3]);
    if constexpr (ELEMS == 8) {
      const bfloat4 v1 = *reinterpret_cast<const device bfloat4*>(bf16_sinks + sink_base + 4u);
      out[4] = float(v1[0]);
      out[5] = float(v1[1]);
      out[6] = float(v1[2]);
      out[7] = float(v1[3]);
    }
    out_scale = 1.0f;
    return;
  }

  if constexpr (KV_MODE == 5) {
    const device bfloat* codes_bf =
        reinterpret_cast<const device bfloat*>(k_codes_base + size_t(tip) * size_t(meta.k_code_bytes_tok)) + ch;
    const bfloat4 v0 = *reinterpret_cast<const device bfloat4*>(codes_bf);
    out[0] = float(v0[0]);
    out[1] = float(v0[1]);
    out[2] = float(v0[2]);
    out[3] = float(v0[3]);
    if constexpr (ELEMS == 8) {
      const bfloat4 v1 = *reinterpret_cast<const device bfloat4*>(codes_bf + 4u);
      out[4] = float(v1[0]);
      out[5] = float(v1[1]);
      out[6] = float(v1[2]);
      out[7] = float(v1[3]);
    }
    out_scale = 1.0f;
  } else if constexpr (KV_MODE == 0 || KV_MODE == 4) {
    const device uchar* codes = k_codes_base + size_t(tip) * size_t(meta.k_code_bytes_tok) + (ch >> 1u);
    const device uchar* scales = k_scales_base + size_t(tip) * size_t(meta.k_scale_bytes_tok);
    const float s = float(uzu::e4m3_to_half(scales[ch >> 4u]));
    if constexpr (ELEMS == 4) {
      const uint packed = uint(*reinterpret_cast<const device ushort*>(codes));
      out[0] = float(uzu::fp4_to_half(uchar((packed >> 0u) & 0xFu))) * s;
      out[1] = float(uzu::fp4_to_half(uchar((packed >> 4u) & 0xFu))) * s;
      out[2] = float(uzu::fp4_to_half(uchar((packed >> 8u) & 0xFu))) * s;
      out[3] = float(uzu::fp4_to_half(uchar((packed >> 12u) & 0xFu))) * s;
    } else {
      const uint packed = *reinterpret_cast<const device uint*>(codes);
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < 8; ++e) {
        out[e] = float(uzu::fp4_to_half(uchar((packed >> (e * 4u)) & 0xFu))) * s;
      }
    }
    // Group-16 scales vary across lanes, so apply per-lane before simd_sum().
    out_scale = 1.0f;
  } else {
    const device char4* codes4 = reinterpret_cast<const device char4*>(
        k_codes_base + size_t(tip) * size_t(meta.k_code_bytes_tok) + ch
    );
    const char4 c0 = codes4[0];
    out[0] = float(c0.x);
    out[1] = float(c0.y);
    out[2] = float(c0.z);
    out[3] = float(c0.w);
    if constexpr (ELEMS == 8) {
      const char4 c1 = codes4[1];
      out[4] = float(c1.x);
      out[5] = float(c1.y);
      out[6] = float(c1.z);
      out[7] = float(c1.w);
    }
    out_scale = float(*reinterpret_cast<const device bfloat*>(k_scales_base + size_t(tip) * size_t(meta.k_scale_bytes_tok)));
  }
}

// Vectorized full-HEAD_DIM V loader for 32-lane simdgroup (page math hoisted by caller).
// Returns already-dequantized values in `out[ELEMS]`.
template <uint HEAD_DIM, uint KV_MODE, uint ELEMS>
METAL_FUNC void load_v_vec_sg(
    const device uchar* v_codes_base,
    const device uchar* v_scales_base,
    const device bfloat* bf16_sinks,
    uint kv_head,
    uint abs_tok,
    uint tip,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    bool has_bf16_sinks,
    uint ch,
    thread float (&out)[ELEMS]
) {
  if (has_bf16_sinks && abs_tok < BF16_SINK_COUNT) {
    const size_t sink_base = ((size_t(kv_head) * BF16_SINK_COUNT + abs_tok) * 2ul + 1ul) * HEAD_DIM + ch;
    const bfloat4 v0 = *reinterpret_cast<const device bfloat4*>(bf16_sinks + sink_base);
    out[0] = float(v0[0]);
    out[1] = float(v0[1]);
    out[2] = float(v0[2]);
    out[3] = float(v0[3]);
    if constexpr (ELEMS == 8) {
      const bfloat4 v1 = *reinterpret_cast<const device bfloat4*>(bf16_sinks + sink_base + 4u);
      out[4] = float(v1[0]);
      out[5] = float(v1[1]);
      out[6] = float(v1[2]);
      out[7] = float(v1[3]);
    }
    return;
  }

  if constexpr (KV_MODE == 5) {
    const device bfloat* codes_bf =
        reinterpret_cast<const device bfloat*>(v_codes_base + size_t(tip) * size_t(meta.v_code_bytes_tok)) + ch;
    const bfloat4 v0 = *reinterpret_cast<const device bfloat4*>(codes_bf);
    out[0] = float(v0[0]);
    out[1] = float(v0[1]);
    out[2] = float(v0[2]);
    out[3] = float(v0[3]);
    if constexpr (ELEMS == 8) {
      const bfloat4 v1 = *reinterpret_cast<const device bfloat4*>(codes_bf + 4u);
      out[4] = float(v1[0]);
      out[5] = float(v1[1]);
      out[6] = float(v1[2]);
      out[7] = float(v1[3]);
    }
  } else if constexpr (KV_MODE == 0 || KV_MODE == 4) {
    const device uchar* codes = v_codes_base + size_t(tip) * size_t(meta.v_code_bytes_tok) + (ch >> 1u);
    const device uchar* scales = v_scales_base + size_t(tip) * size_t(meta.v_scale_bytes_tok);
    const float s = float(uzu::e4m3_to_half(scales[ch >> 4u]));
    if constexpr (ELEMS == 4) {
      const uint packed = uint(*reinterpret_cast<const device ushort*>(codes));
      out[0] = float(uzu::fp4_to_half(uchar((packed >> 0u) & 0xFu))) * s;
      out[1] = float(uzu::fp4_to_half(uchar((packed >> 4u) & 0xFu))) * s;
      out[2] = float(uzu::fp4_to_half(uchar((packed >> 8u) & 0xFu))) * s;
      out[3] = float(uzu::fp4_to_half(uchar((packed >> 12u) & 0xFu))) * s;
    } else {
      const uint packed = *reinterpret_cast<const device uint*>(codes);
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < 8; ++e) {
        out[e] = float(uzu::fp4_to_half(uchar((packed >> (e * 4u)) & 0xFu))) * s;
      }
    }
  } else if constexpr (KV_MODE == 3) {
    const device char4* codes4 = reinterpret_cast<const device char4*>(
        v_codes_base + size_t(tip) * size_t(meta.v_code_bytes_tok) + ch
    );
    const float s = float(*reinterpret_cast<const device bfloat*>(v_scales_base + size_t(tip) * size_t(meta.v_scale_bytes_tok)));
    const char4 c0 = codes4[0];
    out[0] = float(c0.x) * s;
    out[1] = float(c0.y) * s;
    out[2] = float(c0.z) * s;
    out[3] = float(c0.w) * s;
    if constexpr (ELEMS == 8) {
      const char4 c1 = codes4[1];
      out[4] = float(c1.x) * s;
      out[5] = float(c1.y) * s;
      out[6] = float(c1.z) * s;
      out[7] = float(c1.w) * s;
    }
  } else if constexpr (KV_MODE == 1) {
    const device uchar* codes = v_codes_base + size_t(tip) * size_t(meta.v_code_bytes_tok) + (ch >> 1u);
    const device bfloat* sp = reinterpret_cast<const device bfloat*>(
        v_scales_base + size_t(tip) * size_t(meta.v_scale_bytes_tok)
    );
    const float s = float(sp[0]);
    const float z = float(sp[1]);
    if constexpr (ELEMS == 4) {
      const uint packed = uint(*reinterpret_cast<const device ushort*>(codes));
      out[0] = fma(s, float((packed >> 0u) & 0xFu), z);
      out[1] = fma(s, float((packed >> 4u) & 0xFu), z);
      out[2] = fma(s, float((packed >> 8u) & 0xFu), z);
      out[3] = fma(s, float((packed >> 12u) & 0xFu), z);
    } else {
      const uint packed = *reinterpret_cast<const device uint*>(codes);
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < 8; ++e) {
        out[e] = fma(s, float((packed >> (e * 4u)) & 0xFu), z);
      }
    }
  } else {
    const device uchar* codes = v_codes_base + size_t(tip) * size_t(meta.v_code_bytes_tok);
    const device bfloat* sp = reinterpret_cast<const device bfloat*>(
        v_scales_base + size_t(tip) * size_t(meta.v_scale_bytes_tok)
    );
    const float s = float(sp[0]);
    const float z = float(sp[1]);
    const uint grp = ch >> 3u;
    const uint p = uint(codes[grp * 3u + 0u]) | (uint(codes[grp * 3u + 1u]) << 8u) |
                   (uint(codes[grp * 3u + 2u]) << 16u);
    if constexpr (ELEMS == 4) {
      const uint shift = (ch & 4u) ? 12u : 0u;
      out[0] = fma(s, float((p >> (shift + 0u)) & 7u), z);
      out[1] = fma(s, float((p >> (shift + 3u)) & 7u), z);
      out[2] = fma(s, float((p >> (shift + 6u)) & 7u), z);
      out[3] = fma(s, float((p >> (shift + 9u)) & 7u), z);
    } else {
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < 8; ++e) {
        out[e] = fma(s, float((p >> (e * 3u)) & 7u), z);
      }
    }
  }
}

// Preload raw V codes for a 16-element chunk into registers to overlap DRAM latency with Q@K^T.
template <uint HEAD_DIM, uint KV_MODE, uint THREADS_COUNT = 256u, uint BK = 32u>
METAL_FUNC void preload_paged_v_chunks(
    const device uchar* kv_pages,
    uint kv_head,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    bool has_bf16_sinks,
    const threadgroup uint* chunk_toks,
    const threadgroup uint* chunk_page_tip,
    uint tid,
    thread uint4 (&v_raw)[(BK * (HEAD_DIM / 16u)) / THREADS_COUNT]
) {
  constexpr uint CHUNKS_PER_ROW = HEAD_DIM / 16u;
  constexpr uint V_PER_THREAD = (BK * CHUNKS_PER_ROW) / THREADS_COUNT;
  const size_t head_page_base = size_t(kv_head) * size_t(meta.max_pages_per_head);
  const size_t code_off = size_t(meta.v_code_off);
  const size_t code_bt = size_t(meta.v_code_bytes_tok);

  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < V_PER_THREAD; ++i) {
    const uint c = tid + i * THREADS_COUNT;
    const uint k_in_blk = c / CHUNKS_PER_ROW;
    const uint ch_grp = c % CHUNKS_PER_ROW;
    const uint abs_tok = chunk_toks[k_in_blk];
    if (abs_tok == 0xFFFFFFFFu || (has_bf16_sinks && abs_tok < BF16_SINK_COUNT)) {
      v_raw[i] = uint4(0u);
      continue;
    }
    const uint pt = chunk_page_tip[k_in_blk];
    const uint page = pt >> 16u;
    const uint tip = pt & 0xFFFFu;
    const size_t pbase = (head_page_base + size_t(page)) * PAGE_BYTES;
    const device uchar* codes = kv_pages + pbase + code_off + size_t(tip) * code_bt;
    if constexpr (KV_MODE == 3) {
      v_raw[i] = *reinterpret_cast<const device uint4*>(codes + ch_grp * 16u);
    } else if constexpr (KV_MODE == 0 || KV_MODE == 1 || KV_MODE == 4) {
      const uint2 packed = *reinterpret_cast<const device uint2*>(codes + ch_grp * 8u);
      v_raw[i] = uint4(packed.x, packed.y, 0u, 0u);
    } else {
      v_raw[i] = uint4(0u);
    }
  }
}

// Helper: stage 16-element chunks of a BK paged K or V tile into threadgroup half tile [BK, HEAD_DIM+8].
// When IS_VALUE && KV_MODE != 2, consumes preloaded `v_raw` words instead of issuing DRAM loads.
template <uint HEAD_DIM, uint KV_MODE, bool IS_VALUE, uint THREADS_COUNT = 256u, uint BK = 32u>
METAL_FUNC void stage_paged_tile(
    const device uchar* kv_pages,
    const device bfloat* bf16_sinks,
    uint kv_head,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    bool has_bf16_sinks,
    const threadgroup uint* chunk_toks,
    const threadgroup uint* chunk_page_tip,
    const threadgroup float* chunk_v_scales,
    const threadgroup float* chunk_v_zeros,
    const thread uint4 (&v_raw)[(BK * (HEAD_DIM / 16u)) / THREADS_COUNT],
    threadgroup half* kv_tile,
    uint tid
) {
  constexpr uint ROW_STRIDE = HEAD_DIM + 8u;
  constexpr uint CHUNKS_PER_ROW = HEAD_DIM / 16u;
  constexpr uint V_PER_THREAD = (BK * CHUNKS_PER_ROW) / THREADS_COUNT;
  const size_t head_page_base = size_t(kv_head) * size_t(meta.max_pages_per_head);
  const size_t code_off = IS_VALUE ? size_t(meta.v_code_off) : size_t(meta.k_code_off);
  const size_t scale_off = IS_VALUE ? size_t(meta.v_scale_off) : size_t(meta.k_scale_off);
  const size_t code_bt = IS_VALUE ? size_t(meta.v_code_bytes_tok) : size_t(meta.k_code_bytes_tok);
  const size_t scale_bt = IS_VALUE ? size_t(meta.v_scale_bytes_tok) : size_t(meta.k_scale_bytes_tok);

  METAL_PRAGMA_UNROLL
  for (uint i = 0; i < V_PER_THREAD; ++i) {
    const uint c = tid + i * THREADS_COUNT;
    const uint k_in_blk = c / CHUNKS_PER_ROW;
    const uint ch_grp = c % CHUNKS_PER_ROW;
    const uint ch = ch_grp * 16u;
    const uint abs_tok = chunk_toks[k_in_blk];
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(kv_tile + k_in_blk * ROW_STRIDE + ch);

    if (abs_tok == 0xFFFFFFFFu) {
      dst4[0] = half4(0.0h);
      dst4[1] = half4(0.0h);
      dst4[2] = half4(0.0h);
      dst4[3] = half4(0.0h);
      continue;
    }

    if (has_bf16_sinks && abs_tok < BF16_SINK_COUNT) {
      const size_t sink_base =
          ((size_t(kv_head) * BF16_SINK_COUNT + abs_tok) * 2ul + (IS_VALUE ? 1ul : 0ul)) * HEAD_DIM + ch;
      METAL_PRAGMA_UNROLL
      for (uint j = 0; j < 4; ++j) {
        const bfloat4 bv = *reinterpret_cast<const device bfloat4*>(bf16_sinks + sink_base + j * 4u);
        dst4[j] = half4(float4(bv));
      }
      continue;
    }

    const uint pt = chunk_page_tip[k_in_blk];
    const uint page = pt >> 16u;
    const uint tip = pt & 0xFFFFu;
    const size_t pbase = (head_page_base + size_t(page)) * PAGE_BYTES;
    const device uchar* codes = kv_pages + pbase + code_off + size_t(tip) * code_bt;

    if constexpr (KV_MODE == 5) {
      const device bfloat* codes_bf = reinterpret_cast<const device bfloat*>(codes) + ch;
      METAL_PRAGMA_UNROLL
      for (uint j = 0; j < 4; ++j) {
        const bfloat4 bv = *reinterpret_cast<const device bfloat4*>(codes_bf + j * 4u);
        dst4[j] = half4(float4(bv));
      }
    } else if constexpr (KV_MODE == 0 || KV_MODE == 4) {
      const uchar s_byte = kv_pages[pbase + scale_off + size_t(tip) * scale_bt + ch_grp];
      const half s_h = uzu::e4m3_to_half(s_byte);
      const uint2 packed = IS_VALUE ? v_raw[i].xy : *reinterpret_cast<const device uint2*>(codes + ch_grp * 8u);
      const uint w0 = packed.x;
      const uint w1 = packed.y;
      dst4[0] = half4(
          uzu::fp4_to_half(uchar((w0 >> 0u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w0 >> 4u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w0 >> 8u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w0 >> 12u) & 0xFu)) * s_h
      );
      dst4[1] = half4(
          uzu::fp4_to_half(uchar((w0 >> 16u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w0 >> 20u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w0 >> 24u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w0 >> 28u) & 0xFu)) * s_h
      );
      dst4[2] = half4(
          uzu::fp4_to_half(uchar((w1 >> 0u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w1 >> 4u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w1 >> 8u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w1 >> 12u) & 0xFu)) * s_h
      );
      dst4[3] = half4(
          uzu::fp4_to_half(uchar((w1 >> 16u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w1 >> 20u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w1 >> 24u) & 0xFu)) * s_h,
          uzu::fp4_to_half(uchar((w1 >> 28u) & 0xFu)) * s_h
      );
    } else if constexpr (!IS_VALUE || KV_MODE == 3) {
      const uint4 raw = IS_VALUE ? v_raw[i] : *reinterpret_cast<const device uint4*>(codes + ch);
      if constexpr (IS_VALUE) {
        const float s = chunk_v_scales[k_in_blk];
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4; ++j) {
          dst4[j] = half4(float4(as_type<char4>(raw[j])) * s);
        }
      } else {
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4; ++j) {
          dst4[j] = half4(as_type<char4>(raw[j]));
        }
      }
    } else if constexpr (KV_MODE == 1) {
      const float s = chunk_v_scales[k_in_blk];
      const float z = chunk_v_zeros[k_in_blk];
      const uint2 packed = v_raw[i].xy;
      const uint w0 = packed.x;
      const uint w1 = packed.y;
      dst4[0] = half4(
          fma(s, float((w0 >> 0u) & 0xFu), z),
          fma(s, float((w0 >> 4u) & 0xFu), z),
          fma(s, float((w0 >> 8u) & 0xFu), z),
          fma(s, float((w0 >> 12u) & 0xFu), z)
      );
      dst4[1] = half4(
          fma(s, float((w0 >> 16u) & 0xFu), z),
          fma(s, float((w0 >> 20u) & 0xFu), z),
          fma(s, float((w0 >> 24u) & 0xFu), z),
          fma(s, float((w0 >> 28u) & 0xFu), z)
      );
      dst4[2] = half4(
          fma(s, float((w1 >> 0u) & 0xFu), z),
          fma(s, float((w1 >> 4u) & 0xFu), z),
          fma(s, float((w1 >> 8u) & 0xFu), z),
          fma(s, float((w1 >> 12u) & 0xFu), z)
      );
      dst4[3] = half4(
          fma(s, float((w1 >> 16u) & 0xFu), z),
          fma(s, float((w1 >> 20u) & 0xFu), z),
          fma(s, float((w1 >> 24u) & 0xFu), z),
          fma(s, float((w1 >> 28u) & 0xFu), z)
      );
    } else {
      const float s = chunk_v_scales[k_in_blk];
      const float z = chunk_v_zeros[k_in_blk];
      const uint grp0 = ch_grp * 2u;
      const uint grp1 = grp0 + 1u;
      const uint p0 = uint(codes[grp0 * 3u + 0u]) | (uint(codes[grp0 * 3u + 1u]) << 8u) |
                      (uint(codes[grp0 * 3u + 2u]) << 16u);
      const uint p1 = uint(codes[grp1 * 3u + 0u]) | (uint(codes[grp1 * 3u + 1u]) << 8u) |
                      (uint(codes[grp1 * 3u + 2u]) << 16u);
      dst4[0] = half4(
          fma(s, float((p0 >> 0u) & 7u), z),
          fma(s, float((p0 >> 3u) & 7u), z),
          fma(s, float((p0 >> 6u) & 7u), z),
          fma(s, float((p0 >> 9u) & 7u), z)
      );
      dst4[1] = half4(
          fma(s, float((p0 >> 12u) & 7u), z),
          fma(s, float((p0 >> 15u) & 7u), z),
          fma(s, float((p0 >> 18u) & 7u), z),
          fma(s, float((p0 >> 21u) & 7u), z)
      );
      dst4[2] = half4(
          fma(s, float((p1 >> 0u) & 7u), z),
          fma(s, float((p1 >> 3u) & 7u), z),
          fma(s, float((p1 >> 6u) & 7u), z),
          fma(s, float((p1 >> 9u) & 7u), z)
      );
      dst4[3] = half4(
          fma(s, float((p1 >> 12u) & 7u), z),
          fma(s, float((p1 >> 15u) & 7u), z),
          fma(s, float((p1 >> 18u) & 7u), z),
          fma(s, float((p1 >> 21u) & 7u), z)
      );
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
VARIANTS(KV_MODE, 0, 1, 2, 3, 4, 5)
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

  if constexpr (KV_MODE != 0 && KV_MODE != 5) {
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

  if constexpr (KV_MODE == 5) {
    device bfloat* dst = reinterpret_cast<device bfloat*>(
        kv_pages + page_base + (is_key ? size_t(meta.k_code_off) + size_t(tok_in_page) * size_t(meta.k_code_bytes_tok)
                                       : size_t(meta.v_code_off) + size_t(tok_in_page) * size_t(meta.v_code_bytes_tok))
    ) + uint(lane_index) * VALUES_PER_LANE;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      dst[v] = bfloat(values[v]);
    }
  } else if constexpr (KV_MODE == 0 || KV_MODE == 4) {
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

// Fast Decode / Short-Verify paged attention kernel (4 simdgroups = 128 threads, 1 KV head/TG).
// Each 32-lane simdgroup owns the FULL HEAD_DIM (4 elems/lane for D=128, 8 for D=256):
//   - ZERO threadgroup_barriers inside the entire kernel (single simd_sum() per key!)
//   - half q_reg[Q_PER_SG][ELEMS] + 1-key streaming -> low registers, zero spilling on Apple9
//   - Page-hoisted loops (no per-token div/mod) + vectorized char4/ushort/uint loads
//   - Parallel per-simdgroup inverse WHT in epilogue (simdgroup_barrier only!)
template <uint HEAD_DIM, uint KV_MODE, uint Q_PER_SG>
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4, 5)
VARIANTS(Q_PER_SG, 1, 2)
KERNEL(PagedAttentionDecodeV2)(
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
    threadgroup float tg_wht[4][HEAD_DIM],
    const uint32_t kv_head GROUPS(num_kv_heads),
    const uint32_t q_tile GROUPS(q_tiles_per_kv),
    const uint32_t split_idx GROUPS(num_splits),
    const uint32_t tid THREADS(128)
) {
  constexpr uint ELEMS = HEAD_DIM / METAL_SIMD_SIZE; // 4 (D=128) or 8 (D=256)
  constexpr uint ROWS_PER_TG = 4u * Q_PER_SG;
  const uint lane = tid & 31u;
  const uint sg_id = tid >> 5u;
  const uint ch = lane * ELEMS;

  const uint gqa_factor = num_q_heads / num_kv_heads;
  const uint q_head_groups = (gqa_factor + ROWS_PER_TG - 1u) / ROWS_PER_TG;
  const uint q_tok_sparse = q_tile / q_head_groups;

  const float log2_scale = attn_scale * M_LOG2E_F;
  uint q_tok_r[Q_PER_SG];
  uint q_head_r[Q_PER_SG];
  bool valid_r[Q_PER_SG];
  bool active_r[Q_PER_SG];
  half q_reg[Q_PER_SG][ELEMS];
  float o_reg[Q_PER_SG][ELEMS];
  float m_r[Q_PER_SG];
  float l_r[Q_PER_SG];

  bool any_active = false;
  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < Q_PER_SG; ++r) {
    const uint local_row = sg_id * Q_PER_SG + r;
    const uint q_tok = is_sparse ? q_tok_sparse : ((q_tile * ROWS_PER_TG + local_row) / gqa_factor);
    const uint q_head_local = is_sparse ? ((q_tile % q_head_groups) * ROWS_PER_TG + local_row)
                                        : ((q_tile * ROWS_PER_TG + local_row) % gqa_factor);
    const bool in_bounds = (q_tok < suffix_length) && (q_head_local < gqa_factor);
    const bool is_pad = is_trie && in_bounds && (trie[q_tok].trie_start == 0xFFFFFFFFu);

    q_tok_r[r] = q_tok;
    q_head_r[r] = kv_head * gqa_factor + q_head_local;
    valid_r[r] = in_bounds;
    active_r[r] = in_bounds && !is_pad;
    any_active = any_active || active_r[r];
    m_r[r] = -INFINITY;
    l_r[r] = 0.0f;

    if (active_r[r]) {
      const size_t q_base = (size_t(q_head_r[r]) * suffix_length + q_tok) * HEAD_DIM + ch;
      const bfloat4 bv0 = *reinterpret_cast<const device bfloat4*>(q_prepared + q_base);
      q_reg[r][0] = half(float(bv0[0]) * log2_scale);
      q_reg[r][1] = half(float(bv0[1]) * log2_scale);
      q_reg[r][2] = half(float(bv0[2]) * log2_scale);
      q_reg[r][3] = half(float(bv0[3]) * log2_scale);
      if constexpr (ELEMS == 8) {
        const bfloat4 bv1 = *reinterpret_cast<const device bfloat4*>(q_prepared + q_base + 4u);
        q_reg[r][4] = half(float(bv1[0]) * log2_scale);
        q_reg[r][5] = half(float(bv1[1]) * log2_scale);
        q_reg[r][6] = half(float(bv1[2]) * log2_scale);
        q_reg[r][7] = half(float(bv1[3]) * log2_scale);
      }
    } else {
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
        q_reg[r][e] = 0.0h;
      }
    }
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS; ++e) {
      o_reg[r][e] = 0.0f;
    }
  }

  const size_t head_page_base = size_t(kv_head) * size_t(meta.max_pages_per_head);
  const uint tpp = meta.tokens_per_page;

  const auto attend_tile = [&](
      const device uchar* k_codes_base,
      const device uchar* v_codes_base,
      const device uchar* k_scales_base,
      const device uchar* v_scales_base,
      uint abs_base,
      uint tip_base,
      uint n_keys,
      bool apply_suffix_mask
  ) {
    // Store one key's score per lane (32 lanes == TILE_KEYS=32, zero TG SRAM, zero barriers!).
    float s_tile[Q_PER_SG];
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_PER_SG; ++r) {
      s_tile[r] = -INFINITY;
    }

    for (uint j = 0; j < n_keys; ++j) {
      const uint abs_tok = abs_base + j;
      uint key_trie_start = 0u;
      uint key_trie_end = 0u;
      if (apply_suffix_mask && is_trie) {
        const uzu::trie::TrieNode node = trie[abs_tok - prefix_length];
        key_trie_start = node.trie_start;
        key_trie_end = node.trie_end;
      }

      float k_vals[ELEMS];
      float k_scale;
      load_k_vec_sg<HEAD_DIM, KV_MODE, ELEMS>(
          k_codes_base, k_scales_base, bf16_sinks, kv_head, abs_tok, tip_base + j, meta, has_bf16_sinks, ch, k_vals,
          k_scale
      );

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < Q_PER_SG; ++r) {
        float dot_val = 0.0f;
        if (active_r[r]) {
          METAL_PRAGMA_UNROLL
          for (uint e = 0; e < ELEMS; ++e) {
            dot_val = fma(float(q_reg[r][e]), k_vals[e], dot_val);
          }
        }
        const float s_raw = simd_sum(dot_val) * k_scale;
        if (lane == j) {
          bool vis = active_r[r];
          if (vis && apply_suffix_mask) {
            if (is_trie) {
              vis = (key_trie_start != 0xFFFFFFFFu) && (q_tok_r[r] >= key_trie_start) && (q_tok_r[r] <= key_trie_end);
            } else if (is_causal) {
              vis = (abs_tok - prefix_length) <= q_tok_r[r];
            }
          }
          s_tile[r] = vis ? s_raw : -INFINITY;
        }
      }
    }

    // One tile_max, one exp2, and one o_reg rescale per TILE_KEYS=32 keys (32x less overhead!).
    float p_tile[Q_PER_SG];
    float max_p_lane = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_PER_SG; ++r) {
      const float tile_max = simd_max(s_tile[r]);
      if (isfinite(tile_max)) {
        const float next_max = max(m_r[r], tile_max);
        if (l_r[r] > 0.0f && next_max > m_r[r]) {
          const float corr = fast::exp2(m_r[r] - next_max);
          METAL_PRAGMA_UNROLL
          for (uint e = 0; e < ELEMS; ++e) {
            o_reg[r][e] *= corr;
          }
          l_r[r] *= corr;
        }
        const float p_lane = (s_tile[r] > -INFINITY) ? fast::exp2(s_tile[r] - next_max) : 0.0f;
        l_r[r] += simd_sum(p_lane);
        m_r[r] = next_max;
        p_tile[r] = p_lane;
        max_p_lane = max(max_p_lane, p_lane);
      } else {
        p_tile[r] = 0.0f;
      }
    }

    // Visit ONLY keys whose max probability across Q rows >= SPARSE_V_EPS (skips 97%+ of V loads at 64K!).
    uint active_mask = static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot(max_p_lane >= SPARSE_V_EPS)));
    while (active_mask != 0u) {
      const uint j = ctz(active_mask);
      active_mask &= active_mask - 1u;
      float v_vals[ELEMS];
      load_v_vec_sg<HEAD_DIM, KV_MODE, ELEMS>(
          v_codes_base, v_scales_base, bf16_sinks, kv_head, abs_base + j, tip_base + j, meta, has_bf16_sinks, ch, v_vals
      );
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < Q_PER_SG; ++r) {
        const float pr = simd_shuffle(p_tile[r], ushort(j));
        if (pr >= SPARSE_V_EPS) {
          METAL_PRAGMA_UNROLL
          for (uint e = 0; e < ELEMS; ++e) {
            o_reg[r][e] = fma(pr, v_vals[e], o_reg[r][e]);
          }
        }
      }
    }
  };

  // Parallel 8-key-row x 4-keys/lane tile matching vector.metal (CHANNEL_LANES=4, 2 shuffles vs 160).
  // Used on full 32-key dense prefix tiles (zero barriers, zero TG SRAM, full DRAM coalescing).
  const auto attend_tile_32_par = [&](
      const device uchar* k_codes_base,
      const device uchar* v_codes_base,
      const device uchar* k_scales_base,
      const device uchar* v_scales_base,
      uint abs_base,
      uint tip_base
  ) {
    constexpr uint CHANNEL_LANES = 4u;
    constexpr uint KEY_ROWS = 8u;
    constexpr uint KEYS_PER_LANE = 4u;
    const uint key_row = lane / CHANNEL_LANES;
    const uint ch_grp = lane % CHANNEL_LANES;
    const size_t kc_bt = size_t(meta.k_code_bytes_tok);
    const size_t ks_bt = size_t(meta.k_scale_bytes_tok);

    float4 scores[Q_PER_SG] = {};
    if constexpr (KV_MODE == 5) {
      METAL_PRAGMA_UNROLL
      for (uint f = 0; f < HEAD_DIM / 16u; ++f) {
        const uint ch_f = f * 16u + ch_grp * 4u;
        float4 qv[Q_PER_SG];
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < Q_PER_SG; ++r) {
          if (active_r[r]) {
            const size_t qb = (size_t(q_head_r[r]) * suffix_length + q_tok_r[r]) * HEAD_DIM + ch_f;
            qv[r] = float4(*reinterpret_cast<const device bfloat4*>(q_prepared + qb)) * log2_scale;
          } else {
            qv[r] = float4(0.0f);
          }
        }
        METAL_PRAGMA_UNROLL
        for (uint i = 0; i < KEYS_PER_LANE; ++i) {
          const uint tip_i = tip_base + key_row + i * KEY_ROWS;
          const device bfloat* kb =
              reinterpret_cast<const device bfloat*>(k_codes_base + size_t(tip_i) * kc_bt) + ch_f;
          const float4 kv = float4(*reinterpret_cast<const device bfloat4*>(kb));
          METAL_PRAGMA_UNROLL
          for (uint r = 0; r < Q_PER_SG; ++r) {
            scores[r][i] += dot(qv[r], kv);
          }
        }
      }
    } else if constexpr (KV_MODE == 0 || KV_MODE == 4) {
      METAL_PRAGMA_UNROLL
      for (uint f = 0; f < HEAD_DIM / 16u; ++f) {
        const uint ch_f = f * 16u + ch_grp * 4u;
        float4 qv[Q_PER_SG];
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < Q_PER_SG; ++r) {
          if (active_r[r]) {
            const size_t qb = (size_t(q_head_r[r]) * suffix_length + q_tok_r[r]) * HEAD_DIM + ch_f;
            qv[r] = float4(*reinterpret_cast<const device bfloat4*>(q_prepared + qb)) * log2_scale;
          } else {
            qv[r] = float4(0.0f);
          }
        }
        METAL_PRAGMA_UNROLL
        for (uint i = 0; i < KEYS_PER_LANE; ++i) {
          const uint tok_i = abs_base + key_row + i * KEY_ROWS;
          const uint tip_i = tip_base + key_row + i * KEY_ROWS;
          float4 kv;
          if (has_bf16_sinks && tok_i < BF16_SINK_COUNT) {
            const size_t sb = (size_t(kv_head) * BF16_SINK_COUNT + tok_i) * 2ul * HEAD_DIM + ch_f;
            kv = float4(*reinterpret_cast<const device bfloat4*>(bf16_sinks + sb));
          } else {
            const ushort packed = *reinterpret_cast<const device ushort*>(k_codes_base + size_t(tip_i) * kc_bt + (ch_f >> 1u));
            const float s = float(uzu::e4m3_to_half(k_scales_base[size_t(tip_i) * ks_bt + (ch_f >> 4u)]));
            kv = float4(
                float(uzu::fp4_to_half(uchar((packed >> 0u) & 0xFu))),
                float(uzu::fp4_to_half(uchar((packed >> 4u) & 0xFu))),
                float(uzu::fp4_to_half(uchar((packed >> 8u) & 0xFu))),
                float(uzu::fp4_to_half(uchar((packed >> 12u) & 0xFu)))
            ) * s;
          }
          METAL_PRAGMA_UNROLL
          for (uint r = 0; r < Q_PER_SG; ++r) {
            scores[r][i] += dot(qv[r], kv);
          }
        }
      }
    } else {
      for (uint f = 0; f < HEAD_DIM / 16u; ++f) {
        const uint ch_f = f * 16u + ch_grp * 4u;
        float4 qv[Q_PER_SG];
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < Q_PER_SG; ++r) {
          if (active_r[r]) {
            const size_t qb = (size_t(q_head_r[r]) * suffix_length + q_tok_r[r]) * HEAD_DIM + ch_f;
            qv[r] = float4(*reinterpret_cast<const device bfloat4*>(q_prepared + qb)) * log2_scale;
          } else {
            qv[r] = float4(0.0f);
          }
        }
        METAL_PRAGMA_UNROLL
        for (uint i = 0; i < KEYS_PER_LANE; ++i) {
          const uint tip_i = tip_base + key_row + i * KEY_ROWS;
          const float4 kv = float4(*reinterpret_cast<const device char4*>(k_codes_base + size_t(tip_i) * kc_bt + ch_f));
          METAL_PRAGMA_UNROLL
          for (uint r = 0; r < Q_PER_SG; ++r) {
            scores[r][i] += dot(qv[r], kv);
          }
        }
      }
      float4 k_scl;
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < KEYS_PER_LANE; ++i) {
        const uint tip_i = tip_base + key_row + i * KEY_ROWS;
        k_scl[i] = float(*reinterpret_cast<const device bfloat*>(k_scales_base + size_t(tip_i) * ks_bt));
      }
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < Q_PER_SG; ++r) {
        scores[r] *= k_scl;
      }
    }

    float4 probs[Q_PER_SG];
    float4 max_p4 = float4(0.0f);
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_PER_SG; ++r) {
      METAL_PRAGMA_UNROLL
      for (ushort off = 1; off < CHANNEL_LANES; off *= 2) {
        scores[r] += simd_shuffle_xor(scores[r], off);
      }
      if (active_r[r]) {
        const float tile_max = simd_max(max(max(scores[r].x, scores[r].y), max(scores[r].z, scores[r].w)));
        const float next_max = max(m_r[r], tile_max);
        if (l_r[r] > 0.0f && next_max > m_r[r]) {
          const float corr = fast::exp2(m_r[r] - next_max);
          METAL_PRAGMA_UNROLL
          for (uint e = 0; e < ELEMS; ++e) {
            o_reg[r][e] *= corr;
          }
          l_r[r] *= corr;
        }
        probs[r] = fast::exp2(scores[r] - next_max);
        l_r[r] += simd_sum(probs[r].x + probs[r].y + probs[r].z + probs[r].w) / float(CHANNEL_LANES);
        m_r[r] = next_max;
        max_p4 = max(max_p4, probs[r]);
      } else {
        probs[r] = float4(0.0f);
      }
    }

    // Check only active keys using 4 ballot masks (skips 97%+ of V loads on long contexts!).
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < KEYS_PER_LANE; ++i) {
      uint mask = static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot((ch_grp == 0u) && (max_p4[i] >= SPARSE_V_EPS))));
      while (mask != 0u) {
        const uint src_lane = ctz(mask);
        mask &= mask - 1u;
        const uint key_off = (src_lane / CHANNEL_LANES) + i * KEY_ROWS;
        float v_vals[ELEMS];
        load_v_vec_sg<HEAD_DIM, KV_MODE, ELEMS>(
            v_codes_base, v_scales_base, bf16_sinks, kv_head, abs_base + key_off, tip_base + key_off, meta,
            has_bf16_sinks, ch, v_vals
        );
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < Q_PER_SG; ++r) {
          const float pr = simd_shuffle(probs[r][i], ushort(src_lane));
          if (pr >= SPARSE_V_EPS) {
            METAL_PRAGMA_UNROLL
            for (uint e = 0; e < ELEMS; ++e) {
              o_reg[r][e] = fma(pr, v_vals[e], o_reg[r][e]);
            }
          }
        }
      }
    }
  };

  if (any_active) {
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
        // tpp is a multiple of QSA_BLOCK_TOKENS (4), so a 4-token block never straddles pages.
        const uint page = base_tok / tpp;
        const uint tip_base = base_tok % tpp;
        const size_t pbase = (head_page_base + size_t(page)) * PAGE_BYTES;
        const device uchar* kc = kv_pages + pbase + size_t(meta.k_code_off);
        const device uchar* vc = kv_pages + pbase + size_t(meta.v_code_off);
        const device uchar* ks = kv_pages + pbase + size_t(meta.k_scale_off);
        const device uchar* vs = kv_pages + pbase + size_t(meta.v_scale_off);
        attend_tile(kc, vc, ks, vs, base_tok, tip_base, QSA_BLOCK_TOKENS, false);
      }

      if (split_idx == 0u) {
        const uint tail_start = num_full_blocks * QSA_BLOCK_TOKENS;
        if (tail_start < prefix_length) {
          const uint page = tail_start / tpp;
          const uint tip_base = tail_start % tpp;
          const size_t pbase = (head_page_base + size_t(page)) * PAGE_BYTES;
          const device uchar* kc = kv_pages + pbase + size_t(meta.k_code_off);
          const device uchar* vc = kv_pages + pbase + size_t(meta.v_code_off);
          const device uchar* ks = kv_pages + pbase + size_t(meta.k_scale_off);
          const device uchar* vs = kv_pages + pbase + size_t(meta.v_scale_off);
          attend_tile(kc, vc, ks, vs, tail_start, tip_base, prefix_length - tail_start, false);
        }
      }
    } else {
      const uint k_per_split = (prefix_length + num_splits - 1u) / num_splits;
      const uint k_start = split_idx * k_per_split;
      const uint k_end = min(prefix_length, k_start + k_per_split);
      if (k_start < k_end) {
        uint page = k_start / tpp;
        uint tip = k_start % tpp;
        uint k = k_start;
        while (k < k_end) {
          const size_t pbase = (head_page_base + size_t(page)) * PAGE_BYTES;
          const device uchar* kc = kv_pages + pbase + size_t(meta.k_code_off);
          const device uchar* vc = kv_pages + pbase + size_t(meta.v_code_off);
          const device uchar* ks = kv_pages + pbase + size_t(meta.k_scale_off);
          const device uchar* vs = kv_pages + pbase + size_t(meta.v_scale_off);
          const uint end_tip = min(tpp, tip + (k_end - k));
          while (tip < end_tip) {
            const uint n_keys = min(32u, end_tip - tip);
            if (n_keys == 32u && !(has_bf16_sinks && k < BF16_SINK_COUNT)) {
              attend_tile_32_par(kc, vc, ks, vs, k, tip);
            } else {
              attend_tile(kc, vc, ks, vs, k, tip, n_keys, false);
            }
            tip += n_keys;
            k += n_keys;
          }
          ++page;
          tip = 0u;
        }
      }
    }

    // --- PHASE 2: SUFFIX TOKENS [prefix_length .. prefix_length + suffix_length) ON split_idx == 0 ONLY ---
    if (split_idx == 0u && suffix_length > 0u) {
      const uint s_start = prefix_length;
      const uint s_end = prefix_length + suffix_length;
      uint page = s_start / tpp;
      uint tip = s_start % tpp;
      uint k = s_start;
      while (k < s_end) {
        const size_t pbase = (head_page_base + size_t(page)) * PAGE_BYTES;
        const device uchar* kc = kv_pages + pbase + size_t(meta.k_code_off);
        const device uchar* vc = kv_pages + pbase + size_t(meta.v_code_off);
        const device uchar* ks = kv_pages + pbase + size_t(meta.k_scale_off);
        const device uchar* vs = kv_pages + pbase + size_t(meta.v_scale_off);
        const uint end_tip = min(tpp, tip + (s_end - k));
        while (tip < end_tip) {
          const uint n_keys = min(32u, end_tip - tip);
          attend_tile(kc, vc, ks, vs, k, tip, n_keys, true);
          tip += n_keys;
          k += n_keys;
        }
        ++page;
        tip = 0u;
      }
    }
  }

  // --- PHASE 3: EPILOGUE ---
  if (is_split) {
    const size_t total_q_rows = size_t(num_q_heads) * suffix_length;
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_PER_SG; ++r) {
      if (!valid_r[r]) {
        continue;
      }
      const size_t q_row_global = size_t(q_head_r[r]) * suffix_length + q_tok_r[r];
      const size_t partial_slot = size_t(split_idx) * total_q_rows + q_row_global;
      device bfloat* dst = out_or_partial + partial_slot * HEAD_DIM + ch;
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
        dst[e] = bfloat(o_reg[r][e]);
      }
      if (lane == 0u) {
        partial_maxs[partial_slot] = m_r[r];
        partial_sums[partial_slot] = l_r[r];
      }
    }
    return;
  }

  // !is_split: fully parallel per-simdgroup inverse WHT (zero threadgroup_barrier!)
  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < Q_PER_SG; ++r) {
    if (!valid_r[r]) {
      continue;
    }
    const uint qh = q_head_r[r];
    const uint qt = q_tok_r[r];
    const size_t out_base = (size_t(qt) * num_q_heads + qh) * HEAD_DIM + ch;

    if (!active_r[r]) {
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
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

    float vals[ELEMS];
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS; ++e) {
      vals[e] = o_reg[r][e] * inv_denom;
    }

    if constexpr (KV_MODE != 0 && KV_MODE != 5) {
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
        tg_wht[sg_id][ch + e] = vals[e];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      float rotated[ELEMS];
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < ELEMS; ++v) {
        rotated[v] = tg_wht[sg_id][uint(v) * METAL_SIMD_SIZE + lane];
      }
      hadamard::simdgroup_transform<ELEMS, METAL_SIMD_SIZE>(ushort(lane), rotated);
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < ELEMS; ++v) {
        const uint channel = uint(v) * METAL_SIMD_SIZE + lane;
        tg_wht[sg_id][channel] = rotated[v] * uzu::kv_layout::rotation_sign(channel);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
        vals[e] = tg_wht[sg_id][ch + e];
      }
    }

    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS; ++e) {
      float out_v = vals[e];
      if (has_gate) {
        const uint gate_ch = per_head_gate ? qh : (qh * HEAD_DIM + ch + e);
        const size_t gate_off = size_t(qt) * gate_row_stride + gate_ch;
        out_v = sigmoid_gate(out_v, float(gate[gate_off]));
      }
      out_or_partial[out_base + e] = bfloat(out_v);
    }
  }
}

// Q-Tiled FlashAttention-style prefill / deep-verify kernel for unified 256 KiB pages.
// Mirrors matrix_simd.h: 8 simdgroups (256 threads), BK=32 keys, half8x8 simdgroup_matrix MMA,
// BLOCK_ROWS=64 (D=128, SLICES=1) or 32 (D=256, SLICES=2), reusing every paged K/V DRAM block
// across 32-64 query rows with causal early-exit and parallel 8-simdgroup inverse WHT epilogue.
template <uint HEAD_DIM, uint KV_MODE>
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4, 5)
KERNEL(PagedAttentionPrefillV2)(
    const device bfloat* q_prepared,
    const device uchar* kv_pages,
    const device bfloat* bf16_sinks OPTIONAL(has_bf16_sinks),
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
    const constant uint32_t& gate_row_stride OPTIONAL(!is_split && has_gate),
    const bool is_causal SPECIALIZE,
    const bool is_trie SPECIALIZE,
    const bool is_split SPECIALIZE,
    const bool has_gate SPECIALIZE,
    const bool per_head_gate SPECIALIZE,
    const bool has_sinks SPECIALIZE,
    const bool has_bf16_sinks SPECIALIZE,
    threadgroup half kv_tile[(HEAD_DIM == 256 ? 8448 : 8192)],
    threadgroup float exchange[(HEAD_DIM == 256 ? 2048 : 1)],
    threadgroup float2 tile_stats[64],
    threadgroup uint chunk_toks[128],
    threadgroup uint chunk_page_tip[128],
    threadgroup float chunk_k_scales[128],
    threadgroup float chunk_v_scales[128],
    threadgroup float chunk_v_zeros[128],
    const uint32_t kv_head GROUPS(num_kv_heads),
    const uint32_t q_tile GROUPS(q_tiles_per_kv),
    const uint32_t split_idx GROUPS(num_splits),
    const uint32_t tid THREADS(256)
) {
  constexpr uint BK = 32u;
  constexpr uint ROW_STRIDE = HEAD_DIM + 8u;
  constexpr uint NUM_SG = 8u;
  constexpr uint SLICES = HEAD_DIM / 128u; // 1 (D=128) or 2 (D=256)
  constexpr uint BANDS = NUM_SG / SLICES;  // 8 (D=128) or 4 (D=256)
  constexpr uint SLICE_COLS = HEAD_DIM / SLICES;
  constexpr uint BLOCK_ROWS = BANDS * 8u;  // 64 (D=128) or 32 (D=256)
  using Ops = SimdgroupFragmentOps;
  constexpr uint DEPTH_FRAGMENTS = SLICE_COLS / Ops::FRAGMENT_ROWS;
  constexpr uint KEY_FRAGMENTS = BK / Ops::FRAGMENT_COLS;
  constexpr uint VALUE_FRAGMENTS = SLICE_COLS / Ops::FRAGMENT_COLS;
  using Query = Fragment<half, 1, 1, Ops>;
  using Keys = Fragment<half, 1, KEY_FRAGMENTS, Ops, ReadTranspose>;
  using Scores = Fragment<float, 1, KEY_FRAGMENTS, Ops>;
  using Value = Fragment<half, 1, 1, Ops>;
  using Output = Fragment<float, 1, VALUE_FRAGMENTS, Ops>;

  const ushort lane = ushort(tid & 31u);
  const uint sg_id = tid >> 5u;
  const uint band = sg_id / SLICES;
  const uint slice = sg_id % SLICES;
  const uint gqa_factor = num_q_heads / num_kv_heads;
  const uint grouped_rows = gqa_factor * suffix_length;
  const uint tile_first = q_tile * BLOCK_ROWS;
  const uint row_base = tile_first + band * Ops::FRAGMENT_ROWS;
  const uint channel_base = slice * SLICE_COLS;
  const short2 position = Ops::get_position(lane);
  const uint grouped_row = row_base + uint(position.y);
  const bool row_valid = grouped_row < grouped_rows;
  const uint safe_row = min(grouped_row, grouped_rows - 1u);
  const uint q_head_local = safe_row / suffix_length;
  const uint q_pos = safe_row - q_head_local * suffix_length;
  const bool row_is_pad = is_trie && row_valid && (trie[q_pos].trie_start == 0xFFFFFFFFu);
  const bool row_active = row_valid && !row_is_pad;
  const size_t q_row_global = size_t(kv_head * gqa_factor + q_head_local) * suffix_length + q_pos;
  const float log2_scale = attn_scale * M_LOG2E_F;

  Query queries[DEPTH_FRAGMENTS];
  METAL_PRAGMA_UNROLL
  for (ushort depth = 0; depth < DEPTH_FRAGMENTS; ++depth) {
    const size_t off = q_row_global * HEAD_DIM + channel_base + depth * Ops::FRAGMENT_COLS + uint(position.x);
    if (row_active) {
      queries[depth].fragment_at(0, 0) = half2(float2(
          float(q_prepared[off]) * log2_scale,
          float(q_prepared[off + 1u]) * log2_scale
      ));
    } else {
      queries[depth].fragment_at(0, 0) = half2(0.0h);
    }
  }

  // Compute tile min/max query position for causal block skipping and mask-free prefix fast path.
  const uint tile_last = min(tile_first + BLOCK_ROWS - 1u, grouped_rows - 1u);
  const uint h_first = tile_first / suffix_length;
  const uint h_last = tile_last / suffix_length;
  const uint tile_q_min = (h_first == h_last) ? (tile_first % suffix_length) : 0u;
  const uint tile_q_max = (h_first == h_last) ? (tile_last % suffix_length) : (suffix_length - 1u);
  const uint k_len_total = prefix_length + ((is_causal && !is_trie) ? (tile_q_max + 1u) : suffix_length);
  const uint total_blocks = (k_len_total + BK - 1u) / BK;
  const uint b_per_split = (total_blocks + num_splits - 1u) / num_splits;
  const uint b_start = split_idx * b_per_split;
  const uint b_end = min(total_blocks, b_start + b_per_split);
  const uint tpp = meta.tokens_per_page;
  const size_t head_page_base = size_t(kv_head) * size_t(meta.max_pages_per_head);

  Output output;
  output.clear();
  float running_max = -INFINITY;
  float denominator = 0.0f;
  threadgroup float* score_slot = exchange + sg_id * (8u * BK);

  constexpr uint CHUNK_KEYS = 128u;
  constexpr uint CHUNK_BLOCKS = CHUNK_KEYS / BK;
  for (uint block = b_start; block < b_end; ++block) {
    const uint key_base = block * BK;
    const uint chunk_off = ((block - b_start) % CHUNK_BLOCKS) * BK;
    if (chunk_off == 0u && tid < CHUNK_KEYS) {
      const uint abs_tok = key_base + tid;
      if (abs_tok < k_len_total) {
        const uint page = abs_tok / tpp;
        const uint tip = abs_tok % tpp;
        const size_t pbase = (head_page_base + size_t(page)) * PAGE_BYTES;
        chunk_toks[tid] = abs_tok;
        chunk_page_tip[tid] = (page << 16u) | tip;
        if constexpr (KV_MODE == 0 || KV_MODE == 4 || KV_MODE == 5) {
          chunk_k_scales[tid] = 1.0f;
          chunk_v_scales[tid] = 1.0f;
          chunk_v_zeros[tid] = 0.0f;
        } else if (has_bf16_sinks && abs_tok < BF16_SINK_COUNT) {
          chunk_k_scales[tid] = 1.0f;
          chunk_v_scales[tid] = 1.0f;
          chunk_v_zeros[tid] = 0.0f;
        } else {
          chunk_k_scales[tid] = float(*reinterpret_cast<const device bfloat*>(
              kv_pages + pbase + size_t(meta.k_scale_off) + size_t(tip) * size_t(meta.k_scale_bytes_tok)
          ));
          const device bfloat* vp = reinterpret_cast<const device bfloat*>(
              kv_pages + pbase + size_t(meta.v_scale_off) + size_t(tip) * size_t(meta.v_scale_bytes_tok)
          );
          chunk_v_scales[tid] = float(vp[0]);
          chunk_v_zeros[tid] = (KV_MODE == 3) ? 0.0f : float(vp[1]);
        }
      } else {
        chunk_toks[tid] = 0xFFFFFFFFu;
        chunk_page_tip[tid] = 0u;
        chunk_k_scales[tid] = 0.0f;
        chunk_v_scales[tid] = 0.0f;
        chunk_v_zeros[tid] = 0.0f;
      }
    }
    if (chunk_off == 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint4 v_raw[HEAD_DIM / 128u];
    // Stage K tile [BK, HEAD_DIM+8] in half.
    stage_paged_tile<HEAD_DIM, KV_MODE, false>(
        kv_pages, bf16_sinks, kv_head, meta, has_bf16_sinks,
        chunk_toks + chunk_off, chunk_page_tip + chunk_off,
        chunk_v_scales + chunk_off, chunk_v_zeros + chunk_off, v_raw, kv_tile, tid
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap V DRAM loads behind Q@K^T MMA (mirrors matrix_simd.h).
    if constexpr (KV_MODE != 2 && KV_MODE != 5) {
      preload_paged_v_chunks<HEAD_DIM, KV_MODE>(
          kv_pages, kv_head, meta, has_bf16_sinks, chunk_toks + chunk_off, chunk_page_tip + chunk_off, tid, v_raw
      );
    }

    Scores scores;
    scores.clear();
    METAL_PRAGMA_UNROLL
    for (ushort depth = 0; depth < DEPTH_FRAGMENTS; ++depth) {
      Keys keys;
      keys.load_from(lane, fragment_source(kv_tile + channel_base + depth * Ops::FRAGMENT_ROWS, int(ROW_STRIDE)));
      fragment_mma(scores, queries[depth], keys);
    }

    if constexpr (SLICES > 1) {
      scores.store(lane, score_slot, int(BK));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    METAL_PRAGMA_UNROLL
    for (ushort other = 1; other < SLICES; ++other) {
      Scores partial;
      partial.load_from(
          lane,
          fragment_source(exchange + (band * SLICES + (slice + other) % SLICES) * (8u * BK), int(BK))
      );
      scores.for_each_lane([&](ushort, ushort, thread float& score, thread float& value) { score += value; }, partial);
    }

    // Write preloaded V tile into kv_tile while softmax computes below (overlapped before barrier).
    stage_paged_tile<HEAD_DIM, KV_MODE, true>(
        kv_pages, bf16_sinks, kv_head, meta, has_bf16_sinks,
        chunk_toks + chunk_off, chunk_page_tip + chunk_off,
        chunk_v_scales + chunk_off, chunk_v_zeros + chunk_off, v_raw, kv_tile, tid
    );

    if constexpr (KV_MODE != 0 && KV_MODE != 4 && KV_MODE != 5) {
      scores.map_coords(lane, [&](short, short col, float score) {
        return score * chunk_k_scales[chunk_off + col];
      });
    }

    const bool need_mask = is_trie || (key_base + BK > prefix_length + (is_causal ? tile_q_min : 0u)) || (key_base + BK > k_len_total);
    if (need_mask || !row_active) {
      scores.for_each_lane([&](ushort, ushort lane_col, thread float& score) {
        const uint col = lane_col / Ops::THREAD_ELEMENT_COLS * Ops::FRAGMENT_COLS + uint(position.x) +
                         lane_col % Ops::THREAD_ELEMENT_COLS;
        const uint abs_tok = chunk_toks[chunk_off + col];
        bool vis = row_active && (abs_tok != 0xFFFFFFFFu);
        if (vis && abs_tok >= prefix_length) {
          if (is_trie) {
            const uzu::trie::TrieNode node = trie[abs_tok - prefix_length];
            vis = (node.trie_start != 0xFFFFFFFFu) && (q_pos >= node.trie_start) && (q_pos <= node.trie_end);
          } else if (is_causal) {
            vis = (abs_tok - prefix_length) <= q_pos;
          }
        }
        score = vis ? score : -INFINITY;
      });
    }

    float block_max;
    scores.row_reduce(&block_max, -INFINITY, [](float a, float b) { return metal::max(a, b); });
    const float next_max = metal::max(running_max, block_max);
    const float rescale = isfinite(running_max) ? fast::exp2(running_max - next_max) : 0.0f;
    scores.map([&](float score) { return isfinite(next_max) ? fast::exp2(score - next_max) : 0.0f; });
    float block_sum;
    scores.row_reduce(&block_sum, 0.0f, [](float a, float b) { return a + b; });
    denominator = denominator * rescale + block_sum;
    running_max = next_max;
    output.map([&](float value) { return value * rescale; });

    threadgroup_barrier(mem_flags::mem_threadgroup);

    METAL_PRAGMA_UNROLL
    for (ushort key_fragment = 0; key_fragment < KEY_FRAGMENTS; ++key_fragment) {
      METAL_PRAGMA_UNROLL
      for (ushort col = 0; col < VALUE_FRAGMENTS; ++col) {
        Value value;
        value.load_from(
            lane,
            fragment_source(
                kv_tile + key_fragment * Ops::FRAGMENT_ROWS * ROW_STRIDE + channel_base + col * Ops::FRAGMENT_COLS,
                int(ROW_STRIDE)
            )
        );
        SimdgroupMMA<float, 8, 8, float, half>::mma(
            output.fragment_at(0, col),
            scores.fragment_at(0, key_fragment),
            value.fragment_at(0, 0),
            output.fragment_at(0, col)
        );
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (is_split) {
    // Store partial BF16 rows into [num_splits, num_q_heads * suffix_length, HEAD_DIM]
    threadgroup bfloat* tile_values = reinterpret_cast<threadgroup bfloat*>(kv_tile);
    output.store(lane, tile_values + band * Ops::FRAGMENT_ROWS * HEAD_DIM + channel_base, int(HEAD_DIM));
    if (slice == 0u && position.x == 0) {
      tile_stats[band * Ops::FRAGMENT_ROWS + uint(position.y)] = float2(running_max, denominator);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t total_q_rows = size_t(num_q_heads) * suffix_length;
    for (uint row = sg_id; row < BLOCK_ROWS; row += NUM_SG) {
      const uint g_row = tile_first + row;
      if (g_row >= grouped_rows) {
        continue;
      }
      const uint qh_local = g_row / suffix_length;
      const uint qt = g_row - qh_local * suffix_length;
      const uint qh = kv_head * gqa_factor + qh_local;
      const size_t partial_slot = size_t(split_idx) * total_q_rows + size_t(qh) * suffix_length + qt;
      constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
        const uint ch_idx = uint(v) * METAL_SIMD_SIZE + lane;
        out_or_partial[partial_slot * HEAD_DIM + ch_idx] = tile_values[row * HEAD_DIM + ch_idx];
      }
      if (lane == 0u) {
        const float2 stats = tile_stats[row];
        partial_maxs[partial_slot] = stats.x;
        partial_sums[partial_slot] = stats.y;
      }
    }
    return;
  }

  // !is_split: parallel 8-simdgroup epilogue mirroring matrix_simd.h (zero sequential sg_id==0 loop!)
  threadgroup bfloat* tile_values = reinterpret_cast<threadgroup bfloat*>(kv_tile);
  output.store(lane, tile_values + band * Ops::FRAGMENT_ROWS * HEAD_DIM + channel_base, int(HEAD_DIM));
  if (slice == 0u && position.x == 0) {
    tile_stats[band * Ops::FRAGMENT_ROWS + uint(position.y)] = float2(running_max, denominator);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  for (uint row = sg_id; row < BLOCK_ROWS; row += NUM_SG) {
    const uint g_row = tile_first + row;
    if (g_row >= grouped_rows) {
      continue;
    }
    const uint qh_local = g_row / suffix_length;
    const uint qt = g_row - qh_local * suffix_length;
    const uint qh = kv_head * gqa_factor + qh_local;
    const size_t out_base = (size_t(qt) * num_q_heads + qh) * HEAD_DIM;

    if (is_trie && trie[qt].trie_start == 0xFFFFFFFFu) {
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
        out_or_partial[out_base + uint(v) * METAL_SIMD_SIZE + lane] = bfloat(0.0f);
      }
      continue;
    }

    const float2 stats = tile_stats[row];
    float denom = stats.y;
    float corr = 1.0f;
    if (has_sinks) {
      const float sink_score = float(attn_sinks[qh]) * M_LOG2E_F;
      const float gmax = max(stats.x, sink_score);
      if (isfinite(gmax)) {
        corr = denom > 0.0f ? fast::exp2(stats.x - gmax) : 0.0f;
        denom = denom * corr + fast::exp2(sink_score - gmax);
      } else {
        corr = 0.0f;
        denom = 0.0f;
      }
    }
    const float inv_denom = denom > 0.0f ? (corr / denom) : 0.0f;

    float rotated[VALUES_PER_LANE];
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      rotated[v] = float(tile_values[row * HEAD_DIM + uint(v) * METAL_SIMD_SIZE + lane]) * inv_denom;
    }
    if constexpr (KV_MODE != 0 && KV_MODE != 5) {
      hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane, rotated);
    }
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const uint channel = uint(v) * METAL_SIMD_SIZE + lane;
      float out_v = (KV_MODE != 0 && KV_MODE != 5) ? (rotated[v] * uzu::kv_layout::rotation_sign(channel)) : rotated[v];
      if (has_gate) {
        const uint gate_ch = per_head_gate ? qh : (qh * HEAD_DIM + channel);
        const size_t gate_off = size_t(qt) * gate_row_stride + gate_ch;
        out_v = sigmoid_gate(out_v, float(gate[gate_off]));
      }
      out_or_partial[out_base + channel] = bfloat(out_v);
    }
  }
}

// Sparse QSA MMA prefill / deep-verify kernel for unified 256 KiB pages.
// Mirrors matrix_simd.h's IS_SPARSE path: 4 simdgroups (128 threads), BK=16 keys (4 QSA blocks),
// half8x8 simdgroup_matrix MMA, 1 q_tok x up to 8 GQA heads per TG (zero padding overhead on Qwen4),
// full support for selected_blocks sentinel guard, prefix_len % 4 tail, IS_TRIE, bf16_sinks, sinks, gate,
// and parallel 4-simdgroup inverse WHT epilogue.
template <uint HEAD_DIM, uint KV_MODE>
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4, 5)
KERNEL(PagedAttentionSparsePrefillV2)(
    const device bfloat* q_prepared,
    const device uchar* kv_pages,
    const device bfloat* bf16_sinks OPTIONAL(has_bf16_sinks),
    const device int* selected_blocks,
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
    const constant uint32_t& blocks_per_query,
    const constant uint32_t& num_splits,
    const constant float& attn_scale,
    const constant uint32_t& gate_row_stride OPTIONAL(!is_split && has_gate),
    const bool is_causal SPECIALIZE,
    const bool is_trie SPECIALIZE,
    const bool is_split SPECIALIZE,
    const bool has_gate SPECIALIZE,
    const bool per_head_gate SPECIALIZE,
    const bool has_sinks SPECIALIZE,
    const bool has_bf16_sinks SPECIALIZE,
    threadgroup half kv_tile[(HEAD_DIM == 256 ? 4224 : 2176)],
    threadgroup float exchange[512],
    threadgroup float2 tile_stats[8],
    threadgroup uint chunk_toks[16],
    threadgroup uint chunk_page_tip[16],
    threadgroup float chunk_k_scales[16],
    threadgroup float chunk_v_scales[16],
    threadgroup float chunk_v_zeros[16],
    const uint32_t kv_head GROUPS(num_kv_heads),
    const uint32_t q_tok GROUPS(suffix_length),
    const uint32_t split_idx GROUPS(num_splits),
    const uint32_t tid THREADS(128)
) {
  constexpr uint BK = 16u;
  constexpr uint ROW_STRIDE = HEAD_DIM + 8u;
  constexpr uint SLICES = HEAD_DIM / 64u; // 4 (D=256) or 2 (D=128)
  constexpr uint SLICE_COLS = 64u;
  using Ops = SimdgroupFragmentOps;
  constexpr uint DEPTH_FRAGMENTS = SLICE_COLS / Ops::FRAGMENT_ROWS; // 8
  constexpr uint KEY_FRAGMENTS = BK / Ops::FRAGMENT_COLS;           // 2
  constexpr uint VALUE_FRAGMENTS = SLICE_COLS / Ops::FRAGMENT_COLS; // 8
  using Query = Fragment<half, 1, 1, Ops>;
  using Keys = Fragment<half, 1, KEY_FRAGMENTS, Ops, ReadTranspose>;
  using Scores = Fragment<float, 1, KEY_FRAGMENTS, Ops>;
  using Value = Fragment<half, 1, 1, Ops>;
  using Output = Fragment<float, 1, VALUE_FRAGMENTS, Ops>;

  const ushort lane = ushort(tid & 31u);
  const uint sg_id = tid >> 5u;
  const bool slice_active = sg_id < SLICES;
  const uint slice = slice_active ? sg_id : 0u;
  const uint gqa_factor = num_q_heads / num_kv_heads;
  const uint channel_base = slice * SLICE_COLS;
  const short2 position = Ops::get_position(lane);
  const uint q_head_local = uint(position.y);
  const bool head_valid = q_head_local < gqa_factor;
  const bool is_pad = is_trie && (trie[q_tok].trie_start == 0xFFFFFFFFu);
  const bool row_active = slice_active && head_valid && !is_pad;
  const size_t q_row_global = size_t(kv_head * gqa_factor + min(q_head_local, gqa_factor - 1u)) * suffix_length + q_tok;
  const float log2_scale = attn_scale * M_LOG2E_F;

  Query queries[DEPTH_FRAGMENTS];
  METAL_PRAGMA_UNROLL
  for (ushort depth = 0; depth < DEPTH_FRAGMENTS; ++depth) {
    const size_t off = q_row_global * HEAD_DIM + channel_base + depth * Ops::FRAGMENT_COLS + uint(position.x);
    if (row_active) {
      queries[depth].fragment_at(0, 0) = half2(float2(
          float(q_prepared[off]) * log2_scale,
          float(q_prepared[off + 1u]) * log2_scale
      ));
    } else {
      queries[depth].fragment_at(0, 0) = half2(0.0h);
    }
  }

  const uint num_full_blocks = prefix_length / QSA_BLOCK_TOKENS;
  const uint tail_start = num_full_blocks * QSA_BLOCK_TOKENS;
  const uint tail_len = prefix_length - tail_start;
  const uint prefix_sparse_keys = blocks_per_query * QSA_BLOCK_TOKENS;
  const uint total_keys = prefix_sparse_keys + tail_len + suffix_length;
  const uint total_blocks = (total_keys + BK - 1u) / BK;
  const uint b_per_split = (total_blocks + num_splits - 1u) / num_splits;
  const uint b_start = split_idx * b_per_split;
  const uint b_end = min(total_blocks, b_start + b_per_split);
  const uint tpp = meta.tokens_per_page;
  const size_t head_page_base = size_t(kv_head) * size_t(meta.max_pages_per_head);
  const device int* q_blocks = selected_blocks + size_t(q_tok) * blocks_per_query;

  Output output;
  output.clear();
  float running_max = -INFINITY;
  float denominator = 0.0f;
  threadgroup float* score_slot = exchange + sg_id * (8u * BK);

  for (uint block = b_start; block < b_end; ++block) {
    const uint key_base = block * BK;
    if (tid < BK) {
      const uint k_idx = key_base + tid;
      uint abs_tok = 0xFFFFFFFFu;
      if (k_idx < prefix_sparse_keys) {
        const int blk = q_blocks[k_idx / QSA_BLOCK_TOKENS];
        if (blk >= 0 && uint(blk) < num_full_blocks) {
          abs_tok = uint(blk) * QSA_BLOCK_TOKENS + (k_idx & (QSA_BLOCK_TOKENS - 1u));
        }
      } else if (k_idx < prefix_sparse_keys + tail_len) {
        abs_tok = tail_start + (k_idx - prefix_sparse_keys);
      } else if (k_idx < total_keys) {
        const uint k_rel = k_idx - prefix_sparse_keys - tail_len;
        bool vis = true;
        if (is_trie) {
          const uzu::trie::TrieNode node = trie[k_rel];
          vis = (node.trie_start != 0xFFFFFFFFu) && (q_tok >= node.trie_start) && (q_tok <= node.trie_end);
        } else if (is_causal) {
          vis = k_rel <= q_tok;
        }
        if (vis) {
          abs_tok = prefix_length + k_rel;
        }
      }
      chunk_toks[tid] = abs_tok;
      if (abs_tok != 0xFFFFFFFFu) {
        const uint page = abs_tok / tpp;
        const uint tip = abs_tok % tpp;
        const size_t pbase = (head_page_base + size_t(page)) * PAGE_BYTES;
        chunk_page_tip[tid] = (page << 16u) | tip;
        if constexpr (KV_MODE == 0 || KV_MODE == 4 || KV_MODE == 5) {
          chunk_k_scales[tid] = 1.0f;
          chunk_v_scales[tid] = 1.0f;
          chunk_v_zeros[tid] = 0.0f;
        } else if (has_bf16_sinks && abs_tok < BF16_SINK_COUNT) {
          chunk_k_scales[tid] = 1.0f;
          chunk_v_scales[tid] = 1.0f;
          chunk_v_zeros[tid] = 0.0f;
        } else {
          chunk_k_scales[tid] = float(*reinterpret_cast<const device bfloat*>(
              kv_pages + pbase + size_t(meta.k_scale_off) + size_t(tip) * size_t(meta.k_scale_bytes_tok)
          ));
          const device bfloat* vp = reinterpret_cast<const device bfloat*>(
              kv_pages + pbase + size_t(meta.v_scale_off) + size_t(tip) * size_t(meta.v_scale_bytes_tok)
          );
          chunk_v_scales[tid] = float(vp[0]);
          chunk_v_zeros[tid] = (KV_MODE == 3) ? 0.0f : float(vp[1]);
        }
      } else {
        chunk_page_tip[tid] = 0u;
        chunk_k_scales[tid] = 0.0f;
        chunk_v_scales[tid] = 0.0f;
        chunk_v_zeros[tid] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint4 v_raw[(BK * (HEAD_DIM / 16u)) / 128u];
    stage_paged_tile<HEAD_DIM, KV_MODE, false, 128u, BK>(
        kv_pages, bf16_sinks, kv_head, meta, has_bf16_sinks,
        chunk_toks, chunk_page_tip, chunk_v_scales, chunk_v_zeros, v_raw, kv_tile, tid
    );
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (KV_MODE != 2 && KV_MODE != 5) {
      preload_paged_v_chunks<HEAD_DIM, KV_MODE, 128u, BK>(
          kv_pages, kv_head, meta, has_bf16_sinks, chunk_toks, chunk_page_tip, tid, v_raw
      );
    }

    Scores scores;
    scores.clear();
    if (slice_active) {
      METAL_PRAGMA_UNROLL
      for (ushort depth = 0; depth < DEPTH_FRAGMENTS; ++depth) {
        Keys keys;
        keys.load_from(lane, fragment_source(kv_tile + channel_base + depth * Ops::FRAGMENT_ROWS, int(ROW_STRIDE)));
        fragment_mma(scores, queries[depth], keys);
      }
      scores.store(lane, score_slot, int(BK));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slice_active) {
      METAL_PRAGMA_UNROLL
      for (ushort other = 1; other < SLICES; ++other) {
        Scores partial;
        partial.load_from(lane, fragment_source(exchange + ((slice + other) % SLICES) * (8u * BK), int(BK)));
        scores.for_each_lane([&](ushort, ushort, thread float& score, thread float& value) { score += value; }, partial);
      }
    }

    stage_paged_tile<HEAD_DIM, KV_MODE, true, 128u, BK>(
        kv_pages, bf16_sinks, kv_head, meta, has_bf16_sinks,
        chunk_toks, chunk_page_tip, chunk_v_scales, chunk_v_zeros, v_raw, kv_tile, tid
    );

    if (slice_active) {
      if constexpr (KV_MODE != 0 && KV_MODE != 4 && KV_MODE != 5) {
        scores.map_coords(lane, [&](short, short col, float score) {
          return score * chunk_k_scales[col];
        });
      }
      scores.for_each_lane([&](ushort, ushort lane_col, thread float& score) {
        const uint col = lane_col / Ops::THREAD_ELEMENT_COLS * Ops::FRAGMENT_COLS + uint(position.x) +
                         lane_col % Ops::THREAD_ELEMENT_COLS;
        score = (row_active && chunk_toks[col] != 0xFFFFFFFFu) ? score : -INFINITY;
      });
      float block_max;
      scores.row_reduce(&block_max, -INFINITY, [](float a, float b) { return metal::max(a, b); });
      const float next_max = metal::max(running_max, block_max);
      const float rescale = isfinite(running_max) ? fast::exp2(running_max - next_max) : 0.0f;
      scores.map([&](float score) { return isfinite(next_max) ? fast::exp2(score - next_max) : 0.0f; });
      float block_sum;
      scores.row_reduce(&block_sum, 0.0f, [](float a, float b) { return a + b; });
      denominator = denominator * rescale + block_sum;
      running_max = next_max;
      output.map([&](float value) { return value * rescale; });
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slice_active) {
      METAL_PRAGMA_UNROLL
      for (ushort key_fragment = 0; key_fragment < KEY_FRAGMENTS; ++key_fragment) {
        METAL_PRAGMA_UNROLL
        for (ushort col = 0; col < VALUE_FRAGMENTS; ++col) {
          Value value;
          value.load_from(
              lane,
              fragment_source(
                  kv_tile + key_fragment * Ops::FRAGMENT_ROWS * ROW_STRIDE + channel_base + col * Ops::FRAGMENT_COLS,
                  int(ROW_STRIDE)
              )
          );
          SimdgroupMMA<float, 8, 8, float, half>::mma(
              output.fragment_at(0, col),
              scores.fragment_at(0, key_fragment),
              value.fragment_at(0, 0),
              output.fragment_at(0, col)
          );
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup bfloat* tile_values = reinterpret_cast<threadgroup bfloat*>(kv_tile);
  if (slice_active) {
    output.store(lane, tile_values + channel_base, int(HEAD_DIM));
    if (slice == 0u && position.x == 0) {
      tile_stats[q_head_local] = float2(running_max, denominator);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  if (is_split) {
    const size_t total_q_rows = size_t(num_q_heads) * suffix_length;
    for (uint qh_local = sg_id; qh_local < gqa_factor; qh_local += 4u) {
      const uint qh = kv_head * gqa_factor + qh_local;
      const size_t partial_slot = size_t(split_idx) * total_q_rows + size_t(qh) * suffix_length + q_tok;
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
        const uint ch_idx = uint(v) * METAL_SIMD_SIZE + lane;
        out_or_partial[partial_slot * HEAD_DIM + ch_idx] = tile_values[qh_local * HEAD_DIM + ch_idx];
      }
      if (lane == 0u) {
        const float2 stats = tile_stats[qh_local];
        partial_maxs[partial_slot] = stats.x;
        partial_sums[partial_slot] = stats.y;
      }
    }
    return;
  }

  for (uint qh_local = sg_id; qh_local < gqa_factor; qh_local += 4u) {
    const uint qh = kv_head * gqa_factor + qh_local;
    const size_t out_base = (size_t(q_tok) * num_q_heads + qh) * HEAD_DIM;
    if (is_pad) {
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
        out_or_partial[out_base + uint(v) * METAL_SIMD_SIZE + lane] = bfloat(0.0f);
      }
      continue;
    }
    const float2 stats = tile_stats[qh_local];
    float denom = stats.y;
    float corr = 1.0f;
    if (has_sinks) {
      const float sink_score = float(attn_sinks[qh]) * M_LOG2E_F;
      const float gmax = max(stats.x, sink_score);
      if (isfinite(gmax)) {
        corr = denom > 0.0f ? fast::exp2(stats.x - gmax) : 0.0f;
        denom = denom * corr + fast::exp2(sink_score - gmax);
      } else {
        corr = 0.0f;
        denom = 0.0f;
      }
    }
    const float inv_denom = denom > 0.0f ? (corr / denom) : 0.0f;
    float rotated[VALUES_PER_LANE];
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      rotated[v] = float(tile_values[qh_local * HEAD_DIM + uint(v) * METAL_SIMD_SIZE + lane]) * inv_denom;
    }
    if constexpr (KV_MODE != 0 && KV_MODE != 5) {
      hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane, rotated);
    }
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      const uint channel = uint(v) * METAL_SIMD_SIZE + lane;
      float out_v = (KV_MODE != 0 && KV_MODE != 5) ? (rotated[v] * uzu::kv_layout::rotation_sign(channel)) : rotated[v];
      if (has_gate) {
        const uint gate_ch = per_head_gate ? qh : (qh * HEAD_DIM + channel);
        const size_t gate_off = size_t(q_tok) * gate_row_stride + gate_ch;
        out_v = sigmoid_gate(out_v, float(gate[gate_off]));
      }
      out_or_partial[out_base + channel] = bfloat(out_v);
    }
  }
}

// Fused Split-K combine: reads BF16 partials + FP32 LSE stats, merges in FP32 with optional
// attention sinks, applies single inverse WHT (KV_MODE != 0), applies fused gate/per_head_gate,
// and writes final BF16 output.
template <uint HEAD_DIM, uint KV_MODE>
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4, 5)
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

  if constexpr (KV_MODE != 0 && KV_MODE != 5) {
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

// ============================================================================
// Phase 3B: Batched 1-token-per-sequence decode over shared physical KvPagePool
//           with explicit logical-to-physical `page_table` indirection.
//
// Physical page base:
//   phys_block = page_table[seq_meta.page_table_offset + logical_page]
//   pbase = (size_t(phys_block) * size_t(num_kv_heads) + size_t(kv_head)) * PAGE_BYTES
// ============================================================================

template <typename ElementT, uint HEAD_DIM, uint KV_MODE>
VARIANTS(ElementT, bfloat, float)
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4, 5)
KERNEL(PagedKVPrepareBatchedV2)(
    const device ElementT* qkvg,
    device bfloat* q_out,
    device uchar* kv_pages,
    const device uint32_t* page_table,
    const device uzu::kv_page_layout::BatchedSeqMeta* seq_meta,
    const device float* rope_inverse_frequencies OPTIONAL(rope_kind != RoPEKind::None),
    const device float* query_norm_scales OPTIONAL(has_query_norm_scales),
    const device float* key_norm_scales OPTIONAL(has_key_norm_scales),
    const device float* value_norm_scales OPTIONAL(has_value_norm_scales),
    const constant uzu::qkv_norm::QKVNormParams& norm_params,
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& rope_dim OPTIONAL(rope_kind != RoPEKind::None),
    const constant float& rope_scale OPTIONAL(rope_kind != RoPEKind::None),
    const constant uint32_t& input_row_stride,
    const constant uint32_t& num_seqs,
    const RoPEKind rope_kind SPECIALIZE,
    const uint32_t num_kv_heads SPECIALIZE,
    const bool has_query_norm_scales SPECIALIZE,
    const bool has_key_norm_scales SPECIALIZE,
    const bool has_value_norm_scales SPECIALIZE,
    threadgroup float tg_scratch[HEAD_DIM],
    const uint32_t seq_idx GROUPS(num_seqs),
    const uint32_t head_idx GROUPS(num_q_heads + num_kv_heads * 2),
    const uint32_t lane THREADS(METAL_SIMD_SIZE)
) {
  constexpr ushort VALUES_PER_LANE = HEAD_DIM / METAL_SIMD_SIZE;
  const ushort lane_index = ushort(lane);
  const bool is_query = head_idx < num_q_heads;
  const bool is_key = !is_query && head_idx < num_q_heads + num_kv_heads;
  const uint32_t kv_head = is_query ? 0u : (is_key ? head_idx - num_q_heads : head_idx - num_q_heads - num_kv_heads);

  const uzu::kv_page_layout::BatchedSeqMeta sm = seq_meta[seq_idx];
  const device ElementT* head = qkvg + size_t(seq_idx) * input_row_stride + size_t(head_idx) * HEAD_DIM;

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
  const uint32_t rope_position = has_rope ? sm.rope_pos : 0u;
  const uint32_t abs_tok = sm.kv_len;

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

  if constexpr (KV_MODE != 0 && KV_MODE != 5) {
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      values[v] *= uzu::kv_layout::rotation_sign(uint(v) * METAL_SIMD_SIZE + lane_index);
    }
    hadamard::simdgroup_transform<VALUES_PER_LANE, METAL_SIMD_SIZE>(lane_index, values);
  }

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
    const size_t q_row = size_t(head_idx) * num_seqs + seq_idx;
    device bfloat* dst = q_out + q_row * HEAD_DIM + uint(lane_index) * VALUES_PER_LANE;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      dst[v] = bfloat(values[v]);
    }
    return;
  }

  const uint32_t logical_page = abs_tok / meta.tokens_per_page;
  const uint32_t tok_in_page = abs_tok % meta.tokens_per_page;
  const uint32_t phys_block = page_table[sm.page_table_offset + logical_page];
  const size_t page_base = (size_t(phys_block) * size_t(num_kv_heads) + size_t(kv_head)) * PAGE_BYTES;

  if constexpr (KV_MODE == 5) {
    device bfloat* dst = reinterpret_cast<device bfloat*>(
        kv_pages + page_base + (is_key ? size_t(meta.k_code_off) + size_t(tok_in_page) * size_t(meta.k_code_bytes_tok)
                                       : size_t(meta.v_code_off) + size_t(tok_in_page) * size_t(meta.v_code_bytes_tok))
    ) + uint(lane_index) * VALUES_PER_LANE;
    METAL_PRAGMA_UNROLL
    for (ushort v = 0; v < VALUES_PER_LANE; ++v) {
      dst[v] = bfloat(values[v]);
    }
  } else if constexpr (KV_MODE == 0 || KV_MODE == 4) {
    device uchar* dst_codes =
        kv_pages + page_base + (is_key ? size_t(meta.k_code_off) + size_t(tok_in_page) * size_t(meta.k_code_bytes_tok)
                                       : size_t(meta.v_code_off) + size_t(tok_in_page) * size_t(meta.v_code_bytes_tok));
    device uchar* dst_scales = kv_pages + page_base +
                               (is_key ? size_t(meta.k_scale_off) + size_t(tok_in_page) * size_t(meta.k_scale_bytes_tok)
                                       : size_t(meta.v_scale_off) + size_t(tok_in_page) * size_t(meta.v_scale_bytes_tok));
    quantize_nvfp4_four_over_six_lane<VALUES_PER_LANE>(values, lane_index, dst_codes, dst_scales);
  } else if (is_key || KV_MODE == 3) {
    device int8_t* dst_codes = reinterpret_cast<device int8_t*>(
        kv_pages + page_base + (is_key ? size_t(meta.k_code_off) + size_t(tok_in_page) * size_t(meta.k_code_bytes_tok)
                                       : size_t(meta.v_code_off) + size_t(tok_in_page) * size_t(meta.v_code_bytes_tok))
    );
    device bfloat* dst_scale = reinterpret_cast<device bfloat*>(
        kv_pages + page_base + (is_key ? size_t(meta.k_scale_off) + size_t(tok_in_page) * size_t(meta.k_scale_bytes_tok)
                                       : size_t(meta.v_scale_off) + size_t(tok_in_page) * size_t(meta.v_scale_bytes_tok))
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

template <uint HEAD_DIM, uint KV_MODE, uint Q_PER_SG>
VARIANTS(HEAD_DIM, 128, 256)
VARIANTS(KV_MODE, 0, 1, 2, 3, 4, 5)
VARIANTS(Q_PER_SG, 1, 2)
KERNEL(PagedAttentionDecodeBatchedV2)(
    const device bfloat* q_prepared,
    const device uchar* kv_pages,
    const device uint32_t* page_table,
    const device uzu::kv_page_layout::BatchedSeqMeta* seq_meta,
    const device int* selected_blocks OPTIONAL(is_sparse),
    const device bfloat* gate OPTIONAL(!is_split && has_gate),
    const device bfloat* attn_sinks OPTIONAL(!is_split && has_sinks),
    device bfloat* out_or_partial,
    device float* partial_maxs OPTIONAL(is_split),
    device float* partial_sums OPTIONAL(is_split),
    const constant uzu::kv_page_layout::UnifiedPageMeta& meta,
    const constant uint32_t& num_q_heads,
    const constant uint32_t& num_kv_heads,
    const constant uint32_t& num_seqs,
    const constant uint32_t& q_tiles_per_kv,
    const constant uint32_t& num_splits,
    const constant float& attn_scale,
    const constant uint32_t& blocks_per_query OPTIONAL(is_sparse),
    const constant uint32_t& gate_row_stride OPTIONAL(!is_split && has_gate),
    const bool is_sparse SPECIALIZE,
    const bool is_split SPECIALIZE,
    const bool has_gate SPECIALIZE,
    const bool per_head_gate SPECIALIZE,
    const bool has_sinks SPECIALIZE,
    threadgroup float tg_wht[4][HEAD_DIM],
    const uint32_t kv_head GROUPS(num_kv_heads),
    const uint32_t seq_q_tile GROUPS(num_seqs * q_tiles_per_kv),
    const uint32_t split_idx GROUPS(num_splits),
    const uint32_t tid THREADS(128)
) {
  constexpr uint ELEMS = HEAD_DIM / METAL_SIMD_SIZE;
  constexpr uint ROWS_PER_TG = 4u * Q_PER_SG;
  const uint lane = tid & 31u;
  const uint sg_id = tid >> 5u;
  const uint ch = lane * ELEMS;

  const uint seq_idx = seq_q_tile / q_tiles_per_kv;
  const uint q_tile = seq_q_tile % q_tiles_per_kv;
  const uzu::kv_page_layout::BatchedSeqMeta sm = seq_meta[seq_idx];
  const uint gqa_factor = num_q_heads / num_kv_heads;
  const float log2_scale = attn_scale * M_LOG2E_F;

  uint q_head_r[Q_PER_SG];
  bool valid_r[Q_PER_SG];
  half q_reg[Q_PER_SG][ELEMS];
  float o_reg[Q_PER_SG][ELEMS];
  float m_r[Q_PER_SG];
  float l_r[Q_PER_SG];

  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < Q_PER_SG; ++r) {
    const uint local_row = sg_id * Q_PER_SG + r;
    const uint q_head_local = q_tile * ROWS_PER_TG + local_row;
    const bool in_bounds = q_head_local < gqa_factor;
    q_head_r[r] = kv_head * gqa_factor + q_head_local;
    valid_r[r] = in_bounds;
    m_r[r] = -INFINITY;
    l_r[r] = 0.0f;
    if (in_bounds) {
      const size_t q_base = (size_t(q_head_r[r]) * num_seqs + seq_idx) * HEAD_DIM + ch;
      const bfloat4 bv0 = *reinterpret_cast<const device bfloat4*>(q_prepared + q_base);
      q_reg[r][0] = half(float(bv0[0]) * log2_scale);
      q_reg[r][1] = half(float(bv0[1]) * log2_scale);
      q_reg[r][2] = half(float(bv0[2]) * log2_scale);
      q_reg[r][3] = half(float(bv0[3]) * log2_scale);
      if constexpr (ELEMS == 8) {
        const bfloat4 bv1 = *reinterpret_cast<const device bfloat4*>(q_prepared + q_base + 4u);
        q_reg[r][4] = half(float(bv1[0]) * log2_scale);
        q_reg[r][5] = half(float(bv1[1]) * log2_scale);
        q_reg[r][6] = half(float(bv1[2]) * log2_scale);
        q_reg[r][7] = half(float(bv1[3]) * log2_scale);
      }
    } else {
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
        q_reg[r][e] = 0.0h;
      }
    }
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS; ++e) {
      o_reg[r][e] = 0.0f;
    }
  }

  const uint tpp = meta.tokens_per_page;
  const uint total_keys = sm.kv_len + 1u;

  const auto attend_tile_batched = [&](
      const device uchar* k_codes_base,
      const device uchar* v_codes_base,
      const device uchar* k_scales_base,
      const device uchar* v_scales_base,
      uint abs_base,
      uint tip_base,
      uint n_keys
  ) {
    float s_tile[Q_PER_SG];
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_PER_SG; ++r) {
      s_tile[r] = -INFINITY;
    }
    for (uint j = 0; j < n_keys; ++j) {
      float k_vals[ELEMS];
      float k_scale;
      load_k_vec_sg<HEAD_DIM, KV_MODE, ELEMS>(
          k_codes_base, k_scales_base, nullptr, kv_head, abs_base + j, tip_base + j, meta, false, ch, k_vals, k_scale
      );
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < Q_PER_SG; ++r) {
        float dot_val = 0.0f;
        if (valid_r[r]) {
          METAL_PRAGMA_UNROLL
          for (uint e = 0; e < ELEMS; ++e) {
            dot_val = fma(float(q_reg[r][e]), k_vals[e], dot_val);
          }
        }
        const float s_raw = simd_sum(dot_val) * k_scale;
        if (lane == j) {
          s_tile[r] = valid_r[r] ? s_raw : -INFINITY;
        }
      }
    }

    float p_tile[Q_PER_SG];
    float max_p_lane = 0.0f;
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_PER_SG; ++r) {
      const float tile_max = simd_max(s_tile[r]);
      if (isfinite(tile_max)) {
        const float next_max = max(m_r[r], tile_max);
        if (l_r[r] > 0.0f && next_max > m_r[r]) {
          const float corr = fast::exp2(m_r[r] - next_max);
          METAL_PRAGMA_UNROLL
          for (uint e = 0; e < ELEMS; ++e) {
            o_reg[r][e] *= corr;
          }
          l_r[r] *= corr;
        }
        const float p_lane = (s_tile[r] > -INFINITY) ? fast::exp2(s_tile[r] - next_max) : 0.0f;
        l_r[r] += simd_sum(p_lane);
        m_r[r] = next_max;
        p_tile[r] = p_lane;
        max_p_lane = max(max_p_lane, p_lane);
      } else {
        p_tile[r] = 0.0f;
      }
    }

    uint active_mask = static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot(max_p_lane >= SPARSE_V_EPS)));
    while (active_mask != 0u) {
      const uint j = ctz(active_mask);
      active_mask &= active_mask - 1u;
      float v_vals[ELEMS];
      load_v_vec_sg<HEAD_DIM, KV_MODE, ELEMS>(
          v_codes_base, v_scales_base, nullptr, kv_head, abs_base + j, tip_base + j, meta, false, ch, v_vals
      );
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < Q_PER_SG; ++r) {
        const float pr = simd_shuffle(p_tile[r], ushort(j));
        if (pr >= SPARSE_V_EPS) {
          METAL_PRAGMA_UNROLL
          for (uint e = 0; e < ELEMS; ++e) {
            o_reg[r][e] = fma(pr, v_vals[e], o_reg[r][e]);
          }
        }
      }
    }
  };

  if (is_sparse) {
    const uint num_full_blocks = sm.kv_len / QSA_BLOCK_TOKENS;
    const uint b_per_split = (blocks_per_query + num_splits - 1u) / num_splits;
    const uint b_start = split_idx * b_per_split;
    const uint b_end = min(blocks_per_query, b_start + b_per_split);
    const device int* q_blocks = selected_blocks + size_t(sm.sparse_blocks_offset);

    for (uint b = b_start; b < b_end; ++b) {
      const int blk_signed = q_blocks[b];
      if (blk_signed < 0 || uint(blk_signed) >= num_full_blocks) {
        continue;
      }
      const uint base_tok = uint(blk_signed) * QSA_BLOCK_TOKENS;
      const uint logical_page = base_tok / tpp;
      const uint tip_base = base_tok % tpp;
      const uint phys_block = page_table[sm.page_table_offset + logical_page];
      const size_t pbase = (size_t(phys_block) * size_t(num_kv_heads) + size_t(kv_head)) * PAGE_BYTES;
      attend_tile_batched(
          kv_pages + pbase + size_t(meta.k_code_off),
          kv_pages + pbase + size_t(meta.v_code_off),
          kv_pages + pbase + size_t(meta.k_scale_off),
          kv_pages + pbase + size_t(meta.v_scale_off),
          base_tok,
          tip_base,
          QSA_BLOCK_TOKENS
      );
    }
    // Tail prefix tokens [num_full_blocks*4 .. sm.kv_len) plus the current decode token at sm.kv_len.
    if (split_idx == 0u) {
      const uint tail_start = num_full_blocks * QSA_BLOCK_TOKENS;
      uint k = tail_start;
      while (k < total_keys) {
        const uint logical_page = k / tpp;
        const uint tip = k % tpp;
        const uint phys_block = page_table[sm.page_table_offset + logical_page];
        const size_t pbase = (size_t(phys_block) * size_t(num_kv_heads) + size_t(kv_head)) * PAGE_BYTES;
        const uint n_keys = min(32u, min(tpp - tip, total_keys - k));
        attend_tile_batched(
            kv_pages + pbase + size_t(meta.k_code_off),
            kv_pages + pbase + size_t(meta.v_code_off),
            kv_pages + pbase + size_t(meta.k_scale_off),
            kv_pages + pbase + size_t(meta.v_scale_off),
            k,
            tip,
            n_keys
        );
        k += n_keys;
      }
    }
  } else {
    const uint k_per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint k_start = split_idx * k_per_split;
    const uint k_end = min(total_keys, k_start + k_per_split);
    uint k = k_start;
    while (k < k_end) {
      const uint logical_page = k / tpp;
      const uint tip = k % tpp;
      const uint phys_block = page_table[sm.page_table_offset + logical_page];
      const size_t pbase = (size_t(phys_block) * size_t(num_kv_heads) + size_t(kv_head)) * PAGE_BYTES;
      const device uchar* kc = kv_pages + pbase + size_t(meta.k_code_off);
      const device uchar* vc = kv_pages + pbase + size_t(meta.v_code_off);
      const device uchar* ks = kv_pages + pbase + size_t(meta.k_scale_off);
      const device uchar* vs = kv_pages + pbase + size_t(meta.v_scale_off);
      const uint end_tip = min(tpp, tip + (k_end - k));
      uint cur_tip = tip;
      while (cur_tip < end_tip) {
        const uint n_keys = min(32u, end_tip - cur_tip);
        attend_tile_batched(kc, vc, ks, vs, k, cur_tip, n_keys);
        cur_tip += n_keys;
        k += n_keys;
      }
    }
  }

  if (is_split) {
    const size_t total_q_rows = size_t(num_q_heads) * num_seqs;
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < Q_PER_SG; ++r) {
      if (!valid_r[r]) {
        continue;
      }
      const size_t q_row_global = size_t(q_head_r[r]) * num_seqs + seq_idx;
      const size_t partial_slot = size_t(split_idx) * total_q_rows + q_row_global;
      device bfloat* dst = out_or_partial + partial_slot * HEAD_DIM + ch;
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
        dst[e] = bfloat(o_reg[r][e]);
      }
      if (lane == 0u) {
        partial_maxs[partial_slot] = m_r[r];
        partial_sums[partial_slot] = l_r[r];
      }
    }
    return;
  }

  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < Q_PER_SG; ++r) {
    if (!valid_r[r]) {
      continue;
    }
    const uint qh = q_head_r[r];
    const size_t out_base = (size_t(seq_idx) * num_q_heads + qh) * HEAD_DIM + ch;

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

    float vals[ELEMS];
    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS; ++e) {
      vals[e] = o_reg[r][e] * inv_denom;
    }

    if constexpr (KV_MODE != 0 && KV_MODE != 5) {
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
        tg_wht[sg_id][ch + e] = vals[e];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      float rotated[ELEMS];
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < ELEMS; ++v) {
        rotated[v] = tg_wht[sg_id][uint(v) * METAL_SIMD_SIZE + lane];
      }
      hadamard::simdgroup_transform<ELEMS, METAL_SIMD_SIZE>(ushort(lane), rotated);
      METAL_PRAGMA_UNROLL
      for (ushort v = 0; v < ELEMS; ++v) {
        const uint channel = uint(v) * METAL_SIMD_SIZE + lane;
        tg_wht[sg_id][channel] = rotated[v] * uzu::kv_layout::rotation_sign(channel);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      METAL_PRAGMA_UNROLL
      for (uint e = 0; e < ELEMS; ++e) {
        vals[e] = tg_wht[sg_id][ch + e];
      }
    }

    METAL_PRAGMA_UNROLL
    for (uint e = 0; e < ELEMS; ++e) {
      float out_v = vals[e];
      if (has_gate) {
        const uint gate_ch = per_head_gate ? qh : (qh * HEAD_DIM + ch + e);
        const size_t gate_off = size_t(seq_idx) * gate_row_stride + gate_ch;
        out_v = sigmoid_gate(out_v, float(gate[gate_off]));
      }
      out_or_partial[out_base + e] = bfloat(out_v);
    }
  }
}
