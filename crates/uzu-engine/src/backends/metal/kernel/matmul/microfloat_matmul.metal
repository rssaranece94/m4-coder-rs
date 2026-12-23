#include "../common/cache_control.h"
#include "../common/conversion.h"
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/integral_constant.h"
#include "../common/microfloat.h"
#include "../common/sigmoid.h"
#include "../common/soft_cap.h"
#include "../common/thread_context.h"
#include "../generated/gemm.h"
#include "../generated/microfloat.h"
#include "../hadamard_transform/hadamard_transform.h"
#include "common/threadgroup_tile.h"
#include "gemm/common/gemm_rht.h"

using namespace metal;
using namespace uzu;
using namespace uzu::gemm;
using namespace uzu::microfloat;

#define MICROFLOAT_GEMV_SIMDGROUPS 8
#define MICROFLOAT_GEMV_REDUCTION_LANES 32
#define MICROFLOAT_GEMV_ROWS_PER_SG 4
#define MICROFLOAT_GEMV_OUTPUT_ROWS 32

#define MICROFLOAT_GEMM_BM 32
#define MICROFLOAT_GEMM_BN 64
#define MICROFLOAT_GEMM_BK 32
#define MICROFLOAT_GEMM_STRIDE 40

namespace {

template <typename AT>
METAL_FUNC void load_a_x16_aligned(const device AT* ptr, thread float4 (&out)[4]) {
  if constexpr (is_same_v<AT, bfloat>) {
    const device uint4* vec_ptr = reinterpret_cast<const device uint4*>(ptr);
    const uint4 r0 = vec_ptr[0];
    const uint4 r1 = vec_ptr[1];
    out[0] = float4(as_type<bfloat4>(r0.xy));
    out[1] = float4(as_type<bfloat4>(r0.zw));
    out[2] = float4(as_type<bfloat4>(r1.xy));
    out[3] = float4(as_type<bfloat4>(r1.zw));
  } else {
    const device float4* vec_ptr = reinterpret_cast<const device float4*>(ptr);
    out[0] = vec_ptr[0];
    out[1] = vec_ptr[1];
    out[2] = vec_ptr[2];
    out[3] = vec_ptr[3];
  }
}

METAL_FUNC void load_a_x16_half(const device bfloat* ptr, thread half4 (&out)[4]) {
  const device uint4* vec_ptr = reinterpret_cast<const device uint4*>(ptr);
  const uint4 r0 = vec_ptr[0];
  const uint4 r1 = vec_ptr[1];
  out[0] = half4(float4(as_type<bfloat4>(r0.xy)));
  out[1] = half4(float4(as_type<bfloat4>(r0.zw)));
  out[2] = half4(float4(as_type<bfloat4>(r1.xy)));
  out[3] = half4(float4(as_type<bfloat4>(r1.zw)));
}

template <typename AT>
METAL_FUNC void store_t4(threadgroup AT* dst, float4 val) {
  *reinterpret_cast<threadgroup vec<AT, 4>*>(dst) = vec<AT, 4>(val);
}

template <MicrofloatFormat FORMAT, typename AT, uint INPUT_ROW_TILE>
METAL_FUNC void accumulate_microfloat_vec(
    uint vec_idx,
    const device uint4* codes_row_vec,
    const device uint8_t* scales_row,
    const device AT* a_base,
    uint in_vec_size,
    uint input_row_base,
    uint batch_size,
    bool gathered,
    bool bypass_l1_l2,
    thread float (&acc)[INPUT_ROW_TILE]
) {
  const uint4 w =
      bypass_l1_l2 ? load_cache_control<CachePolicy::BypassL1L2>(codes_row_vec + vec_idx) : codes_row_vec[vec_idx];

  if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
    const ushort s_pair = reinterpret_cast<const device ushort*>(scales_row)[vec_idx];
    const half4 s_h = e4m3x4_to_half4(uint(s_pair));
    const float s0 = float(s_h.x);
    const float s1 = float(s_h.y);

    half4 hw0[4];
    unpack_fp4_x8(w.x, hw0[0], hw0[1]);
    unpack_fp4_x8(w.y, hw0[2], hw0[3]);
    half4 hw1[4];
    unpack_fp4_x8(w.z, hw1[0], hw1[1]);
    unpack_fp4_x8(w.w, hw1[2], hw1[3]);

    const uint k_elem0 = vec_idx * 32u;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
      const uint input_row = input_row_base + i;
      if (gathered || INPUT_ROW_TILE == 1 || input_row < batch_size) {
        float4 a0[4];
        float4 a1[4];
        load_a_x16_aligned(a_base + size_t(input_row) * in_vec_size + k_elem0, a0);
        load_a_x16_aligned(a_base + size_t(input_row) * in_vec_size + k_elem0 + 16u, a1);
        float d0 = 0.0f;
        float d1 = 0.0f;
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4; ++j) {
          d0 += dot(a0[j], float4(hw0[j]));
          d1 += dot(a1[j], float4(hw1[j]));
        }
        acc[i] += s0 * d0 + s1 * d1;
      }
    }
  } else if constexpr (FORMAT == MicrofloatFormat::Mxfp4) {
    const float s = e8m0_to_float(scales_row[vec_idx]);
    half4 hw0[4];
    unpack_fp4_x8(w.x, hw0[0], hw0[1]);
    unpack_fp4_x8(w.y, hw0[2], hw0[3]);
    half4 hw1[4];
    unpack_fp4_x8(w.z, hw1[0], hw1[1]);
    unpack_fp4_x8(w.w, hw1[2], hw1[3]);

    const uint k_elem0 = vec_idx * 32u;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
      const uint input_row = input_row_base + i;
      if (gathered || INPUT_ROW_TILE == 1 || input_row < batch_size) {
        float4 a0[4];
        float4 a1[4];
        load_a_x16_aligned(a_base + size_t(input_row) * in_vec_size + k_elem0, a0);
        load_a_x16_aligned(a_base + size_t(input_row) * in_vec_size + k_elem0 + 16u, a1);
        float d = 0.0f;
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4; ++j) {
          d += dot(a0[j], float4(hw0[j])) + dot(a1[j], float4(hw1[j]));
        }
        acc[i] += s * d;
      }
    }
  } else {
    const float s = e8m0_to_float(scales_row[vec_idx >> 1]);
    half4 hw[4];
    unpack_fp8_x16(w, hw);

    const uint k_elem0 = vec_idx * 16u;
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
      const uint input_row = input_row_base + i;
      if (gathered || INPUT_ROW_TILE == 1 || input_row < batch_size) {
        float4 a0[4];
        load_a_x16_aligned(a_base + size_t(input_row) * in_vec_size + k_elem0, a0);
        float d = 0.0f;
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4; ++j) {
          d += dot(a0[j], float4(hw[j]));
        }
        acc[i] += s * d;
      }
    }
  }
}

template <MicrofloatFormat FORMAT>
METAL_FUNC float decode_microfloat_scalar(
    const device uint8_t* codes_row,
    const device uint8_t* scales_row,
    uint k_idx
) {
  constexpr uint GROUP_SIZE = (FORMAT == MicrofloatFormat::Nvfp4) ? 16u : 32u;
  const uint scale_byte = scales_row[k_idx / GROUP_SIZE];
  if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
    const uchar byte = codes_row[k_idx >> 1];
    const uchar nibble = (k_idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
    return float(fp4_to_half(nibble)) * float(e4m3_to_half(scale_byte));
  } else if constexpr (FORMAT == MicrofloatFormat::Mxfp4) {
    const uchar byte = codes_row[k_idx >> 1];
    const uchar nibble = (k_idx & 1u) ? (byte >> 4) : (byte & 0x0Fu);
    return float(fp4_to_half(nibble)) * e8m0_to_float(scale_byte);
  } else {
    return float(e4m3_to_half(codes_row[k_idx])) * e8m0_to_float(scale_byte);
  }
}

template <MicrofloatFormat FORMAT, typename AT, typename DT, uint ROWS_PER_SG, bool USE_HALF_DOT>
METAL_FUNC void accumulate_microfloat_rows_tile1(
    uint vec_idx,
    const device uint8_t* codes,
    const device uint8_t* scales,
    const thread uint (&weight_rows)[ROWS_PER_SG],
    uint row_bytes,
    uint scale_stride,
    const device AT* a_base,
    bool bypass_l1_l2,
    thread float (&acc)[ROWS_PER_SG]
) {
  (void)bypass_l1_l2;
  if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
    const uint k_elem0 = vec_idx * 32u;
    if constexpr (USE_HALF_DOT && is_same_v<AT, bfloat>) {
      half4 a0[4];
      half4 a1[4];
      load_a_x16_half(a_base + k_elem0, a0);
      load_a_x16_half(a_base + k_elem0 + 16u, a1);

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const device uint4* codes_row =
            reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
        const device ushort* scales_row =
            reinterpret_cast<const device ushort*>(scales + size_t(weight_rows[r]) * scale_stride);
        const uint4 w =
            bypass_l1_l2 ? load_cache_control<CachePolicy::BypassL1L2>(codes_row + vec_idx) : codes_row[vec_idx];
        const ushort s_pair = scales_row[vec_idx];
        const half4 s_h = e4m3x4_to_half4(uint(s_pair));

        half4 hw0[4];
        unpack_fp4_x8(w.x, hw0[0], hw0[1]);
        unpack_fp4_x8(w.y, hw0[2], hw0[3]);
        half4 hw1[4];
        unpack_fp4_x8(w.z, hw1[0], hw1[1]);
        unpack_fp4_x8(w.w, hw1[2], hw1[3]);

        half4 d0 = 0.0h;
        half4 d1 = 0.0h;
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4u; ++j) {
          d0 = fma(a0[j], hw0[j], d0);
          d1 = fma(a1[j], hw1[j], d1);
        }
        acc[r] += float(s_h.x) * (float(d0.x) + float(d0.y) + float(d0.z) + float(d0.w)) +
                  float(s_h.y) * (float(d1.x) + float(d1.y) + float(d1.z) + float(d1.w));
      }
    } else {
      float4 a0[4];
      float4 a1[4];
      load_a_x16_aligned(a_base + k_elem0, a0);
      load_a_x16_aligned(a_base + k_elem0 + 16u, a1);

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const device uint4* codes_row =
            reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
        const device ushort* scales_row =
            reinterpret_cast<const device ushort*>(scales + size_t(weight_rows[r]) * scale_stride);
        const uint4 w =
            bypass_l1_l2 ? load_cache_control<CachePolicy::BypassL1L2>(codes_row + vec_idx) : codes_row[vec_idx];
        const ushort s_pair = scales_row[vec_idx];
        const half4 s_h = e4m3x4_to_half4(uint(s_pair));
        const float s0 = float(s_h.x);
        const float s1 = float(s_h.y);

        half4 hw0[4];
        unpack_fp4_x8(w.x, hw0[0], hw0[1]);
        unpack_fp4_x8(w.y, hw0[2], hw0[3]);
        half4 hw1[4];
        unpack_fp4_x8(w.z, hw1[0], hw1[1]);
        unpack_fp4_x8(w.w, hw1[2], hw1[3]);

        float d0 = 0.0f;
        float d1 = 0.0f;
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4u; ++j) {
          d0 += dot(a0[j], float4(hw0[j]));
          d1 += dot(a1[j], float4(hw1[j]));
        }
        acc[r] += s0 * d0 + s1 * d1;
      }
    }
  } else if constexpr (FORMAT == MicrofloatFormat::Mxfp4) {
    const uint k_elem0 = vec_idx * 32u;
    float4 a0[4];
    float4 a1[4];
    load_a_x16_aligned(a_base + k_elem0, a0);
    load_a_x16_aligned(a_base + k_elem0 + 16u, a1);

    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
      const device uint4* codes_row = reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
      const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
      const uint4 w =
          bypass_l1_l2 ? load_cache_control<CachePolicy::BypassL1L2>(codes_row + vec_idx) : codes_row[vec_idx];
      const float s = e8m0_to_float(scales_row[vec_idx]);

      half4 hw0[4];
      unpack_fp4_x8(w.x, hw0[0], hw0[1]);
      unpack_fp4_x8(w.y, hw0[2], hw0[3]);
      half4 hw1[4];
      unpack_fp4_x8(w.z, hw1[0], hw1[1]);
      unpack_fp4_x8(w.w, hw1[2], hw1[3]);

      float d = 0.0f;
      METAL_PRAGMA_UNROLL
      for (uint j = 0; j < 4u; ++j) {
        d += dot(a0[j], float4(hw0[j])) + dot(a1[j], float4(hw1[j]));
      }
      acc[r] += s * d;
    }
  } else {
    const uint k_elem0 = vec_idx * 16u;
    if constexpr (USE_HALF_DOT && is_same_v<AT, bfloat>) {
      half4 a0[4];
      load_a_x16_half(a_base + k_elem0, a0);

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const device uint4* codes_row =
            reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
        const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
        const uint4 w =
            bypass_l1_l2 ? load_cache_control<CachePolicy::BypassL1L2>(codes_row + vec_idx) : codes_row[vec_idx];
        const float s = e8m0_to_float(scales_row[vec_idx >> 1]);
        half4 hw[4];
        unpack_fp8_x16(w, hw);
        half4 dh = 0.0h;
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4u; ++j) {
          dh = fma(a0[j], hw[j], dh);
        }
        acc[r] += s * (float(dh.x) + float(dh.y) + float(dh.z) + float(dh.w));
      }
    } else {
      float4 a0[4];
      load_a_x16_aligned(a_base + k_elem0, a0);

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const device uint4* codes_row =
            reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
        const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
        const uint4 w =
            bypass_l1_l2 ? load_cache_control<CachePolicy::BypassL1L2>(codes_row + vec_idx) : codes_row[vec_idx];
        const float s = e8m0_to_float(scales_row[vec_idx >> 1]);
        half4 hw[4];
        unpack_fp8_x16(w, hw);
        float d = 0.0f;
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4u; ++j) {
          d += dot(a0[j], float4(hw[j]));
        }
        acc[r] += s * d;
      }
    }
  }
}

} // namespace

template <typename AT, typename BT, typename DT, MicrofloatFormat FORMAT, uint INPUT_ROW_TILE, uint ROWS_PER_SG>
VARIANTS(AT, bfloat, float)
VARIANTS(BT, bfloat, float)
VARIANTS(DT, bfloat, float)
CONSTRAINT(BT == AT || BT == DT)
VARIANTS(FORMAT, MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)
VARIANTS(INPUT_ROW_TILE, 1, 2, 3, 4, 8)
VARIANTS(ROWS_PER_SG, 1, 4)
CONSTRAINT(ROWS_PER_SG == 4 || (AT == "bfloat" && DT == "bfloat"))
KERNEL(MicrofloatGemv)(
    const device uint8_t* codes,
    const device uint8_t* scales,
    const device float* global_scale OPTIONAL(FORMAT == MicrofloatFormat::Nvfp4),
    const device AT* a,
    device DT* d,
    const device BT* output_bias OPTIONAL(output_transform.contains(GemmDTransform::BIAS)),
    const device int32_t* hadamard_factors OPTIONAL(output_transform.contains(GemmDTransform::RHT)),
    const device uint* gather_indices OPTIONAL(gathered),
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant uint& output_row_stride,
    const constant uint& batch_size,
    const constant float& ab_scale,
    const constant float& soft_cap OPTIONAL(output_transform.contains(GemmDTransform::SOFT_CAP)),
    const constant uint& gather_first_row OPTIONAL(gathered),
    const constant uint& gather_row_count OPTIONAL(gathered),
    const GemmDTransform output_transform SPECIALIZE,
    const bool gathered SPECIALIZE,
    const bool gather_shared SPECIALIZE,
    const bool use_half_dot SPECIALIZE,
    threadgroup float shared_results[INPUT_ROW_TILE * MICROFLOAT_GEMV_OUTPUT_ROWS],
    const uint output_tile_idx GROUPS(out_vec_size.div_ceil(MICROFLOAT_GEMV_SIMDGROUPS * ROWS_PER_SG)),
    const uint input_tile_idx GROUPS(batch_size.div_ceil(INPUT_ROW_TILE)),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(MICROFLOAT_GEMV_SIMDGROUPS)
) {
  const uint input_row_base = input_tile_idx * INPUT_ROW_TILE;
  // Per-input-row gather lists (the original gathered mode) always have every tile row valid. In shared mode one list
  // serves all input rows and partial tiles are bounds-checked exactly like the non-gathered path.
  const bool rows_unchecked = gathered && !gather_shared;

  constexpr uint GROUP_SIZE = (FORMAT == MicrofloatFormat::Nvfp4) ? 16u : 32u;
  constexpr uint VEC_ELEMS = (FORMAT == MicrofloatFormat::Mxfp8) ? 16u : 32u;
  constexpr uint TG_OUTPUT_ROWS = MICROFLOAT_GEMV_SIMDGROUPS * ROWS_PER_SG;
  const uint row_bytes = (FORMAT == MicrofloatFormat::Mxfp8) ? in_vec_size : (in_vec_size + 1u) / 2u;
  const uint scale_stride = (in_vec_size + GROUP_SIZE - 1u) / GROUP_SIZE;

  uint global_rows[ROWS_PER_SG];
  uint weight_rows[ROWS_PER_SG];
  bool row_in_range[ROWS_PER_SG];
  bool active_gather[ROWS_PER_SG];

  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < ROWS_PER_SG; ++r) {
    const uint row_in_tg = simd_group * ROWS_PER_SG + r;
    const uint global_row = output_tile_idx * TG_OUTPUT_ROWS + row_in_tg;
    const bool in_range = global_row < out_vec_size;
    uint weight_row = in_range ? global_row : 0u;
    bool gather_ok = true;
    if (gathered) {
      const uint safe_col = in_range ? global_row : (out_vec_size - 1u);
      const size_t gather_offset = gather_shared ? size_t(safe_col) : size_t(input_row_base) * out_vec_size + safe_col;
      const uint gather_idx = gather_indices[gather_offset];
      const uint g_row = gather_idx - gather_first_row;
      gather_ok = g_row < gather_row_count;
      weight_row = (in_range && gather_ok) ? g_row : 0u;
    }
    global_rows[r] = global_row;
    weight_rows[r] = weight_row;
    row_in_range[r] = in_range;
    active_gather[r] = gather_ok;
  }

  float acc[ROWS_PER_SG][INPUT_ROW_TILE];
  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < ROWS_PER_SG; ++r) {
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
      acc[r][i] = 0.0f;
    }
  }

  // Weight rows are uniform per simdgroup: when every row of this simdgroup is out of range or gathered out, nothing it
  // computes is ever written, so skip the accumulation (acc stays 0). This must not return early: the RHT epilogue
  // below has a threadgroup barrier that every simdgroup has to reach.
  bool simd_has_active_row = !gathered;
  if (gathered) {
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < ROWS_PER_SG; ++r) {
      simd_has_active_row = simd_has_active_row || (row_in_range[r] && active_gather[r]);
    }
  }

  const bool aligned_fast = (in_vec_size % VEC_ELEMS == 0u) && ((ulong(codes) & 15ul) == 0ul) &&
                            ((ulong(a) & 15ul) == 0ul) &&
                            (FORMAT != MicrofloatFormat::Nvfp4 || ((ulong(scales) & 1ul) == 0ul));

  if (!simd_has_active_row) {
    // Gathered-out simdgroup: leave acc at zero.
  } else if (aligned_fast) {
    const uint k_vecs = in_vec_size / VEC_ELEMS;
    const bool bypass_l1_l2 = false;
    if constexpr (INPUT_ROW_TILE == 1u) {
      float acc_t1[ROWS_PER_SG] = {0.0f};
      const device AT* a_row0 = a + size_t(input_row_base) * in_vec_size;
      if (use_half_dot && is_same_v<AT, bfloat> && FORMAT != MicrofloatFormat::Mxfp4) {
        for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += MICROFLOAT_GEMV_REDUCTION_LANES) {
          accumulate_microfloat_rows_tile1<FORMAT, AT, DT, ROWS_PER_SG, true>(
              vec_idx,
              codes,
              scales,
              weight_rows,
              row_bytes,
              scale_stride,
              a_row0,
              bypass_l1_l2,
              acc_t1
          );
        }
      } else {
        for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += MICROFLOAT_GEMV_REDUCTION_LANES) {
          accumulate_microfloat_rows_tile1<FORMAT, AT, DT, ROWS_PER_SG, false>(
              vec_idx,
              codes,
              scales,
              weight_rows,
              row_bytes,
              scale_stride,
              a_row0,
              bypass_l1_l2,
              acc_t1
          );
        }
      }
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < ROWS_PER_SG; ++r) {
        acc[r][0] = acc_t1[r];
      }
    } else {
      for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += MICROFLOAT_GEMV_REDUCTION_LANES) {
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < ROWS_PER_SG; ++r) {
          const device uint4* codes_row_vec =
              reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
          const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
          accumulate_microfloat_vec<FORMAT, AT, INPUT_ROW_TILE>(
              vec_idx,
              codes_row_vec,
              scales_row,
              a,
              in_vec_size,
              input_row_base,
              batch_size,
              rows_unchecked,
              bypass_l1_l2,
              acc[r]
          );
        }
      }
    }
  } else {
    for (uint k_idx = simd_lane; k_idx < in_vec_size; k_idx += MICROFLOAT_GEMV_REDUCTION_LANES) {
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const device uint8_t* codes_row = codes + size_t(weight_rows[r]) * row_bytes;
        const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
        const float w_val = decode_microfloat_scalar<FORMAT>(codes_row, scales_row, k_idx);
        METAL_PRAGMA_UNROLL
        for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
          const uint input_row = input_row_base + i;
          if (rows_unchecked || INPUT_ROW_TILE == 1 || input_row < batch_size) {
            acc[r][i] = fma(float(a[size_t(input_row) * in_vec_size + k_idx]), w_val, acc[r][i]);
          }
        }
      }
    }
  }

  float final_acc[ROWS_PER_SG][INPUT_ROW_TILE];
  const float gs = (FORMAT == MicrofloatFormat::Nvfp4) ? global_scale[0] : 1.0f;
  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < ROWS_PER_SG; ++r) {
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
      float sum = simd_sum(acc[r][i]);
      if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
        sum *= gs;
      }
      final_acc[r][i] = sum;
    }
  }

  const bool use_rht = output_transform.contains(GemmDTransform::RHT);
  if (!use_rht) {
    if (simd_lane == 0u) {
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < ROWS_PER_SG; ++r) {
        if (row_in_range[r] && (!gathered || active_gather[r])) {
          const uint global_row = global_rows[r];
          METAL_PRAGMA_UNROLL
          for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
            const uint input_row = input_row_base + i;
            if (rows_unchecked || INPUT_ROW_TILE == 1 || input_row < batch_size) {
              float val = final_acc[r][i];
              if (output_transform.contains(GemmDTransform::SCALE)) {
                val *= ab_scale;
              }
              if (output_transform.contains(GemmDTransform::BIAS)) {
                val += float(output_bias[global_row]);
              }
              if (output_transform.contains(GemmDTransform::SOFT_CAP)) {
                val = uzu::apply_soft_cap(val, soft_cap);
              }
              d[size_t(input_row) * output_row_stride + global_row] = static_cast<DT>(val);
            }
          }
        }
      }
    }
    return;
  }

  if constexpr (ROWS_PER_SG == 4 && INPUT_ROW_TILE <= 4) {
    if (simd_lane == 0u) {
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < ROWS_PER_SG; ++r) {
        const uint row_in_tg = simd_group * ROWS_PER_SG + r;
        const bool active_output = row_in_range[r] && (!gathered || active_gather[r]);
        METAL_PRAGMA_UNROLL
        for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
          const uint input_row = input_row_base + i;
          float val = 0.0f;
          if (active_output && (rows_unchecked || INPUT_ROW_TILE == 1 || input_row < batch_size)) {
            val = final_acc[r][i];
            if (output_transform.contains(GemmDTransform::SCALE)) {
              val *= ab_scale;
            }
            if (output_transform.contains(GemmDTransform::SOFT_CAP)) {
              val = uzu::apply_soft_cap(val, soft_cap);
            }
          }
          shared_results[i * MICROFLOAT_GEMV_OUTPUT_ROWS + row_in_tg] = val;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0u) {
      constexpr uint VECTORS_PER_INPUT = MICROFLOAT_GEMV_OUTPUT_ROWS / hadamard::VECTOR_SIZE;
      constexpr uint VECTORS = INPUT_ROW_TILE * VECTORS_PER_INPUT;
      const uint vector_index = simd_lane;
      const uint input_index = vector_index / VECTORS_PER_INPUT;
      const uint local_row = (vector_index % VECTORS_PER_INPUT) * hadamard::VECTOR_SIZE;
      const uint input_row = input_row_base + input_index;
      const uint out_row = output_tile_idx * MICROFLOAT_GEMV_OUTPUT_ROWS + local_row;
      const bool active = vector_index < VECTORS && input_row < batch_size && out_row < out_vec_size;
      const float4 values =
          active ? float4(load_vec4(shared_results + input_index * MICROFLOAT_GEMV_OUTPUT_ROWS + local_row)) : 0.0f;
      const float4 rotated =
          hadamard::simdgroup_transform_vector(static_cast<ushort>(simd_lane), values, HADAMARD_TRANSFORM_BLOCK_SIZE);
      if (active) {
        float4 res = rotated * float4(load_vec4(hadamard_factors + out_row));
        if (output_transform.contains(GemmDTransform::BIAS)) {
          res += float4(load_vec4(output_bias + out_row));
        }
        store_vec4(d + size_t(input_row) * output_row_stride + out_row, vec<DT, hadamard::VECTOR_SIZE>(res));
      }
    }
  }
}

// High-parallelism B=1 microfloat GEMV for small N (e.g., N=4 block_inject_weight):
// 1 threadgroup per output row, all 8 simdgroups cooperate across K.
template <MicrofloatFormat FORMAT>
VARIANTS(FORMAT, MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp8)
KERNEL(MicrofloatGemvTinyN)(
    const device uint8_t* codes,
    const device uint8_t* scales,
    const device float* global_scale OPTIONAL(FORMAT == MicrofloatFormat::Nvfp4),
    const device bfloat* a,
    device bfloat* d,
    const device bfloat* output_bias OPTIONAL(output_transform.contains(GemmDTransform::BIAS)),
    const constant uint& in_vec_size,
    const constant uint& out_vec_size,
    const constant float& ab_scale,
    const constant float& soft_cap OPTIONAL(output_transform.contains(GemmDTransform::SOFT_CAP)),
    const GemmDTransform output_transform SPECIALIZE,
    const bool use_half_dot SPECIALIZE,
    threadgroup float sg_sums[MICROFLOAT_GEMV_SIMDGROUPS],
    const uint global_row GROUPS(out_vec_size),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(MICROFLOAT_GEMV_SIMDGROUPS)
) {
  constexpr uint GROUP_SIZE = (FORMAT == MicrofloatFormat::Nvfp4) ? 16u : 32u;
  constexpr uint VEC_ELEMS = (FORMAT == MicrofloatFormat::Mxfp8) ? 16u : 32u;
  constexpr uint TOTAL_THREADS = MICROFLOAT_GEMV_SIMDGROUPS * 32u;
  const uint row_bytes = (FORMAT == MicrofloatFormat::Mxfp8) ? in_vec_size : (in_vec_size + 1u) / 2u;
  const uint scale_stride = (in_vec_size + GROUP_SIZE - 1u) / GROUP_SIZE;
  const uint tid = simd_group * 32u + simd_lane;

  float acc = 0.0f;
  const bool aligned_fast = (in_vec_size % VEC_ELEMS == 0u) && ((ulong(codes) & 15ul) == 0ul) &&
                            ((ulong(a) & 15ul) == 0ul) &&
                            (FORMAT != MicrofloatFormat::Nvfp4 || ((ulong(scales) & 1ul) == 0ul));
  if (aligned_fast) {
    const uint k_vecs = in_vec_size / VEC_ELEMS;
    const device uint4* codes_row = reinterpret_cast<const device uint4*>(codes + size_t(global_row) * row_bytes);
    const device uint8_t* scales_row = scales + size_t(global_row) * scale_stride;
    for (uint vec_idx = tid; vec_idx < k_vecs; vec_idx += TOTAL_THREADS) {
      const uint4 w = codes_row[vec_idx];
      if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
        const uint k_elem0 = vec_idx * 32u;
        const ushort s_pair = reinterpret_cast<const device ushort*>(scales_row)[vec_idx];
        const half4 s_h = e4m3x4_to_half4(uint(s_pair));
        half4 hw0[4];
        unpack_fp4_x8(w.x, hw0[0], hw0[1]);
        unpack_fp4_x8(w.y, hw0[2], hw0[3]);
        half4 hw1[4];
        unpack_fp4_x8(w.z, hw1[0], hw1[1]);
        unpack_fp4_x8(w.w, hw1[2], hw1[3]);
        if (use_half_dot) {
          half4 a0[4];
          half4 a1[4];
          load_a_x16_half(a + k_elem0, a0);
          load_a_x16_half(a + k_elem0 + 16u, a1);
          half4 d0 = 0.0h;
          half4 d1 = 0.0h;
          METAL_PRAGMA_UNROLL
          for (uint j = 0; j < 4u; ++j) {
            d0 = fma(a0[j], hw0[j], d0);
            d1 = fma(a1[j], hw1[j], d1);
          }
          acc += float(s_h.x) * (float(d0.x) + float(d0.y) + float(d0.z) + float(d0.w)) +
                 float(s_h.y) * (float(d1.x) + float(d1.y) + float(d1.z) + float(d1.w));
        } else {
          float4 a0[4];
          float4 a1[4];
          load_a_x16_aligned(a + k_elem0, a0);
          load_a_x16_aligned(a + k_elem0 + 16u, a1);
          float d0 = 0.0f;
          float d1 = 0.0f;
          METAL_PRAGMA_UNROLL
          for (uint j = 0; j < 4u; ++j) {
            d0 += dot(a0[j], float4(hw0[j]));
            d1 += dot(a1[j], float4(hw1[j]));
          }
          acc += float(s_h.x) * d0 + float(s_h.y) * d1;
        }
      } else {
        const uint k_elem0 = vec_idx * 16u;
        const float s = e8m0_to_float(scales_row[vec_idx >> 1]);
        half4 hw[4];
        unpack_fp8_x16(w, hw);
        if (use_half_dot) {
          half4 a0[4];
          load_a_x16_half(a + k_elem0, a0);
          half4 dh = 0.0h;
          METAL_PRAGMA_UNROLL
          for (uint j = 0; j < 4u; ++j) {
            dh = fma(a0[j], hw[j], dh);
          }
          acc += s * (float(dh.x) + float(dh.y) + float(dh.z) + float(dh.w));
        } else {
          float4 a0[4];
          load_a_x16_aligned(a + k_elem0, a0);
          float d = 0.0f;
          METAL_PRAGMA_UNROLL
          for (uint j = 0; j < 4u; ++j) {
            d += dot(a0[j], float4(hw[j]));
          }
          acc += s * d;
        }
      }
    }
  } else {
    const device uint8_t* codes_row = codes + size_t(global_row) * row_bytes;
    const device uint8_t* scales_row = scales + size_t(global_row) * scale_stride;
    for (uint k_idx = tid; k_idx < in_vec_size; k_idx += TOTAL_THREADS) {
      acc = fma(float(a[k_idx]), decode_microfloat_scalar<FORMAT>(codes_row, scales_row, k_idx), acc);
    }
  }

  const float sg_sum = simd_sum(acc);
  if (simd_lane == 0u) {
    sg_sums[simd_group] = sg_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group == 0u) {
    float val = simd_sum(simd_lane < MICROFLOAT_GEMV_SIMDGROUPS ? sg_sums[simd_lane] : 0.0f);
    if (simd_lane == 0u) {
      if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
        val *= global_scale[0];
      }
      if (output_transform.contains(GemmDTransform::SCALE)) {
        val *= ab_scale;
      }
      if (output_transform.contains(GemmDTransform::BIAS)) {
        val += float(output_bias[global_row]);
      }
      if (output_transform.contains(GemmDTransform::SOFT_CAP)) {
        val = uzu::apply_soft_cap(val, soft_cap);
      }
      d[global_row] = static_cast<bfloat>(val);
    }
  }
}

template <typename AT, typename BT, typename DT, MicrofloatFormat FORMAT>
VARIANTS(AT, bfloat, float)
VARIANTS(BT, bfloat, float)
VARIANTS(DT, bfloat, float)
CONSTRAINT(BT == AT || BT == DT)
VARIANTS(FORMAT, MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)
KERNEL(MicrofloatGemm)(
    const device uint8_t* codes,
    const device uint8_t* scales,
    const device float* global_scale OPTIONAL(FORMAT == MicrofloatFormat::Nvfp4),
    const device AT* a,
    device DT* d,
    const device BT* output_bias OPTIONAL(output_transform.contains(GemmDTransform::BIAS)),
    const device int32_t* hadamard_factors OPTIONAL(output_transform.contains(GemmDTransform::RHT)),
    const constant uint& m,
    const constant uint& n,
    const constant uint& k,
    const constant uint& output_row_stride,
    const constant float& ab_scale,
    const constant float& soft_cap OPTIONAL(output_transform.contains(GemmDTransform::SOFT_CAP)),
    const GemmDTransform output_transform SPECIALIZE,
    threadgroup AT a_shared[MICROFLOAT_GEMM_BM * MICROFLOAT_GEMM_STRIDE],
    threadgroup AT b_shared[MICROFLOAT_GEMM_BN * MICROFLOAT_GEMM_STRIDE],
    threadgroup float rht_stage[MICROFLOAT_GEMM_BM * MICROFLOAT_GEMM_BN],
    const uint group_x GROUPS(n.div_ceil(MICROFLOAT_GEMM_BN)),
    const uint group_y GROUPS(m.div_ceil(MICROFLOAT_GEMM_BM)),
    const uint thread_x THREADS(32),
    const uint thread_y THREADS(2),
    const uint thread_z THREADS(2),
    const ThreadContext thread_context
) {
  (void)group_x;
  (void)group_y;
  (void)thread_x;
  (void)thread_y;
  (void)thread_z;

  const uint block_row = thread_context.threadgroup_position.y * MICROFLOAT_GEMM_BM;
  const uint block_col = thread_context.threadgroup_position.x * MICROFLOAT_GEMM_BN;
  if (block_row >= m || block_col >= n) {
    return;
  }

  using TileAccumulator = uzu::matmul::ThreadgroupTile<
      AT,
      AT,
      MICROFLOAT_GEMM_BM,
      MICROFLOAT_GEMM_BN,
      MICROFLOAT_GEMM_BK,
      2,
      2,
      false,
      true,
      MICROFLOAT_GEMM_STRIDE,
      MICROFLOAT_GEMM_STRIDE>;

  TileAccumulator accumulator(thread_context);
  const uint tid = thread_context.simdgroup_index * 32u + thread_context.simd_lane_id;

  constexpr uint GROUP_SIZE = (FORMAT == MicrofloatFormat::Nvfp4) ? 16u : 32u;
  constexpr uint VEC_ELEMS = (FORMAT == MicrofloatFormat::Mxfp8) ? 16u : 32u;
  const uint row_bytes = (FORMAT == MicrofloatFormat::Mxfp8) ? k : (k + 1u) / 2u;
  const uint scale_stride = (k + GROUP_SIZE - 1u) / GROUP_SIZE;

  const bool fast_a = (k % 8u == 0u) && ((ulong(a) & 15ul) == 0ul);
  const bool fast_b = (k % VEC_ELEMS == 0u) && ((ulong(codes) & 15ul) == 0ul) &&
                      (FORMAT != MicrofloatFormat::Nvfp4 || ((ulong(scales) & 1ul) == 0ul));

  const uint a_r = tid >> 2;
  const uint a_c = (tid & 3u) * 8u;
  const uint global_m = block_row + a_r;

  for (uint k_base = 0u; k_base < k; k_base += MICROFLOAT_GEMM_BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load A tile [32, 32] into a_shared.
    if (global_m < m && k_base + MICROFLOAT_GEMM_BK <= k && fast_a) {
      if constexpr (is_same_v<AT, bfloat>) {
        const uint4 raw = *reinterpret_cast<const device uint4*>(a + size_t(global_m) * k + k_base + a_c);
        *reinterpret_cast<threadgroup uint4*>(a_shared + a_r * MICROFLOAT_GEMM_STRIDE + a_c) = raw;
      } else {
        const device float4* src_f4 = reinterpret_cast<const device float4*>(a + size_t(global_m) * k + k_base + a_c);
        *reinterpret_cast<threadgroup float4*>(a_shared + a_r * MICROFLOAT_GEMM_STRIDE + a_c) = src_f4[0];
        *reinterpret_cast<threadgroup float4*>(a_shared + a_r * MICROFLOAT_GEMM_STRIDE + a_c + 4u) = src_f4[1];
      }
    } else if (global_m < m) {
      METAL_PRAGMA_UNROLL
      for (uint j = 0; j < 8u; ++j) {
        const uint k_idx = k_base + a_c + j;
        a_shared[a_r * MICROFLOAT_GEMM_STRIDE + a_c + j] = (k_idx < k) ? a[size_t(global_m) * k + k_idx] : AT(0);
      }
    } else {
      METAL_PRAGMA_UNROLL
      for (uint j = 0; j < 8u; ++j) {
        a_shared[a_r * MICROFLOAT_GEMM_STRIDE + a_c + j] = AT(0);
      }
    }

    // Load & dequantize B tile [64, 32] into b_shared.
    if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
      if (tid < MICROFLOAT_GEMM_BN) {
        const uint b_r = block_col + tid;
        threadgroup AT* b_dst = b_shared + tid * MICROFLOAT_GEMM_STRIDE;
        if (b_r < n && k_base + MICROFLOAT_GEMM_BK <= k && fast_b) {
          const uint4 w = *reinterpret_cast<const device uint4*>(codes + size_t(b_r) * row_bytes + (k_base >> 1));
          const ushort s_pair =
              *reinterpret_cast<const device ushort*>(scales + size_t(b_r) * scale_stride + (k_base >> 4));
          const half4 s_h = e4m3x4_to_half4(uint(s_pair));
          const float s0 = float(s_h.x);
          const float s1 = float(s_h.y);
          half4 hw[8];
          unpack_fp4_x32(w, hw);
          METAL_PRAGMA_UNROLL
          for (uint j = 0; j < 4u; ++j) {
            store_t4(b_dst + j * 4u, float4(hw[j]) * s0);
            store_t4(b_dst + (j + 4u) * 4u, float4(hw[j + 4u]) * s1);
          }
        } else if (b_r < n) {
          const device uint8_t* codes_r = codes + size_t(b_r) * row_bytes;
          const device uint8_t* scales_r = scales + size_t(b_r) * scale_stride;
          for (uint j = 0; j < MICROFLOAT_GEMM_BK; ++j) {
            const uint k_idx = k_base + j;
            b_dst[j] = (k_idx < k) ? AT(decode_microfloat_scalar<FORMAT>(codes_r, scales_r, k_idx)) : AT(0);
          }
        } else {
          for (uint j = 0; j < MICROFLOAT_GEMM_BK; ++j) {
            b_dst[j] = AT(0);
          }
        }
      }
    } else if constexpr (FORMAT == MicrofloatFormat::Mxfp4) {
      if (tid < MICROFLOAT_GEMM_BN) {
        const uint b_r = block_col + tid;
        threadgroup AT* b_dst = b_shared + tid * MICROFLOAT_GEMM_STRIDE;
        if (b_r < n && k_base + MICROFLOAT_GEMM_BK <= k && fast_b) {
          const uint4 w = *reinterpret_cast<const device uint4*>(codes + size_t(b_r) * row_bytes + (k_base >> 1));
          const float s = e8m0_to_float(scales[size_t(b_r) * scale_stride + (k_base >> 5)]);
          half4 hw[8];
          unpack_fp4_x32(w, hw);
          METAL_PRAGMA_UNROLL
          for (uint j = 0; j < 8u; ++j) {
            store_t4(b_dst + j * 4u, float4(hw[j]) * s);
          }
        } else if (b_r < n) {
          const device uint8_t* codes_r = codes + size_t(b_r) * row_bytes;
          const device uint8_t* scales_r = scales + size_t(b_r) * scale_stride;
          for (uint j = 0; j < MICROFLOAT_GEMM_BK; ++j) {
            const uint k_idx = k_base + j;
            b_dst[j] = (k_idx < k) ? AT(decode_microfloat_scalar<FORMAT>(codes_r, scales_r, k_idx)) : AT(0);
          }
        } else {
          for (uint j = 0; j < MICROFLOAT_GEMM_BK; ++j) {
            b_dst[j] = AT(0);
          }
        }
      }
    } else {
      const uint b_local_r = tid >> 1;
      const uint half_idx = tid & 1u;
      const uint b_r = block_col + b_local_r;
      const uint k_off = k_base + half_idx * 16u;
      threadgroup AT* b_dst = b_shared + b_local_r * MICROFLOAT_GEMM_STRIDE + half_idx * 16u;
      if (b_r < n && k_off + 16u <= k && fast_b) {
        const uint4 w = *reinterpret_cast<const device uint4*>(codes + size_t(b_r) * row_bytes + k_off);
        const float s = e8m0_to_float(scales[size_t(b_r) * scale_stride + (k_base >> 5)]);
        half4 hw[4];
        unpack_fp8_x16(w, hw);
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4u; ++j) {
          store_t4(b_dst + j * 4u, float4(hw[j]) * s);
        }
      } else if (b_r < n) {
        const device uint8_t* codes_r = codes + size_t(b_r) * row_bytes;
        const device uint8_t* scales_r = scales + size_t(b_r) * scale_stride;
        for (uint j = 0; j < 16u; ++j) {
          const uint k_idx = k_off + j;
          b_dst[j] = (k_idx < k) ? AT(decode_microfloat_scalar<FORMAT>(codes_r, scales_r, k_idx)) : AT(0);
        }
      } else {
        for (uint j = 0; j < 16u; ++j) {
          b_dst[j] = AT(0);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    accumulator.matmul(a_shared, b_shared);
  }

  if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
    accumulator.scale(global_scale[0]);
  }
  if (output_transform.contains(GemmDTransform::SCALE)) {
    accumulator.scale(ab_scale);
  }

  const ushort tile_block_rows = min(uint(MICROFLOAT_GEMM_BM), m - block_row);
  const ushort tile_block_cols = min(uint(MICROFLOAT_GEMM_BN), n - block_col);
  const short2 dimensions = short2(tile_block_cols, tile_block_rows);
  const ushort lane = thread_context.simd_lane_id;
  device DT* d_block = d + size_t(block_row) * output_row_stride + block_col;

  if (output_transform.contains(GemmDTransform::RHT)) {
    if (output_transform.contains(GemmDTransform::SOFT_CAP)) {
      accumulator.for_each_output([&](ushort, ushort, ushort, thread float& value) {
        value = uzu::apply_soft_cap(value, soft_cap);
      });
    }
    accumulator.template store_result<false>(lane, rht_stage, MICROFLOAT_GEMM_BN, dimensions);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    apply_output_random_hadamard_transform(
        rht_stage,
        MICROFLOAT_GEMM_BN,
        d_block,
        hadamard_factors + block_col,
        output_bias + block_col,
        output_transform.contains(GemmDTransform::BIAS),
        tile_block_rows,
        tile_block_cols,
        output_row_stride,
        4u,
        thread_context
    );
    return;
  }

  if (output_transform.contains(GemmDTransform::BIAS)) {
    accumulator.template apply_bias<false>(output_bias + block_col, dimensions);
  }
  if (output_transform.contains(GemmDTransform::SOFT_CAP)) {
    accumulator.for_each_output([&](ushort, ushort, ushort, thread float& value) {
      value = uzu::apply_soft_cap(value, soft_cap);
    });
  }
  accumulator.template store_result<false>(lane, d_block, int(output_row_stride), dimensions);
}

// Fused B=1 Hyper-Connection Down + Inject + LowRankActivation (`MXFP8`).
// Computes `out_low_rank[0..low_rank_dim]` (with `x/S * sigmoid(x/S)` fused) and
// `out_injection[0..stream_count]` in a single 65-TG dispatch (`4` rows/TG, `2` SGs/row across K).
template <uint MAX_BATCH>
VARIANTS(MAX_BATCH, 1, 4, 8)
KERNEL(GatedResidualDownInjectMxfp8)(
    const device bfloat* normalized,
    const device uint8_t* down_codes,
    const device uint8_t* down_scales,
    const device uint8_t* inj_codes,
    const device uint8_t* inj_scales,
    device bfloat* out_low_rank,
    device bfloat* out_injection,
    const constant uint& in_vec_size,
    const constant uint& low_rank_dim,
    const constant uint& stream_count,
    const constant uint& batch_size,
    threadgroup float tg_partial[MAX_BATCH * 2 * 4],
    const uint output_tile_idx GROUPS((low_rank_dim + stream_count).div_ceil(2)),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(8)
) {
  const uint row_in_tg = simd_group >> 2;
  const uint k_quarter = simd_group & 3u;
  const uint global_row = output_tile_idx * 2u + row_in_tg;
  const uint total_rows = low_rank_dim + stream_count;
  const uint k_vecs = in_vec_size / 16u;
  const uint scale_stride = in_vec_size / 32u;

  float acc[MAX_BATCH];
  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    acc[b] = 0.0f;
  }
  if (global_row < total_rows) {
    const bool is_down = global_row < low_rank_dim;
    const uint local_row = is_down ? global_row : (global_row - low_rank_dim);
    const device uint4* codes_row =
        reinterpret_cast<const device uint4*>((is_down ? down_codes : inj_codes) + size_t(local_row) * in_vec_size);
    const device uint8_t* scales_row = (is_down ? down_scales : inj_scales) + size_t(local_row) * scale_stride;

    const uint vec_start = (k_vecs * k_quarter) >> 2;
    const uint vec_end = (k_vecs * (k_quarter + 1u)) >> 2;
    for (uint vec_idx = vec_start + simd_lane; vec_idx < vec_end; vec_idx += 32u) {
      const uint4 w = codes_row[vec_idx];
      const float s = e8m0_to_float(scales_row[vec_idx >> 1]);
      half4 hw[4];
      unpack_fp8_x16(w, hw);
      const float4 hw0 = float4(hw[0]);
      const float4 hw1 = float4(hw[1]);
      const float4 hw2 = float4(hw[2]);
      const float4 hw3 = float4(hw[3]);
      METAL_PRAGMA_UNROLL
      for (uint b = 0u; b < MAX_BATCH; ++b) {
        if (MAX_BATCH == 1u || b < batch_size) {
          float4 a0[4];
          load_a_x16_aligned(normalized + size_t(b) * in_vec_size + vec_idx * 16u, a0);
          const float d = dot(a0[0], hw0) + dot(a0[1], hw1) + dot(a0[2], hw2) + dot(a0[3], hw3);
          acc[b] += s * d;
        }
      }
    }
  }

  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    if (MAX_BATCH == 1u || b < batch_size) {
      const float sg_sum = simd_sum(acc[b]);
      if (simd_lane == 0u) {
        tg_partial[(b * 2u + row_in_tg) * 4u + k_quarter] = sg_sum;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (k_quarter == 0u && simd_lane == 0u && global_row < total_rows) {
    METAL_PRAGMA_UNROLL
    for (uint b = 0u; b < MAX_BATCH; ++b) {
      if (MAX_BATCH == 1u || b < batch_size) {
        const uint base = (b * 2u + row_in_tg) * 4u;
        const float val = tg_partial[base + 0u] + tg_partial[base + 1u] + tg_partial[base + 2u] + tg_partial[base + 3u];
        if (global_row < low_rank_dim) {
          const float x = val / float(stream_count);
          out_low_rank[size_t(b) * low_rank_dim + global_row] = static_cast<bfloat>(sigmoid_gate(x, x));
        } else {
          out_injection[size_t(b) * stream_count + (global_row - low_rank_dim)] = static_cast<bfloat>(val);
        }
      }
    }
  }
}

// Fused B<=8 Hyper-Connection Up-Projection + Stream Mix (`MXFP8`, `hadamard_size == 0`, `low_rank_dim <= 1024`).
// Uses 8 channels/TG (256 TGs for D=2048) with dual-stream half-warps so all 32 lanes stay busy for K=256.
template <uint MAX_BATCH>
VARIANTS(MAX_BATCH, 1, 4, 8)
KERNEL(GatedResidualUpMixMxfp8)(
    const device bfloat* normalized,
    const device bfloat* act_low_rank,
    const device uint8_t* up_codes,
    const device uint8_t* up_scales,
    device bfloat* output,
    const constant uint& model_dim,
    const constant uint& stream_count,
    const constant uint& low_rank_dim,
    const constant uint& batch_size,
    threadgroup uint4 tg_a[MAX_BATCH * 128],
    const uint group_idx GROUPS(model_dim.div_ceil(8)),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(8)
) {
  const uint tid = simd_group * 32u + simd_lane;
  const uint pkts = low_rank_dim / 8u;
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    if (MAX_BATCH == 1u || b < batch_size) {
      const device uint4* src = reinterpret_cast<const device uint4*>(act_low_rank + size_t(b) * low_rank_dim);
      for (uint i = tid; i < pkts; i += 256u) {
        tg_a[b * 128u + i] = src[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint s_half = simd_lane >> 4;
  const uint k_lane = simd_lane & 15u;
  const uint channel = group_idx * 8u + simd_group;
  const uint k_vecs = low_rank_dim / 16u;
  const uint scale_stride = low_rank_dim / 32u;

  float local_mix_sum[MAX_BATCH];
  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    local_mix_sum[b] = 0.0f;
  }

  for (uint s_base = 0u; s_base < stream_count; s_base += 2u) {
    const uint s = s_base + s_half;
    float d[MAX_BATCH];
    METAL_PRAGMA_UNROLL
    for (uint b = 0u; b < MAX_BATCH; ++b) {
      d[b] = 0.0f;
    }
    if (channel < model_dim && s < stream_count) {
      const uint row = s * model_dim + channel;
      const device uint4* codes_row = reinterpret_cast<const device uint4*>(up_codes + size_t(row) * low_rank_dim);
      const device uint8_t* scales_row = up_scales + size_t(row) * scale_stride;
      for (uint vec_idx = k_lane; vec_idx < k_vecs; vec_idx += 16u) {
        const uint4 w = codes_row[vec_idx];
        const float sc = e8m0_to_float(scales_row[vec_idx >> 1]);
        half4 hw[4];
        unpack_fp8_x16(w, hw);
        const float4 hw0 = float4(hw[0]);
        const float4 hw1 = float4(hw[1]);
        const float4 hw2 = float4(hw[2]);
        const float4 hw3 = float4(hw[3]);
        METAL_PRAGMA_UNROLL
        for (uint b = 0u; b < MAX_BATCH; ++b) {
          if (MAX_BATCH == 1u || b < batch_size) {
            const uint4 p0 = tg_a[b * 128u + vec_idx * 2u + 0u];
            const uint4 p1 = tg_a[b * 128u + vec_idx * 2u + 1u];
            const float dot_val = dot(float4(as_type<bfloat4>(p0.xy)), hw0) +
                                  dot(float4(as_type<bfloat4>(p0.zw)), hw1) +
                                  dot(float4(as_type<bfloat4>(p1.xy)), hw2) + dot(float4(as_type<bfloat4>(p1.zw)), hw3);
            d[b] += sc * dot_val;
          }
        }
      }
    }
    METAL_PRAGMA_UNROLL
    for (uint b = 0u; b < MAX_BATCH; ++b) {
      d[b] += simd_shuffle_xor(d[b], 8u);
      d[b] += simd_shuffle_xor(d[b], 4u);
      d[b] += simd_shuffle_xor(d[b], 2u);
      d[b] += simd_shuffle_xor(d[b], 1u);
      if (k_lane == 0u && channel < model_dim && s < stream_count && (MAX_BATCH == 1u || b < batch_size)) {
        const float norm_val = float(normalized[(size_t(b) * stream_count + s) * model_dim + channel]);
        local_mix_sum[b] += sigmoid_gate(norm_val, d[b]);
      }
    }
  }

  if (channel < model_dim) {
    METAL_PRAGMA_UNROLL
    for (uint b = 0u; b < MAX_BATCH; ++b) {
      if (MAX_BATCH == 1u || b < batch_size) {
        const float total_mix = local_mix_sum[b] + simd_shuffle_xor(local_mix_sum[b], 16u);
        if (simd_lane == 0u) {
          output[size_t(b) * model_dim + channel] = static_cast<bfloat>(total_mix / float(stream_count));
        }
      }
    }
  }
}

// Fused B<=8 Shared Expert Up + Gate + SiLU + SharedGateLogit (`MXFP8`).
template <uint MAX_BATCH>
VARIANTS(MAX_BATCH, 1, 4, 8)
KERNEL(MoeSharedUpGateActMxfp8)(
    const device bfloat* input,
    const device uint8_t* up_codes,
    const device uint8_t* up_scales,
    const device uint8_t* gate_codes,
    const device uint8_t* gate_scales,
    const device bfloat* shared_gate_w OPTIONAL(has_shared_gate),
    device bfloat* out_hidden,
    device float* out_gate_scale OPTIONAL(has_shared_gate),
    const constant uint& model_dim,
    const constant uint& hidden_dim,
    const constant uint& batch_size,
    const bool has_shared_gate SPECIALIZE,
    threadgroup float tg_sums[MAX_BATCH * 8],
    const uint group_idx GROUPS(hidden_dim.div_ceil(8) + if has_shared_gate { 1 } else { 0 }),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(8)
) {
  const uint hidden_groups = (hidden_dim + 7u) / 8u;
  if (has_shared_gate && group_idx == hidden_groups) {
    const uint tid = simd_group * 32u + simd_lane;
    const uint pkts = model_dim / 8u;
    const device uint4* g_pkts = reinterpret_cast<const device uint4*>(shared_gate_w);
    float acc[MAX_BATCH];
    METAL_PRAGMA_UNROLL
    for (uint b = 0u; b < MAX_BATCH; ++b) {
      acc[b] = 0.0f;
    }
    for (uint p = tid; p < pkts; p += 256u) {
      const uint4 gp = g_pkts[p];
      const float4 g0 = float4(as_type<bfloat4>(gp.xy));
      const float4 g1 = float4(as_type<bfloat4>(gp.zw));
      METAL_PRAGMA_UNROLL
      for (uint b = 0u; b < MAX_BATCH; ++b) {
        if (MAX_BATCH == 1u || b < batch_size) {
          const device uint4* x_pkts = reinterpret_cast<const device uint4*>(input + size_t(b) * model_dim);
          const uint4 xp = x_pkts[p];
          acc[b] += dot(float4(as_type<bfloat4>(xp.xy)), g0) + dot(float4(as_type<bfloat4>(xp.zw)), g1);
        }
      }
    }
    METAL_PRAGMA_UNROLL
    for (uint b = 0u; b < MAX_BATCH; ++b) {
      if (MAX_BATCH == 1u || b < batch_size) {
        const float sg = simd_sum(acc[b]);
        if (simd_lane == 0u) {
          tg_sums[b * 8u + simd_group] = sg;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0u) {
      METAL_PRAGMA_UNROLL
      for (uint b = 0u; b < MAX_BATCH; ++b) {
        if (MAX_BATCH == 1u || b < batch_size) {
          const float total = simd_sum(simd_lane < 8u ? tg_sums[b * 8u + simd_lane] : 0.0f);
          if (simd_lane == 0u) {
            out_gate_scale[b] = sigmoid(total);
          }
        }
      }
    }
    return;
  }

  const uint row = group_idx * 8u + simd_group;
  if (row >= hidden_dim) {
    return;
  }
  const uint k_vecs = model_dim / 16u;
  const uint scale_stride = model_dim / 32u;
  const device uint4* u_codes_row = reinterpret_cast<const device uint4*>(up_codes + size_t(row) * model_dim);
  const device uint4* g_codes_row = reinterpret_cast<const device uint4*>(gate_codes + size_t(row) * model_dim);
  const device uint8_t* u_scales_row = up_scales + size_t(row) * scale_stride;
  const device uint8_t* g_scales_row = gate_scales + size_t(row) * scale_stride;

  float up_acc[MAX_BATCH];
  float gate_acc[MAX_BATCH];
  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    up_acc[b] = 0.0f;
    gate_acc[b] = 0.0f;
  }
  for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += 32u) {
    const uint4 wu = u_codes_row[vec_idx];
    const uint4 wg = g_codes_row[vec_idx];
    const float su = e8m0_to_float(u_scales_row[vec_idx >> 1]);
    const float sg = e8m0_to_float(g_scales_row[vec_idx >> 1]);
    half4 hwu[4];
    half4 hwg[4];
    unpack_fp8_x16(wu, hwu);
    unpack_fp8_x16(wg, hwg);
    const float4 hwu0 = float4(hwu[0]), hwu1 = float4(hwu[1]), hwu2 = float4(hwu[2]), hwu3 = float4(hwu[3]);
    const float4 hwg0 = float4(hwg[0]), hwg1 = float4(hwg[1]), hwg2 = float4(hwg[2]), hwg3 = float4(hwg[3]);
    METAL_PRAGMA_UNROLL
    for (uint b = 0u; b < MAX_BATCH; ++b) {
      if (MAX_BATCH == 1u || b < batch_size) {
        float4 a0[4];
        load_a_x16_aligned(input + size_t(b) * model_dim + vec_idx * 16u, a0);
        const float du = dot(a0[0], hwu0) + dot(a0[1], hwu1) + dot(a0[2], hwu2) + dot(a0[3], hwu3);
        const float dg = dot(a0[0], hwg0) + dot(a0[1], hwg1) + dot(a0[2], hwg2) + dot(a0[3], hwg3);
        up_acc[b] += su * du;
        gate_acc[b] += sg * dg;
      }
    }
  }

  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    if (MAX_BATCH == 1u || b < batch_size) {
      const float up_val = simd_sum(up_acc[b]);
      const float gate_val = simd_sum(gate_acc[b]);
      if (simd_lane == 0u) {
        out_hidden[size_t(b) * hidden_dim + row] = static_cast<bfloat>(up_val * (gate_val * sigmoid(gate_val)));
      }
    }
  }
}

// Fused B<=8 Shared Expert Down + GateScale + In-Place Residual Add (`MXFP8`).
template <uint MAX_BATCH>
VARIANTS(MAX_BATCH, 1, 4, 8)
KERNEL(MoeSharedDownAddMxfp8)(
    const device bfloat* hidden,
    const device uint8_t* down_codes,
    const device uint8_t* down_scales,
    const device float* gate_scale OPTIONAL(has_shared_gate),
    device bfloat* routed_out,
    const constant uint& model_dim,
    const constant uint& hidden_dim,
    const constant uint& batch_size,
    const bool has_shared_gate SPECIALIZE,
    threadgroup float tg_h[MAX_BATCH == 1 ? 2048 : 1],
    const uint group_idx GROUPS(model_dim.div_ceil(8)),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(8)
) {
  if constexpr (MAX_BATCH == 1u) {
    const uint tid = simd_group * 32u + simd_lane;
    const uint hidden_vecs = hidden_dim / 8u;
    const device uint4* h_pkts = reinterpret_cast<const device uint4*>(hidden);
    for (uint v = tid; v < hidden_vecs; v += 256u) {
      const uint4 pkt = h_pkts[v];
      threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(tg_h + v * 8u);
      dst[0] = float4(as_type<bfloat4>(pkt.xy));
      dst[1] = float4(as_type<bfloat4>(pkt.zw));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint row = group_idx * 8u + simd_group;
  if (row >= model_dim) {
    return;
  }

  const uint k_vecs = hidden_dim / 16u;
  const uint scale_stride = hidden_dim / 32u;
  const device uint4* codes_row = reinterpret_cast<const device uint4*>(down_codes + size_t(row) * hidden_dim);
  const device uint8_t* scales_row = down_scales + size_t(row) * scale_stride;
  float acc[MAX_BATCH];
  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    acc[b] = 0.0f;
  }
  for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += 32u) {
    const uint4 w = codes_row[vec_idx];
    const float sc = e8m0_to_float(scales_row[vec_idx >> 1]);
    half4 hw[4];
    unpack_fp8_x16(w, hw);
    const float4 hw0 = float4(hw[0]), hw1 = float4(hw[1]), hw2 = float4(hw[2]), hw3 = float4(hw[3]);
    if constexpr (MAX_BATCH == 1u) {
      const threadgroup float4* tg_h4 = reinterpret_cast<const threadgroup float4*>(tg_h + vec_idx * 16u);
      const float d = dot(tg_h4[0], hw0) + dot(tg_h4[1], hw1) + dot(tg_h4[2], hw2) + dot(tg_h4[3], hw3);
      acc[0] += sc * d;
    } else {
      METAL_PRAGMA_UNROLL
      for (uint b = 0u; b < MAX_BATCH; ++b) {
        if (b < batch_size) {
          float4 a0[4];
          load_a_x16_aligned(hidden + size_t(b) * hidden_dim + vec_idx * 16u, a0);
          const float d = dot(a0[0], hw0) + dot(a0[1], hw1) + dot(a0[2], hw2) + dot(a0[3], hw3);
          acc[b] += sc * d;
        }
      }
    }
  }

  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    if (MAX_BATCH == 1u || b < batch_size) {
      const float sum = simd_sum(acc[b]);
      if (simd_lane == 0u) {
        const float g = has_shared_gate ? gate_scale[b] : 1.0f;
        const size_t idx = size_t(b) * model_dim + row;
        routed_out[idx] = static_cast<bfloat>(float(routed_out[idx]) + g * sum);
      }
    }
  }
}

// Fused B<=8 DeltaNet OutputStack `[MXFP8 part0, MXFP8 part1, BF16 part2, BF16 part3]` -> 1 dispatch instead of 4.
template <uint MAX_BATCH>
VARIANTS(MAX_BATCH, 1, 4, 8)
KERNEL(Stack2Mxfp82Bf16)(
    const device bfloat* a,
    const device uint8_t* codes0,
    const device uint8_t* scales0,
    const device uint8_t* codes1,
    const device uint8_t* scales1,
    const device bfloat* weights2,
    const device bfloat* weights3,
    device bfloat* output,
    const constant uint& in_vec_size,
    const constant uint& end0,
    const constant uint& end1,
    const constant uint& end2,
    const constant uint& end3,
    const constant uint& batch_size,
    const uint group_idx GROUPS(end3.div_ceil(8)),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(8)
) {
  const uint row = group_idx * 8u + simd_group;
  if (row >= end3) {
    return;
  }
  const uint k_vecs = in_vec_size / 16u;
  const uint scale_stride = in_vec_size / 32u;
  float acc[MAX_BATCH];
  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    acc[b] = 0.0f;
  }

  if (row < end1) {
    const bool is_p0 = row < end0;
    const uint local_row = is_p0 ? row : (row - end0);
    const device uint4* codes_row =
        reinterpret_cast<const device uint4*>((is_p0 ? codes0 : codes1) + size_t(local_row) * in_vec_size);
    const device uint8_t* scales_row = (is_p0 ? scales0 : scales1) + size_t(local_row) * scale_stride;
    for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += 32u) {
      const uint4 w = codes_row[vec_idx];
      const float s = e8m0_to_float(scales_row[vec_idx >> 1]);
      half4 hw[4];
      unpack_fp8_x16(w, hw);
      const float4 hw0 = float4(hw[0]), hw1 = float4(hw[1]), hw2 = float4(hw[2]), hw3 = float4(hw[3]);
      METAL_PRAGMA_UNROLL
      for (uint b = 0u; b < MAX_BATCH; ++b) {
        if (MAX_BATCH == 1u || b < batch_size) {
          float4 a0[4];
          load_a_x16_aligned(a + size_t(b) * in_vec_size + vec_idx * 16u, a0);
          const float d = dot(a0[0], hw0) + dot(a0[1], hw1) + dot(a0[2], hw2) + dot(a0[3], hw3);
          acc[b] += s * d;
        }
      }
    }
  } else {
    const bool is_p2 = row < end2;
    const uint local_row = is_p2 ? (row - end1) : (row - end2);
    const device bfloat* w_row = (is_p2 ? weights2 : weights3) + size_t(local_row) * in_vec_size;
    for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += 32u) {
      float4 w0[4];
      load_a_x16_aligned(w_row + vec_idx * 16u, w0);
      METAL_PRAGMA_UNROLL
      for (uint b = 0u; b < MAX_BATCH; ++b) {
        if (MAX_BATCH == 1u || b < batch_size) {
          float4 a0[4];
          load_a_x16_aligned(a + size_t(b) * in_vec_size + vec_idx * 16u, a0);
          METAL_PRAGMA_UNROLL
          for (uint j = 0u; j < 4u; ++j) {
            acc[b] += dot(a0[j], w0[j]);
          }
        }
      }
    }
  }

  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    if (MAX_BATCH == 1u || b < batch_size) {
      const float sum = simd_sum(acc[b]);
      if (simd_lane == 0u) {
        output[size_t(b) * end3 + row] = static_cast<bfloat>(sum);
      }
    }
  }
}

// Fused B<=8 QSA OutputStack `[BF16 part0..part4]` -> 1 dispatch instead of 5.
template <uint MAX_BATCH>
VARIANTS(MAX_BATCH, 1, 4, 8)
KERNEL(Stack5Bf16)(
    const device bfloat* a,
    const device bfloat* w0,
    const device bfloat* w1,
    const device bfloat* w2,
    const device bfloat* w3,
    const device bfloat* w4,
    device bfloat* output,
    const constant uint& in_vec_size,
    const constant uint& end0,
    const constant uint& end1,
    const constant uint& end2,
    const constant uint& end3,
    const constant uint& end4,
    const constant uint& batch_size,
    const uint group_idx GROUPS(end4.div_ceil(8)),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(8)
) {
  const uint row = group_idx * 8u + simd_group;
  if (row >= end4) {
    return;
  }
  const device bfloat* w_base;
  uint local_row;
  if (row < end0) {
    w_base = w0;
    local_row = row;
  } else if (row < end1) {
    w_base = w1;
    local_row = row - end0;
  } else if (row < end2) {
    w_base = w2;
    local_row = row - end1;
  } else if (row < end3) {
    w_base = w3;
    local_row = row - end2;
  } else {
    w_base = w4;
    local_row = row - end3;
  }
  const device bfloat* w_row = w_base + size_t(local_row) * in_vec_size;
  const uint k_vecs = in_vec_size / 16u;
  float acc[MAX_BATCH];
  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    acc[b] = 0.0f;
  }
  for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += 32u) {
    float4 wv[4];
    load_a_x16_aligned(w_row + vec_idx * 16u, wv);
    METAL_PRAGMA_UNROLL
    for (uint b = 0u; b < MAX_BATCH; ++b) {
      if (MAX_BATCH == 1u || b < batch_size) {
        float4 a0[4];
        load_a_x16_aligned(a + size_t(b) * in_vec_size + vec_idx * 16u, a0);
        METAL_PRAGMA_UNROLL
        for (uint j = 0u; j < 4u; ++j) {
          acc[b] += dot(a0[j], wv[j]);
        }
      }
    }
  }
  METAL_PRAGMA_UNROLL
  for (uint b = 0u; b < MAX_BATCH; ++b) {
    if (MAX_BATCH == 1u || b < batch_size) {
      const float sum = simd_sum(acc[b]);
      if (simd_lane == 0u) {
        output[size_t(b) * end4 + row] = static_cast<bfloat>(sum);
      }
    }
  }
}
