#include "../common/cache_control.h"
#include "../common/conversion.h"
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/integral_constant.h"
#include "../common/microfloat.h"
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

template <MicrofloatFormat FORMAT, typename AT, typename DT>
METAL_FUNC void accumulate_microfloat_rows_tile1(
    uint vec_idx,
    const device uint8_t* codes,
    const device uint8_t* scales,
    const thread uint (&weight_rows)[MICROFLOAT_GEMV_ROWS_PER_SG],
    uint row_bytes,
    uint scale_stride,
    const device AT* a_base,
    bool bypass_l1_l2,
    thread float (&acc)[MICROFLOAT_GEMV_ROWS_PER_SG]
) {
  // Keep BF16 GEMV dot products in FP32 (`half` overflows at 65504 on unscaled E4M3 weights x large BF16 activations).
  constexpr bool USE_HALF_DOT = false;
  (void)bypass_l1_l2;
  if constexpr (FORMAT == MicrofloatFormat::Nvfp4) {
    const uint k_elem0 = vec_idx * 32u;
    if constexpr (USE_HALF_DOT) {
      half4 a0[4];
      half4 a1[4];
      load_a_x16_half(a_base + k_elem0, a0);
      load_a_x16_half(a_base + k_elem0 + 16u, a1);

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
        const device uint4* codes_row = reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
        const device ushort* scales_row =
            reinterpret_cast<const device ushort*>(scales + size_t(weight_rows[r]) * scale_stride);
        const uint4 w = codes_row[vec_idx];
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
        acc[r] += float(s_h.x) * (float(d0.x + d0.y) + float(d0.z + d0.w))
                + float(s_h.y) * (float(d1.x + d1.y) + float(d1.z + d1.w));
      }
    } else {
      float4 a0[4];
      float4 a1[4];
      load_a_x16_aligned(a_base + k_elem0, a0);
      load_a_x16_aligned(a_base + k_elem0 + 16u, a1);

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
        const device uint4* codes_row = reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
        const device ushort* scales_row =
            reinterpret_cast<const device ushort*>(scales + size_t(weight_rows[r]) * scale_stride);
        const uint4 w = codes_row[vec_idx];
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
    for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
      const device uint4* codes_row = reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
      const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
      const uint4 w = codes_row[vec_idx];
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
    if constexpr (USE_HALF_DOT) {
      half4 a0[4];
      load_a_x16_half(a_base + k_elem0, a0);

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
        const device uint4* codes_row = reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
        const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
        const uint4 w = codes_row[vec_idx];
        const float s = e8m0_to_float(scales_row[vec_idx >> 1]);
        half4 hw[4];
        unpack_fp8_x16(w, hw);
        half4 dh = 0.0h;
        METAL_PRAGMA_UNROLL
        for (uint j = 0; j < 4u; ++j) {
          dh = fma(a0[j], hw[j], dh);
        }
        acc[r] += s * (float(dh.x + dh.y) + float(dh.z + dh.w));
      }
    } else {
      float4 a0[4];
      load_a_x16_aligned(a_base + k_elem0, a0);

      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
        const device uint4* codes_row = reinterpret_cast<const device uint4*>(codes + size_t(weight_rows[r]) * row_bytes);
        const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
        const uint4 w = codes_row[vec_idx];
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

template <typename AT, typename BT, typename DT, MicrofloatFormat FORMAT, uint INPUT_ROW_TILE>
VARIANTS(AT, bfloat, float)
VARIANTS(BT, bfloat, float)
VARIANTS(DT, bfloat, float)
CONSTRAINT(BT == AT || BT == DT)
VARIANTS(FORMAT, MicrofloatFormat::Nvfp4, MicrofloatFormat::Mxfp4, MicrofloatFormat::Mxfp8)
VARIANTS(INPUT_ROW_TILE, 1, 2, 3, 4)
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
    threadgroup float shared_results[INPUT_ROW_TILE * MICROFLOAT_GEMV_OUTPUT_ROWS],
    const uint output_tile_idx GROUPS(out_vec_size.div_ceil(MICROFLOAT_GEMV_OUTPUT_ROWS)),
    const uint input_tile_idx GROUPS(batch_size.div_ceil(INPUT_ROW_TILE)),
    const uint simd_lane THREADS(32),
    const uint simd_group THREADS(MICROFLOAT_GEMV_SIMDGROUPS)
) {
  const uint input_row_base = input_tile_idx * INPUT_ROW_TILE;

  constexpr uint GROUP_SIZE = (FORMAT == MicrofloatFormat::Nvfp4) ? 16u : 32u;
  constexpr uint VEC_ELEMS = (FORMAT == MicrofloatFormat::Mxfp8) ? 16u : 32u;
  const uint row_bytes = (FORMAT == MicrofloatFormat::Mxfp8) ? in_vec_size : (in_vec_size + 1u) / 2u;
  const uint scale_stride = (in_vec_size + GROUP_SIZE - 1u) / GROUP_SIZE;

  uint global_rows[MICROFLOAT_GEMV_ROWS_PER_SG];
  uint weight_rows[MICROFLOAT_GEMV_ROWS_PER_SG];
  bool row_in_range[MICROFLOAT_GEMV_ROWS_PER_SG];
  bool active_gather[MICROFLOAT_GEMV_ROWS_PER_SG];

  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
    const uint row_in_tg = simd_group * MICROFLOAT_GEMV_ROWS_PER_SG + r;
    const uint global_row = output_tile_idx * MICROFLOAT_GEMV_OUTPUT_ROWS + row_in_tg;
    const bool in_range = global_row < out_vec_size;
    uint weight_row = in_range ? global_row : 0u;
    bool gather_ok = true;
    if (gathered) {
      const uint safe_col = in_range ? global_row : (out_vec_size - 1u);
      const uint gather_idx = gather_indices[size_t(input_row_base) * out_vec_size + safe_col];
      const uint g_row = gather_idx - gather_first_row;
      gather_ok = g_row < gather_row_count;
      weight_row = (in_range && gather_ok) ? g_row : 0u;
    }
    global_rows[r] = global_row;
    weight_rows[r] = weight_row;
    row_in_range[r] = in_range;
    active_gather[r] = gather_ok;
  }

  float acc[MICROFLOAT_GEMV_ROWS_PER_SG][INPUT_ROW_TILE];
  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
      acc[r][i] = 0.0f;
    }
  }

  const bool aligned_fast = (in_vec_size % VEC_ELEMS == 0u) && ((ulong(codes) & 15ul) == 0ul) &&
                            ((ulong(a) & 15ul) == 0ul) &&
                            (FORMAT != MicrofloatFormat::Nvfp4 || ((ulong(scales) & 1ul) == 0ul));

  if (aligned_fast) {
    const uint k_vecs = in_vec_size / VEC_ELEMS;
    const bool bypass_l1_l2 = !gathered;
    if constexpr (INPUT_ROW_TILE == 1u) {
      float acc_t1[MICROFLOAT_GEMV_ROWS_PER_SG] = {0.0f};
      const device AT* a_row0 = a + size_t(input_row_base) * in_vec_size;
      for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += MICROFLOAT_GEMV_REDUCTION_LANES) {
        accumulate_microfloat_rows_tile1<FORMAT, AT, DT>(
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
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
        acc[r][0] = acc_t1[r];
      }
    } else {
      for (uint vec_idx = simd_lane; vec_idx < k_vecs; vec_idx += MICROFLOAT_GEMV_REDUCTION_LANES) {
        METAL_PRAGMA_UNROLL
        for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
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
              gathered,
              bypass_l1_l2,
              acc[r]
          );
        }
      }
    }
  } else {
    for (uint k_idx = simd_lane; k_idx < in_vec_size; k_idx += MICROFLOAT_GEMV_REDUCTION_LANES) {
      METAL_PRAGMA_UNROLL
      for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
        const device uint8_t* codes_row = codes + size_t(weight_rows[r]) * row_bytes;
        const device uint8_t* scales_row = scales + size_t(weight_rows[r]) * scale_stride;
        const float w_val = decode_microfloat_scalar<FORMAT>(codes_row, scales_row, k_idx);
        METAL_PRAGMA_UNROLL
        for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
          const uint input_row = input_row_base + i;
          if (gathered || INPUT_ROW_TILE == 1 || input_row < batch_size) {
            acc[r][i] = fma(float(a[size_t(input_row) * in_vec_size + k_idx]), w_val, acc[r][i]);
          }
        }
      }
    }
  }

  float final_acc[MICROFLOAT_GEMV_ROWS_PER_SG][INPUT_ROW_TILE];
  const float gs = (FORMAT == MicrofloatFormat::Nvfp4) ? global_scale[0] : 1.0f;
  METAL_PRAGMA_UNROLL
  for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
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
      for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
        if (row_in_range[r] && (!gathered || active_gather[r])) {
          const uint global_row = global_rows[r];
          METAL_PRAGMA_UNROLL
          for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
            const uint input_row = input_row_base + i;
            if (gathered || INPUT_ROW_TILE == 1 || input_row < batch_size) {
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

  if (simd_lane == 0u) {
    METAL_PRAGMA_UNROLL
    for (uint r = 0; r < MICROFLOAT_GEMV_ROWS_PER_SG; ++r) {
      const uint row_in_tg = simd_group * MICROFLOAT_GEMV_ROWS_PER_SG + r;
      const bool active_output = row_in_range[r] && (!gathered || active_gather[r]);
      METAL_PRAGMA_UNROLL
      for (uint i = 0; i < INPUT_ROW_TILE; ++i) {
        const uint input_row = input_row_base + i;
        float val = 0.0f;
        if (active_output && (gathered || INPUT_ROW_TILE == 1 || input_row < batch_size)) {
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
