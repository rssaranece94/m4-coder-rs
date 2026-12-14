#include <metal_stdlib>
#include "../activation/activations.h"
#include "../common/dsl.h"
#include "../common/thread_context.h"
#include "../hadamard_transform/hadamard_transform.h"

using namespace metal;

// In-place RMSNorm + output gate for DeltaNet prefill output.
// One simdgroup per (token, head), four channels per lane.
//
// in_out[i] = in_out[i] * inv_rms * norm_weight[i] * act(z[i])

#define HEAD_V_DIM 128
#define HEADS_PER_GROUP 4

template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(DeltaNetNormGate)(
    device const float* raw_in OPTIONAL(has_raw_in),
    device T* in_out,
    device const T* in_proj,
    device const float* norm_weight,
    constant const uint& num_v_heads,
    constant const uint& head_v_dim,
    constant const uint& value_dim,
    constant const uint& conv_dim,
    constant const uint& total_proj_dim,
    constant const float& norm_epsilon,
    constant const float& activation_alpha,
    constant const uint& suffix_len,
    const ActivationType act_type SPECIALIZE,
    const bool has_raw_in SPECIALIZE,
    const ThreadContext thread_context,
    const uint token_idx GROUPS(suffix_len),
    const uint head_group GROUPS(num_v_heads.div_ceil(HEADS_PER_GROUP)),
    const uint tid THREADS(HEADS_PER_GROUP * METAL_SIMD_SIZE)
) {
  static_assert(HEAD_V_DIM == METAL_SIMD_SIZE * hadamard::VECTOR_SIZE, "a simdgroup owns one head");
  const uint hv_idx = head_group * HEADS_PER_GROUP + thread_context.simdgroup_index;
  if (hv_idx >= num_v_heads) {
    return;
  }
  const uint channel = thread_context.simd_lane_id * hadamard::VECTOR_SIZE;
  const uint column = hv_idx * HEAD_V_DIM + channel;
  const uint out_offset = token_idx * value_dim + column;

  device T* out = in_out + out_offset;
  const float4 values = has_raw_in ? load_vec4(raw_in + out_offset) : float4(load_vec4(out));
  const float inv_rms = rsqrt(simd_sum(dot(values, values)) / float(head_v_dim) + norm_epsilon);
  const float4 weights = load_vec4(norm_weight + channel);
  const float4 gates = float4(load_vec4(in_proj + token_idx * total_proj_dim + conv_dim + column));
  float4 result;
  for (uint i = 0; i < hadamard::VECTOR_SIZE; ++i) {
    result[i] = values[i] * inv_rms * weights[i] * activate(gates[i], act_type, activation_alpha);
  }
  store_vec4(out, result);
}
