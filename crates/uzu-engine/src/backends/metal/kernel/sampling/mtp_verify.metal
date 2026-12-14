#include <metal_stdlib>
#include "../common/defines.h"
#include "../common/dsl.h"
#include "../common/logit.h"
#include "../common/thread_context.h"

using namespace metal;

#define MTP_VERIFY_THREADS 256
#define MTP_VERIFY_SIMDS (MTP_VERIFY_THREADS / METAL_SIMD_SIZE)

// Reduces a single `[vocab_size]` logit row to its greedy argmax token ID (lowest index breaks ties).
template <typename T>
METAL_FUNC uint reduce_row_argmax(
    const device T* row_logits,
    uint vocab_size,
    threadgroup float* tg_vals,
    threadgroup uint* tg_idxs,
    uint lane,
    uint sg,
    uint tid
) {
  Logit best = Logit::LOWEST;
  for (uint idx = tid; idx < vocab_size; idx += MTP_VERIFY_THREADS) {
    Logit cand = Logit::load(row_logits, idx);
    if (cand > best) {
      best = cand;
    }
  }

  Logit sg_best = SimdReduceMaxLogit::simd_reduce(best);
  if (lane == 0u) {
    tg_vals[sg] = sg_best.value;
    tg_idxs[sg] = sg_best.index;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    Logit final_best = Logit::LOWEST;
    if (lane < MTP_VERIFY_SIMDS) {
      final_best = Logit{.value = tg_vals[lane], .index = tg_idxs[lane]};
    }
    Logit reduced = SimdReduceMaxLogit::simd_reduce(final_best);
    if (lane == 0u) {
      tg_idxs[0] = reduced.index;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tg_idxs[0];
}

// Samples a greedy draft token directly on GPU (`out_tokens[out_index] = argmax(logits)`).
template <typename T>
VARIANTS(T, float, bfloat)
KERNEL(MtpArgmaxToken)(
    const device T* logits,
    device uint* out_tokens,
    const constant uint& vocab_size,
    const constant uint& out_index,
    threadgroup float* tg_vals THREADGROUP(MTP_VERIFY_SIMDS),
    threadgroup uint* tg_idxs THREADGROUP(MTP_VERIFY_SIMDS),
    const ThreadContext thread_context,
    uint tg GROUPS(1),
    uint tid THREADS(MTP_VERIFY_THREADS)
) {
  const uint tok = reduce_row_argmax(
      logits,
      vocab_size,
      tg_vals,
      tg_idxs,
      thread_context.simd_lane_id,
      thread_context.simdgroup_index,
      tid
  );
  if (tid == 0u) {
    out_tokens[out_index] = tok;
  }
}

// Single-dispatch zero-CPU-roundtrip MTP greedy verifier:
// Evaluates `verify_logits[0..=draft_count]` against `draft_tokens[0..draft_count]`,
// emits `out_accepted_tokens[0..accepted_count]`, `out_accepted_indices[0..accepted_count] = 0..accepted_count`,
// and writes `out_meta[0] = accepted_count (1..=draft_count+1)` + `out_meta[1] = next_root_token`
// for downstream `StateAdvanceIndirect`.
template <typename T>
VARIANTS(T, float, bfloat)
KERNEL(MtpVerifyGreedyAccept)(
    const device T* verify_logits,
    const device uint* draft_tokens,
    device uint* out_accepted_tokens,
    device uint* out_accepted_indices,
    device uint* out_accepted_count,
    device uint* out_next_root_token,
    const constant uint& vocab_size,
    const constant uint& draft_count,
    threadgroup float* tg_vals THREADGROUP(MTP_VERIFY_SIMDS),
    threadgroup uint* tg_idxs THREADGROUP(MTP_VERIFY_SIMDS),
    threadgroup uint* tg_done THREADGROUP(1),
    const ThreadContext thread_context,
    uint tg GROUPS(1),
    uint tid THREADS(MTP_VERIFY_THREADS)
) {
  if (tid == 0u) {
    tg_done[0] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = 0u; r <= draft_count; ++r) {
    const uint verified_tok = reduce_row_argmax(
        verify_logits + size_t(r) * vocab_size,
        vocab_size,
        tg_vals,
        tg_idxs,
        thread_context.simd_lane_id,
        thread_context.simdgroup_index,
        tid
    );

    if (tid == 0u) {
      out_accepted_tokens[r] = verified_tok;
      out_accepted_indices[r] = r;
      if (r == draft_count || verified_tok != draft_tokens[r]) {
        out_accepted_count[0] = r + 1u;
        out_next_root_token[0] = verified_tok;
        tg_done[0] = 1u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_done[0] != 0u) {
      break;
    }
  }
}
