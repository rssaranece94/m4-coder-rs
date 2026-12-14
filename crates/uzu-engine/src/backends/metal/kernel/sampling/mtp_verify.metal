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

// DFlash 2 CandidateSelector greedy walk:
// Scores adjacent candidate transitions `unary_logits[s, c] + dot(pre[prev]*h_proj[s], suc[cand])`
// sequentially from the verified `anchor_token[0]`, writing `out_sampled[0..chain_length]`.
KERNEL(DFlashCandidateSelect)(
    const device uint* candidate_ids,
    const device float* unary_logits,
    const device bfloat* h_proj,
    const device bfloat* pre_codebook,
    const device bfloat* suc_codebook,
    const device uint* anchor_token,
    device uint* out_sampled,
    const constant uint& chain_length,
    const constant uint& top_k,
    const constant uint& rank,
    threadgroup float* tg_h_pre THREADGROUP(512),
    threadgroup float* tg_scores THREADGROUP(32),
    threadgroup uint* tg_prev THREADGROUP(1),
    const ThreadContext thread_context,
    uint tg GROUPS(1),
    uint tid THREADS(MTP_VERIFY_THREADS)
) {
  if (tid == 0u) {
    tg_prev[0] = anchor_token[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lane = thread_context.simd_lane_id;
  const uint sg = thread_context.simdgroup_index;

  for (uint s = 0u; s < chain_length; ++s) {
    const uint prev_id = tg_prev[0];
    const device bfloat* pre_row = pre_codebook + size_t(prev_id) * rank;
    const device bfloat* h_row = h_proj + size_t(s) * rank;
    for (uint d = tid; d < rank; d += MTP_VERIFY_THREADS) {
      tg_h_pre[d] = float(bfloat(float(pre_row[d]) * float(h_row[d])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c_base = 0u; c_base < top_k; c_base += MTP_VERIFY_SIMDS) {
      const uint c = c_base + sg;
      if (c < top_k) {
        const uint cid = candidate_ids[size_t(s) * top_k + c];
        const device bfloat* suc_row = suc_codebook + size_t(cid) * rank;
        float dot_acc = 0.0f;
        for (uint d = lane; d < rank; d += METAL_SIMD_SIZE) {
          dot_acc = fma(tg_h_pre[d], float(suc_row[d]), dot_acc);
        }
        const float bilinear = simd_sum(dot_acc);
        if (lane == 0u) {
          tg_scores[c] = unary_logits[size_t(s) * top_k + c] + float(bfloat(bilinear));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      Logit best = Logit::LOWEST;
      if (lane < top_k) {
        best = Logit{.value = tg_scores[lane], .index = lane};
      }
      const Logit reduced = SimdReduceMaxLogit::simd_reduce(best);
      if (lane == 0u) {
        const uint best_tok = candidate_ids[size_t(s) * top_k + reduced.index];
        out_sampled[s] = best_tok;
        tg_prev[0] = best_tok;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
