#include <metal_stdlib>
#include "../common/threadgroup_reduce.h"
#include "../common/thread_context.h"
#include "../common/defines.h"
#include "../common/dsl.h"

#define SCREENED_HEAD_THREADS 1024
#define SCREENED_HEAD_SIMDS (SCREENED_HEAD_THREADS / METAL_SIMD_SIZE)

// Exact screened LM head, step 2. One threadgroup per batch row `b`:
//   nx[b] = sqrt(sum_k x[b,k]^2) * (1 + 2^-10)          (f32)
//   L[b]  = max_r (screen[b,r] - c[r] * nx[b])           (f32)
template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(ScreenedHeadRowBound)(
    const device T* x,
    const device float* screen,
    const device float* bound,
    device float* x_norm,
    device float* lower_bound,
    constant uint& vocab_size,
    constant uint& hidden_size,
    constant uint& batch_size,
    threadgroup float shared[SCREENED_HEAD_SIMDS],
    const ThreadContext thread_context,
    const uint batch_idx GROUPS(batch_size),
    const uint thread_idx THREADS(SCREENED_HEAD_THREADS)
) {
  const device T* x_row = x + size_t(batch_idx) * hidden_size;
  float sum = 0.0f;
  for (uint k = thread_idx; k < hidden_size; k += SCREENED_HEAD_THREADS) {
    const float v = static_cast<float>(x_row[k]);
    sum = fma(v, v, sum);
  }
  sum = threadgroup_cooperative_reduce<SimdReduceSum<float>, SCREENED_HEAD_THREADS>(sum, shared, thread_context);
  const float nx = sqrt(sum) * (1.0f + 1.0f / 1024.0f);

  const device float* screen_row = screen + size_t(batch_idx) * vocab_size;
  float best = -INFINITY;
  for (uint r = thread_idx; r < vocab_size; r += SCREENED_HEAD_THREADS) {
    best = max(best, screen_row[r] - bound[r] * nx);
  }
  best = threadgroup_cooperative_reduce<SimdReduceMax<float>, SCREENED_HEAD_THREADS>(best, shared, thread_context);
  if (thread_idx == 0) {
    x_norm[batch_idx] = nx;
    lower_bound[batch_idx] = best;
  }
}

static inline float screened_head_round_bf16(float v) {
  return static_cast<float>(static_cast<bfloat>(v));
}

// Step 3: row r survives iff it survives for ANY batch row b, i.e. bf16_rne(screen[b,r] + c[r] * nx[b]) >=
// bf16_rne(L[b]). `survivors[r]` (one list shared by all batch rows) becomes `r + index_base` for survivors and
// 0xFFFFFFFF otherwise.
PUBLIC KERNEL(ScreenedHeadMark)(
    const device float* screen,
    const device float* bound,
    const device float* x_norm,
    const device float* lower_bound,
    device uint* survivors,
    constant uint& vocab_size,
    constant uint& index_base,
    constant uint& batch_size,
    const uint r AXIS(vocab_size, 256)
) {
  bool survive = false;
  for (uint b = 0; b < batch_size; ++b) {
    const float hi = screen[size_t(b) * vocab_size + r] + bound[r] * x_norm[b];
    survive = survive || screened_head_round_bf16(hi) >= screened_head_round_bf16(lower_bound[b]);
  }
  survivors[r] = survive ? (r + index_base) : 0xFFFFFFFFu;
}

// Step 5: pruned rows (sentinel in the shared list) become -inf, survivors keep their exact logit.
template <typename T>
VARIANTS(T, float, bfloat)
PUBLIC KERNEL(ScreenedHeadFill)(
    device T* logits,
    const device uint* survivors,
    constant uint& vocab_size,
    constant uint& length,
    const uint position AXIS(length, 256)
) {
  if (survivors[position % vocab_size] == 0xFFFFFFFFu) {
    logits[position] = static_cast<T>(-INFINITY);
  }
}
