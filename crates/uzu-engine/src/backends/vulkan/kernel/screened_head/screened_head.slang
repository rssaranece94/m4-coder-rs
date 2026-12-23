import definitions;
import common.workgroup_reduction;

static const uint SCREENED_HEAD_THREADS = 1024;

float screened_head_round_bf16(float value) {
  var bits = asuint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return value;
  }
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return asfloat(bits & 0xffff0000u);
}

// Exact screened LM head, step 2: per batch row, nx = |x| * (1 + 2^-10) and L = max_r (screen - bound * nx).
[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]] func ScreenedHeadRowBound<T : IStorageFloat>(
  Ptr<T, Access.Read> x,
  Ptr<float, Access.Read> screen,
  Ptr<float, Access.Read> bound,
  Ptr<float, Access.ReadWrite> x_norm,
  Ptr<float, Access.ReadWrite> lower_bound,
  uint vocab_size,
  uint hidden_size,
  uint batch_size,
  [[Groups("batch_size")]] uint batch_idx,
  [[Threads("1024")]] uint thread_idx,
) {
  var sum = 0.0;
  for (uint k = thread_idx; k < hidden_size; k += SCREENED_HEAD_THREADS) {
    let value = x[batch_idx * hidden_size + k].toFloat();
    sum = fma(value, value, sum);
  }
  sum = workgroup_reduce<Sum<float>, SCREENED_HEAD_THREADS>(sum);
  let nx = sqrt(sum) * (1.0 + 1.0 / 1024.0);
  var best = NEGATIVE_INFINITY;
  for (uint r = thread_idx; r < vocab_size; r += SCREENED_HEAD_THREADS) {
    best = max(best, screen[batch_idx * vocab_size + r] - bound[r] * nx);
  }
  best = workgroup_reduce<Max<float>, SCREENED_HEAD_THREADS>(best);
  if (thread_idx == 0) {
    x_norm[batch_idx] = nx;
    lower_bound[batch_idx] = best;
  }
}

// Step 3: row r survives iff it survives for ANY batch row: bf16_rne(screen + bound * nx) >= bf16_rne(L). One list
// shared by all batch rows.
[[Kernel]] [[Public]] func ScreenedHeadMark(
  Ptr<float, Access.Read> screen,
  Ptr<float, Access.Read> bound,
  Ptr<float, Access.Read> x_norm,
  Ptr<float, Access.Read> lower_bound,
  Ptr<uint, Access.ReadWrite> survivors,
  uint vocab_size,
  uint index_base,
  uint batch_size,
  [[Axis("vocab_size", "256")]] uint r,
) {
  var survive = false;
  for (uint b = 0; b < batch_size; ++b) {
    let hi = screen[b * vocab_size + r] + bound[r] * x_norm[b];
    survive = survive || (screened_head_round_bf16(hi) >= screened_head_round_bf16(lower_bound[b]));
  }
  survivors[r] = survive ? (r + index_base) : 0xffffffffu;
}

// Step 5: pruned rows (sentinel in the shared list) become -inf.
[[Variants("T", "float, bf16")]]
[[Kernel]] [[Public]] func ScreenedHeadFill<T : IStorageFloat>(
  Ptr<T, Access.ReadWrite> logits,
  Ptr<uint, Access.Read> survivors,
  uint vocab_size,
  uint length,
  [[Axis("length", "256")]] uint position,
) {
  if (survivors[position % vocab_size] == 0xffffffffu) {
    logits[position] = T.fromFloat(NEGATIVE_INFINITY);
  }
}
