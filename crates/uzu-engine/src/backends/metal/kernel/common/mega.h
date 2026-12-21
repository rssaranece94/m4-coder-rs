#pragma once

#include <metal_stdlib>

using namespace metal;

// SIMD-group yielding is available starting with Apple11.
constant constexpr int MTL_GPU_FAMILY_APPLE11 = 1011;

// Metal 4.1 adds acquire/release atomics with a mem_flags scope and yield_simdgroup. The default build uses
// -std=metal4.1 and takes the first branch of every #if below, which is the original code. A build with
// UZU_METAL_STD=metal4.0 (to run on macOS 26) gets the classic fence mapping instead: a relaxed atomic plus a
// seq_cst device fence before (release) and/or after (acquire) it, and always the non-yielding wait paths.
// Stronger ordering than the 4.1 code, so correct but slower; that build is for testing, not for production.
// The MoE mega/staged kernels have not been executed in a 4.0 build (only compiled); treat them as unverified there.
#if __METAL_VERSION__ >= 410
#define UZU_MEGA_SCOPED_ATOMICS 1
#else
#define UZU_MEGA_SCOPED_ATOMICS 0
#endif

METAL_FUNC void mega_device_acquire_fence() {
#if UZU_MEGA_SCOPED_ATOMICS
  atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
#else
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
}

METAL_FUNC uint mega_fetch_add_release(device atomic_uint* object, uint value) {
#if UZU_MEGA_SCOPED_ATOMICS
  return atomic_fetch_add_explicit(object, value, memory_order_release, mem_flags::mem_device);
#else
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return atomic_fetch_add_explicit(object, value, memory_order_relaxed);
#endif
}

METAL_FUNC uint mega_fetch_add_acq_rel(device atomic_uint* object, uint value) {
#if UZU_MEGA_SCOPED_ATOMICS
  return atomic_fetch_add_explicit(object, value, memory_order_acq_rel, mem_flags::mem_device);
#else
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  uint previous = atomic_fetch_add_explicit(object, value, memory_order_relaxed);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return previous;
#endif
}

METAL_FUNC void mega_store_release(device atomic_uint* object, uint value) {
#if UZU_MEGA_SCOPED_ATOMICS
  atomic_store_explicit(object, value, memory_order_release, mem_flags::mem_device);
#else
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  atomic_store_explicit(object, value, memory_order_relaxed);
#endif
}

METAL_FUNC bool mega_use_native_waits() {
#if UZU_MEGA_SCOPED_ATOMICS
  return __metal_supports_family(MTL_GPU_FAMILY_APPLE11);
#else
  return false;
#endif
}

// Grid waits require all producer threadgroups to make progress while consumers are resident.
// Publish after the producing lanes have made their writes visible to the publishing lane.
METAL_FUNC void grid_publish(device atomic_uint* arrived) {
  mega_fetch_add_release(arrived, 1u);
}

// Poll from one lane. Callers consuming the published data supply the acquire fence.
METAL_FUNC void wait_for_count_relaxed(device atomic_uint* count, uint expected) {
  while (atomic_fetch_add_explicit(count, 0u, memory_order_relaxed) < expected) {
  }
}

#if UZU_MEGA_SCOPED_ATOMICS
METAL_FUNC void wait_for_count_native(device atomic_uint* count, uint producers, uint lane) {
  while (simd_broadcast_first(atomic_fetch_add_explicit(count, 0u, memory_order_relaxed)) < producers)
    yield_simdgroup(1);
  if (lane == 0)
    atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
}
#endif

METAL_FUNC void wait_for_count_emulated(device atomic_uint* count, uint producers, uint lane) {
  if (lane == 0) {
    wait_for_count_relaxed(count, producers);
    mega_device_acquire_fence();
  }
}

METAL_FUNC void wait_for_count(device atomic_uint* count, uint producers, uint lane) {
#if UZU_MEGA_SCOPED_ATOMICS
  if (mega_use_native_waits()) {
    wait_for_count_native(count, producers, lane);
    return;
  }
#endif
  wait_for_count_emulated(count, producers, lane);
}

METAL_FUNC void grid_wait(device atomic_uint* count, uint producers, uint sg, uint lane) {
  if (sg == 0)
    wait_for_count(count, producers, lane);
  threadgroup_barrier(mem_flags::mem_device);
}

METAL_FUNC void simd_wait(device atomic_uint* count, uint producers, uint lane) {
  wait_for_count(count, producers, lane);
  simdgroup_barrier(mem_flags::mem_device);
}

METAL_FUNC bool last_producer(device atomic_uint* count, uint producers, uint lane) {
  bool last = false;
  if (lane == 0) {
    last = mega_fetch_add_acq_rel(count, 1u) + 1 == producers;
  }
  if (!simd_broadcast_first(uint(last)))
    return false;
  simdgroup_barrier(mem_flags::mem_device);
  return true;
}

// Only the last arriving threadgroup resets the counter. Each counter serves one barrier per dispatch.
METAL_FUNC bool arrive_and_reset(device atomic_uint* arrivals, uint count) {
  bool last = mega_fetch_add_acq_rel(arrivals, 1u) + 1 == count;
  if (last)
    mega_store_release(arrivals, 0u);
  return last;
}

#if UZU_MEGA_SCOPED_ATOMICS
METAL_FUNC void grid_barrier_native(device atomic_uint* arrivals, uint count, uint lane) {
  bool last = lane == 0 && arrive_and_reset(arrivals, count);
  if (!simd_broadcast_first(uint(last))) {
    while (simd_broadcast_first(atomic_fetch_add_explicit(arrivals, 0u, memory_order_relaxed)) != 0u)
      yield_simdgroup(1);
    if (lane == 0)
      atomic_thread_fence(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
  }
}
#endif

METAL_FUNC void grid_barrier_emulated(device atomic_uint* arrivals, uint count, uint lane) {
  if (lane == 0 && !arrive_and_reset(arrivals, count)) {
    while (atomic_fetch_add_explicit(arrivals, 0u, memory_order_relaxed) != 0u) {
    }
    mega_device_acquire_fence();
  }
}

METAL_FUNC void grid_barrier(device atomic_uint* arrivals, uint count, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_device);
  if (sg == 0) {
#if UZU_MEGA_SCOPED_ATOMICS
    if (mega_use_native_waits()) {
      grid_barrier_native(arrivals, count, lane);
    } else {
      grid_barrier_emulated(arrivals, count, lane);
    }
#else
    grid_barrier_emulated(arrivals, count, lane);
#endif
  }
  threadgroup_barrier(mem_flags::mem_device);
}

METAL_FUNC uint
steal_threadgroup_work(device atomic_uint* ctr, threadgroup uint* scratch, uint step, uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0)
    *scratch = atomic_fetch_add_explicit(ctr, step, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint next = *scratch;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return next;
}

METAL_FUNC uint steal_simd_work(device atomic_uint* queue, uint step, uint lane) {
  uint next = lane == 0 ? atomic_fetch_add_explicit(queue, step, memory_order_relaxed) : 0;
  return simd_broadcast_first(next);
}

// Each worker owns an initial range. Later ranges come from the shared counter, initially zero.
template <typename Claim, typename Visit>
METAL_FUNC void for_each_work(uint begin, uint end, uint workers, uint worker, uint step, Claim claim, Visit visit) {
  uint initial = workers * step;
  for (uint base = begin + worker * step; base < end;) {
    uint stop = min(base + step, end);
    for (uint i = base; i < stop; ++i)
      visit(i, i == base);
    if (end - begin <= initial)
      break;
    base = begin + initial + claim();
  }
}
