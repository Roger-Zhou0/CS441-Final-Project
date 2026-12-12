// Parallel sum reduction over a strided array: out += sum_{i<n} in[i*stride]
// Compile-time knobs (preprocessor macros):
//   TG     threads per threadgroup            {32..1024}
//   EPT    elements accumulated per thread    {1..32}
//   STRAT  0 = threadgroup-memory tree, 1 = simd_sum + threadgroup combine,
//          2 = simd_sum + one atomic per simdgroup
//   ACCESS 0 = blocked (each thread reads EPT consecutive logical elements)
//          1 = interleaved (consecutive threads read consecutive elements)
#include <metal_stdlib>
using namespace metal;

struct Params { uint n; uint stride; };

kernel void k_main(device const float* in      [[buffer(0)]],
                   device atomic_float* out    [[buffer(1)]],
                   constant Params& p          [[buffer(2)]],
                   uint gid   [[threadgroup_position_in_grid]],
                   uint lid   [[thread_position_in_threadgroup]],
                   uint lane  [[thread_index_in_simdgroup]],
                   uint sgid  [[simdgroup_index_in_threadgroup]])
{
    float acc = 0.0f;
    const uint base = gid * (TG * EPT);
    for (uint e = 0; e < EPT; ++e) {
#if ACCESS == 0
        uint idx = base + lid * EPT + e;
#else
        uint idx = base + e * TG + lid;
#endif
        if (idx < p.n) acc += in[idx * p.stride];
    }
#if STRAT == 0
    threadgroup float sh[TG];
    sh[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG / 2; s > 0; s >>= 1) {
        if (lid < s) sh[lid] += sh[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) atomic_fetch_add_explicit(out, sh[0], memory_order_relaxed);
#elif STRAT == 1
    acc = simd_sum(acc);
    threadgroup float sh[32];
    if (lane == 0) sh[sgid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float v = (lane < TG / 32) ? sh[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) atomic_fetch_add_explicit(out, v, memory_order_relaxed);
    }
#else
    acc = simd_sum(acc);
    if (lane == 0) atomic_fetch_add_explicit(out, acc, memory_order_relaxed);
#endif
}
