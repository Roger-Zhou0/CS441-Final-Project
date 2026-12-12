// Row-wise softmax of a rows x cols matrix (numerically stable: max, sum-exp, normalise).
// Knobs:
//   STRAT 0 = one thread per row, threadgroup of P1 threads
//   STRAT 1 = P2 lanes per row (4/8/16/32, reduced with simd shuffles), threadgroup P1
//   STRAT 2 = one threadgroup of P1 threads per row (simd reductions + threadgroup combine)
#include <metal_stdlib>
using namespace metal;

struct Params { uint rows; uint cols; };

#if STRAT == 0
kernel void k_main(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                   constant Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if (gid >= p.rows) return;
    device const float* x = in + (ulong)gid * p.cols;
    device float* y = out + (ulong)gid * p.cols;
    float m = -INFINITY;
    for (uint c = 0; c < p.cols; ++c) m = max(m, x[c]);
    float s = 0.0f;
    for (uint c = 0; c < p.cols; ++c) s += exp(x[c] - m);
    float inv = 1.0f / s;
    for (uint c = 0; c < p.cols; ++c) y[c] = exp(x[c] - m) * inv;
}
#elif STRAT == 1
#define LPR P2
kernel void k_main(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                   constant Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    uint row = gid / LPR, lane = gid % LPR;
    bool valid = row < p.rows;
    device const float* x = in + (ulong)(valid ? row : 0) * p.cols;
    device float* y = out + (ulong)(valid ? row : 0) * p.cols;
    float m = -INFINITY;
    if (valid) for (uint c = lane; c < p.cols; c += LPR) m = max(m, x[c]);
    for (uint off = LPR / 2; off > 0; off >>= 1) m = max(m, simd_shuffle_xor(m, (ushort)off));
    float s = 0.0f;
    if (valid) for (uint c = lane; c < p.cols; c += LPR) s += exp(x[c] - m);
    for (uint off = LPR / 2; off > 0; off >>= 1) s += simd_shuffle_xor(s, (ushort)off);
    float inv = 1.0f / s;
    if (valid) for (uint c = lane; c < p.cols; c += LPR) y[c] = exp(x[c] - m) * inv;
}
#else
#define TG P1
kernel void k_main(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                   constant Params& p [[buffer(2)]],
                   uint row  [[threadgroup_position_in_grid]],
                   uint lid  [[thread_position_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[32];
    device const float* x = in + (ulong)row * p.cols;
    device float* y = out + (ulong)row * p.cols;
    float m = -INFINITY;
    for (uint c = lid; c < p.cols; c += TG) m = max(m, x[c]);
    m = simd_max(m);
    if (lane == 0) sh[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = (lane < TG / 32) ? sh[lane] : -INFINITY;
    m = simd_max(m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint c = lid; c < p.cols; c += TG) s += exp(x[c] - m);
    s = simd_sum(s);
    if (lane == 0) sh[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = (lane < TG / 32) ? sh[lane] : 0.0f;
    s = simd_sum(s);
    float inv = 1.0f / s;
    for (uint c = lid; c < p.cols; c += TG) y[c] = exp(x[c] - m) * inv;
}
#endif
