// SGEMM: C (M x N) = A (M x K) * B (K x N), row-major.
// Knobs:
//   STRAT 0 = naive, one output per thread, threadgroup P1 x P2
//   STRAT 1 = shared-memory tiled, tile TS=P1, WPT=P2 outputs per thread
//             (threadgroup TS x TS/WPT), PAD = extra column in threadgroup tiles
#include <metal_stdlib>
using namespace metal;

struct Params { uint M; uint N; uint K; };

#if STRAT == 0
kernel void k_main(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
                   device float* C [[buffer(2)]], constant Params& p [[buffer(3)]],
                   uint2 g [[thread_position_in_grid]])
{
    uint col = g.x, row = g.y;
    if (row >= p.M || col >= p.N) return;
    float acc = 0.0f;
    for (uint k = 0; k < p.K; ++k) acc += A[row * p.K + k] * B[k * p.N + col];
    C[row * p.N + col] = acc;
}
#else
#define TS P1
#define WPT P2
#define RTS (TS / WPT)
kernel void k_main(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
                   device float* C [[buffer(2)]], constant Params& p [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint2 t  [[thread_position_in_threadgroup]])
{
    threadgroup float As[TS][TS + PAD];
    threadgroup float Bs[TS][TS + PAD];
    const uint col = tg.x * TS + t.x;
    const uint rowBase = tg.y * TS;
    float acc[WPT];
    for (uint w = 0; w < WPT; ++w) acc[w] = 0.0f;
    for (uint t0 = 0; t0 < p.K; t0 += TS) {
        for (uint w = 0; w < WPT; ++w) {
            uint r = t.y + w * RTS;
            uint gr = rowBase + r, gk = t0 + t.x;
            As[r][t.x] = (gr < p.M && gk < p.K) ? A[gr * p.K + gk] : 0.0f;
            uint bk = t0 + r;
            Bs[r][t.x] = (bk < p.K && col < p.N) ? B[bk * p.N + col] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TS; ++k) {
            float b = Bs[k][t.x];
            for (uint w = 0; w < WPT; ++w) acc[w] += As[t.y + w * RTS][k] * b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint w = 0; w < WPT; ++w) {
        uint row = rowBase + t.y + w * RTS;
        if (row < p.M && col < p.N) C[row * p.N + col] = acc[w];
    }
}
#endif
