// Out-of-place matrix transpose: in is rows x cols (row-major), out is cols x rows.
// Knobs:
//   STRAT 0 = naive, coalesced reads / strided writes; threadgroup P1 x P2 threads
//   STRAT 1 = naive, strided reads / coalesced writes; threadgroup P1 x P2 threads
//   STRAT 2 = tiled via threadgroup memory; tile P1 x P1, threadgroup P1 x P2
//             (each thread moves P1/P2 rows of the tile); PAD adds 1 column of padding
#include <metal_stdlib>
using namespace metal;

struct Params { uint rows; uint cols; };

#if STRAT == 0
kernel void k_main(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                   constant Params& p [[buffer(2)]], uint2 g [[thread_position_in_grid]])
{
    // g.x indexes columns of in, g.y rows of in
    if (g.x < p.cols && g.y < p.rows) out[g.x * p.rows + g.y] = in[g.y * p.cols + g.x];
}
#elif STRAT == 1
kernel void k_main(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                   constant Params& p [[buffer(2)]], uint2 g [[thread_position_in_grid]])
{
    // g.x indexes columns of out (= rows of in), g.y rows of out
    if (g.x < p.rows && g.y < p.cols) out[g.y * p.rows + g.x] = in[g.x * p.cols + g.y];
}
#else
#define TILE P1
#define BY P2
kernel void k_main(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                   constant Params& p [[buffer(2)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint2 t  [[thread_position_in_threadgroup]])
{
    threadgroup float tile[TILE][TILE + PAD];
    uint x = tg.x * TILE + t.x;
    uint y0 = tg.y * TILE;
    for (uint j = t.y; j < TILE; j += BY) {
        uint y = y0 + j;
        if (x < p.cols && y < p.rows) tile[j][t.x] = in[y * p.cols + x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ox = tg.y * TILE + t.x;     // column in out (row index of in)
    uint oy0 = tg.x * TILE;          // row in out (column index of in)
    for (uint j = t.y; j < TILE; j += BY) {
        uint oy = oy0 + j;
        if (ox < p.rows && oy < p.cols) out[oy * p.rows + ox] = tile[t.x][j];
    }
}
#endif
