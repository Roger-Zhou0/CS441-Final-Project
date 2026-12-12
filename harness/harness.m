// Metal kernel benchmarking harness.
//
// usage: harness <kernel> <kernel.metal> <workloads.csv> <configs.csv> <out.csv> <reps> <min_ms> <seed>
//   kernel        reduce | transpose | matmul
//   workloads.csv rows "wid,a,b,c"            (reduce: n,stride,-; transpose: rows,cols,-; matmul: M,N,K)
//   configs.csv   rows "cid,strat,p1,p2,p3"   (reduce: TG,EPT,ACCESS; transpose/matmul: P1,P2,PAD)
//   out.csv       appended rows "wid,cid,rep,time_us,k,ok"
//
// For every workload: allocate + initialise buffers, verify each config once against a
// CPU reference, calibrate K (number of back-to-back dispatches in one command buffer so
// that one timing sample covers >= min_ms of GPU time), then run `reps` passes over all
// configs in a freshly shuffled order. Each sample is (GPUEndTime-GPUStartTime)/K.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { int wid; long a, b, c; } Workload;
typedef struct { int cid, strat, p1, p2, p3; id<MTLComputePipelineState> pso; int bad; } Config;

static const char *KERNEL;

static int read_csv_ints(const char *path, long *vals, int ncols, int maxrows) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    char line[1024]; int r = 0;
    while (fgets(line, sizeof line, f) && r < maxrows) {
        if (line[0] < '0' || line[0] > '9') continue;  // skip header / blank
        char *s = line;
        for (int c = 0; c < ncols; c++) { vals[r * ncols + c] = strtol(s, &s, 10); if (*s == ',') s++; }
        r++;
    }
    fclose(f);
    return r;
}

static MTLSize tg_size(Config *c) {
    if (!strcmp(KERNEL, "reduce")) return MTLSizeMake(c->p1, 1, 1);
    if (!strcmp(KERNEL, "transpose")) return MTLSizeMake(c->p1, c->p2, 1);
    if (!strcmp(KERNEL, "softmax")) return MTLSizeMake(c->p1, 1, 1);
    // matmul
    if (c->strat == 0) return MTLSizeMake(c->p1, c->p2, 1);
    return MTLSizeMake(c->p1, c->p1 / c->p2, 1);
}

static long cdiv(long a, long b) { return (a + b - 1) / b; }

static void encode(id<MTLComputeCommandEncoder> e, Config *c, Workload *w, NSArray<id<MTLBuffer>> *bufs) {
    [e setComputePipelineState:c->pso];
    for (NSUInteger i = 0; i < bufs.count; i++) [e setBuffer:bufs[i] offset:0 atIndex:i];
    MTLSize tg = tg_size(c);
    if (!strcmp(KERNEL, "reduce")) {
        uint32_t p[2] = {(uint32_t)w->a, (uint32_t)w->b};
        [e setBytes:p length:sizeof p atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(cdiv(w->a, (long)c->p1 * c->p2), 1, 1) threadsPerThreadgroup:tg];
    } else if (!strcmp(KERNEL, "transpose")) {
        long rows = w->a, cols = w->b;
        uint32_t p[2] = {(uint32_t)rows, (uint32_t)cols};
        [e setBytes:p length:sizeof p atIndex:2];
        if (c->strat == 0) [e dispatchThreads:MTLSizeMake(cols, rows, 1) threadsPerThreadgroup:tg];
        else if (c->strat == 1) [e dispatchThreads:MTLSizeMake(rows, cols, 1) threadsPerThreadgroup:tg];
        else [e dispatchThreadgroups:MTLSizeMake(cdiv(cols, c->p1), cdiv(rows, c->p1), 1) threadsPerThreadgroup:tg];
    } else if (!strcmp(KERNEL, "softmax")) {
        long rows = w->a, cols = w->b;
        uint32_t p[2] = {(uint32_t)rows, (uint32_t)cols};
        [e setBytes:p length:sizeof p atIndex:2];
        if (c->strat == 0) [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:tg];
        else if (c->strat == 1) [e dispatchThreads:MTLSizeMake(rows * c->p2, 1, 1) threadsPerThreadgroup:tg];
        else [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:tg];
    } else {
        long M = w->a, N = w->b, K = w->c;
        uint32_t p[3] = {(uint32_t)M, (uint32_t)N, (uint32_t)K};
        [e setBytes:p length:sizeof p atIndex:3];
        if (c->strat == 0) [e dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:tg];
        else [e dispatchThreadgroups:MTLSizeMake(cdiv(N, c->p1), cdiv(M, c->p1), 1) threadsPerThreadgroup:tg];
    }
}

// Runs k back-to-back dispatches in one command buffer; returns GPU seconds (or -1 on error).
static double run(id<MTLCommandQueue> q, Config *c, Workload *w, NSArray<id<MTLBuffer>> *bufs, int k) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    for (int i = 0; i < k; i++) encode(e, c, w, bufs);
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "cmdbuf error: %s\n", cb.error.localizedDescription.UTF8String); return -1; }
    return cb.GPUEndTime - cb.GPUStartTime;
}

int main(int argc, char **argv) { @autoreleasepool {
    if (argc != 9) { fprintf(stderr, "usage: harness kernel src workloads configs out reps min_ms seed\n"); return 1; }
    KERNEL = argv[1];
    int reps = atoi(argv[6]); double min_s = atof(argv[7]) / 1000.0; srand(atoi(argv[8]));

    static long wv[100000 * 4], cv[10000 * 5];
    int nw = read_csv_ints(argv[3], wv, 4, 100000);
    int nc = read_csv_ints(argv[4], cv, 5, 10000);
    Workload *W = calloc(nw, sizeof *W); Config *C = calloc(nc, sizeof *C);
    for (int i = 0; i < nw; i++) W[i] = (Workload){(int)wv[4*i], wv[4*i+1], wv[4*i+2], wv[4*i+3]};
    for (int i = 0; i < nc; i++) { C[i].cid = (int)cv[5*i]; C[i].strat = (int)cv[5*i+1]; C[i].p1 = (int)cv[5*i+2]; C[i].p2 = (int)cv[5*i+3]; C[i].p3 = (int)cv[5*i+4]; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSString *src = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:nil];
    if (!src) { fprintf(stderr, "cannot read kernel source\n"); return 1; }

    // Compile one pipeline per config, with the knobs as compile-time constants.
    for (int i = 0; i < nc; i++) {
        Config *c = &C[i];
        MTLCompileOptions *opt = [MTLCompileOptions new];
        if (!strcmp(KERNEL, "reduce"))
            opt.preprocessorMacros = @{@"TG": @(c->p1), @"EPT": @(c->p2), @"STRAT": @(c->strat), @"ACCESS": @(c->p3)};
        else
            opt.preprocessorMacros = @{@"STRAT": @(c->strat), @"P1": @(c->p1), @"P2": @(c->p2), @"PAD": @(c->p3)};
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { fprintf(stderr, "compile fail cid %d: %s\n", c->cid, err.localizedDescription.UTF8String); c->bad = 1; continue; }
        c->pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_main"] error:&err];
        if (!c->pso) { c->bad = 1; continue; }
        MTLSize t = tg_size(c);
        if (t.width * t.height > c->pso.maxTotalThreadsPerThreadgroup) c->bad = 2;
    }

    FILE *out = fopen(argv[5], "a");
    int *order = malloc(nc * sizeof(int)), *ok = malloc(nc * sizeof(int)), *kk = malloc(nc * sizeof(int));

    for (int wi = 0; wi < nw; wi++) { @autoreleasepool {
        Workload *w = &W[wi];
        NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray array];
        double ref = 0; float *refm = NULL; long out_len = 0;
        // ---- allocate + initialise + CPU reference ----
        if (!strcmp(KERNEL, "reduce")) {
            long n = w->a, s = w->b, len = n * s;
            id<MTLBuffer> in = [dev newBufferWithLength:len * 4 options:MTLResourceStorageModeShared];
            float *x = in.contents;
            for (long i = 0; i < len; i++) x[i] = (float)((i % 5) + 1) * 0.25f;
            for (long i = 0; i < n; i++) ref += x[i * s];
            [bufs addObject:in];
            [bufs addObject:[dev newBufferWithLength:4 options:MTLResourceStorageModeShared]];
        } else if (!strcmp(KERNEL, "transpose")) {
            long rows = w->a, cols = w->b;
            id<MTLBuffer> in = [dev newBufferWithLength:rows * cols * 4 options:MTLResourceStorageModeShared];
            float *x = in.contents;
            for (long i = 0; i < rows * cols; i++) x[i] = (float)(i % 100003);
            [bufs addObject:in];
            [bufs addObject:[dev newBufferWithLength:rows * cols * 4 options:MTLResourceStorageModeShared]];
            out_len = rows * cols;
        } else if (!strcmp(KERNEL, "softmax")) {
            long rows = w->a, cols = w->b;
            id<MTLBuffer> in = [dev newBufferWithLength:rows * cols * 4 options:MTLResourceStorageModeShared];
            float *x = in.contents;
            for (long i = 0; i < rows * cols; i++) x[i] = (float)((i * 2654435761UL) % 1000) * 0.01f - 5.0f;
            [bufs addObject:in];
            [bufs addObject:[dev newBufferWithLength:rows * cols * 4 options:MTLResourceStorageModeShared]];
            out_len = rows * cols;
            refm = malloc(rows * cols * sizeof(float));
            for (long r = 0; r < rows; r++) {
                float *xr = x + r * cols, *yr = refm + r * cols; double m = -INFINITY, sum = 0;
                for (long j = 0; j < cols; j++) m = fmax(m, xr[j]);
                for (long j = 0; j < cols; j++) sum += exp(xr[j] - m);
                for (long j = 0; j < cols; j++) yr[j] = (float)(exp(xr[j] - m) / sum);
            }
        } else {
            long M = w->a, N = w->b, K = w->c;
            id<MTLBuffer> A = [dev newBufferWithLength:M * K * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> B = [dev newBufferWithLength:K * N * 4 options:MTLResourceStorageModeShared];
            float *a = A.contents, *b = B.contents;
            for (long i = 0; i < M * K; i++) a[i] = (float)((int)(i % 3) - 1);
            for (long i = 0; i < K * N; i++) b[i] = (float)((int)(i % 5) - 2);
            [bufs addObject:A]; [bufs addObject:B];
            [bufs addObject:[dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared]];
            out_len = M * N;
            if (M * N * K <= (1L << 27)) {  // CPU reference only when cheap
                refm = calloc(M * N, sizeof(float));
                for (long i = 0; i < M; i++) for (long k = 0; k < K; k++) {
                    float av = a[i * K + k]; if (av == 0) continue;
                    for (long j = 0; j < N; j++) refm[i * N + j] += av * b[k * N + j];
                }
            }
        }
        // ---- verify + calibrate each config ----
        for (int ci = 0; ci < nc; ci++) {
            Config *c = &C[ci]; ok[ci] = 0; kk[ci] = 0;
            if (c->bad) { ok[ci] = -c->bad; continue; }
            id<MTLBuffer> ob = bufs.lastObject;
            if (!strcmp(KERNEL, "reduce")) *(float *)ob.contents = 0; else memset(ob.contents, 0, out_len * 4);
            if (run(q, c, w, bufs, 1) < 0) { ok[ci] = -3; continue; }
            if (!strcmp(KERNEL, "reduce")) {
                double g = *(float *)ob.contents;
                ok[ci] = fabs(g - ref) <= 1e-3 * fabs(ref) + 1e-3;
            } else if (!strcmp(KERNEL, "transpose")) {
                long rows = w->a, cols = w->b; float *x = bufs[0].contents, *y = ob.contents; int good = 1;
                for (long i = 0; i < rows && good; i++) for (long j = 0; j < cols; j++)
                    if (y[j * rows + i] != x[i * cols + j]) { good = 0; break; }
                ok[ci] = good;
            } else if (!strcmp(KERNEL, "softmax")) {
                float *y = ob.contents; int good = 1;
                for (long i = 0; i < out_len; i++) if (fabsf(y[i] - refm[i]) > 1e-6f + 1e-3f * refm[i]) { good = 0; break; }
                ok[ci] = good;
            } else if (refm) {
                float *y = ob.contents; int good = 1;
                for (long i = 0; i < out_len; i++) if (fabsf(y[i] - refm[i]) > 1e-3f) { good = 0; break; }
                ok[ci] = good;
            } else ok[ci] = 2;  // not checked (too large for CPU reference)
            // calibration: warm run, then pick K so a sample spans >= min_s
            double t = run(q, c, w, bufs, 1);
            t = fmin(t, run(q, c, w, bufs, 1));
            int k = (int)ceil(min_s / fmax(t, 1e-7));
            kk[ci] = k < 1 ? 1 : (k > 2000 ? 2000 : k);
        }
        // ---- timed passes, shuffled order each pass ----
        for (int r = 0; r < reps; r++) {
            int m = 0;
            for (int ci = 0; ci < nc; ci++) if (ok[ci] > 0) order[m++] = ci;
            for (int i = m - 1; i > 0; i--) { int j = rand() % (i + 1); int t = order[i]; order[i] = order[j]; order[j] = t; }
            for (int i = 0; i < m; i++) {
                int ci = order[i];
                double t = run(q, &C[ci], w, bufs, kk[ci]);
                fprintf(out, "%d,%d,%d,%.4f,%d,%d\n", w->wid, C[ci].cid, r, t < 0 ? -1.0 : t * 1e6 / kk[ci], kk[ci], ok[ci]);
            }
        }
        for (int ci = 0; ci < nc; ci++) if (ok[ci] <= 0) fprintf(out, "%d,%d,-1,-1,0,%d\n", w->wid, C[ci].cid, ok[ci]);
        fflush(out);
        free(refm);
        fprintf(stderr, "[%s] workload %d (%d/%d) done\n", KERNEL, w->wid, wi + 1, nw);
    }}
    fclose(out);
    return 0;
}}
