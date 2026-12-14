// cuda_cpu_shim.h -- lets g++ compile qcore_cuda.cu UNMODIFIED so its kernel logic can be tested on a CPU.
// A "launch" is a sequential loop over (blockIdx, threadIdx); atomicAdd is a plain add (single-threaded).
// This verifies index maths, grid-stride loops, per-thread accumulation and the binary search.  It cannot verify
// CUDA runtime behaviour (memory model, real atomics, occupancy) -- that needs a GPU.
#pragma once
#include <cmath>
#include <cstdint>
#define __global__
#define __device__
#define __forceinline__ inline
struct qshim_dim3 { long long x = 0, y = 1, z = 1; };
static qshim_dim3 blockDim, blockIdx, threadIdx, gridDim;
static inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
static inline double atomicAdd(double* a, double v) { double o = *a; *a += v; return o; }
template <class F, class... A>
static void qshim_launch(long long grid, long long block, F f, A... a) {
    gridDim.x = grid; blockDim.x = block;
    for (long long b = 0; b < grid; ++b) {
        blockIdx.x = b;
        for (long long t = 0; t < block; ++t) { threadIdx.x = t; f(a...); }
    }
}
