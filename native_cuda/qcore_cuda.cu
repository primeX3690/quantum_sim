// qcore_cuda.cu -- CUDA statevector kernels (EXPERIMENTAL: not compiled or run
// in the environment where this project was developed -- no NVIDIA GPU there).
// Loaded and compiled at run time by core_engine/cuda_backend.py through CuPy's
// RawModule (NVRTC), so no nvcc / build step is needed on the GPU machine.
// Same index conventions as the CPU kernels: qubit 0 = most significant bit.
#include <cupy/complex.cuh>
typedef complex<double> cd;

extern "C" __global__ void apply_1q(cd* s, const cd* g, int bitpos, long long half)
{
    long long k = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= half) return;
    long long bit = 1LL << bitpos, low = bit - 1;
    long long i0 = ((k & ~low) << 1) | (k & low), i1 = i0 | bit;
    cd a = s[i0], b = s[i1];
    s[i0] = g[0] * a + g[1] * b;
    s[i1] = g[2] * a + g[3] * b;
}

// bitpos_lo < bitpos_hi are the two physical bit positions; g is 4x4 in |q0 q1> order,
// swap_roles = 1 if q0 sits on the high bit position.
extern "C" __global__ void apply_2q(cd* s, const cd* g, int bitpos_lo, int bitpos_hi, int swap_roles, long long quarter)
{
    long long k = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= quarter) return;
    long long lo = 1LL << bitpos_lo, hi = 1LL << bitpos_hi;
    long long x = k;
    x = ((x & ~(lo - 1)) << 1) | (x & (lo - 1));
    x = ((x & ~(hi - 1)) << 1) | (x & (hi - 1));
    long long b0 = swap_roles ? hi : lo, b1 = swap_roles ? lo : hi;   // q0 -> b0, q1 -> b1
    long long idx[4] = {x, x | b1, x | b0, x | b0 | b1};
    cd v[4] = {s[idx[0]], s[idx[1]], s[idx[2]], s[idx[3]]};
    for (int r = 0; r < 4; ++r)
        s[idx[r]] = g[r*4+0]*v[0] + g[r*4+1]*v[1] + g[r*4+2]*v[2] + g[r*4+3]*v[3];
}

// Per-amplitude partial products of <psi|P|psi> (host sums them with cupy.sum).
extern "C" __global__ void pauli_terms(const cd* s, double* out_re, double* out_im,
                                       unsigned long long xmask, unsigned long long zmask, long long dim)
{
    long long x = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (x >= dim) return;
    double sign = (__popcll((unsigned long long)x & zmask) & 1) ? -1.0 : 1.0;
    cd t = conj(s[(unsigned long long)x ^ xmask]) * s[x] * sign;
    out_re[x] = t.real(); out_im[x] = t.imag();
}
