// qcore_cuda.cu -- GPU statevector kernels for the from-scratch quantum engine (v3.3).
//
// STATUS: the kernel LOGIC (all index maths, per-thread accumulation, binary search) is verified on the CPU by compiling
// THIS FILE unmodified against native_cuda/cuda_cpu_shim.h (tests/test_cuda_kernels_cpu_shim.py).  It has NOT been
// executed on an NVIDIA GPU -- none was available -- so cuda_backend.py runs a GPU-vs-NumPy self-test before first use.
//
// Self-contained: no CuPy / thrust / cuComplex headers.  Works unchanged
//   * at run time through NVRTC (cupy.RawModule, no nvcc needed on the GPU box), and
//   * ahead of time:  nvcc -O3 -std=c++14 -arch=sm_80 --cubin qcore_cuda.cu   (see CPP_CORE_AND_PACKAGING.md)
//
// Conventions (identical to the C++/NumPy kernels): qubit 0 = most significant bit of the amplitude index,
// complex128 amplitudes as interleaved doubles.  Gates arrive as row-major complex128 matrices.
//
// Indexing technique: a gate acting on a set of "hole" bits H (target and control positions) only touches amplitudes
// whose other bits range over 2^(n-|H|) values.  Thread k rebuilds the full index by inserting a zero bit at every hole
// position, lowest first:   x = ((x & ~low) << 1) | (x & low),  low = (hole & -hole) - 1.   Controls are then forced to 1,
// so no thread idles on a controlled gate.  Consecutive threads touch consecutive amplitudes whenever the lowest hole bit
// is >= 4 (coalesced 128-byte transactions); for low target bits the pair (i0, i1) sits in one cache line.
//
// All kernels use grid-stride loops, so any grid size is correct.

struct cdbl { double x, y; };

__device__ __forceinline__ cdbl c_make(double a, double b) { cdbl r; r.x = a; r.y = b; return r; }
__device__ __forceinline__ cdbl c_add(cdbl a, cdbl b) { return c_make(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ cdbl c_mul(cdbl a, cdbl b) { return c_make(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
__device__ __forceinline__ cdbl c_conj(cdbl a) { return c_make(a.x, -a.y); }
__device__ __forceinline__ cdbl c_scale(cdbl a, double s) { return c_make(a.x * s, a.y * s); }

__device__ __forceinline__ long long insert_holes(long long x, unsigned long long holes)
{
    for (unsigned long long m = holes; m; m &= (m - 1)) {
        long long low = (long long)((m & (~m + 1ULL)) - 1ULL);          // (m & -m) - 1
        x = ((x & ~low) << 1) | (x & low);
    }
    return x;
}

#define GRID_STRIDE(k, count) \
    for (long long k = (long long)blockDim.x * blockIdx.x + threadIdx.x; k < (count); k += (long long)blockDim.x * gridDim.x)

// ---------------------------------------------------------------------------------------------------------------------
// 1-qubit gates
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void apply_1q(cdbl* s, const cdbl* g, int bitpos, long long half)
{
    const long long bit = 1LL << bitpos, low = bit - 1;
    GRID_STRIDE(k, half) {
        long long i0 = ((k & ~low) << 1) | (k & low), i1 = i0 | bit;
        cdbl a = s[i0], b = s[i1];
        s[i0] = c_add(c_mul(g[0], a), c_mul(g[1], b));
        s[i1] = c_add(c_mul(g[2], a), c_mul(g[3], b));
    }
}

// diagonal 1q gate (Z, S, T, RZ, P): s[i] *= d[bit(i)]
extern "C" __global__ void apply_diag_1q(cdbl* s, double d0r, double d0i, double d1r, double d1i, int bitpos, long long dim)
{
    cdbl d0 = c_make(d0r, d0i), d1 = c_make(d1r, d1i);
    GRID_STRIDE(i, dim) {
        s[i] = c_mul(s[i], ((i >> bitpos) & 1) ? d1 : d0);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2-qubit general 4x4 (target of the fusion pass).  bitpos_lo < bitpos_hi; g in |q0 q1> order; swap_roles = 1 if q0 is the high bit.
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void apply_2q(cdbl* s, const cdbl* g, int bitpos_lo, int bitpos_hi, int swap_roles, long long quarter)
{
    const long long lo = 1LL << bitpos_lo, hi = 1LL << bitpos_hi;
    const long long b0 = swap_roles ? hi : lo, b1 = swap_roles ? lo : hi;       // q0 -> b0, q1 -> b1
    GRID_STRIDE(k, quarter) {
        long long x = insert_holes(k, (unsigned long long)(lo | hi));
        long long idx[4] = {x, x | b1, x | b0, x | b0 | b1};
        cdbl v[4];
        for (int r = 0; r < 4; ++r) v[r] = s[idx[r]];
        for (int r = 0; r < 4; ++r) {
            cdbl acc = c_make(0.0, 0.0);
            for (int c = 0; c < 4; ++c) acc = c_add(acc, c_mul(g[r * 4 + c], v[c]));
            s[idx[r]] = acc;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// controlled gates.  tmask = single target bit, cmask = OR of control bits (all must be 1); count = 2^(n - 1 - #controls)
// ---------------------------------------------------------------------------------------------------------------------
// arbitrary controlled 1q unitary: CRZ, CRX, CU, ... with any number of controls
extern "C" __global__ void apply_mc_1q(cdbl* s, const cdbl* g, unsigned long long tmask, unsigned long long cmask, long long count)
{
    GRID_STRIDE(k, count) {
        long long x = insert_holes(k, tmask | cmask);
        long long i0 = x | (long long)cmask, i1 = i0 | (long long)tmask;
        cdbl a = s[i0], b = s[i1];
        s[i0] = c_add(c_mul(g[0], a), c_mul(g[1], b));
        s[i1] = c_add(c_mul(g[2], a), c_mul(g[3], b));
    }
}

// multi-controlled X (CNOT = 1 control, Toffoli = 2, MCX = any): pure amplitude swap, no arithmetic
extern "C" __global__ void apply_mcx(cdbl* s, unsigned long long tmask, unsigned long long cmask, long long count)
{
    GRID_STRIDE(k, count) {
        long long x = insert_holes(k, tmask | cmask);
        long long i0 = x | (long long)cmask, i1 = i0 | (long long)tmask;
        cdbl t = s[i0]; s[i0] = s[i1]; s[i1] = t;
    }
}

// multi-controlled phase: s[i] *= phase where every bit of `mask` is 1 (CZ, CCZ, CP, MCZ).  count = 2^(n - popcount(mask))
extern "C" __global__ void apply_mc_phase(cdbl* s, double ph_re, double ph_im, unsigned long long mask, long long count)
{
    cdbl ph = c_make(ph_re, ph_im);
    GRID_STRIDE(k, count) {
        long long i = insert_holes(k, mask) | (long long)mask;
        s[i] = c_mul(s[i], ph);
    }
}

// SWAP: exchange amplitudes whose bits at amask / bmask differ.  count = 2^(n-2)
extern "C" __global__ void apply_swap(cdbl* s, unsigned long long amask, unsigned long long bmask, long long count)
{
    GRID_STRIDE(k, count) {
        long long x = insert_holes(k, amask | bmask);
        long long i = x | (long long)amask, j = x | (long long)bmask;
        cdbl t = s[i]; s[i] = s[j]; s[j] = t;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// probabilities, shot sampling (CDF binary search ON the device), measurement support
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void abs2(const cdbl* s, double* out, long long dim)
{
    GRID_STRIDE(i, dim) { out[i] = s[i].x * s[i].x + s[i].y * s[i].y; }
}

// cdf[i] = sum_{j<=i} p_j (inclusive; built with cupy.cumsum).  Each shot finds the smallest i with
// cdf[i] > u * cdf[dim-1] by binary search -- zero-probability outcomes can never be returned (u in [0,1)).
extern "C" __global__ void sample_cdf(const double* cdf, long long dim, const double* u, long long shots, long long* out)
{
    const double total = cdf[dim - 1];
    GRID_STRIDE(t, shots) {
        double target = u[t] * total;
        long long lo = 0, hi = dim - 1;
        while (lo < hi) {
            long long mid = lo + ((hi - lo) >> 1);
            if (cdf[mid] > target) hi = mid; else lo = mid + 1;
        }
        out[t] = lo;
    }
}

// P(bit = 1): each thread accumulates a private partial sum over its stride, then ONE atomicAdd per thread
extern "C" __global__ void prob_one(const cdbl* s, int bitpos, long long half, double* out)
{
    const long long bit = 1LL << bitpos, low = bit - 1;
    double acc = 0.0;
    GRID_STRIDE(k, half) {
        long long i1 = (((k & ~low) << 1) | (k & low)) | bit;
        acc += s[i1].x * s[i1].x + s[i1].y * s[i1].y;
    }
    if (acc != 0.0) atomicAdd(out, acc);
}

// projective collapse: zero the branch != outcome, scale the kept branch by `scale` (= 1/sqrt(p_outcome))
extern "C" __global__ void collapse(cdbl* s, int bitpos, int outcome, double scale, long long half)
{
    const long long bit = 1LL << bitpos, low = bit - 1;
    GRID_STRIDE(k, half) {
        long long i0 = ((k & ~low) << 1) | (k & low), i1 = i0 | bit;
        if (outcome) { s[i0] = c_make(0.0, 0.0); s[i1] = c_scale(s[i1], scale); }
        else         { s[i1] = c_make(0.0, 0.0); s[i0] = c_scale(s[i0], scale); }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Kraus noise on the device: reduced density matrix of the target qubit(s) -> branch weights w_k = tr(K_k rho K_k^dag)
// on the host, a branch is drawn, then applied with apply_1q / apply_2q using K_k / sqrt(w_k).
// out: 2*d*d doubles, element (a,b) at [(a*d+b)*2] (re) and +1 (im), zeroed by the host.
// rho[a][b] = sum_rest psi[a,rest] conj(psi[b,rest]).  Per-thread accumulation + one atomicAdd per entry per thread.
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void rdm_1q(const cdbl* s, int bitpos, long long half, double* out)
{
    const long long bit = 1LL << bitpos, low = bit - 1;
    double r00 = 0, r11 = 0, r01r = 0, r01i = 0;
    GRID_STRIDE(k, half) {
        long long i0 = ((k & ~low) << 1) | (k & low), i1 = i0 | bit;
        cdbl a = s[i0], b = s[i1];
        r00 += a.x * a.x + a.y * a.y;
        r11 += b.x * b.x + b.y * b.y;
        cdbl t = c_mul(a, c_conj(b));
        r01r += t.x; r01i += t.y;
    }
    atomicAdd(&out[0], r00);
    atomicAdd(&out[6], r11);
    atomicAdd(&out[2], r01r); atomicAdd(&out[3], r01i);
    atomicAdd(&out[4], r01r); atomicAdd(&out[5], -r01i);          // rho10 = conj(rho01)
}

extern "C" __global__ void rdm_2q(const cdbl* s, int bitpos_lo, int bitpos_hi, int swap_roles, long long quarter, double* out)
{
    const long long lo = 1LL << bitpos_lo, hi = 1LL << bitpos_hi;
    const long long b0 = swap_roles ? hi : lo, b1 = swap_roles ? lo : hi;
    double acc[32];
    for (int i = 0; i < 32; ++i) acc[i] = 0.0;
    GRID_STRIDE(k, quarter) {
        long long x = insert_holes(k, (unsigned long long)(lo | hi));
        cdbl v[4];
        v[0] = s[x]; v[1] = s[x | b1]; v[2] = s[x | b0]; v[3] = s[x | b0 | b1];
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                cdbl t = c_mul(v[a], c_conj(v[b]));
                acc[(a * 4 + b) * 2] += t.x;
                acc[(a * 4 + b) * 2 + 1] += t.y;
            }
    }
    for (int i = 0; i < 32; ++i) if (acc[i] != 0.0) atomicAdd(&out[i], acc[i]);
}

// ---------------------------------------------------------------------------------------------------------------------
// Pauli expectation: per-amplitude partial products, summed on the host with cupy.sum
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void pauli_terms(const cdbl* s, double* out_re, double* out_im,
                                       unsigned long long xmask, unsigned long long zmask, long long dim)
{
    GRID_STRIDE(x, dim) {
        double sign = (__popcll((unsigned long long)x & zmask) & 1) ? -1.0 : 1.0;
        cdbl t = c_scale(c_mul(c_conj(s[(unsigned long long)x ^ xmask]), s[x]), sign);
        out_re[x] = t.x; out_im[x] = t.y;
    }
}
