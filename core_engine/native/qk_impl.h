/* Template: included twice from qkernels.c with REAL=double and REAL=float.
   State is an interleaved (re, im) array of length 2 * 2^n.
   All kernels work IN PLACE, so no temporary copy of the state is needed. */

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define FN(name) CAT(name, SUF)

QK_EXPORT void FN(qk_apply_1q)(REAL *s, int n, int p, const REAL *g)
{
    if (n < 1 || n > 62 || p < 0 || p >= n) return;
    const int64_t half = (int64_t)1 << (n - 1);
    const int64_t mask = ((int64_t)1 << p) - 1;
    const REAL g00r = g[0], g00i = g[1], g01r = g[2], g01i = g[3];
    const REAL g10r = g[4], g10i = g[5], g11r = g[6], g11i = g[7];
    int64_t i;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (half > 16384)
#endif
    for (i = 0; i < half; i++) {
        int64_t i0 = ((i >> p) << (p + 1)) | (i & mask);
        int64_t i1 = i0 | ((int64_t)1 << p);
        REAL ar = s[2 * i0], ai = s[2 * i0 + 1];
        REAL br = s[2 * i1], bi = s[2 * i1 + 1];
        s[2 * i0]     = g00r * ar - g00i * ai + g01r * br - g01i * bi;
        s[2 * i0 + 1] = g00r * ai + g00i * ar + g01r * bi + g01i * br;
        s[2 * i1]     = g10r * ar - g10i * ai + g11r * br - g11i * bi;
        s[2 * i1 + 1] = g10r * ai + g10i * ar + g11r * bi + g11i * br;
    }
}

/* pa: bit position of the gate's FIRST qubit (row-index MSB), pb: second. */
QK_EXPORT void FN(qk_apply_2q)(REAL *s, int n, int pa, int pb, const REAL *g)
{
    if (n < 2 || n > 62 || pa < 0 || pa >= n || pb < 0 || pb >= n || pa == pb) return;
    const int64_t quarter = (int64_t)1 << (n - 2);
    const int lo = pa < pb ? pa : pb;
    const int hi = pa < pb ? pb : pa;
    const int64_t mlo = ((int64_t)1 << lo) - 1;
    const int64_t mhi = ((int64_t)1 << hi) - 1;
    const int64_t bit_a = (int64_t)1 << pa, bit_b = (int64_t)1 << pb;
    int64_t i;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (quarter > 8192)
#endif
    for (i = 0; i < quarter; i++) {
        int64_t x = ((i >> lo) << (lo + 1)) | (i & mlo);
        int64_t base = ((x >> hi) << (hi + 1)) | (x & mhi);
        int64_t idx[4];
        idx[0] = base;
        idx[1] = base | bit_b;
        idx[2] = base | bit_a;
        idx[3] = base | bit_a | bit_b;
        REAL vr[4], vi[4];
        int r, c;
        for (c = 0; c < 4; c++) { vr[c] = s[2 * idx[c]]; vi[c] = s[2 * idx[c] + 1]; }
        for (r = 0; r < 4; r++) {
            REAL accr = 0, acci = 0;
            for (c = 0; c < 4; c++) {
                REAL gr = g[2 * (4 * r + c)], gi = g[2 * (4 * r + c) + 1];
                accr += gr * vr[c] - gi * vi[c];
                acci += gr * vi[c] + gi * vr[c];
            }
            s[2 * idx[r]] = accr;
            s[2 * idx[r] + 1] = acci;
        }
    }
}

/* Sum of |amp|^2 over indices with bit p == 0 and == 1 (reduced density
   diagonal of one qubit) plus the off-diagonal <a0|a1>. out[4] = p0,p1,re,im */
QK_EXPORT void FN(qk_reduced_1q)(const REAL *s, int n, int p, double *out)
{
    if (n < 1 || n > 62 || p < 0 || p >= n) { out[0] = out[1] = out[2] = out[3] = 0; return; }
    const int64_t half = (int64_t)1 << (n - 1);
    const int64_t mask = ((int64_t)1 << p) - 1;
    double p0 = 0, p1 = 0, cr = 0, ci = 0;
    int64_t i;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:p0,p1,cr,ci) if (half > 16384)
#endif
    for (i = 0; i < half; i++) {
        int64_t i0 = ((i >> p) << (p + 1)) | (i & mask);
        int64_t i1 = i0 | ((int64_t)1 << p);
        double ar = s[2 * i0], ai = s[2 * i0 + 1];
        double br = s[2 * i1], bi = s[2 * i1 + 1];
        p0 += ar * ar + ai * ai;
        p1 += br * br + bi * bi;
        cr += ar * br + ai * bi;      /* Re(a * conj(b)) */
        ci += ai * br - ar * bi;      /* Im(a * conj(b)) */
    }
    out[0] = p0; out[1] = p1; out[2] = cr; out[3] = ci;
}
