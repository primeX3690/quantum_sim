// Host wrappers around the kernels of qcore_cuda.cu compiled through cuda_cpu_shim.h (test use only).
#include "cuda_cpu_shim.h"
#include "qcore_cuda.cu"
#define L(name, ...) qshim_launch(grid, block, name, __VA_ARGS__)
extern "C" {
void h_apply_1q(cdbl* s, const cdbl* g, int bp, long long half, int grid, int block) { L(apply_1q, s, g, bp, half); }
void h_apply_diag_1q(cdbl* s, double a, double b, double c, double d, int bp, long long dim, int grid, int block) { L(apply_diag_1q, s, a, b, c, d, bp, dim); }
void h_apply_2q(cdbl* s, const cdbl* g, int lo, int hi, int sw, long long q, int grid, int block) { L(apply_2q, s, g, lo, hi, sw, q); }
void h_apply_mc_1q(cdbl* s, const cdbl* g, unsigned long long t, unsigned long long c, long long n, int grid, int block) { L(apply_mc_1q, s, g, t, c, n); }
void h_apply_mcx(cdbl* s, unsigned long long t, unsigned long long c, long long n, int grid, int block) { L(apply_mcx, s, t, c, n); }
void h_apply_mc_phase(cdbl* s, double r, double i, unsigned long long m, long long n, int grid, int block) { L(apply_mc_phase, s, r, i, m, n); }
void h_apply_swap(cdbl* s, unsigned long long a, unsigned long long b, long long n, int grid, int block) { L(apply_swap, s, a, b, n); }
void h_abs2(const cdbl* s, double* o, long long dim, int grid, int block) { L(abs2, s, o, dim); }
void h_sample_cdf(const double* cdf, long long dim, const double* u, long long shots, long long* o, int grid, int block) { L(sample_cdf, cdf, dim, u, shots, o); }
void h_prob_one(const cdbl* s, int bp, long long half, double* o, int grid, int block) { L(prob_one, s, bp, half, o); }
void h_collapse(cdbl* s, int bp, int out, double sc, long long half, int grid, int block) { L(collapse, s, bp, out, sc, half); }
void h_rdm_1q(const cdbl* s, int bp, long long half, double* o, int grid, int block) { L(rdm_1q, s, bp, half, o); }
void h_rdm_2q(const cdbl* s, int lo, int hi, int sw, long long q, double* o, int grid, int block) { L(rdm_2q, s, lo, hi, sw, q, o); }
void h_pauli_terms(const cdbl* s, double* re, double* im, unsigned long long x, unsigned long long z, long long dim, int grid, int block) { L(pauli_terms, s, re, im, x, z, dim); }
}
