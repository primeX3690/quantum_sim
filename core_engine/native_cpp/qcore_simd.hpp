// qcore_simd.hpp -- runtime-dispatched SIMD chunk kernels (scalar / AVX2+FMA / AVX-512F).
//
// One binary carries all three paths; the CPU is asked at run time which one it may use, so the same build runs on
// a Ryzen (AVX2) and on a Xeon (AVX-512). GCC and Clang (including MinGW) use per-function target attributes.
// MSVC gets the AVX2 path only when compiled with /arch:AVX2, otherwise the scalar path.
#pragma once
#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define QC_HAVE_AVX2 1
#define QC_HAVE_AVX512 1
#define QC_ATTR_AVX2 __attribute__((target("avx2,fma")))
#define QC_ATTR_AVX512 __attribute__((target("avx512f,avx2,fma")))
#include <immintrin.h>
#elif defined(_MSC_VER) && defined(__AVX2__)
#define QC_HAVE_AVX2 1
#define QC_ATTR_AVX2
#include <immintrin.h>
#endif

namespace qcore {
namespace simd {

using cd = std::complex<double>;

static constexpr int kMaxDense = 5;      // largest dense fused gate
static constexpr int kMaxDiag = 8;       // largest diagonal fused gate (phase table of 256 entries)

struct Gate {
    int k = 0;
    int pos[kMaxDiag] = {0};             // local bit positions, ascending; matrix-index bit j <-> pos[j]
    bool diag = false;
    std::vector<double> mre, mim;        // dense: row-major real / imaginary parts
    std::vector<cd> col;                 // dense: column-major copy
    std::vector<cd> table;               // diagonal: 2^k phases
};

}  // namespace simd
}  // namespace qcore

// ---- scalar ----------------------------------------------------------------------------------------------
namespace qcore { namespace simd { namespace scalar_t {
struct V { double r, i; };
inline V load(const double* p) { return {p[0], p[1]}; }
inline void store(double* p, V v) { p[0] = v.r; p[1] = v.i; }
inline V set1(double x) { return {x, x}; }
inline V zero() { return {0.0, 0.0}; }
inline V fma(V a, V b, V c) { return {a.r * b.r + c.r, a.i * b.i + c.i}; }
inline V mul(V a, V b) { return {a.r * b.r, a.i * b.i}; }
inline V swp(V a) { return {a.i, a.r}; }
inline V addsub(V a, V b) { return {a.r - b.r, a.i + b.i}; }
}}}  // namespace qcore::simd::scalar_t

#define QC_NS qcore::simd::k_scalar
#define QC_TARGET
#define QC_W 1
#define vec_t ::qcore::simd::scalar_t::V
#define QV_LOAD ::qcore::simd::scalar_t::load
#define QV_LOADU ::qcore::simd::scalar_t::load
#define QV_STORE ::qcore::simd::scalar_t::store
#define QV_STOREU ::qcore::simd::scalar_t::store
#define QV_SET1 ::qcore::simd::scalar_t::set1
#define QV_ZERO ::qcore::simd::scalar_t::zero
#define QV_FMA ::qcore::simd::scalar_t::fma
#define QV_MUL ::qcore::simd::scalar_t::mul
#define QV_SWAP ::qcore::simd::scalar_t::swp
#define QV_ADDSUB ::qcore::simd::scalar_t::addsub
#include "qcore_simd_impl.inc"
#undef QC_NS
#undef QC_TARGET
#undef QC_W
#undef vec_t
#undef QV_LOAD
#undef QV_LOADU
#undef QV_STORE
#undef QV_STOREU
#undef QV_SET1
#undef QV_ZERO
#undef QV_FMA
#undef QV_MUL
#undef QV_SWAP
#undef QV_ADDSUB

// ---- AVX2 + FMA ------------------------------------------------------------------------------------------
#ifdef QC_HAVE_AVX2
#define QC_NS qcore::simd::k_avx2
#define QC_TARGET QC_ATTR_AVX2
#define QC_W 2
#define vec_t __m256d
#define QV_LOAD _mm256_load_pd
#define QV_LOADU _mm256_loadu_pd
#define QV_STORE _mm256_store_pd
#define QV_STOREU _mm256_storeu_pd
#define QV_SET1 _mm256_set1_pd
#define QV_ZERO _mm256_setzero_pd
#define QV_FMA _mm256_fmadd_pd
#define QV_MUL _mm256_mul_pd
#define QV_SWAP(x) _mm256_permute_pd((x), 0x5)
#define QV_ADDSUB _mm256_addsub_pd
#include "qcore_simd_impl.inc"
#undef QC_NS
#undef QC_TARGET
#undef QC_W
#undef vec_t
#undef QV_LOAD
#undef QV_LOADU
#undef QV_STORE
#undef QV_STOREU
#undef QV_SET1
#undef QV_ZERO
#undef QV_FMA
#undef QV_MUL
#undef QV_SWAP
#undef QV_ADDSUB
#endif

// ---- AVX-512F --------------------------------------------------------------------------------------------
#ifdef QC_HAVE_AVX512
#define QC_NS qcore::simd::k_avx512
#define QC_TARGET QC_ATTR_AVX512
#define QC_W 4
#define vec_t __m512d
#define QV_LOAD _mm512_load_pd
#define QV_LOADU _mm512_loadu_pd
#define QV_STORE _mm512_store_pd
#define QV_STOREU _mm512_storeu_pd
#define QV_SET1 _mm512_set1_pd
#define QV_ZERO _mm512_setzero_pd
#define QV_FMA _mm512_fmadd_pd
#define QV_MUL _mm512_mul_pd
#define QV_SWAP(x) _mm512_permute_pd((x), 0x55)
#define QV_ADDSUB(a, b) _mm512_fmaddsub_pd((a), _mm512_set1_pd(1.0), (b))
#include "qcore_simd_impl.inc"
#undef QC_NS
#undef QC_TARGET
#undef QC_W
#undef vec_t
#undef QV_LOAD
#undef QV_LOADU
#undef QV_STORE
#undef QV_STOREU
#undef QV_SET1
#undef QV_ZERO
#undef QV_FMA
#undef QV_MUL
#undef QV_SWAP
#undef QV_ADDSUB
#endif

namespace qcore {
namespace simd {

enum Level { SCALAR = 0, AVX2 = 1, AVX512 = 2 };

inline int detect_level() {
#if defined(QC_HAVE_AVX512) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return AVX512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return AVX2;
    return SCALAR;
#elif defined(QC_HAVE_AVX2)
    return AVX2;
#else
    return SCALAR;
#endif
}

inline int& forced_level() { static int lv = -1; return lv; }
inline int active_level() {
    static const int hw = detect_level();
    return forced_level() < 0 ? hw : std::min(forced_level(), hw);
}
inline const char* level_name(int lv) { return lv == AVX512 ? "avx512" : (lv == AVX2 ? "avx2" : "scalar"); }

inline void run_gate(cd* psi, int nbits, const Gate& g, int level) {
    if (g.diag) {
#ifdef QC_HAVE_AVX512
        if (level >= AVX512 && nbits >= 2) { k_avx512::diagonal(psi, nbits, g.pos, g.k, g.table.data()); return; }
#endif
#ifdef QC_HAVE_AVX2
        if (level >= AVX2 && nbits >= 1) { k_avx2::diagonal(psi, nbits, g.pos, g.k, g.table.data()); return; }
#endif
        k_scalar::diagonal(psi, nbits, g.pos, g.k, g.table.data());
        return;
    }
#ifdef QC_HAVE_AVX512
    if (level >= AVX512 && k_avx512::dense(psi, nbits, g)) return;
#endif
#ifdef QC_HAVE_AVX2
    if (level >= AVX2 && k_avx2::dense(psi, nbits, g)) return;
#endif
    (void)level;
    k_scalar::dense(psi, nbits, g);
}

}  // namespace simd
}  // namespace qcore
