/* qkernels.c -- optional native (C, OpenMP) statevector kernels.
   Built on demand by core_engine/kernels.py; if no compiler is available the
   engine silently uses its pure-NumPy path. No external libraries. */
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define QK_EXPORT __declspec(dllexport)
#else
#define QK_EXPORT
#endif

#define REAL double
#define SUF _d
#include "qk_impl.h"
#undef REAL
#undef SUF
#undef CAT_
#undef CAT
#undef FN

#define REAL float
#define SUF _f
#include "qk_impl.h"

QK_EXPORT void qk_set_threads(int t)
{
#ifdef _OPENMP
    if (t > 0) omp_set_num_threads(t);
#else
    (void)t;
#endif
}

QK_EXPORT int qk_max_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
