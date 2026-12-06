// qcore_statevector.hpp -- in-place gate multiplication on a dense statevector (and, through the
// vectorisation trick, on density matrices), Pauli kernels and Kraus-trajectory weights.
#pragma once
#include "qcore_common.hpp"

namespace qcore {
namespace sv {

inline cd* state_ptr(ArrStrict& a, int n) {
    if (n < 1 || n > 40) fail("n_qubits must be in [1, 40]");
    if (a.ndim() != 1 || static_cast<u64>(a.shape(0)) != (1ULL << n))
        fail("state must be a 1-D complex128 array of length 2**n");
    return a.mutable_data();
}

// ---- raw kernels (pointer + n, already validated) --------------------------------------------------
inline void kernel_1q(cd* s, int n, const cd g[4], int q) {
    const u64 bit = bit_of(q, n), half = 1ULL << (n - 1), low = bit - 1;
    const cd g00 = g[0], g01 = g[1], g10 = g[2], g11 = g[3];
    #pragma omp parallel for schedule(static) if (n >= kParallelQubits)
    for (i64 k = 0; k < static_cast<i64>(half); ++k) {
        const u64 i0 = ((static_cast<u64>(k) & ~low) << 1) | (static_cast<u64>(k) & low);
        const u64 i1 = i0 | bit;
        const cd a = s[i0], b = s[i1];
        s[i0] = g00 * a + g01 * b;
        s[i1] = g10 * a + g11 * b;
    }
}

inline void kernel_2q(cd* s, int n, const cd g[16], int q0, int q1) {
    const u64 b0 = bit_of(q0, n), b1 = bit_of(q1, n);
    const u64 lo = std::min(b0, b1), hi = std::max(b0, b1);
    const u64 quarter = 1ULL << (n - 2);
    #pragma omp parallel for schedule(static) if (n >= kParallelQubits)
    for (i64 k = 0; k < static_cast<i64>(quarter); ++k) {
        u64 x = static_cast<u64>(k);
        x = ((x & ~(lo - 1)) << 1) | (x & (lo - 1));          // open a hole at the low bit
        x = ((x & ~(hi - 1)) << 1) | (x & (hi - 1));          // open a hole at the high bit
        const u64 idx[4] = {x, x | b1, x | b0, x | b0 | b1};  // |q0 q1> = 00,01,10,11
        const cd v[4] = {s[idx[0]], s[idx[1]], s[idx[2]], s[idx[3]]};
        for (int r = 0; r < 4; ++r)
            s[idx[r]] = g[r * 4 + 0] * v[0] + g[r * 4 + 1] * v[1] + g[r * 4 + 2] * v[2] + g[r * 4 + 3] * v[3];
    }
}

// General k-qubit gate, G is dim x dim row-major, qubits[0] = most significant bit of the gate index.
inline void kernel_kq(cd* s, int n, const CMatRM& G, const std::vector<int>& qubits) {
    const int k = static_cast<int>(qubits.size());
    const int dim = 1 << k;
    std::vector<u64> off(static_cast<size_t>(dim));
    std::vector<int> pos(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) pos[static_cast<size_t>(i)] = n - 1 - qubits[static_cast<size_t>(i)];
    for (int m = 0; m < dim; ++m) {
        u64 o = 0;
        for (int i = 0; i < k; ++i)
            if (m & (1 << (k - 1 - i))) o |= 1ULL << pos[static_cast<size_t>(i)];
        off[static_cast<size_t>(m)] = o;
    }
    std::sort(pos.begin(), pos.end());
    const u64 groups = 1ULL << (n - k);
    #pragma omp parallel if (n >= kParallelQubits)
    {
        CVec v(dim), w(dim);
        #pragma omp for schedule(static)
        for (i64 gi = 0; gi < static_cast<i64>(groups); ++gi) {
            u64 x = static_cast<u64>(gi);
            for (int p : pos) {                                  // ascending: open holes one by one
                const u64 lowm = (1ULL << p) - 1;
                x = ((x & ~lowm) << 1) | (x & lowm);
            }
            for (int m = 0; m < dim; ++m) v(m) = s[x | off[static_cast<size_t>(m)]];
            w.noalias() = G * v;
            for (int m = 0; m < dim; ++m) s[x | off[static_cast<size_t>(m)]] = w(m);
        }
    }
}

inline CMatRM gate_matrix(const Arr& gate, int dim, const char* what) {
    if (gate.ndim() != 2 || gate.shape(0) != dim || gate.shape(1) != dim)
        fail(std::string(what) + ": gate must be " + std::to_string(dim) + "x" + std::to_string(dim));
    return CRMap(gate.data(), dim, dim);
}

// ---- python-facing -----------------------------------------------------------------------------------
inline void apply_1q(ArrStrict state, Arr gate, int q, int n) {
    cd* s = state_ptr(state, n);
    check_qubits({q}, n, 1, "apply_1q");
    const CMatRM G = gate_matrix(gate, 2, "apply_1q");
    const cd g[4] = {G(0, 0), G(0, 1), G(1, 0), G(1, 1)};
    py::gil_scoped_release nogil;
    kernel_1q(s, n, g, q);
}

inline void apply_2q(ArrStrict state, Arr gate, int q0, int q1, int n) {
    cd* s = state_ptr(state, n);
    check_qubits({q0, q1}, n, 2, "apply_2q");
    const CMatRM G = gate_matrix(gate, 4, "apply_2q");
    cd g[16];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) g[i * 4 + j] = G(i, j);
    py::gil_scoped_release nogil;
    kernel_2q(s, n, g, q0, q1);
}

inline void apply_kq(ArrStrict state, Arr gate, std::vector<int> qubits, int n) {
    cd* s = state_ptr(state, n);
    check_qubits(qubits, n, 8, "apply_kq");
    const CMatRM G = gate_matrix(gate, 1 << static_cast<int>(qubits.size()), "apply_kq");
    py::gil_scoped_release nogil;
    kernel_kq(s, n, G, qubits);
}

// weights[k] = || K_k |psi> ||^2 for k-qubit Kraus operators, WITHOUT touching or copying the state.
// Uses R = sum_groups v v^dagger (d x d reduced matrix) so cost is O(2^n d^2) and memory O(d^2).
inline py::array_t<double> kraus_weights(ArrStrict state, Arr ops, std::vector<int> qubits, int n) {
    cd* s = state_ptr(state, n);
    check_qubits(qubits, n, 4, "kraus_weights");
    const int k = static_cast<int>(qubits.size());
    const int dim = 1 << k;
    if (ops.ndim() != 3 || ops.shape(1) != dim || ops.shape(2) != dim) fail("kraus_weights: ops must have shape (nk, 2**k, 2**k)");
    const i64 nk = ops.shape(0);
    std::vector<u64> off(static_cast<size_t>(dim));
    std::vector<int> pos(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) pos[static_cast<size_t>(i)] = n - 1 - qubits[static_cast<size_t>(i)];
    for (int m = 0; m < dim; ++m) {
        u64 o = 0;
        for (int i = 0; i < k; ++i) if (m & (1 << (k - 1 - i))) o |= 1ULL << pos[static_cast<size_t>(i)];
        off[static_cast<size_t>(m)] = o;
    }
    std::sort(pos.begin(), pos.end());
    const i64 groups = static_cast<i64>(1ULL << (n - k));
    CMat R = CMat::Zero(dim, dim);
    {
        py::gil_scoped_release nogil;
        #pragma omp parallel if (n >= kParallelQubits)
        {
            CMat Rloc = CMat::Zero(dim, dim);
            CVec v(dim);
            #pragma omp for schedule(static) nowait
            for (i64 gi = 0; gi < groups; ++gi) {
                u64 x = static_cast<u64>(gi);
                for (int p : pos) { const u64 lowm = (1ULL << p) - 1; x = ((x & ~lowm) << 1) | (x & lowm); }
                for (int m = 0; m < dim; ++m) v(m) = s[x | off[static_cast<size_t>(m)]];
                Rloc.noalias() += v * v.adjoint();
            }
            #pragma omp critical(qcore_kraus_weights)
            R += Rloc;
        }
    }
    py::array_t<double> out(static_cast<py::ssize_t>(nk));
    double* o = out.mutable_data();
    const cd* K = ops.data();
    const size_t dd = static_cast<size_t>(dim) * static_cast<size_t>(dim);
    for (i64 i = 0; i < nk; ++i) {
        CRMap Ki(K + static_cast<size_t>(i) * dd, dim, dim);
        const CMat M = Ki.adjoint() * Ki;                        // K^dagger K
        cd acc = 0;
        for (int a = 0; a < dim; ++a) for (int b = 0; b < dim; ++b) acc += M(a, b) * R(b, a);
        o[i] = acc.real();
    }
    return out;
}

// ---- Pauli kernels -----------------------------------------------------------------------------------
inline cd i_pow(int ny) {
    switch (ny & 3) { case 0: return cd(1, 0); case 1: return cd(0, 1); case 2: return cd(-1, 0); default: return cd(0, -1); }
}

inline py::array_t<double> pauli_expectation(Arr state, py::array_t<u64, py::array::c_style | py::array::forcecast> xmasks,
                                              py::array_t<u64, py::array::c_style | py::array::forcecast> zmasks,
                                              py::array_t<int, py::array::c_style | py::array::forcecast> nys) {
    if (state.ndim() != 1) fail("pauli_expectation: state must be 1-D");
    const i64 dim = state.shape(0);
    if (dim < 1 || (dim & (dim - 1)) != 0) fail("pauli_expectation: state length must be a power of two");
    const i64 T = xmasks.shape(0);
    if (zmasks.shape(0) != T || nys.shape(0) != T) fail("pauli_expectation: mask arrays must have equal length");
    const u64 full = static_cast<u64>(dim) - 1;
    const cd* s = state.data();
    auto X = xmasks.unchecked<1>(); auto Z = zmasks.unchecked<1>(); auto Y = nys.unchecked<1>();
    for (i64 t = 0; t < T; ++t) if ((X(t) & ~full) || (Z(t) & ~full)) fail("pauli_expectation: mask exceeds register width");
    py::array_t<double> out(static_cast<py::ssize_t>(T));
    auto o = out.mutable_unchecked<1>();
    py::gil_scoped_release nogil;
    for (i64 t = 0; t < T; ++t) {
        const u64 xm = X(t), zm = Z(t);
        double re = 0.0, im = 0.0;
        #pragma omp parallel for reduction(+:re,im) schedule(static) if (dim >= (1 << 14))
        for (i64 x = 0; x < dim; ++x) {
            const double sign = (popc(static_cast<u64>(x) & zm) & 1) ? -1.0 : 1.0;
            const cd term = std::conj(s[static_cast<u64>(x) ^ xm]) * s[x] * sign;
            re += term.real(); im += term.imag();
        }
        o(t) = (i_pow(Y(t)) * cd(re, im)).real();          // Hermitian Pauli => real expectation
    }
    return out;
}

inline void pauli_rotate(ArrStrict state, u64 xmask, u64 zmask, int ny, double theta, int n) {
    cd* s = state_ptr(state, n);
    const i64 dim = 1LL << n;
    const u64 full = static_cast<u64>(dim) - 1;
    if ((xmask & ~full) || (zmask & ~full)) fail("pauli_rotate: mask exceeds register width");
    const double c = std::cos(theta), sn = std::sin(theta);
    const cd mis = cd(0, -sn);
    const cd ph = i_pow(ny);
    py::gil_scoped_release nogil;
    if (xmask == 0) {
        #pragma omp parallel for schedule(static) if (dim >= (1 << 14))
        for (i64 x = 0; x < dim; ++x) {
            const double sign = (popc(static_cast<u64>(x) & zmask) & 1) ? -1.0 : 1.0;
            s[x] *= cd(c, -sn * sign * ph.real());
        }
        return;
    }
    #pragma omp parallel for schedule(static) if (dim >= (1 << 14))
    for (i64 x = 0; x < dim; ++x) {
        const u64 y = static_cast<u64>(x) ^ xmask;
        if (static_cast<u64>(x) > y) continue;                        // each pair once
        const cd px = ph * ((popc(y & zmask) & 1) ? -1.0 : 1.0) * s[y];
        const cd py_ = ph * ((popc(static_cast<u64>(x) & zmask) & 1) ? -1.0 : 1.0) * s[x];
        s[x] = c * s[x] + mis * px;
        s[y] = c * s[y] + mis * py_;
    }
}

}  // namespace sv
}  // namespace qcore
