// qcore_noise.hpp -- Kraus noise operators in C++/Eigen: T1/T2 thermal relaxation, depolarizing gate errors
// (average-gate-infidelity parameterised), density-matrix channel application, readout bit flips, plus the
// batched BB84 prepare/measure kernel.
//
// The builders reproduce noise_channel/kraus.py operator-for-operator (same ordering, same formulas), so the
// NumPy and C++ backends compute the SAME channel from the SAME calibration numbers
// (noise_channel/hardware_presets.json):
//     populations relax as exp(-t/T1), coherences as exp(-t/T2)      -> thermal_relaxation_kraus
//     depolarizing lambda = error * d / (d - 1)                        -> depolarizing_kraus
//     readout: symmetric bit flip with probability readout_error       -> readout_probs / flip_bits
#pragma once
#include "qcore_common.hpp"
#include "qcore_statevector.hpp"

namespace qcore {
namespace noise {

using KrausList = std::vector<CMatRM>;

inline py::array_t<cd> to_array(const KrausList& ops) {
    if (ops.empty()) fail("empty Kraus list");
    const py::ssize_t nk = static_cast<py::ssize_t>(ops.size());
    const py::ssize_t d = ops[0].rows();
    py::array_t<cd> out(std::vector<py::ssize_t>{nk, d, d});
    cd* p = out.mutable_data();
    for (py::ssize_t k = 0; k < nk; ++k) {
        RMap(p + k * d * d, d, d) = ops[static_cast<size_t>(k)];
    }
    return out;
}

inline CMatRM mat2(cd a, cd b, cd c, cd d) { CMatRM m(2, 2); m << a, b, c, d; return m; }

inline KrausList generalized_amplitude_damping(double g, double pe) {
    if (!(g >= 0 && g <= 1 && pe >= 0 && pe <= 1)) fail("gamma and p_excited must be in [0, 1]");
    const double a = std::sqrt(1 - pe), b = std::sqrt(pe);
    KrausList all{
        a * mat2(1, 0, 0, std::sqrt(1 - g)),
        a * mat2(0, std::sqrt(g), 0, 0),
        b * mat2(std::sqrt(1 - g), 0, 0, 1),
        b * mat2(0, 0, std::sqrt(g), 0)};
    KrausList out;
    for (auto& K : all) if (K.cwiseAbs().maxCoeff() > 0) out.push_back(K);
    return out;
}

inline KrausList compose(const KrausList& first, const KrausList& second) {     // first, then second
    KrausList out;
    for (const auto& A : first) for (const auto& B : second) out.push_back(B * A);
    return out;
}

inline KrausList phase_flip(double p) {                                          // pauli_channel({"Z": p})
    if (p < 0 || p > 1 + 1e-12) fail("Pauli probabilities must be >= 0 and sum to <= 1");
    KrausList out;
    const double pI = 0.0 + (1 - p);
    if (pI > 0) out.push_back(std::sqrt(pI) * CMatRM::Identity(2, 2));
    if (p > 0) out.push_back(std::sqrt(p) * mat2(1, 0, 0, -1));
    return out;
}

inline py::array_t<cd> thermal_relaxation(double t1, double t2, double t, double p_excited) {
    if (t < 0) fail("duration must be >= 0");
    if (t == 0 || (std::isinf(t1) && std::isinf(t2))) return to_array({CMatRM::Identity(2, 2)});
    if (t2 > 2 * t1 * (1 + 1e-9)) fail("unphysical: T2 > 2*T1");
    const double gamma = std::isinf(t1) ? 0.0 : -std::expm1(-t / t1);               // 1 - exp(-t/T1)
    double one_minus_f;
    if (std::isinf(t2)) one_minus_f = 1.0;
    else {
        const double expo = -t / t2 + (std::isinf(t1) ? 0.0 : t / (2.0 * t1));         // ln( exp(-t/T2)/sqrt(1-gamma) )
        one_minus_f = -std::expm1(std::min(expo, 0.0));
    }
    KrausList chan = (gamma > 0 || p_excited > 0) ? generalized_amplitude_damping(gamma, p_excited)
                                                  : KrausList{CMatRM::Identity(2, 2)};
    const double p_z = one_minus_f / 2;
    if (p_z > 0) chan = compose(chan, phase_flip(p_z));
    return to_array(chan);
}

inline CMatRM pauli(char c) {
    switch (c) {
        case 'I': return CMatRM::Identity(2, 2);
        case 'X': return mat2(0, 1, 1, 0);
        case 'Y': return mat2(0, cd(0, -1), cd(0, 1), 0);
        default:  return mat2(1, 0, 0, -1);
    }
}

// rho -> (1-lam) rho + lam I/d, as Pauli-Kraus operators in itertools.product("IXYZ") order
inline py::array_t<cd> depolarizing(double lam, int nq) {
    if (nq < 1 || nq > 3) fail("depolarizing: nq must be 1..3");
    const int d2 = 1 << (2 * nq);
    if (!(lam >= 0 && lam <= static_cast<double>(d2) / (d2 - 1) + 1e-12)) fail("depolarizing parameter out of range");
    const double each = lam / d2;
    double total = 0.0;
    for (int i = 0; i < d2 - 1; ++i) total += each;                                   // same summation as the NumPy dict sum
    if (total > 1 + 1e-12) fail("Pauli probabilities must be >= 0 and sum to <= 1");
    static const char L[4] = {'I', 'X', 'Y', 'Z'};
    KrausList out;
    for (int idx = 0; idx < d2; ++idx) {
        std::vector<char> lab(static_cast<size_t>(nq));
        for (int q = 0; q < nq; ++q) lab[static_cast<size_t>(q)] = L[(idx >> (2 * (nq - 1 - q))) & 3];
        const bool ident = (idx == 0);
        const double p = ident ? (0.0 + (1 - total)) : each;
        if (!(p > 0)) continue;
        CMatRM m = CMatRM::Ones(1, 1);
        for (char c : lab) {
            const CMatRM P = pauli(c);
            CMatRM k(m.rows() * 2, m.cols() * 2);
            for (Eigen::Index i = 0; i < m.rows(); ++i)
                for (Eigen::Index j = 0; j < m.cols(); ++j) k.block(i * 2, j * 2, 2, 2) = m(i, j) * P;
            m = std::move(k);
        }
        out.push_back(std::sqrt(p) * m);
    }
    return to_array(out);
}

// ---- density matrix (flat 4^n array, index = ket * 2^n + bra) -------------------------------------------
inline cd* dm_ptr(ArrStrict& a, int n) {
    if (n < 1 || n > 13) fail("density matrix: n_qubits must be in [1, 13]");
    if (a.ndim() != 1 || static_cast<u64>(a.shape(0)) != (1ULL << (2 * n)))
        fail("density matrix must be a flat complex128 array of length 4**n");
    return a.mutable_data();
}

inline void dm_unitary(ArrStrict rho, Arr U, std::vector<int> qs, int n) {
    cd* r = dm_ptr(rho, n);
    check_qubits(qs, n, 4, "dm_unitary");
    const CMatRM G = sv::gate_matrix(U, 1 << static_cast<int>(qs.size()), "dm_unitary");
    const CMatRM Gc = G.conjugate();
    std::vector<int> bra;
    for (int q : qs) bra.push_back(n + q);
    py::gil_scoped_release nogil;
    sv::kernel_kq(r, 2 * n, G, qs);                                                   // U on the ket indices
    sv::kernel_kq(r, 2 * n, Gc, bra);                                                 // conj(U) on the bra indices
}

// rho -> sum_k K rho K^dagger, applied IN PLACE as one superoperator S = sum_k K (x) conj(K) on the
// (ket, bra) index pair: no per-Kraus copies of rho, so memory stays at 1x 4^n.
inline void dm_channel(ArrStrict rho, Arr ops, std::vector<int> qs, int n) {
    cd* r = dm_ptr(rho, n);
    check_qubits(qs, n, 4, "dm_channel");
    const int k = static_cast<int>(qs.size());
    const int d = 1 << k;
    if (ops.ndim() != 3 || ops.shape(1) != d || ops.shape(2) != d) fail("dm_channel: ops must have shape (nk, 2**k, 2**k)");
    CMatRM S = CMatRM::Zero(d * d, d * d);
    for (py::ssize_t i = 0; i < ops.shape(0); ++i) {
        CRMap K(ops.data() + i * d * d, d, d);
        for (int a = 0; a < d; ++a) for (int b = 0; b < d; ++b)
            S.block(a * d, b * d, d, d) += K(a, b) * K.conjugate();
    }
    std::vector<int> all = qs;
    for (int q : qs) all.push_back(n + q);
    py::gil_scoped_release nogil;
    sv::kernel_kq(r, 2 * n, S, all);
}

inline py::array_t<double> dm_probabilities(ArrStrict rho, int n) {
    const cd* r = dm_ptr(rho, n);
    const i64 dim = 1LL << n;
    py::array_t<double> out(static_cast<py::ssize_t>(dim));
    double* o = out.mutable_data();
    for (i64 i = 0; i < dim; ++i) o[i] = r[i * dim + i].real();
    return out;
}

inline double dm_purity(ArrStrict rho, int n) {                                         // Re tr(rho^2) = Re sum_ij rho_ij rho_ji
    const cd* r = dm_ptr(rho, n);
    const i64 dim = 1LL << n;
    double acc = 0.0;
    #pragma omp parallel for reduction(+:acc) schedule(static) if (dim >= 256)
    for (i64 i = 0; i < dim; ++i) {
        cd row = 0;
        for (i64 j = 0; j < dim; ++j) row += r[i * dim + j] * r[j * dim + i];
        acc += row.real();
    }
    return acc;
}

inline double dm_fidelity_pure(ArrStrict rho, Arr psi, int n) {                         // <psi|rho|psi>
    const cd* r = dm_ptr(rho, n);
    const i64 dim = 1LL << n;
    if (psi.ndim() != 1 || psi.shape(0) != dim) fail("psi must have length 2**n");
    CRMap R(r, dim, dim);
    Eigen::Map<const CVec> v(psi.data(), dim);
    return (v.adjoint() * (R * v))(0, 0).real();
}

// ---- readout -------------------------------------------------------------------------------------------------
// probs (length 2^n) <- confusion matrices applied qubit by qubit, in place.  A[read,true] = [[1-p01, p10],[p01, 1-p10]]
inline void readout_probs(py::array_t<double, py::array::c_style> probs, py::array_t<double, py::array::c_style | py::array::forcecast> p01,
                          py::array_t<double, py::array::c_style | py::array::forcecast> p10, int n) {
    if (n < 1 || n > 40) fail("readout_probs: n out of range");
    if (probs.ndim() != 1 || static_cast<u64>(probs.shape(0)) != (1ULL << n)) fail("probs must have length 2**n");
    if (p01.shape(0) != n || p10.shape(0) != n) fail("p01 / p10 must have one entry per qubit");
    double* p = probs.mutable_data();
    for (int q = 0; q < n; ++q) {
        const double a = p01.data()[q], b = p10.data()[q];
        if (!(a >= 0 && a <= 1 && b >= 0 && b <= 1)) fail("readout probabilities must be in [0, 1]");
        const u64 bit = bit_of(q, n);
        const u64 half = 1ULL << (n - 1), low = bit - 1;
        for (u64 k = 0; k < half; ++k) {
            const u64 i0 = ((k & ~low) << 1) | (k & low), i1 = i0 | bit;
            const double x0 = p[i0], x1 = p[i1];
            p[i0] = (1 - a) * x0 + b * x1;
            p[i1] = a * x0 + (1 - b) * x1;
        }
    }
}

// bits (shots, n) uint8 in place: flip qubit q with P(0->1)=p01, P(1->0)=p10 using pre-drawn uniforms u (shots)
inline void flip_bits(py::array_t<std::uint8_t, py::array::c_style> bits, int q, py::array_t<double, py::array::c_style | py::array::forcecast> u,
                      double p01, double p10) {
    if (bits.ndim() != 2) fail("bits must be 2-D (shots, n)");
    const i64 shots = bits.shape(0), n = bits.shape(1);
    if (q < 0 || q >= n) fail("flip_bits: qubit out of range");
    if (u.ndim() != 1 || u.shape(0) != shots) fail("flip_bits: u must have one entry per shot");
    std::uint8_t* b = bits.mutable_data();
    const double* uu = u.data();
    for (i64 s = 0; s < shots; ++s) {
        std::uint8_t& v = b[s * n + q];
        const bool flip = (v == 0) ? (uu[s] < p01) : (uu[s] < p10);
        if (flip) v = static_cast<std::uint8_t>(1 - v);
    }
}

// ---- BB84 -----------------------------------------------------------------------------------------------------
// One-qubit statevector evolution for every transmission: prepare |bit> in `basis`, optional intercept-resend,
// Bob's basis rotation + projective measurement. Uniform draws are supplied by the caller in the SAME order the
// Python loop consumes them, so results are bit-identical to the pure-Python protocol for the same seed.
inline py::array_t<std::int64_t> bb84_bob_bits(ArrI alice_bits, ArrI alice_bases, ArrI bob_bases, ArrI eve_bases,
                                               ArrD u, bool eavesdropper) {
    const i64 N = alice_bits.shape(0);
    if (alice_bits.ndim() != 1 || alice_bases.shape(0) != N || bob_bases.shape(0) != N) fail("bb84: array length mismatch");
    if (eavesdropper && (eve_bases.ndim() != 1 || eve_bases.shape(0) != N)) fail("bb84: eve_bases length mismatch");
    const i64 cols = eavesdropper ? 2 : 1;
    if (u.ndim() != 2 || u.shape(0) != N || u.shape(1) != cols) fail("bb84: uniforms must have shape (N, 1 or 2)");
    const double h = 1.0 / std::sqrt(2.0);
    const std::int64_t *ab = alice_bits.data(), *aB = alice_bases.data(), *bB = bob_bases.data();
    const std::int64_t* eB = eavesdropper ? eve_bases.data() : nullptr;
    const double* U = u.data();
    py::array_t<std::int64_t> out(static_cast<py::ssize_t>(N));
    std::int64_t* o = out.mutable_data();

    auto prepare = [&](std::int64_t bit, std::int64_t basis, cd& a, cd& b) {
        a = 1.0; b = 0.0;
        if (bit) { const cd t = a; a = b; b = t; }                                     // X
        if (basis) { const cd x = a, y = b; a = h * x + h * y; b = h * x - h * y; }    // H
    };
    auto measure = [&](std::int64_t basis, cd& a, cd& b, double ur) -> std::int64_t {
        if (basis) { const cd x = a, y = b; a = h * x + h * y; b = h * x - h * y; }
        const double p0 = std::norm(a), p1 = std::norm(b);
        const std::int64_t outcome = (ur < p1 / (p0 + p1)) ? 1 : 0;
        if (outcome) { a = 0.0; b /= std::sqrt(p1); } else { b = 0.0; a /= std::sqrt(p0); }
        return outcome;
    };
    py::gil_scoped_release nogil;
    #pragma omp parallel for schedule(static) if (N >= 4096)
    for (i64 i = 0; i < N; ++i) {
        cd a, b;
        prepare(ab[i], aB[i], a, b);
        if (eavesdropper) {
            const std::int64_t eb = measure(eB[i], a, b, U[i * 2 + 0]);
            prepare(eb, eB[i], a, b);
            o[i] = measure(bB[i], a, b, U[i * 2 + 1]);
        } else {
            o[i] = measure(bB[i], a, b, U[i]);
        }
    }
    return out;
}

}  // namespace noise
}  // namespace qcore
