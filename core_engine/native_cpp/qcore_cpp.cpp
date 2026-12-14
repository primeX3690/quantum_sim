// qcore_cpp.cpp -- C++17 / Eigen / OpenMP compute core for my_quantum_core, exposed with pybind11.
//
//   statevector   apply_1q / apply_2q / apply_kq, pauli_expectation, pauli_rotate, sv_kraus_weights
//   MPS           mps_apply_2q (contract -> gate -> truncated SVD, fused), mps_move_center (QR gauge),
//                 mps_overlap / mps_expectation_1q / mps_amplitude / mps_to_statevector,
//                 mps_canonical_copy + mps_sample (perfect sampling), mps_bond_singular_values, Kraus jumps
//   noise         thermal_relaxation_kraus, depolarizing_kraus, dm_unitary / dm_channel (in place),
//                 readout_probs, flip_bits
//   QKD           bb84_bob_bits (batched one-qubit prepare/measure)
//   generic       svd_truncated, contract_two_site
//
// Convention (identical to the Python engine): qubit 0 is the MOST significant bit of the amplitude index.
// Build: python build_cpp.py | pip install . | cmake (see CMakeLists.txt). Needs pybind11 + Eigen 3.3+.
#include "qcore_common.hpp"
#include "qcore_statevector.hpp"
#include "qcore_mps.hpp"
#include "qcore_noise.hpp"
#include "qcore_stabilizer.hpp"
#include "qcore_fusion.hpp"
#include "qcore_lindblad.hpp"

#ifndef QCORE_VERSION
#define QCORE_VERSION "3.4.0"
#endif

using namespace qcore;

// Truncated SVD: (U, S, Vh) keeping at most max_rank values, dropping s_i^2 <= cutoff * sum(s^2).
static py::tuple svd_truncated(Arr a, int max_rank, double cutoff) {
    if (a.ndim() != 2 || a.shape(0) < 1 || a.shape(1) < 1) fail("svd_truncated: matrix must be 2-D and non-empty");
    if (cutoff < 0) fail("svd_truncated: cutoff must be >= 0");
    const int m = static_cast<int>(a.shape(0)), nn = static_cast<int>(a.shape(1));
    const CMat M = CRMap(a.data(), m, nn);                                  // column-major copy for the solver
    Eigen::BDCSVD<CMat> svd;
    {
        py::gil_scoped_release nogil;
        svd.compute(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    }
    const RVec& sv = svd.singularValues();
    double tot = 0;
    for (Eigen::Index i = 0; i < sv.size(); ++i) tot += sv(i) * sv(i);
    int keep = 0;
    for (Eigen::Index i = 0; i < sv.size(); ++i) if (sv(i) * sv(i) > cutoff * tot) ++keep;
    keep = std::max(1, keep);
    if (max_rank > 0) keep = std::min(keep, max_rank);
    keep = std::min<int>(keep, static_cast<int>(sv.size()));
    py::array_t<cd> U({m, keep}), Vh({keep, nn});
    py::array_t<double> S(keep);
    RMap(U.mutable_data(), m, keep) = svd.matrixU().leftCols(keep);
    RMap(Vh.mutable_data(), keep, nn) = svd.matrixV().leftCols(keep).adjoint();
    std::memcpy(S.mutable_data(), sv.data(), sizeof(double) * static_cast<size_t>(keep));
    return py::make_tuple(U, S, Vh);
}

// theta[(l,s),(s2,r)] = sum_m A[l,s,m] B[m,s2,r]   (zero-copy inputs, result written in place)
static py::array_t<cd> contract_two_site(Arr A, Arr B) {
    if (A.ndim() != 3 || B.ndim() != 3 || A.shape(2) != B.shape(0)) fail("contract_two_site: bad shapes");
    const i64 l = A.shape(0), s = A.shape(1), m = A.shape(2), s2 = B.shape(1), r = B.shape(2);
    py::array_t<cd> out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(l * s), static_cast<py::ssize_t>(s2 * r)});
    RMap Om(out.mutable_data(), l * s, s2 * r);
    CRMap Am(A.data(), l * s, m), Bm(B.data(), m, s2 * r);
    { py::gil_scoped_release nogil; Om.noalias() = Am * Bm; }
    return out;
}

static int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
static void set_threads(int t) {
#ifdef _OPENMP
    if (t > 0) omp_set_num_threads(t);
#else
    (void)t;
#endif
}

PYBIND11_MODULE(_qcore_cpp, m) {
    m.doc() = "C++17/Eigen/OpenMP compute core for my_quantum_core";
    m.attr("__version__") = QCORE_VERSION;
    m.attr("has_openmp") = py::bool_(
#ifdef _OPENMP
        true
#else
        false
#endif
    );
    m.attr("features") = py::make_tuple("statevector", "pauli", "mps", "noise", "bb84", "stabilizer", "damping", "crosstalk", "fusion", "lindblad");

    // generic
    m.def("svd_truncated", &svd_truncated, "truncated SVD via Eigen BDCSVD");
    m.def("contract_two_site", &contract_two_site, "A(l,s,m) B(m,s2,r) -> (l*s, s2*r)");
    m.def("max_threads", &max_threads);
    m.def("set_threads", &set_threads);

    // statevector
    // noconvert on every in-place buffer: otherwise pybind11 silently copies a wrong-dtype or strided array,
    // mutates the temporary and the caller's data never changes.
    m.def("apply_1q", &sv::apply_1q, "in-place 1-qubit gate", py::arg("state").noconvert(), py::arg("gate"), py::arg("q"), py::arg("n"));
    m.def("apply_2q", &sv::apply_2q, "in-place 2-qubit gate on any pair", py::arg("state").noconvert(), py::arg("gate"),
          py::arg("q0"), py::arg("q1"), py::arg("n"));
    m.def("apply_kq", &sv::apply_kq, "in-place k-qubit gate (k<=8)", py::arg("state").noconvert(), py::arg("gate"),
          py::arg("qubits"), py::arg("n"));
    m.def("pauli_expectation", &sv::pauli_expectation, "real <psi|P_t|psi> for many Pauli strings");
    m.def("pauli_rotate", &sv::pauli_rotate, "in-place exp(-i theta P)", py::arg("state").noconvert(), py::arg("xmask"),
          py::arg("zmask"), py::arg("ny"), py::arg("theta"), py::arg("n"));
    m.def("sv_kraus_weights", &sv::kraus_weights, "||K_k psi||^2 for k-qubit Kraus operators (no state copy)");

    // v3.4 gate fusion + cache-blocked execution
    m.def("run_fused", &fusion::run_fused, "fuse + cache-block a gate list and apply it in place",
          py::arg("state").noconvert(), py::arg("gates"), py::arg("n"), py::arg("max_fused") = 3,
          py::arg("block_bits") = 14, py::arg("high_bits") = 7);
    m.def("fuse_program", &fusion::fuse_program, "fused gate list as (matrix, qubits) pairs", py::arg("gates"),
          py::arg("n"), py::arg("max_fused") = 3, py::arg("max_diag") = 8);
    m.def("aligned_zeros", &fusion::aligned_zeros, "64-byte aligned zero vector (complex128)");
    m.def("simd_level", [] { return std::string(simd::level_name(simd::active_level())); });
    m.def("set_simd_level", [](const std::string& s) {
        if (s == "auto") simd::forced_level() = -1;
        else if (s == "scalar") simd::forced_level() = simd::SCALAR;
        else if (s == "avx2") simd::forced_level() = simd::AVX2;
        else if (s == "avx512") simd::forced_level() = simd::AVX512;
        else fail("simd level must be auto, scalar, avx2 or avx512");
    });
    m.def("mps_run_program", &mps::run_program, "apply a whole 1q/2q program to an MPS");

    // v3.4 open quantum systems
    lindblad::bind(m);

    // MPS
    m.def("mps_apply_1q", [](py::list L, int q, Arr g) { mps::apply_1q(L, q, g); }, "in-place single-site gate on an MPS list");
    m.def("mps_move_center", [](py::list L, int c, int t) { return mps::move_center(L, c, t); }, "QR gauge sweep, returns new centre");
    m.def("mps_apply_2q", &mps::apply_2q, "two-qubit gate on any pair: SWAP routing + fused contract/SVD/truncate");
    m.def("mps_overlap", [](py::list a, py::list b) { return mps::overlap(a, b, nullptr, -1); }, "<b|a>");
    m.def("mps_expectation_1q", [](py::list a, Arr op, int q) {
        if (op.ndim() != 2 || op.shape(0) != 2 || op.shape(1) != 2) fail("operator must be 2x2");
        if (q < 0 || q >= static_cast<int>(py::len(a))) fail("qubit out of range");
        return mps::overlap(a, a, &op, q);
    }, "<psi|op_q|psi>");
    m.def("mps_amplitude", [](py::list a, std::string bits) { return mps::amplitude(a, bits); }, "<bitstring|psi>");
    m.def("mps_to_statevector", [](py::list a) { return mps::to_statevector(a); }, "dense vector (verification only)");
    m.def("mps_canonical_copy", [](py::list a) { return mps::canonical_copy(a); }, "right-canonical deep copy");
    m.def("mps_sample", [](py::list a, ArrD u) { return mps::sample(a, u); }, "perfect sampling from a right-canonical MPS");
    m.def("mps_bond_singular_values", [](py::list a, int bond) { return mps::bond_singular_values(a, bond); }, "Schmidt values across a cut");
    m.def("mps_kraus_weights", [](py::list a, int q, Arr ops) { return mps::kraus_weights(a, q, ops); }, "||K_k T_q||^2");
    m.def("mps_site_norm2", [](py::list a, int q) { return mps::site_norm2(a, q); });
    m.def("mps_apply_1q_scaled", [](py::list a, int q, Arr K, double s) { mps::apply_1q_scaled(a, q, K, s); });

    // noise
    m.def("thermal_relaxation_kraus", &noise::thermal_relaxation, "T1/T2 Kraus operators (nk,2,2)");
    m.def("depolarizing_kraus", &noise::depolarizing, "depolarizing Pauli-Kraus operators (nk,d,d)");
    m.def("dm_unitary", &noise::dm_unitary, "rho -> U rho U^dagger in place", py::arg("rho").noconvert(), py::arg("U"),
          py::arg("qubits"), py::arg("n"));
    m.def("dm_channel", &noise::dm_channel, "rho -> sum_k K rho K^dagger in place (superoperator)", py::arg("rho").noconvert(),
          py::arg("ops"), py::arg("qubits"), py::arg("n"));
    m.def("dm_probabilities", &noise::dm_probabilities);
    m.def("dm_purity", &noise::dm_purity);
    m.def("dm_fidelity_pure", &noise::dm_fidelity_pure);
    m.def("readout_probs", &noise::readout_probs, "apply per-qubit confusion matrices to a probability vector in place",
          py::arg("probs").noconvert(), py::arg("p01"), py::arg("p10"), py::arg("n"));
    m.def("flip_bits", &noise::flip_bits, "readout bit flips on sampled bitstrings", py::arg("bits").noconvert(), py::arg("q"),
          py::arg("u"), py::arg("p01"), py::arg("p10"));

    // v3.3 damping + ZZ crosstalk
    m.def("amplitude_damping_kraus", &noise::amplitude_damping_kraus, "K0,K1 of amplitude damping(gamma)");
    m.def("phase_damping_kraus", &noise::phase_damping_kraus, "K0,K1 of phase damping(lambda)");
    m.def("t1t2_damping_kraus", &noise::t1t2_damping_kraus, "T1/T2 idle channel = amplitude damping then pure dephasing");
    m.def("damping_parameters", &noise::damping_parameters, "(gamma, lambda) for (T1, T2, t)");
    m.def("zz_crosstalk_sv", &noise::zz_crosstalk_sv, "in-place prod exp(-i phi/4 ZZ) on a statevector",
          py::arg("state").noconvert(), py::arg("n"), py::arg("qa"), py::arg("qb"), py::arg("phi"));
    m.def("zz_crosstalk_dm", &noise::zz_crosstalk_dm, "in-place D rho D^dagger for the ZZ unitary",
          py::arg("rho").noconvert(), py::arg("n"), py::arg("qa"), py::arg("qb"), py::arg("phi"));

    // v3.3 stabilizer (Clifford tableau)
    py::class_<stab::Tableau>(m, "Tableau")
        .def(py::init<int>())
        .def_property_readonly("n", [](const stab::Tableau& t) { return t.n; })
        .def("reset", &stab::Tableau::reset_all)
        .def("h", &stab::Tableau::h).def("s", &stab::Tableau::s).def("sdg", &stab::Tableau::sdg)
        .def("x", &stab::Tableau::xgate).def("y", &stab::Tableau::ygate).def("z", &stab::Tableau::zgate)
        .def("cx", &stab::Tableau::cx).def("cz", &stab::Tableau::cz).def("swap", &stab::Tableau::swap)
        .def("measure", [](stab::Tableau& t, int a, u64 seed) { stab::SplitMix64 r(seed); bool det = false;
                                                                  int o = t.measure(a, r, &det); return py::make_tuple(o, det); },
             py::arg("qubit"), py::arg("seed"))
        .def("peek_z", &stab::Tableau::peek_z)
        .def("stabilizers", &stab::Tableau::stabilizers)
        .def("destabilizers", &stab::Tableau::destabilizers);
    m.def("stab_run", &stab::run_circuit, "run an instruction table for many shots -> (shots, n_meas) uint8 records");

    // QKD
    m.def("bb84_bob_bits", &noise::bb84_bob_bits, "batched BB84 prepare / intercept-resend / measure");
}
