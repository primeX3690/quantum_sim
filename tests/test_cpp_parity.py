"""C++17/Eigen/OpenMP core vs the pure NumPy engine: every converted kernel (MPS contraction + gate + SVD
truncation, QR gauge moves, overlaps, sampling, Kraus noise operators, density-matrix channels, BB84) must give
the same mathematical output (1e-12 on primitives, 1e-10 on whole circuits). Skipped when the module is not built."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._skip import skip
from core_engine import cpp_backend as cpp
from core_engine.mps_engine import MPSState, BondGuardExceeded
from core_engine.custom_gates import gate_H, gate_CNOT, gate_RY, gate_X, gate_Z


def _need():
    if not (cpp.available() and cpp.has("mps") and cpp.has("noise")):
        skip("C++ core not built: " + cpp.info()["status"])


def _haar(d, rng):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / abs(np.diag(r)))


def _random_pair(n, depth, seed, **kw):
    rng = np.random.default_rng(seed)
    a, b = MPSState(n, engine="numpy", **kw), MPSState(n, engine="cpp", **kw)
    for _ in range(depth):
        q = int(rng.integers(n)); U = _haar(2, rng)
        a.apply_1q(U, q); b.apply_1q(U, q)
        q0, q1 = rng.choice(n, 2, replace=False); G = _haar(4, rng)
        a.apply_2q(G, int(q0), int(q1)); b.apply_2q(G, int(q0), int(q1))
    return a, b


def test_mps_random_circuits_match_numpy_engine_exactly():
    _need()
    for n, depth, seed in ((4, 12, 0), (6, 20, 1), (8, 14, 2), (9, 10, 3)):
        a, b = _random_pair(n, depth, seed)
        va, vb = a.to_statevector(), b.to_statevector()
        assert np.max(np.abs(va - vb)) < 1e-10, (n, np.max(np.abs(va - vb)))        # gauge-invariant amplitudes
        assert abs(abs(np.vdot(va, vb)) - 1) < 1e-12
        assert a.bond_dims() == b.bond_dims()
        assert abs(a.norm() - b.norm()) < 1e-12 and abs(b.norm() - 1) < 1e-10
        assert abs(a.truncation_error - b.truncation_error) < 1e-14
        assert abs(a.overlap(b)) > 1 - 1e-10 and abs(b.overlap(a) - np.conj(a.overlap(b))) < 1e-12


def test_mps_truncated_runs_agree_on_error_budget_and_fidelity_estimate():
    _need()
    a, b = _random_pair(8, 24, 7, max_bond_dim=4)
    assert a.bond_dims() == b.bond_dims()
    assert abs(a.truncation_error - b.truncation_error) < 1e-10
    assert abs(a.estimated_fidelity() - b.estimated_fidelity()) < 1e-10
    assert np.max(np.abs(a.to_statevector() - b.to_statevector())) < 1e-8      # truncation is gauge dependent only at ~1e-10


def test_mps_queries_amplitude_expectation_entropy_match():
    _need()
    a, b = _random_pair(7, 16, 11)
    for bits in ("0000000", "1010101", "1111111", "0110010"):
        assert abs(a.amplitude(bits) - b.amplitude(bits)) < 1e-12
    for q in range(7):
        for op in (gate_X(), gate_Z(), gate_H()):
            assert abs(a.expectation_1q(op, q) - b.expectation_1q(op, q)) < 1e-12
    for bond in range(6):
        assert abs(a.entanglement_entropy(bond) - b.entanglement_entropy(bond)) < 1e-10


def test_mps_sampling_is_identical_for_the_same_seed():
    _need()
    a, b = _random_pair(6, 14, 5)
    ca, cb = a.sample(2000, seed=9), b.sample(2000, seed=9)
    assert ca == cb and sum(cb.values()) == 2000
    g = MPSState(100, engine="cpp"); g.h(0)
    for i in range(99):
        g.cnot(i, i + 1)
    counts = g.sample(500, seed=1)
    assert set(counts) <= {"0" * 100, "1" * 100} and sum(counts.values()) == 500


def test_mps_100_qubit_ghz_exact_on_both_engines():
    _need()
    for eng in ("numpy", "cpp"):
        m = MPSState(100, engine=eng); m.h(0)
        for i in range(99):
            m.cnot(i, i + 1)
        a0, a1 = m.amplitude("0" * 100), m.amplitude("1" * 100)
        assert abs(abs(a0) ** 2 - 0.5) < 1e-12 and abs(abs(a1) ** 2 - 0.5) < 1e-12
        assert abs(abs((a0 + a1) / np.sqrt(2)) ** 2 - 1.0) < 1e-12 and m.max_bond() == 2


def test_mps_bond_guard_and_kraus_jump_and_errors():
    _need()
    rng = np.random.default_rng(0)
    G = _haar(4, rng)
    for eng in ("numpy", "cpp"):
        m = MPSState(6, bond_guard=1, engine=eng)
        m.h(0)
        try:
            m.cnot(0, 1)
            assert False
        except BondGuardExceeded:
            pass
    K0 = np.array([[1, 0], [0, np.sqrt(0.9)]], dtype=complex); K1 = np.array([[0, np.sqrt(0.1)], [0, 0]], dtype=complex)
    a, b = _random_pair(5, 8, 2)
    ra, rb = np.random.default_rng(4), np.random.default_rng(4)
    for q in (0, 2, 4, 1):
        assert a.apply_kraus_jump([K0, K1], q, ra) == b.apply_kraus_jump([K0, K1], q, rb)
    assert np.max(np.abs(a.to_statevector() - b.to_statevector())) < 1e-10
    for bad in (lambda: MPSState(3, engine="cpp").apply_2q(np.eye(3), 0, 1),
                lambda: MPSState(3, engine="cpp").apply_2q(np.eye(4), 0, 0),
                lambda: MPSState(3, engine="cpp").apply_2q(np.eye(4), 0, 5),
                lambda: MPSState(3, engine="cpp").apply_1q(np.eye(2), 3)):
        try:
            bad(); assert False
        except (ValueError, IndexError, RuntimeError):
            pass


def test_svd_qr_contraction_primitives_match_numpy():
    _need()
    r = np.random.default_rng(3)
    A = r.normal(size=(60, 45)) + 1j * r.normal(size=(60, 45))
    U, S, Vh = cpp.svd_truncated(A, 0, 0.0)
    assert np.max(np.abs((U * S) @ Vh - A)) < 1e-12 and np.max(np.abs(S - np.linalg.svd(A, compute_uv=False))) < 1e-12
    X = r.normal(size=(5, 2, 7)) + 1j * r.normal(size=(5, 2, 7)); Y = r.normal(size=(7, 2, 3)) + 1j * r.normal(size=(7, 2, 3))
    assert np.max(np.abs(cpp.contract_two_site(X, Y) - np.einsum("lsm,mtr->lstr", X, Y).reshape(10, 6))) < 1e-12
    T = [np.ascontiguousarray(x) for x in (r.normal(size=(1, 2, 3)) + 0j, r.normal(size=(3, 2, 4)) + 0j, r.normal(size=(4, 2, 1)) + 0j)]
    ref = np.einsum("asb,btc,cud->astud", *[t for t in T]).reshape(-1)
    c = cpp._mod.mps_move_center(T, 0, 2)                                    # QR sweep must not change the state
    assert c == 2 and np.max(np.abs(np.asarray(cpp._mod.mps_to_statevector(T)) - ref)) < 1e-12
    Q = T[1].reshape(-1, T[1].shape[2])
    assert np.allclose(Q.conj().T @ Q, np.eye(Q.shape[1]), atol=1e-12)        # left-orthonormal after the sweep


def test_density_matrix_channels_and_kraus_weights_match_numpy():
    _need()
    from noise_channel import kraus as K
    r = np.random.default_rng(1)
    n = 4
    psi = r.normal(size=16) + 1j * r.normal(size=16); psi /= np.linalg.norm(psi)
    ops1 = K.thermal_relaxation(30.0, 25.0, 0.15)
    ops2 = K.depolarizing_from_gate_error(0.04, 2)
    for qs, ops in (([2], ops1), ([0, 3], ops2), ([3, 1], ops2)):
        a, b = K.DensityMatrix(n, "numpy"), K.DensityMatrix(n, "cpp")
        for dm in (a, b):
            dm.unitary(_haar(2, r) if False else gate_H(), [0]); dm.unitary(gate_CNOT(), [0, 1])
            dm.kraus(ops, qs)
        assert np.max(np.abs(a.matrix() - b.matrix())) < 1e-13
        assert abs(a.purity() - b.purity()) < 1e-13
    ws = cpp.kraus_weights(psi.copy(), ops2, [1, 2], n)
    ref = []
    for Kk in ops2:
        v = psi.reshape(2, 2, 2, 2).copy()
        out = np.tensordot(Kk.reshape(2, 2, 2, 2), v, axes=([2, 3], [1, 2]))          # (a,b,q0,q3)
        ref.append(np.vdot(out, out).real)
    assert np.allclose(ws, ref, atol=1e-13) and abs(ws.sum() - 1) < 1e-12
    p = np.abs(psi) ** 2
    r1 = K.apply_readout_to_probs(p, K.ReadoutError(0.03, 0.05), n, engine="numpy")
    r2 = K.apply_readout_to_probs(p, K.ReadoutError(0.03, 0.05), n, engine="cpp")
    assert np.max(np.abs(r1 - r2)) < 1e-15


def test_bb84_cpp_equals_numpy_bit_for_bit():
    _need()
    from algorithms.qkd_bb84 import simulate_bb84
    for n in (400, 5000):
        for eve in (False, True):
            assert simulate_bb84(n, eve, seed=3, backend="numpy") == simulate_bb84(n, eve, seed=3, backend="cpp")


def test_cpp_inputs_are_validated_not_trusted():
    _need()
    m = cpp._mod
    bad_calls = [lambda: m.apply_kq(np.zeros(8, dtype=complex), np.eye(4), [0, 9], 3),
                 lambda: m.apply_kq(np.zeros(8, dtype=complex), np.eye(4), [1, 1], 3),
                 lambda: m.apply_kq(np.zeros(8, dtype=complex), np.eye(8), [0, 1], 3),
                 lambda: m.dm_channel(np.zeros(10, dtype=complex), np.eye(2)[None], [0], 2),
                 lambda: m.mps_apply_2q([np.zeros((1, 2, 1), dtype=complex)], 0, np.eye(4), 0, 1, 0, 1e-12, 0, 0.0, 1.0),
                 lambda: m.mps_amplitude([np.zeros((1, 2, 1), dtype=complex)], "2"),
                 lambda: m.bb84_bob_bits(np.zeros(3, np.int64), np.zeros(2, np.int64), np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros((3, 1)), False),
                 lambda: m.thermal_relaxation_kraus(10.0, 30.0, 1.0, 0.0)]
    for f in bad_calls:
        try:
            f(); assert False, "accepted invalid input"
        except (ValueError, TypeError, RuntimeError):
            pass
