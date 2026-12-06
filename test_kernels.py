"""Gate kernels (native C + NumPy), memory behaviour, Kraus jumps."""
import os
import numpy as np
from core_engine import kernels as K
from core_engine.kronecker_solver import (
    apply_single_qubit_gate_efficient as old1, apply_two_qubit_gate_general as old2)
from core_engine.custom_gates import (
    gate_H, gate_X, gate_Y, gate_Z, gate_S, gate_T, gate_RX, gate_RY, gate_RZ, gate_SX,
    gate_U3, gate_CNOT, gate_CZ, gate_SWAP, gate_CPHASE, gate_ISWAP, gate_CCX)
from core_engine.statevector import QuantumState


def _rand_state(n, seed=0, dtype=np.complex128):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return (v / np.linalg.norm(v)).astype(dtype)


def _backends():
    return [False, True] if K.info()["backend"] == "native" else [False]


def test_1q_kernels_match_reference_all_gates():
    n = 7
    psi = _rand_state(n)
    for g in [gate_H(), gate_X(), gate_Y(), gate_Z(), gate_S(), gate_T(), gate_RX(.7),
              gate_RY(1.1), gate_RZ(2.0), gate_SX(), gate_U3(.3, .5, .7)]:
        for q in range(n):
            ref = old1(psi.copy(), g, q, n)
            for nat in _backends():
                assert np.abs(K.apply_1q(psi.copy(), g, q, n, use_native=nat) - ref).max() < 1e-12


def test_2q_kernels_match_reference_all_gates_all_pairs():
    n = 6
    psi = _rand_state(n, 1)
    for g in [gate_CNOT(), gate_CZ(), gate_SWAP(), gate_CPHASE(.9), gate_ISWAP()]:
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                ref = old2(psi.copy(), g, a, b, n)
                for nat in _backends():
                    assert np.abs(K.apply_2q(psi.copy(), g, a, b, n, use_native=nat) - ref).max() < 1e-12


def test_three_qubit_gate_without_dense_matrix():
    n = 8
    psi = _rand_state(n, 2)
    full = np.kron(np.kron(np.eye(4), gate_CCX()), np.eye(2 ** (n - 5)))
    assert np.abs(K.apply_kq(psi.copy(), gate_CCX(), [2, 3, 4], n) - full @ psi).max() < 1e-12


def test_quantumstate_never_builds_full_operator(monkeypatch=None):
    import core_engine.kronecker_solver as ks
    original = ks.expand_gate_to_n_qubits

    def boom(*a, **k):
        raise AssertionError("dense 2^n x 2^n operator was requested")
    ks.expand_gate_to_n_qubits = boom
    try:
        qs = QuantumState(6)
        qs.apply_h(0)
        qs.apply_cnot_general(0, 5)
        qs.apply_gate(gate_CCX(), [0, 2, 5])
        qs.apply_cphase_general(1, 4, 0.3)
    finally:
        ks.expand_gate_to_n_qubits = original
    assert abs(np.linalg.norm(qs.state) - 1) < 1e-12


def test_gates_are_applied_in_place():
    s = _rand_state(10)
    out = K.apply_1q(s, gate_H(), 3, 10)
    assert out is s
    out = K.apply_2q(s, gate_CNOT(), 2, 8, 10)
    assert out is s


def test_complex64_precision_and_dtype_preserved():
    n = 8
    p64 = _rand_state(n, 3, np.complex64)
    p128 = p64.astype(np.complex128)
    for nat in _backends():
        a = K.apply_1q(p64.copy(), gate_H(), 4, n, use_native=nat)
        assert a.dtype == np.complex64
        assert np.abs(a - old1(p128.copy(), gate_H(), 4, n)).max() < 1e-6


def test_native_selftest_and_fallback_flag():
    info = K.info()
    assert info["backend"] in ("native", "numpy")
    if info["backend"] == "native":
        assert K._self_test()


def test_reduced_1q_matches_direct_computation():
    n = 6
    psi = _rand_state(n, 4)
    for q in range(n):
        p0, p1, c = K.reduced_1q(psi, q, n)
        t = psi.reshape(2 ** q, 2, -1)
        assert abs(p0 - np.vdot(t[:, 0, :], t[:, 0, :]).real) < 1e-12
        assert abs(p1 - np.vdot(t[:, 1, :], t[:, 1, :]).real) < 1e-12
        assert abs(c - np.sum(t[:, 0, :] * t[:, 1, :].conj())) < 1e-12


def test_dense_limit_tracks_memory_and_precision():
    old = os.environ.get("QCORE_MAX_MEM_GB")
    try:
        os.environ["QCORE_MAX_MEM_GB"] = "4"
        a = K.max_dense_qubits()
        os.environ["QCORE_MAX_MEM_GB"] = "16"
        b = K.max_dense_qubits()
        assert b >= a + 1
        assert K.max_dense_qubits(np.complex64) == b + 1
    finally:
        if old is None:
            os.environ.pop("QCORE_MAX_MEM_GB", None)
        else:
            os.environ["QCORE_MAX_MEM_GB"] = old


def test_kraus_jump_average_reproduces_channel():
    rng = np.random.default_rng(0)
    g = 0.3
    kraus = [np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex),
             np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex)]
    N = 3000
    tot = np.zeros((4, 4), dtype=complex)
    for _ in range(N):
        q = QuantumState(2)
        q.apply_h(0); q.apply_ry(1, 0.9); q.apply_cnot(0, 1)
        q.apply_kraus_jump(kraus, 1, rng)
        tot += np.outer(q.state, q.state.conj())
    tot /= N
    q = QuantumState(2)
    q.apply_h(0); q.apply_ry(1, 0.9); q.apply_cnot(0, 1)
    rho = np.outer(q.state, q.state.conj())
    expected = sum(np.kron(np.eye(2), k) @ rho @ np.kron(np.eye(2), k).conj().T for k in kraus)
    assert np.abs(tot - expected).max() < 0.03


def test_sampling_and_dict_are_vectorised_and_correct():
    qs = QuantumState(3)
    qs.apply_h(0); qs.apply_cnot(0, 1); qs.apply_cnot(1, 2)
    assert set(qs.measure_probabilities_dict()) == {"000", "111"}
    counts = qs.sample(4000, seed=1)
    assert set(counts) <= {"000", "111"} and abs(counts["000"] - 2000) < 200
