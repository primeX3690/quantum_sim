"""C++/OpenMP/Eigen core: every kernel is checked against an independent NumPy computation.
Skipped (not failed) when the C++ module could not be built on this machine."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._skip import skip
from core_engine import cpp_backend as cpp, kernels
from core_engine.custom_gates import gate_RY, gate_CNOT, gate_CPHASE
from chemistry.pauli import PauliSum

_P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def _need():
    if not cpp.available():
        skip("C++ core not built: " + cpp.info()["status"])


def _rnd(n, seed=0):
    r = np.random.default_rng(seed)
    v = r.normal(size=1 << n) + 1j * r.normal(size=1 << n)
    return v / np.linalg.norm(v)


def _dense(label):
    m = np.array([[1]], dtype=complex)
    for c in label:
        m = np.kron(m, _P[c])
    return m


def test_cpp_1q_and_2q_gates_match_numpy():
    _need()
    for n in (3, 8, 15):
        psi = _rnd(n, n)
        for q in (0, n // 2, n - 1):
            a = psi.copy(); cpp.apply_1q(a, gate_RY(0.7), q, n)
            assert np.allclose(a, kernels.apply_1q(psi.copy(), gate_RY(0.7), q, n, use_native=False), atol=1e-12)
        for q0, q1 in ((0, 1), (n - 1, 0), (2, n - 1)):
            if q0 == q1:
                continue
            for g in (gate_CNOT(), gate_CPHASE(0.9)):
                a = psi.copy(); cpp.apply_2q(a, g, q0, q1, n)
                assert np.allclose(a, kernels.apply_2q(psi.copy(), g, q0, q1, n, use_native=False), atol=1e-12)


def test_cpp_kq_gate_matches_numpy():
    _need()
    r = np.random.default_rng(3)
    U = np.linalg.qr(r.normal(size=(16, 16)) + 1j * r.normal(size=(16, 16)))[0]
    psi = _rnd(9, 1)
    a = psi.copy(); cpp.apply_kq(a, U, [7, 1, 4, 0], 9)
    assert np.allclose(a, kernels.apply_kq(psi.copy(), U, [7, 1, 4, 0], 9), atol=1e-12)
    assert abs(np.linalg.norm(a) - 1) < 1e-12


def test_cpp_pauli_expectation_and_rotation_match_dense_matrices():
    _need()
    from scipy.linalg import expm
    n = 5
    psi = _rnd(n, 7)
    labels = ["XYZIX", "IIIII", "ZZIYY", "YIIIY", "IXXXI"]
    ev = cpp.pauli_expectation_labels(psi, labels, n)
    for l, e in zip(labels, ev):
        assert abs(np.real(psi.conj() @ _dense(l) @ psi) - e) < 1e-12
    for l in ("XYZIX", "ZIIII", "IIYII", "XXXXX"):
        a = psi.copy(); cpp.pauli_rotate(a, l, 0.37, n)
        assert np.allclose(a, expm(-0.37j * _dense(l)) @ psi, atol=1e-12)


def test_cpp_svd_and_two_site_contraction():
    _need()
    r = np.random.default_rng(5)
    A = r.normal(size=(40, 30)) + 1j * r.normal(size=(40, 30))
    U, S, Vh = cpp.svd_truncated(A, 0, 0.0)
    assert np.allclose(U * S @ Vh, A, atol=1e-10)
    assert np.allclose(S, np.linalg.svd(A, compute_uv=False))
    U, S, Vh = cpp.svd_truncated(A, 5, 0.0)
    assert len(S) == 5
    X = r.normal(size=(3, 2, 4)) + 0j; Y = r.normal(size=(4, 2, 5)) + 0j
    assert np.allclose(cpp.contract_two_site(X, Y), np.einsum("lsm,mtr->lstr", X, Y).reshape(6, 10))


def test_cpp_backend_rejects_bad_input_cleanly():
    _need()
    try:
        cpp.apply_1q(np.zeros(8, dtype=np.complex64), np.eye(2), 0, 3)
        assert False
    except TypeError:
        pass
    try:
        cpp.apply_1q(np.zeros(8, dtype=complex), np.eye(2), 0, 4)      # wrong n for the vector
        assert False
    except (ValueError, RuntimeError):
        pass


def test_cuda_backend_is_gated_and_honest():
    from core_engine import cuda_backend as gpu
    info = gpu.info()
    assert info["tested_on_hardware"] is False
    if not gpu.available():
        try:
            gpu.GPUState(4)
            assert False
        except RuntimeError:
            pass
