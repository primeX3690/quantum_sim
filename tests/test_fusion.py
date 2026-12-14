"""Gate fusion, cache-blocked execution and SIMD kernels (core_engine/fusion.py)."""
import ast
import os
import numpy as np
from core_engine import fusion, cpp_backend
from core_engine.circuit import QuantumCircuit
from core_engine.mps_engine import MPSState
from tests._skip import skip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _need():
    if not fusion.available():
        skip("C++ core not built")


def _apply(psi, U, qs, n):
    k = len(qs)
    t = np.moveaxis(psi.reshape([2] * n), qs, range(k))
    shape = t.shape
    t = (U @ t.reshape(2 ** k, -1)).reshape(shape)
    return np.moveaxis(t, range(k), qs).reshape(-1)


def _random_gates(rng, n, m, max_k=4):
    out = []
    for _ in range(m):
        k = int(rng.integers(1, min(max_k, n) + 1))
        qs = [int(q) for q in rng.choice(n, k, replace=False)]
        if rng.random() < 0.35:
            U = np.diag(np.exp(1j * rng.uniform(0, 6, 2 ** k)))
        else:
            U = np.linalg.qr(rng.normal(size=(2 ** k, 2 ** k)) + 1j * rng.normal(size=(2 ** k, 2 ** k)))[0]
        out.append((np.ascontiguousarray(U), qs))
    return out


def test_fused_execution_matches_numpy_reference_all_simd_levels():
    _need()
    rng = np.random.default_rng(11)
    try:
        for level in ("scalar", "avx2", "avx512"):          # capped to what the CPU really has
            cpp_backend._mod.set_simd_level(level)
            for _ in range(30):
                n = int(rng.integers(4, 13))
                gates = _random_gates(rng, n, int(rng.integers(1, 40)), 5)
                psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
                psi /= np.linalg.norm(psi)
                ref = psi.copy()
                for U, qs in gates:
                    ref = _apply(ref, U, qs, n)
                got = np.ascontiguousarray(psi.copy())
                cpp_backend._mod.run_fused(got, gates, n, int(rng.integers(0, 6)), int(rng.integers(8, 12)), 5)
                assert np.abs(got - ref).max() < 1e-10, (level, n)
    finally:
        cpp_backend._mod.set_simd_level("auto")


def test_fusion_reduces_blocks_and_memory_passes():
    _need()
    qc = QuantumCircuit(16)
    for _ in range(6):
        for q in range(16):
            qc.ry(q, 0.3)
        for q in range(15):
            qc.cnot(q, q + 1)
    state, stats = fusion.run_circuit(qc)
    assert stats["fused_blocks"] < 0.6 * stats["input_gates"]
    assert stats["pass_reduction"] > 0.7
    assert abs(np.linalg.norm(state) - 1) < 1e-10


def test_fused_program_is_equivalent_without_execution():
    _need()
    rng = np.random.default_rng(5)
    for _ in range(25):
        n = 6
        gates = _random_gates(rng, n, 25, 2)
        psi = np.zeros(2 ** n, complex)
        psi[0] = 1
        a, b = psi.copy(), psi.copy()
        for U, qs in gates:
            a = _apply(a, U, qs, n)
        for U, qs in fusion.fuse(gates, n, 2, 2):
            assert len(qs) <= 2
            b = _apply(b, U, qs, n)
        assert np.abs(a - b).max() < 1e-10


def test_aligned_state_and_circuit_integration():
    _need()
    assert fusion.zero_state(12).ctypes.data % 64 == 0
    qc = QuantumCircuit(11)
    for q in range(11):
        qc.h(q).rz(q, 0.1 * q)
    for q in range(10):
        qc.cphase(q, q + 1, 0.4).iswap(q, q + 1)
    fast = qc._run_statevector().state
    os.environ["QCORE_FUSION"] = "0"
    try:
        slow = qc._run_statevector().state
    finally:
        os.environ.pop("QCORE_FUSION")
    assert np.abs(fast - slow).max() < 1e-12


def test_mps_program_matches_gate_by_gate():
    _need()
    rng = np.random.default_rng(3)
    n = 7
    gates = _random_gates(rng, n, 40, 2)
    a, b = MPSState(n, engine="cpp"), MPSState(n, engine="cpp")
    for U, qs in gates:
        a.apply_1q(U, *qs) if len(qs) == 1 else a.apply_2q(U, *qs)
    b.apply_program(gates)
    assert np.abs(a.to_statevector() - b.to_statevector()).max() < 1e-9


def test_fused_mps_works_beyond_64_qubits():
    _need()
    n = 90
    m = MPSState(n)
    gates = [(fusion.gate_matrix("h"), [0])] + [(fusion.gate_matrix("cnot"), [i, i + 1]) for i in range(n - 1)]
    m.apply_program(gates)
    assert abs(abs(m.amplitude("1" * n)) - 2 ** -0.5) < 1e-10


def test_invalid_input_is_rejected():
    _need()
    X = fusion.gate_matrix("x")
    for gates, n in ([[(X, [3])], 3], [[(X, [0, 0])], 3], [[(np.eye(3, dtype=complex), [0])], 3]):
        try:
            cpp_backend._mod.run_fused(np.zeros(8, complex), gates, n)
        except (ValueError, RuntimeError):
            continue
        raise AssertionError("invalid gate accepted")


def test_no_third_party_quantum_library_in_the_engine():
    banned = {"qiskit", "qiskit_aer", "cirq", "pennylane", "qutip", "stim"}
    for folder in ("core_engine", "sensing", "algorithms"):
        for dirpath, _, files in os.walk(os.path.join(ROOT, folder)):
            for f in files:
                if not f.endswith(".py"):
                    continue
                tree = ast.parse(open(os.path.join(dirpath, f), encoding="utf-8").read())
                for node in ast.walk(tree):
                    names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                             else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else [])
                    assert not banned & {x.split(".")[0] for x in names}, (folder, f)
