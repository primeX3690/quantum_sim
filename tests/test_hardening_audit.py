"""Hardening audit: invalid input, memory safety, precision, reproducibility."""
import numpy as np
import pytest

from core_engine import cpp_backend as cpp, guards, kernels
from core_engine.circuit import QuantumCircuit, cond_eq
from core_engine.mps_engine import MPSState
from core_engine.statevector import QuantumState
from noise_channel import kraus as kr
from qasm.openqasm import QasmError, loads

ENGINES = ["numpy"] + (["cpp"] if cpp.available() else [])
needs_cpp = pytest.mark.skipif(not cpp.available(), reason="C++ core not built")


# ---- qubit validation ------------------------------------------------------
@pytest.mark.parametrize("q", [-1, -20, 5, 64, 0.5, True])
def test_bad_qubit_rejected_everywhere(q):
    with pytest.raises(ValueError):
        QuantumCircuit(5).h(q)
    st = QuantumState(5)
    with pytest.raises(ValueError):
        st.apply_h(q)
    assert st.state[0] == 1 and np.linalg.norm(st.state) == 1       # state untouched
    for engine in ENGINES:
        with pytest.raises((ValueError, IndexError)):
            MPSState(5, engine=engine).h(q)


@pytest.mark.parametrize("call", [
    lambda c: c.cnot(0, 0), lambda c: c.ccx(1, 1, 2), lambda c: c.ccx(0, 1, 0), lambda c: c.swap(2, 2)])
def test_duplicate_control_target(call):
    with pytest.raises(ValueError):
        call(QuantumCircuit(3))


def test_duplicate_qubits_on_states_and_kernels():
    with pytest.raises(ValueError):
        QuantumState(3).apply_cnot_general(1, 1)
    for engine in ENGINES:
        with pytest.raises(ValueError):
            MPSState(3, engine=engine).cnot(2, 2)
    psi = np.zeros(8, complex)
    with pytest.raises(ValueError):
        kernels.apply_2q(psi, np.eye(4), 1, 1, 3)
    with pytest.raises(ValueError):
        kernels.apply_1q(psi, np.eye(2), 0, 4)                      # state length != 2**n
    with pytest.raises(ValueError):
        kernels.apply_2q(psi, np.eye(2), 0, 1, 3)                   # gate too small for the C kernel


@pytest.mark.parametrize("n", [0, -3, 2.5, True])
def test_bad_qubit_count(n):
    for cls in (QuantumCircuit, QuantumState, MPSState):
        with pytest.raises(ValueError):
            cls(n)


def test_nested_dynamic_ops_and_json_are_validated():
    with pytest.raises(ValueError):
        QuantumCircuit(2).if_block(cond_eq([0], 1), [("reset", (99,), ())])
    with pytest.raises(ValueError):
        QuantumCircuit(2).if_block(cond_eq([0], 1), [("measure", (-1,), (0,))])
    with pytest.raises(ValueError):
        QuantumCircuit(2).rx(0, float("nan"))
    with pytest.raises(ValueError):
        QuantumCircuit.from_dict({"n_qubits": 2, "n_clbits": 1, "cregs": {"c": [0, 5]}})


# ---- >= 32 qubits: 64-bit indexing ----------------------------------------
@pytest.mark.parametrize("engine", ENGINES)
def test_wide_register_mps(engine):
    n = 70
    m = MPSState(n, engine=engine)
    m.h(0)
    for i in range(n - 1):
        m.cnot(i, i + 1)
    assert set(m.sample(64, seed=3)) <= {"0" * n, "1" * n}
    assert abs(m.amplitude("1" * n)) == pytest.approx(2 ** -0.5, abs=1e-12)


def test_wide_register_stabilizer_crosses_word_boundary():
    from core_engine.stabilizer import StabilizerState
    s = StabilizerState(70, seed=5)
    s.h(0)
    for i in range(69):
        s.cx(i, i + 1)
    assert len(set(s.measure_all().tolist())) == 1


def test_64bit_masks_do_not_truncate():
    x, z, ny = cpp._encode_pauli("X" + "I" * 38 + "Z", 40)
    assert x == 1 << 39 and z == 1 and ny == 0
    from core_engine.cuda_backend import _np_holes
    assert _np_holes(2, 1 << 33).tolist() == [0, 1]
    assert _np_holes(2, 1).tolist() == [0, 2]


# ---- OOM guard ------------------------------------------------------------
def test_oom_guard_rejects_and_auto_routes(monkeypatch):
    monkeypatch.setenv("QCORE_MAX_MEM_GB", "1")
    with pytest.raises(MemoryError):
        QuantumState(33)
    qc = QuantumCircuit(33).h(0).cnot(0, 32)
    with pytest.raises(MemoryError):
        qc.run(backend="statevector")
    assert qc.run(shots=50, seed=1)["backend"] == "mps"
    from core_engine.custom_gates import oracle_mark_state
    with pytest.raises(MemoryError):
        oracle_mark_state(0, 20)
    with pytest.raises(ValueError):
        oracle_mark_state(-1, 3)


# ---- unitarity / CPTP ------------------------------------------------------
@pytest.mark.parametrize("bad", [2 * np.eye(2), np.array([[1, 1], [0, 1]]), np.full((2, 2), np.nan)])
def test_non_unitary_rejected(bad):
    with pytest.raises(ValueError):
        QuantumState(2).apply_gate(bad, [0])
    for engine in ENGINES:
        with pytest.raises(ValueError):
            MPSState(2, engine=engine).apply_1q(bad, 0)


def test_unitary_tolerance_is_configurable():
    nearly = np.eye(2) * (1 + 1e-6)
    with pytest.raises(ValueError):
        guards.unitary(nearly)
    guards.unitary(nearly, atol=1e-4)


def test_non_cptp_rejected():
    bad = [np.eye(2) * 0.9]
    assert not kr.is_cptp(bad) and not kr.is_cptp([])
    with pytest.raises(ValueError):
        kr.NoiseModel().add_gate_error(bad)
    with pytest.raises(ValueError):
        QuantumState(1).apply_kraus_jump(bad, 0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        MPSState(1).apply_kraus_jump(bad, 0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        kr.pauli_channel({"x": 0.5})
    for t1, t2, t in [(0, 1, 1), (-1, -1, 1), (1, 1, float("nan"))]:
        with pytest.raises(ValueError):
            kr.thermal_relaxation(t1, t2, t, engine="numpy")


# ---- FFI boundary ----------------------------------------------------------
@needs_cpp
def test_inplace_bindings_refuse_silent_copies():
    X = np.array([[0, 1], [1, 0]], complex)
    for buf in (np.array([1.0, 0, 0, 0]), np.zeros(8, complex)[::2]):
        with pytest.raises(TypeError):
            cpp._mod.apply_1q(buf, X, 0, 2)


@needs_cpp
def test_mps_gate_on_converted_tensor_is_not_lost():
    X = np.array([[0, 1], [1, 0]], complex)
    tensors = [np.array([1.0, 0.0]).reshape(1, 2, 1)]               # float64, forces a conversion
    cpp._mod.mps_apply_1q(tensors, 0, X)
    assert np.allclose(tensors[0].ravel(), [0, 1])


# ---- precision -------------------------------------------------------------
def _deep(n, gates, seed):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(gates):
        a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        k = rng.integers(5)
        if k == 0: qc.h(a)
        elif k == 1: qc.u3(a, *rng.uniform(0, 6, 3))
        elif k == 2: qc.t(a)
        elif k == 3: qc.cnot(a, b)
        else: qc.cphase(a, b, float(rng.uniform(0, 6)))
    return qc


def test_deep_circuit_norm_and_agreement():
    qc = _deep(8, 800, 11)
    dense = qc.statevector()
    assert abs(np.linalg.norm(dense) - 1) < 1e-12
    for engine in ENGINES:
        m = MPSState(8, engine=engine)
        for name, q, p in qc.ops:
            getattr(m, name)(*q, *p)
        assert abs(m.norm() - 1) < 1e-12
        assert np.allclose(m.to_statevector(), dense, atol=1e-9)


@pytest.mark.parametrize("engine", ENGINES)
def test_truncation_renormalises_and_reports(engine):
    m = MPSState(10, max_bond_dim=2, engine=engine)
    for name, q, p in _deep(10, 150, 4).ops:
        getattr(m, name)(*q, *p)
    assert abs(m.norm() - 1) < 1e-10
    assert m.discarded_weight > 0 and 0 <= m.estimated_fidelity() < 1


# ---- reproducibility -------------------------------------------------------
@pytest.mark.parametrize("backend", ["statevector", "mps"])
def test_seed_replay(backend):
    qc = _deep(6, 60, 2)
    run = lambda **kw: qc.run(shots=300, backend=backend, seed=99, **kw)["counts"]
    assert run() == run()
    nm = kr.NoiseModel.from_profile("noisy_nisq")
    noisy = lambda: qc.run(shots=100, seed=7, noise=nm, noise_method="trajectory")["counts"]
    assert noisy() == noisy()


def test_stabilizer_seed_replay_matches_across_backends():
    from core_engine.stabilizer import StabilizerCircuit
    c = StabilizerCircuit(3).h(0).cx(0, 1).depolarize1(2, 0.3).measure(0).measure(1).measure(2)
    a = c.sample(200, seed=42, backend="numpy")
    assert np.array_equal(a, c.sample(200, seed=42, backend="numpy"))
    if cpp.available():
        assert np.array_equal(a, c.sample(200, seed=42, backend="cpp"))


# ---- hostile OpenQASM ------------------------------------------------------
@pytest.mark.parametrize("src", [
    "qubit[2] q; x q[0", "qubit[2] q; barrier q", "qubit q; rx(1<<100000000000) q;",
    "qubit q; for int i in [0:1000000000000] { x q; }", "qubit q; pow(1000000000000) @ x q;",
    "qubit q; bit[1000000000000] c;", "qubit q; rx(" + "(" * 5000 + "1" + ")" * 5000 + ") q;",
    "qubit q; rx(10.0**10000) q;", "qubit[2] q; cx q[0], q[0];"])
def test_hostile_qasm_raises_parse_error(src):
    with pytest.raises(QasmError):
        loads(src)
