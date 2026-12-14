"""Clifford tableau simulator: stabilizer groups vs the dense statevector engine, C++ vs NumPy backend
(identical records), measurement statistics, noise channels and the 100-qubit speed claim."""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core_engine.stabilizer import StabilizerState, StabilizerCircuit, cpp_available
from core_engine.circuit import QuantumCircuit

_P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1., -1.])}
CLIFF1 = ["h", "s", "sdg", "x", "y", "z"]
CLIFF2 = ["cnot", "cz", "swap"]


def _pauli_matrix(label):
    sign = -1.0 if label[0] == "-" else 1.0
    m = np.array([[1.0]], dtype=complex)
    for c in label[1:]:
        m = np.kron(m, _P[c])
    return sign * m


def _random_clifford(n, depth, rng):
    qc = QuantumCircuit(n)
    for _ in range(depth):
        if rng.random() < 0.5:
            qc.add(CLIFF1[rng.integers(len(CLIFF1))], [int(rng.integers(n))])
        else:
            a, b = rng.choice(n, 2, replace=False)
            qc.add(CLIFF2[rng.integers(len(CLIFF2))], [int(a), int(b)])
    return qc


def test_stabilizer_generators_stabilise_the_dense_state():
    rng = np.random.default_rng(3)
    for backend in ("cpp", "numpy") if cpp_available() else ("numpy",):
        for trial in range(15):
            n = int(rng.integers(2, 7))
            qc = _random_clifford(n, 40, rng)
            psi = qc.statevector()
            st = StabilizerState(n, backend=backend).apply_circuit(qc)
            gens = st.stabilizers()
            assert len(gens) == n
            for g in gens:
                assert abs(np.vdot(psi, _pauli_matrix(g) @ psi) - 1.0) < 1e-10, (backend, g)


def test_cpp_and_numpy_backends_give_identical_records():
    if not cpp_available():
        return
    rng = np.random.default_rng(5)
    n = 7
    c = StabilizerCircuit(n)
    for _ in range(60):
        k = rng.integers(6)
        a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        if k == 0: c.h(a)
        elif k == 1: c.s(a)
        elif k == 2: c.cx(a, b)
        elif k == 3: c.cz(a, b)
        elif k == 4: c.depolarize2(a, b, 0.2)
        else: c.measure(a, flip=0.1)
    for q in range(n):
        c.measure(q)
    a = c.sample(200, seed=11, backend="cpp")
    b = c.sample(200, seed=11, backend="numpy")
    assert a.shape == b.shape and np.array_equal(a, b)


def test_ghz_correlations_and_statistics():
    n = 20
    c = StabilizerCircuit(n)
    c.h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    for q in range(n):
        c.measure(q)
    rec = c.sample(4000, seed=2)
    assert np.all(rec.min(axis=1) == rec.max(axis=1))            # all equal in every shot
    assert abs(rec[:, 0].mean() - 0.5) < 0.04


def test_deterministic_measurement_and_peek():
    st = StabilizerState(3)
    assert st.peek_z(0) == 1
    st.x(1)
    assert st.peek_z(1) == -1 and st.measure(1) == 1
    st.h(2)
    assert st.peek_z(2) == 0


def test_noise_channels_rates():
    c = StabilizerCircuit(1)
    c.x_error(0, 0.1).measure(0)
    assert abs(c.sample(40000, seed=1).mean() - 0.1) < 0.01
    c = StabilizerCircuit(1)
    c.depolarize1(0, 0.3).measure(0)                              # X or Y flips Z: 2/3 of the errors
    assert abs(c.sample(40000, seed=1).mean() - 0.3 * 2 / 3) < 0.01
    c = StabilizerCircuit(2)
    c.depolarize2(0, 1, 0.3).measure(0)                           # 8 of 15 two-qubit Paulis flip qubit 0's Z
    assert abs(c.sample(40000, seed=1).mean() - 0.3 * 8 / 15) < 0.01
    c = StabilizerCircuit(1)
    c.measure(0, flip=0.2)
    assert abs(c.sample(40000, seed=1).mean() - 0.2) < 0.01


def test_non_clifford_rejected():
    st = StabilizerState(2)
    for bad in ("t", "rz"):
        try:
            st.apply(bad, [0], [0.3])
        except ValueError:
            continue
        raise AssertionError("non-Clifford gate was accepted")
    st.apply("rz", [0], [np.pi / 2])                              # Clifford angle is fine


def test_100_qubit_circuit_is_fast():
    if not cpp_available():
        return
    n = 128
    c = StabilizerCircuit(n)
    c.h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    for q in range(n):
        c.measure(q)
    c.sample(1, seed=0)                                           # warm-up
    t0 = time.perf_counter()
    rec = c.sample(1, seed=1)
    dt = time.perf_counter() - t0
    assert rec.min() == rec.max()
    assert dt < 0.05, f"128-qubit GHZ prepare+readout took {dt * 1e3:.1f} ms"


def test_input_validation():
    c = StabilizerCircuit(2)
    c.cx(0, 5)
    try:
        c.sample(1)
    except ValueError:
        return
    raise AssertionError("out-of-range qubit accepted")


def test_joint_measurement_distribution_matches_dense_probabilities():
    rng = np.random.default_rng(9)
    for _ in range(6):
        n = 5
        qc = _random_clifford(n, 50, rng)
        probs = np.abs(qc.statevector()) ** 2
        c = StabilizerCircuit(n)
        for name, qs, _p in qc.ops:
            getattr(c, {"cnot": "cx"}.get(name, name))(*qs)
        for q in range(n):
            c.measure(q)
        rec = c.sample(20000, seed=int(rng.integers(1 << 30)))
        idx = (rec.astype(np.int64) * (1 << np.arange(n - 1, -1, -1))).sum(axis=1)     # qubit 0 = MSB
        emp = np.bincount(idx, minlength=1 << n) / len(idx)
        assert 0.5 * np.abs(emp - probs).sum() < 0.03          # total variation distance (stat. noise ~0.01)
        assert emp[probs < 1e-12].sum() == 0.0                 # never samples a zero-probability outcome
