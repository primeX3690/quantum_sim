"""OpenQASM 2/3 parser: unitary-level checks of every gate decomposition, modifiers, control flow, errors."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qasm import loads, dumps, run_qasm, parse, QasmError, QasmUnsupported
from core_engine.circuit import QuantumCircuit
from core_engine.custom_gates import gate_U3, gate_RX, gate_RY, gate_RZ

I = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
P0, P1 = np.diag([1, 0]), np.diag([0, 1])


def _cu(U):
    return np.kron(P0, I) + np.kron(P1, U)


def _unitary(qc):
    n = qc.n_qubits
    U = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for j in range(2 ** n):
        sv = qc.statevector(initial=np.eye(2 ** n)[j].astype(complex)) if "initial" in qc.statevector.__code__.co_varnames else None
        if sv is None:
            from core_engine.statevector import QuantumState
            s = QuantumState(n); s.state[:] = 0; s.state[j] = 1
            alias = {"cnot": "apply_cnot_general", "cz": "apply_cz_general", "swap": "apply_swap_general",
                     "cphase": "apply_cphase_general", "iswap": "apply_iswap_general", "sdg": "apply_s_dag", "tdg": "apply_tdg"}
            for name, q, p in qc.ops:
                if name == "ccx":
                    s.apply_ccx(*q) if hasattr(s, "apply_ccx") else s.apply_toffoli(*q)
                else:
                    getattr(s, alias.get(name, "apply_" + name))(*q, *p)
            sv = s.state
        U[:, j] = sv
    return U


def _same(A, B, phase_ok=True):
    k = np.argmax(abs(B))
    ph = A.flat[k] / B.flat[k]
    return abs(abs(ph) - 1) < 1e-9 and np.allclose(A, (ph if phase_ok else 1) * B, atol=1e-9)


def _two(src):
    return loads('OPENQASM 3;include "stdgates.inc";qubit[2] q;' + src)


def test_bell_program_counts_and_bit_order():
    t = 'OPENQASM 3.0;include "stdgates.inc";qubit[3] q;bit[3] c;h q[0];cx q[0],q[1];cx q[1],q[2];c = measure q;'
    r = run_qasm(t, shots=2000, seed=1)
    assert set(r["counts"]) == {"000", "111"} and abs(r["counts"]["000"] - 1000) < 150
    # Qiskit order: x on q[0] only -> c[0]=1 -> printed rightmost
    r = run_qasm('OPENQASM 3;include "stdgates.inc";qubit[2] q;bit[2] c;x q[0];c = measure q;', shots=10, seed=1)
    assert r["counts"] == {"01": 10}


def test_standard_two_qubit_gates_match_reference_unitaries():
    from scipy.linalg import expm
    th, ph, lam = 0.7, 1.3, -0.4
    ref = {"cy": _cu(Y), "ch": _cu(H), "crz(0.7)": _cu(gate_RZ(.7)), "crx(0.7)": _cu(gate_RX(.7)),
           "cry(0.7)": _cu(gate_RY(.7)), "cu3(0.7,1.3,-0.4)": _cu(gate_U3(th, ph, lam)),
           "cu(0.7,1.3,-0.4,0.5)": _cu(np.exp(.5j) * gate_U3(th, ph, lam)),
           "rzz(0.7)": expm(-.35j * np.kron(Z, Z)), "rxx(0.7)": expm(-.35j * np.kron(X, X)),
           "ryy(0.7)": expm(-.35j * np.kron(Y, Y)), "cp(0.7)": np.diag([1, 1, 1, np.exp(.7j)]), "cx": _cu(X),
           "cz": np.diag([1, 1, 1, -1]), "swap": np.eye(4)[[0, 2, 1, 3]]}
    for g, U in ref.items():
        assert _same(_unitary(_two(f"{g} q[0],q[1];")), U), g


def test_controlled_forms_are_exact_including_global_phase():
    for g, U in {"cy": _cu(Y), "ch": _cu(H), "crx(0.7)": _cu(gate_RX(.7)),
                 "cu(0.7,1.3,-0.4,0.5)": _cu(np.exp(.5j) * gate_U3(.7, 1.3, -.4))}.items():
        assert np.allclose(_unitary(_two(f"{g} q[0],q[1];")), U, atol=1e-9), g


def test_three_qubit_gates_and_modifiers():
    U = np.eye(8, dtype=complex); U[[5, 6]] = U[[6, 5]]
    assert np.allclose(_unitary(loads('OPENQASM 3;qubit[3] q;cswap q[0],q[1],q[2];')), U)
    assert np.allclose(_unitary(loads('OPENQASM 3;qubit[3] q;ccz q[0],q[1],q[2];')), np.diag([1] * 7 + [-1]))
    T = np.eye(8, dtype=complex); T[[6, 7]] = T[[7, 6]]
    assert np.allclose(_unitary(loads('OPENQASM 3;qubit[3] q;ctrl(2) @ x q[0],q[1],q[2];')), T)
    assert np.allclose(_unitary(loads('OPENQASM 3;qubit[3] q;ctrl @ cx q[0],q[1],q[2];')), T)
    for src, ref in [("ctrl @ rx(0.7) q[0],q[1];", _cu(gate_RX(.7))), ("negctrl @ x q[0],q[1];", np.kron(P0, X) + np.kron(P1, I)),
                     ("inv @ cu3(0.7,1.3,-0.4) q[0],q[1];", _cu(gate_U3(.7, 1.3, -.4)).conj().T)]:
        assert _same(_unitary(_two(src)), ref), src
    assert _same(_unitary(_two("inv @ s q[0];")), np.kron(np.diag([1, -1j]), I))
    assert _same(_unitary(_two("pow(2) @ s q[0];")), np.kron(np.diag([1, -1]), I))
    assert _same(_unitary(_two("pow(0.5) @ rz(1.0) q[0];")), np.kron(gate_RZ(.5), I))


def test_custom_gates_loops_constants_and_inputs():
    src = '''OPENQASM 3;include "stdgates.inc";
    const int n = 4; qubit[n] q;
    gate bell a,b { h a; cx a,b; }
    gate rot(t) a { rz(t/2) a; rx(t) a; }
    bell q[0],q[1];
    for int i in [0:n-2] { cx q[i], q[i+1]; }
    rot(pi/3) q;
    for int i in {0,2} { h q[i]; }
    '''
    qc = loads(src)
    assert qc.n_qubits == 4 and len(qc) == 2 + 3 + 8 + 2
    qc = loads('OPENQASM 3;input float theta;qubit q;rx(theta) q;', params={"theta": 1.5})
    assert abs(qc.ops[0][2][0] - 1.5) < 1e-12
    try:
        loads('OPENQASM 3;input float theta;qubit q;rx(theta) q;'); assert False
    except QasmError:
        pass


def test_qasm2_syntax_and_measurement_map():
    p = parse('OPENQASM 2.0;include "qelib1.inc";qreg q[2];creg c[2];h q[0];cx q[0],q[1];measure q -> c;')
    assert p.measurements == [(0, 0), (1, 1)] and p.version == 2
    p = parse('OPENQASM 3;qubit[2] q;bit[2] c;x q[1];c[0] = measure q[1];')
    assert p.measurements == [(1, 0)]


def test_unsupported_and_invalid_programs_raise_clear_errors():
    # v3.3: mid-circuit measure / reset / if are SUPPORTED (tests/test_dynamic_circuits.py); these stay unsupported
    bad_unsup = ['OPENQASM 3;qubit q;bit c;while (c==0) { h q; }', 'OPENQASM 3;qubit q;bit c;switch (c) { }']
    for b in bad_unsup:
        try:
            loads(b); assert False, b
        except QasmUnsupported:
            pass
    for b in ['OPENQASM 3;qubit q;foo q;', 'OPENQASM 3;qubit[2] q;cx q[0],q[0];', 'OPENQASM 3;qubit[2] q;h q[5];',
              'OPENQASM 3;qubit q;h q', 'OPENQASM 3;qubit[2] q;rx q[0];', 'OPENQASM 3;h q;']:
        try:
            loads(b); assert False, b
        except QasmError:
            pass


def test_export_roundtrip_preserves_the_unitary():
    qc = QuantumCircuit(3).h(0).rx(1, .4).iswap(0, 2).cphase(1, 2, .9).u3(0, .1, .2, .3).sdg(1).cnot(2, 0).sx(1).swap(0, 1)
    assert _same(_unitary(qc), _unitary(loads(dumps(qc))))
    assert dumps(qc).startswith("OPENQASM 3.0;")


def test_size_guard():
    try:
        loads("OPENQASM 3;qubit[100000] q;"); assert False
    except QasmError:
        pass
