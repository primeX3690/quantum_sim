"""Pauli algebra, Jordan-Wigner Hamiltonians, UCCSD-VQE (analytic gradient) and Trotter evolution,
all checked against dense linear algebra and (when PySCF is installed) PySCF's own FCI."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._skip import skip
from chemistry.pauli import PauliSum, PauliOp, exp_pauli_circuit, trotter_circuit
from chemistry.molecules import molecule, available_cached
from chemistry.fermion import hartree_fock_state, hubbard_hamiltonian
from chemistry.vqe import VQE
from core_engine.mps_engine import MPSState


def test_pauli_string_parsing_formats():
    H = PauliSum.from_string("-0.81 I + 0.17 Z0 - 0.22 Z1 + 0.12 Z0 Z1 + 4.5e-2 X0 X1 - 0.3*Y0 Y1")
    assert H.n == 2 and H.terms == {"II": -0.81, "ZI": 0.17, "IZ": -0.22, "ZZ": 0.12, "XX": 0.045, "YY": -0.3}
    assert PauliSum.from_string("0.25 XXI - 0.1 IZZ + 0.4 YIY").terms == {"XXI": .25, "IZZ": -.1, "YIY": .4}
    for bad in ("", "0.5 Q0", "0.5 X", "0.5 X0 Z0", "XX + YYY"):
        try:
            PauliSum.from_string(bad); assert False, bad
        except ValueError:
            pass


def test_expectation_apply_and_product_match_dense_matrices():
    rng = np.random.default_rng(0)
    n = 5
    H = PauliSum(n, {l: rng.normal() for l in ["XYZIX", "ZZIYY", "IIIII", "YIIIY", "IXXXI"]})
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n); psi /= np.linalg.norm(psi)
    M = H.to_matrix()
    assert np.allclose(M, M.conj().T)
    assert abs(H.expectation(psi) - np.real(psi.conj() @ M @ psi)) < 1e-12
    assert np.allclose(H.apply(psi), M @ psi)
    A, B = PauliSum(2, {"XY": 1, "ZI": 2}), PauliSum(2, {"YZ": 1j, "XX": .5})
    assert np.allclose((A * B).to_matrix(), A.to_matrix() @ B.to_matrix())


def test_mps_expectation_equals_statevector_expectation():
    m = MPSState(4); m.h(0); m.cnot(0, 1); m.ry(2, .7); m.cnot(2, 3); m.cnot(1, 2)
    H = PauliSum(4, {"XXII": .3, "ZZII": .5, "IZYY": .2, "XIIX": .7})
    assert abs(H.expectation(m) - H.expectation(m.to_statevector())) < 1e-10


def test_pauli_rotation_circuit_matches_matrix_exponential():
    from scipy.linalg import expm
    rng = np.random.default_rng(1)
    for lab in ("XYZ", "YYI", "ZIZ", "IXI"):
        qc = QuantumCircuitHelper(3); exp_pauli_circuit(qc, lab, 0.37)
        U = expm(-0.37j * PauliSum(3, {lab: 1}).to_matrix())
        v = rng.normal(size=8) + 1j * rng.normal(size=8); v /= np.linalg.norm(v)
        out, ref = _run(qc, v), U @ v
        k = np.argmax(abs(ref))
        assert np.allclose(out, out[k] / ref[k] * ref, atol=1e-10), lab
        assert np.allclose(PauliOp(lab).rotate(v, 0.37), ref, atol=1e-12)


def QuantumCircuitHelper(n):
    from core_engine.circuit import QuantumCircuit
    return QuantumCircuit(n)


def _run(qc, v):
    from core_engine.statevector import QuantumState
    s = QuantumState(qc.n_qubits); s.state[:] = v
    alias = {"cnot": "apply_cnot_general", "sdg": "apply_s_dag"}
    for name, q, p in qc.ops:
        getattr(s, alias.get(name, "apply_" + name))(*q, *p)
    return s.state


def test_trotter_error_scales_with_order():
    from scipy.linalg import expm
    H = PauliSum.from_string("0.7 Z0 Z1 + 0.5 X0 + 0.3 X1 + 0.2 Y0 Y1")
    exact = expm(-1j * H.to_matrix())[:, 0]
    def err(steps, order):
        return 1 - abs(np.vdot(exact, _run(trotter_circuit(H, 1.0, steps, order), np.array([1, 0, 0, 0], complex)))) ** 2
    assert err(8, 1) < err(2, 1) / 8                        # infidelity ~ 1/steps^2
    assert err(8, 2) < err(2, 2) / 100                      # 2nd order converges faster
    assert err(4, 2) < err(4, 1) / 10


def test_cached_molecules_reproduce_known_energies():
    assert {"H2_0.7350", "LIH_1.5950", "H2O_0.9584"} <= set(available_cached())
    p = molecule("H2")
    assert p.n_qubits == 4 and abs(p.fci_energy - (-1.137306)) < 1e-5 and abs(p.hf_energy - (-1.116999)) < 1e-5
    hf = hartree_fock_state(p.n_orb, p.n_alpha, p.n_beta)
    assert abs(p.hamiltonian.expectation(hf) - p.hf_energy) < 1e-8          # JW Hamiltonian reproduces HF
    e = p.hamiltonian.exact_ground_energy(p.n_alpha, p.n_beta)
    assert abs(e - p.fci_energy) < 1e-8                                       # and the exact FCI energy
    assert abs(molecule("LiH").fci_energy - (-7.882175)) < 1e-5


def test_jordan_wigner_build_matches_pyscf_fci_when_available():
    try:
        import pyscf  # noqa: F401
    except ImportError:
        skip("PySCF not installed")
    from chemistry.molecules import build_with_pyscf
    p = build_with_pyscf("H2", 0.9)
    assert abs(p.hamiltonian.exact_ground_energy(1, 1) - p.fci_energy) < 1e-7


def test_uccsd_gradient_is_exact_and_vqe_hits_fci():
    p = molecule("H2")
    v = VQE(p.hamiltonian, p.n_alpha, p.n_beta)
    npar, rots = v.build_uccsd()
    psi0 = hartree_fock_state(p.n_orb, p.n_alpha, p.n_beta)
    th = np.random.default_rng(0).normal(size=npar) * .3
    E, g = v._uccsd_energy_grad(th, rots, psi0)
    for i in range(npar):
        e = np.eye(npar)[i] * 1e-6
        num = (v._uccsd_energy_grad(th + e, rots, psi0)[0] - v._uccsd_energy_grad(th - e, rots, psi0)[0]) / 2e-6
        assert abs(num - g[i]) < 1e-7
    r = v.run_uccsd()
    assert abs(r["energy"] - p.fci_energy) < 1e-6 and r["chemical_accuracy"]
    assert r["energy"] >= p.fci_energy - 1e-9                                  # variational principle


def test_vqe_lih_and_h2o_reach_chemical_accuracy():
    for name, tol in (("LiH", 1e-5), ("H2O", 1.6e-3)):
        p = molecule(name)
        r = VQE(p.hamiltonian, p.n_alpha, p.n_beta).run_uccsd()
        assert r["energy"] >= p.fci_energy - 1e-8
        assert abs(r["energy"] - p.fci_energy) < tol, (name, r["energy"], p.fci_energy)
        assert r["energy"] < p.hf_energy - 0.01                                # recovers correlation energy


def test_hardware_efficient_vqe_on_h2_is_variational_and_close():
    p = molecule("H2")
    r = VQE(p.hamiltonian, p.n_alpha, p.n_beta).run_hea(layers=2, maxiter=150, seed=1)
    assert r["energy"] >= p.fci_energy - 1e-9 and r["energy"] < p.hf_energy


def test_hubbard_dimer_matches_analytic_ground_energy():
    t, U = 1.0, 4.0
    H = hubbard_hamiltonian(2, 1, t, U)
    e = H.exact_ground_energy(1, 1)
    assert abs(e - (U - np.sqrt(U ** 2 + 16 * t ** 2)) / 2) < 1e-10
