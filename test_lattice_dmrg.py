"""Spin-chain MPO + DMRG against exact diagonalisation and closed-form energies."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemistry import lattice as L


def _mpo_matrix_ok(n, two, one):
    M = L.to_pauli_sum(n, two, one).to_matrix()
    Wm = L.mpo_to_matrix(L.build_mpo(n, two, one))
    return np.allclose(M, Wm, atol=1e-12) or np.allclose(M, Wm.T, atol=1e-12)


def test_mpo_reproduces_the_hamiltonian_matrix():
    for n in (2, 3, 5):
        assert _mpo_matrix_ok(n, *L.heisenberg_terms(L.chain_bonds(n), n, 1.0, 0.7, 0.3))
        assert _mpo_matrix_ok(n, *L.ising_terms(L.chain_bonds(n), n, 1.0, 0.8))
    assert _mpo_matrix_ok(6, *L.heisenberg_terms(L.ladder_bonds(3, 2), 6))      # longer-range snake bonds


def test_dmrg_matches_exact_diagonalisation():
    for n in (8, 12):
        two, one = L.heisenberg_terms(L.chain_bonds(n), n)
        r = L.dmrg(n, two, one, chi=64, product=[i % 2 for i in range(n)], return_mps=False)
        assert abs(r["energy"] - L.ed_energy(n, two, one)) < 1e-7
        two, one = L.ising_terms(L.chain_bonds(n), n, 1, 1)
        assert abs(L.dmrg(n, two, one, chi=64, return_mps=False)["energy"] - L.ed_energy(n, two, one)) < 1e-7
    two, one = L.heisenberg_terms(L.ladder_bonds(3, 3), 9)                      # 2D 3x3 lattice
    assert abs(L.dmrg(9, two, one, chi=64, seed=1, return_mps=False)["energy"] - L.ed_energy(9, two, one)) < 1e-7


def test_critical_ising_chain_matches_free_fermion_closed_form():
    # H = -sum ZZ - sum X, open chain: E0 = 1 - 1/sin(pi / (2(2N+1)))   (exact)
    for n in (12, 30):
        exact = 1 - 1 / np.sin(np.pi / (2 * (2 * n + 1)))
        r = L.ising_chain(n, chi=24, sweeps=8, return_mps=False)
        assert abs(r["energy"] - exact) < 1e-6, (n, r["energy"], exact)


def test_large_heisenberg_chain_energy_per_site_and_entropy():
    n = 60
    r = L.heisenberg_chain(n, chi=24, sweeps=6)
    e = r["energy_per_site"]
    bulk = 0.25 - np.log(2)                                   # Bethe-ansatz infinite-chain value
    assert bulk - 0.003 < e < bulk + 0.006                    # open-chain boundary correction is positive and O(1/N)
    ent = r["entanglement_entropy"]
    assert len(ent) == n - 1 and max(ent) > 0.7               # critical chain: entropy grows toward the middle
    assert abs(sum(r["sz"])) < 1e-6                           # singlet ground state
    assert r["max_bond"] <= 24


def test_dmrg_state_loads_into_circuit_engine_mps_and_correlations_work():
    n = 10
    two, one = L.heisenberg_terms(L.chain_bonds(n), n)
    r = L.dmrg(n, two, one, chi=32, product=[i % 2 for i in range(n)])
    m = L.to_mps_state(r["mps_tensors"])
    assert abs(m.norm() - 1) < 1e-8
    from chemistry.pauli import PauliSum
    H = L.to_pauli_sum(n, two, one)
    assert abs(H.expectation(m) - r["energy"]) < 1e-7
    c = L.correlation(r["mps_tensors"], "Z", 0, "Z", 1)
    assert c < 0                                              # antiferromagnetic nearest-neighbour correlation
