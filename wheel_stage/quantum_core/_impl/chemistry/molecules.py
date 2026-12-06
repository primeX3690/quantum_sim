"""
molecules.py
-------------
Molecular electronic-structure problems for the quantum solvers.

    prob = molecule("H2", bond=0.74)       # also "LiH", "H2O", "BeH2" etc via PySCF
    prob.hamiltonian    -> PauliSum (qubit Hamiltonian, Hartree)
    prob.n_qubits, prob.n_alpha, prob.n_beta, prob.hf_energy, prob.fci_energy (reference)

Integrals come from PySCF (optional dependency: pip install pyscf) -- PySCF only supplies
the one/two-electron integrals and the classical HF / FCI reference numbers. Everything
after that (fermion->qubit mapping, UCCSD, VQE, exact sector diagonalisation) is this
project's own code. Ready-made Hamiltonians for H2 / LiH / H2O at equilibrium are cached in
chemistry/data/*.json, so those work without PySCF installed.

Active spaces (frozen core): LiH -> 5 orbitals/2 electrons (10 qubits);
H2O -> 6 orbitals/8 electrons (12 qubits); H2 -> 2 orbitals/2 electrons (4 qubits). STO-3G.
"""
import json
import os
import numpy as np

from quantum_core._impl.chemistry.pauli import PauliSum
from quantum_core._impl.chemistry.fermion import molecular_hamiltonian

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ANG = 1.0

# geometry builders (bond in Angstrom)
def _geom(name, bond):
    name = name.upper()
    if name == "H2":
        return [("H", (0, 0, 0)), ("H", (0, 0, bond))], 0, 0, 2, None
    if name == "LIH":
        return [("Li", (0, 0, 0)), ("H", (0, 0, bond))], 0, 0, 5, 2
    if name == "BEH2":
        return [("Be", (0, 0, 0)), ("H", (0, 0, bond)), ("H", (0, 0, -bond))], 0, 0, 6, 4
    if name == "H2O":
        ang = np.deg2rad(104.5 / 2)
        return [("O", (0, 0, 0)), ("H", (bond * np.sin(ang), 0, bond * np.cos(ang))),
                ("H", (-bond * np.sin(ang), 0, bond * np.cos(ang)))], 0, 0, 6, 8
    raise KeyError(name)


DEFAULT_BOND = {"H2": 0.735, "LIH": 1.595, "H2O": 0.9584, "BEH2": 1.326}


class MolecularProblem:
    def __init__(self, name, hamiltonian, n_alpha, n_beta, n_orb, e_hf, e_fci, e_core, meta=None):
        self.name, self.hamiltonian = name, hamiltonian
        self.n_alpha, self.n_beta, self.n_orb = n_alpha, n_beta, n_orb
        self.hf_energy, self.fci_energy, self.e_core = e_hf, e_fci, e_core
        self.meta = meta or {}

    @property
    def n_qubits(self):
        return 2 * self.n_orb

    def to_json_dict(self):
        return {"name": self.name, "n_alpha": self.n_alpha, "n_beta": self.n_beta, "n_orb": self.n_orb,
                "hf_energy": self.hf_energy, "fci_energy": self.fci_energy, "e_core": self.e_core,
                "meta": self.meta, "hamiltonian": self.hamiltonian.to_dict()}

    @classmethod
    def from_json_dict(cls, d):
        return cls(d["name"], PauliSum.from_json_dict(d["hamiltonian"]), d["n_alpha"], d["n_beta"], d["n_orb"],
                   d["hf_energy"], d["fci_energy"], d["e_core"], d.get("meta"))

    def __repr__(self):
        return (f"MolecularProblem({self.name}, {self.n_qubits} qubits, {len(self.hamiltonian)} Pauli terms, "
                f"HF={self.hf_energy:.6f}, FCI={self.fci_energy:.6f} Ha)")


def build_with_pyscf(name, bond, basis="sto-3g", ncas=None, nelecas=None):
    try:
        from pyscf import gto, scf, mcscf, ao2mo
    except ImportError as e:
        raise ImportError("PySCF is needed to build this molecule: pip install pyscf") from e
    atoms, charge, spin, def_ncas, def_nelecas = _geom(name, bond)
    mol = gto.M(atom=[(s, c) for s, c in atoms], basis=basis, charge=charge, spin=spin, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    ncas = ncas or def_ncas
    nelecas = nelecas or def_nelecas or mol.nelectron
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.kernel()                                    # exact (FCI) energy inside the active space
    h1, e_core = mc.get_h1eff()
    eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
    H = molecular_hamiltonian(h1, eri, e_core)
    na = nb = nelecas // 2
    return MolecularProblem(name.upper(), H, na, nb, ncas, float(mf.e_tot), float(mc.e_tot), float(e_core),
                            meta={"bond_angstrom": bond, "basis": basis, "ncas": ncas, "nelecas": nelecas})


def molecule(name, bond=None, basis="sto-3g", use_cache=True, **kw):
    """Cached equilibrium problems load instantly; anything else is built with PySCF."""
    key = name.upper()
    if key not in DEFAULT_BOND:
        raise KeyError(f"unknown molecule '{name}'. Available: {sorted(DEFAULT_BOND)} "
                       f"(use build_with_pyscf for a custom geometry)")
    bond = DEFAULT_BOND[key] if bond is None else bond
    if use_cache and basis == "sto-3g" and not kw:
        path = os.path.join(DATA_DIR, f"{key}_{bond:.4f}.json")
        if os.path.exists(path):
            with open(path) as f:
                return MolecularProblem.from_json_dict(json.load(f))
    return build_with_pyscf(key, bond, basis, **kw)


def available_cached():
    if not os.path.isdir(DATA_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(DATA_DIR) if f.endswith(".json"))
