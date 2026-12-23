"""
drug_vqe.py -- quantum-chemistry front end for drug-discovery workflows, built on chemistry/vqe.py and chemistry/molecules.py.

  * Load custom geometry (.xyz) or a custom Hamiltonian (.json: the repo's MolecularProblem schema or a plain Pauli-term list).
  * Active-space Hamiltonian from any geometry (PySCF supplies integrals only; mapping, UCCSD and VQE are the repo's own code).
    Results are cached on disk (verticals/biopharma/data/cache) so the shipped demos run WITHOUT PySCF.
  * Ground-state binding energy of a ligand fragment to a target fragment:  E_bind = E(complex) - E(ligand) - E(target)
    for VQE, exact active-space diagonalisation (CASCI) and Hartree-Fock, in Hartree and kcal/mol.
  * Dissociation curves, optionally under realistic hardware noise: the optimised UCCSD circuit is compiled to gates
    (CNOT ladders + RZ) and executed on an exact density-matrix simulator with the Kraus noise models of noise_channel/kraus.py
    (depolarising gate errors, T1/T2 relaxation with ASAP idle scheduling; Kraus kernels run on core_engine/native_cpp/qcore_noise.hpp
    when the C++ core is built). Zero-noise extrapolation (CNOT folding 1x/3x/5x) is applied as error mitigation.

Honest scope: minimal basis sets (STO-3G default) and small active spaces. Binding energies in a 4-orbital active space around a
Hartree-Fock reference are dominated by the HF part; they validate the PIPELINE (geometry -> Hamiltonian -> VQE -> noisy hardware
model) and are not predictive affinities. No basis-set-superposition correction is applied. Not for clinical or purchasing decisions.
"""
import hashlib
import json
import math
import os
import time

import numpy as np

from chemistry.molecules import MolecularProblem
from chemistry.pauli import PauliSum, exp_pauli_circuit
from chemistry.vqe import VQE, CHEMICAL_ACCURACY
from chemistry.fermion import hartree_fock_state
from verticals.common import DISCLAIMER, md_table, fmt, now_iso

HARTREE_TO_KCAL = 627.5094740631
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
FRAGMENTS = {"water": "h2o.xyz", "hf": "hf.xyz", "ammonia": "nh3.xyz", "h2": "h2.xyz", "lih": "lih.xyz", "water_hf_complex": "h2o_hf_complex.xyz"}


# ------------------------------------------------------------------------------------------------ geometry / JSON input
def read_xyz(path_or_text):
    """-> (atoms [(symbol, (x, y, z))], comment). Accepts a file path or the text itself. Coordinates in Angstrom."""
    text = open(path_or_text).read() if os.path.exists(str(path_or_text)) else str(path_or_text)
    lines = [l for l in text.strip().splitlines()]
    try:
        n = int(lines[0].split()[0])
    except (ValueError, IndexError):
        raise ValueError("not an XYZ file: first line must be the atom count")
    body = lines[2:2 + n]
    if len(body) != n:
        raise ValueError(f"XYZ declares {n} atoms but has {len(body)} coordinate lines")
    atoms = []
    for ln in body:
        p = ln.split()
        if len(p) < 4:
            raise ValueError(f"bad XYZ line: {ln!r}")
        atoms.append((p[0].capitalize(), (float(p[1]), float(p[2]), float(p[3]))))
    return atoms, (lines[1] if len(lines) > 1 else "")


def write_xyz(atoms, path, comment=""):
    with open(path, "w") as f:
        f.write(f"{len(atoms)}\n{comment}\n")
        for s, (x, y, z) in atoms:
            f.write(f"{s:<2s} {x:12.6f} {y:12.6f} {z:12.6f}\n")


def fragment(name):
    if name not in FRAGMENTS:
        raise KeyError(f"unknown fragment {name!r}; available {sorted(FRAGMENTS)}")
    return read_xyz(os.path.join(DATA_DIR, FRAGMENTS[name]))[0]


def load_hamiltonian_json(path_or_dict):
    """Custom Hamiltonian. Accepts (a) the repo's MolecularProblem JSON, or (b)
    {"name", "n_qubits", "n_alpha", "n_beta", "terms": [["XXYY", coeff], ...] | [{"pauli": .., "coeff": ..}], optional e_core, hf_energy, fci_energy}."""
    d = json.load(open(path_or_dict)) if isinstance(path_or_dict, (str, os.PathLike)) else dict(path_or_dict)
    if "hamiltonian" in d:
        return MolecularProblem.from_json_dict(d)
    if "terms" not in d or "n_qubits" not in d:
        raise ValueError("Hamiltonian JSON needs 'n_qubits' and 'terms'")
    n = int(d["n_qubits"])
    H = PauliSum(n)
    for t in d["terms"]:
        if isinstance(t, dict):
            lab, c = t["pauli"], t["coeff"]
        else:
            lab, c = t[0], t[1] + (1j * t[2] if len(t) > 2 else 0)
        H.add(lab, c)
    if not H.is_hermitian():
        raise ValueError("Hamiltonian is not Hermitian (complex coefficient on a Hermitian Pauli string?)")
    na, nb = int(d.get("n_alpha", n // 4)), int(d.get("n_beta", n // 4))
    prob = MolecularProblem(d.get("name", "custom-hamiltonian"), H, na, nb, n // 2, d.get("hf_energy", float("nan")), d.get("fci_energy", float("nan")),
                            d.get("e_core", 0.0), meta={"source": "pauli-json"})
    if not math.isfinite(prob.hf_energy):
        prob.hf_energy = float(H.expectation(hartree_fock_state(prob.n_orb, na, nb)))
    if not math.isfinite(prob.fci_energy):
        prob.fci_energy = float(H.exact_ground_energy(na, nb)) if n <= 13 else float("nan")
    return prob


def export_pauli_json(problem, path):
    d = {"name": problem.name, "n_qubits": problem.n_qubits, "n_alpha": problem.n_alpha, "n_beta": problem.n_beta, "e_core": problem.e_core,
         "hf_energy": problem.hf_energy, "fci_energy": problem.fci_energy,
         "terms": [[l, float(np.real(c))] for l, c in problem.hamiltonian.terms.items() if abs(np.imag(c)) < 1e-12]}
    json.dump(d, open(path, "w"), indent=1)
    return path


# ------------------------------------------------------------------------------------------------ Hamiltonian from geometry
def _key(atoms, charge, spin, basis, ncas, nelecas):
    s = json.dumps([[a, [round(c, 6) for c in xyz]] for a, xyz in atoms]) + f"|{charge}|{spin}|{basis}|{ncas}|{nelecas}"
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def hamiltonian_from_geometry(atoms, charge=0, spin=0, basis="sto-3g", ncas=4, nelecas=None, name=None, use_cache=True):
    """Active-space qubit Hamiltonian (Jordan-Wigner, 2*ncas qubits) around the HOMO-LUMO gap of a closed-shell molecule."""
    if spin != 0:
        raise ValueError("closed-shell (spin=0) systems only: UCCSD here uses n_alpha == n_beta")
    nelecas_req = nelecas
    key = _key(atoms, charge, spin, basis, ncas, nelecas)
    path = os.path.join(CACHE_DIR, key + ".json")
    if use_cache and os.path.exists(path):
        return MolecularProblem.from_json_dict(json.load(open(path)))
    try:
        from pyscf import gto, scf, mcscf, ao2mo
    except ImportError as e:
        raise ImportError("this geometry is not in the shipped cache and needs PySCF (pip install pyscf) to build its Hamiltonian") from e
    from chemistry.fermion import molecular_hamiltonian
    mol = gto.M(atom=[(s, tuple(c)) for s, c in atoms], basis=basis, charge=charge, spin=spin, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    if not mf.converged:
        raise RuntimeError("RHF did not converge for this geometry")
    nmo, nocc = mol.nao_nr(), mol.nelectron // 2
    ncas = min(ncas, nmo)
    if nelecas is None:                     # frontier-orbital active space: as many virtuals as exist (up to ncas/2) around the HOMO-LUMO gap
        virt_act = min(ncas // 2, nmo - nocc)
        occ_act = min(ncas - virt_act, nocc)
        ncas = occ_act + virt_act
        nelecas = 2 * occ_act
    if nelecas % 2 or nelecas > mol.nelectron or (mol.nelectron - nelecas) % 2:
        raise ValueError("active electron count incompatible with the molecule (core must hold an even number of electrons)")
    if (mol.nelectron - nelecas) // 2 + ncas > nmo:
        raise ValueError("active space does not fit into the orbital basis")
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.kernel()
    h1, e_core = mc.get_h1eff()
    eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
    H = molecular_hamiltonian(h1, eri, e_core)
    prob = MolecularProblem(name or "custom", H, nelecas // 2, nelecas // 2, ncas, float(mf.e_tot), float(mc.e_tot), float(e_core),
                            meta={"basis": basis, "ncas": ncas, "nelecas": nelecas, "charge": charge, "atoms": [[a, list(c)] for a, c in atoms]})
    if use_cache:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            json.dump(prob.to_json_dict(), open(path, "w"))
        except OSError:
            pass
    return prob


# ------------------------------------------------------------------------------------------------ ground state / VQE
def solve_ground_state(problem, maxiter=300, x0=None):
    v = VQE(problem.hamiltonian, problem.n_alpha, problem.n_beta, problem.n_orb)
    r = v.run_uccsd(x0=x0, maxiter=maxiter)
    r["hf_energy"] = float(problem.hf_energy)
    r["fci_energy"] = float(problem.fci_energy)
    r["correlation_energy_recovered_pct"] = (100.0 * (r["energy"] - problem.hf_energy) / (problem.fci_energy - problem.hf_energy)
                                             if abs(problem.fci_energy - problem.hf_energy) > 1e-9 else 100.0)
    return v, r


def binding_energy(complex_xyz, ligand_xyz, target_xyz, ncas=4, basis="sto-3g", maxiter=300, charge=0):
    """E_bind = E(complex) - E(ligand) - E(target); geometries as atom lists, xyz text/paths or fragment names."""
    def atoms_of(x):
        if isinstance(x, (list, tuple)):
            return x
        if isinstance(x, str) and x in FRAGMENTS:
            return fragment(x)
        return read_xyz(x)[0]
    parts, t0 = {}, time.time()
    for label, x in (("complex", complex_xyz), ("ligand", ligand_xyz), ("target", target_xyz)):
        atoms = atoms_of(x)
        prob = hamiltonian_from_geometry(atoms, charge, 0, basis, ncas, name=label)
        v, r = solve_ground_state(prob, maxiter)
        parts[label] = {"atoms": len(atoms), "active_space": f"({2 * (prob.n_alpha)}e, {prob.n_orb}o)", "qubits": prob.n_qubits, "pauli_terms": len(prob.hamiltonian), "e_hf": r["hf_energy"],
                        "e_vqe": r["energy"], "e_exact": r["fci_energy"], "vqe_error_mHa": (r["energy"] - r["fci_energy"]) * 1000,
                        "n_params": r["n_params"], "iterations": r["iterations"], "seconds": r["seconds"]}
    def be(key):
        return parts["complex"][key] - parts["ligand"][key] - parts["target"][key]
    res = {"basis": basis, "active_orbitals": ncas, "fragments": parts}
    for k, label in (("e_vqe", "vqe"), ("e_exact", "exact_active_space"), ("e_hf", "hartree_fock")):
        res[f"binding_{label}_Ha"] = be(k)
        res[f"binding_{label}_kcal_mol"] = be(k) * HARTREE_TO_KCAL
    res["vqe_vs_exact_kcal_mol"] = res["binding_vqe_kcal_mol"] - res["binding_exact_active_space_kcal_mol"]
    res["correlation_contribution_kcal_mol"] = res["binding_exact_active_space_kcal_mol"] - res["binding_hartree_fock_kcal_mol"]
    res["chemical_accuracy_vqe_vs_exact"] = bool(abs(res["vqe_vs_exact_kcal_mol"]) < CHEMICAL_ACCURACY * HARTREE_TO_KCAL)
    res["seconds"] = time.time() - t0
    res["size_consistent"] = False
    res["headline_note"] = ("The Hartree-Fock binding energy is the physically meaningful number here. The CAS/VQE value adds correlation computed in DIFFERENT active spaces for "
                            "complex, ligand and target, so the correlation increment is not size-consistent (it is dominated by how much correlation each active space captures). "
                            "Use the VQE-vs-exact difference per system to validate the quantum solver, not the absolute CAS binding energy to predict affinity.")
    res["caveats"] = ["No basis-set-superposition-error correction; STO-3G over-binds/under-binds hydrogen bonds qualitatively.",
                      "Fragments use equal-size active spaces around their own HOMO-LUMO gap; the HF part dominates the binding energy.",
                      "Binding energies are electronic energies at fixed geometries (no ZPE, thermal or solvation terms)."]
    return res


# ------------------------------------------------------------------------------------------------ noisy circuits
_SELF_INVERSE = {"h", "x", "y", "z", "cnot", "cx", "cz"}


def peephole(qc):
    """Cancel adjacent self-inverse gate pairs (H-H, CNOT-CNOT, ...) that act on the same qubits with nothing in between (standard transpiler pass)."""
    from core_engine.circuit import QuantumCircuit
    out = []
    for op in qc.ops:
        name, qs, ps = op
        qset = set(qs)
        j = None
        for k in range(len(out) - 1, -1, -1):
            if set(out[k][1]) & qset:
                j = k
                break
        if j is not None and out[j][0] == name and tuple(out[j][1]) == tuple(qs) and name in _SELF_INVERSE:
            out.pop(j)
        else:
            out.append(op)
    new = QuantumCircuit(qc.n_qubits)
    new.ops.extend(out)
    return new


def ansatz_circuit(vqe: VQE, theta, fold=1, singles=True, optimize=True):
    """UCCSD circuit (HF preparation + Pauli-exponential rotations -> H/S/CNOT/RZ). fold = odd integer: every CNOT is replaced by `fold`
    copies (identity in the ideal case) for zero-noise extrapolation. singles=False builds the doubles-only (compact) ansatz."""
    from core_engine.circuit import QuantumCircuit
    if fold < 1 or fold % 2 == 0:
        raise ValueError("fold must be an odd positive integer")
    npar, rots = vqe.build_uccsd(singles, True)
    if len(theta) != npar:
        raise ValueError(f"theta has {len(theta)} entries but the ansatz has {npar} parameters")
    psi0 = hartree_fock_state(vqe.n_orb, vqe.n_alpha, vqe.n_beta)
    idx = int(np.nonzero(psi0)[0][0])
    bits = format(idx, f"0{vqe.n}b")
    qc = QuantumCircuit(vqe.n)
    for q, b in enumerate(bits):
        if b == "1":
            qc.x(q)
    for k, op, fac in rots:
        exp_pauli_circuit(qc, op.label, fac * theta[k])
    if optimize:
        qc = peephole(qc)
    if fold == 1:
        return qc
    out = QuantumCircuit(vqe.n)
    for name, qs, ps in qc.ops:
        reps = fold if (len(qs) == 2 and name in ("cnot", "cx")) else 1
        for _ in range(reps):
            out.ops.append((name, qs, ps))
    return out


def circuit_stats(qc):
    two = sum(1 for _, qs, _ in qc.ops if len(qs) == 2)
    return {"gates": len(qc.ops), "two_qubit_gates": two}


def noisy_energy(vqe: VQE, theta, profile="ionq_forte_enterprise", fold=1, engine="auto", model=None, singles=True):
    """<H> of the (noisy) UCCSD state from an exact density-matrix simulation under a hardware noise profile."""
    from noise_channel.kraus import DensityMatrix, NoiseModel, MAX_DENSITY_QUBITS
    if vqe.n > MAX_DENSITY_QUBITS:
        raise MemoryError(f"density-matrix noise simulation limited to {MAX_DENSITY_QUBITS} qubits")
    qc = ansatz_circuit(vqe, theta, fold, singles)
    m = model or NoiseModel.from_profile(profile, engine=engine)
    dm = DensityMatrix(vqe.n, engine=engine)
    for kind, obj, qs in m.compile_circuit(qc):
        (dm.unitary if kind == "unitary" else dm.kraus)(obj, list(qs))
    H = vqe.H.to_matrix()
    return float(np.real(np.trace(dm.matrix() @ H)))


def zero_noise_extrapolate(scales, energies):
    s, e = np.asarray(scales, float), np.asarray(energies, float)
    lin = np.polyfit(s, e, 1)
    out = {"linear": float(np.polyval(lin, 0.0))}
    if len(s) >= 3:
        out["richardson_quadratic"] = float(np.polyval(np.polyfit(s, e, 2), 0.0))
    return out


def noisy_vqe_point(problem, theta, vqe, profile, fold_scales=(1, 3, 5), engine="auto", compact=True):
    """Noisy + ZNE energy. compact=True re-optimises a doubles-only UCCSD (singles vanish by symmetry for closed-shell systems like H2) and
    cancels redundant gates, giving the shallowest circuit this ansatz family offers; compact=False uses the full UCCSD circuit."""
    if compact:
        r2 = vqe.run_uccsd(singles=False, x0=None)
        th, singles = r2["params"], False
    else:
        th, singles = theta, True
    es = [noisy_energy(vqe, th, profile, f, engine, singles=singles) for f in fold_scales]
    z = zero_noise_extrapolate(fold_scales, es)
    st = circuit_stats(ansatz_circuit(vqe, th, 1, singles))
    return {"energies_by_fold": dict(zip(map(int, fold_scales), es)), "raw": es[0], "zne_linear": z["linear"], "zne_richardson": z.get("richardson_quadratic"),
            "ansatz": "doubles-only UCCSD" if compact else "full UCCSD", **st, "noiseless_energy_of_ansatz": float(vqe.H.expectation(_state_of(vqe, th, singles)))}


def _state_of(vqe, th, singles):
    npar, rots = vqe.build_uccsd(singles, True)
    psi = hartree_fock_state(vqe.n_orb, vqe.n_alpha, vqe.n_beta)
    for k, op, fac in rots:
        psi = op.rotate(psi, fac * th[k])
    return psi


# ------------------------------------------------------------------------------------------------ dissociation curves
def displace_fragment(atoms, moving, axis_from, axis_to, distance):
    """Place the atoms `moving` so that the distance between atom axis_from and atom axis_to equals `distance` (rigid translation along the bond)."""
    p_from = np.array(atoms[axis_from][1], float)
    p_to = np.array(atoms[axis_to][1], float)
    u = (p_to - p_from) / np.linalg.norm(p_to - p_from)
    shift = (distance - np.linalg.norm(p_to - p_from)) * u
    out = []
    for i, (s, c) in enumerate(atoms):
        out.append((s, tuple(np.array(c, float) + (shift if i in moving else 0.0))))
    return out


def _molecule(system, R, basis="sto-3g"):
    """Diatomic problem from the on-disk cache (works without PySCF), else built via chemistry.molecules (PySCF) and cached."""
    path = os.path.join(CACHE_DIR, f"mol_{system.upper()}_{basis}_{R:.4f}.json")
    if os.path.exists(path):
        return MolecularProblem.from_json_dict(json.load(open(path)))
    from chemistry.molecules import molecule
    prob = molecule(system, bond=R, basis=basis)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        json.dump(prob.to_json_dict(), open(path, "w"))
    except OSError:
        pass
    return prob


def dissociation_curve(system="H2", distances=None, noise_profile=None, ncas=None, basis="sto-3g", fold_scales=(1, 3, 5), max_noisy_qubits=8,
                       atoms=None, moving=None, axis=None, maxiter=300, engine="auto", verbose=False):
    """Potential-energy curve with HF, exact active-space, noiseless VQE and (optionally) noisy / ZNE-mitigated VQE energies.
    system: 'H2' | 'LiH' (diatomics from chemistry.molecules; cached grid works without PySCF) or atoms=[...] with moving=[atom indices] and
    axis=(i, j): the distance between atoms i and j is scanned by translating the `moving` atoms."""
    rows, t0, x0 = [], time.time(), None
    if atoms is None:
        distances = distances or ([0.4, 0.5, 0.6, 0.735, 0.9, 1.1, 1.4, 1.8, 2.2, 2.8] if system.upper() == "H2" else [1.0, 1.3, 1.595, 1.9, 2.3, 2.8, 3.4])
    elif not distances or moving is None or axis is None:
        raise ValueError("custom scans need distances, moving and axis")
    for R in distances:
        prob = _molecule(system, R, basis) if atoms is None else hamiltonian_from_geometry(
            displace_fragment(atoms, set(moving), axis[0], axis[1], R), 0, 0, basis, ncas or 4, name=f"scan-{R}")
        v, r = solve_ground_state(prob, maxiter, x0)
        x0 = r["params"]
        row = {"R_angstrom": float(R), "qubits": prob.n_qubits, "e_hf": r["hf_energy"], "e_exact": r["fci_energy"], "e_vqe": r["energy"],
               "vqe_error_mHa": (r["energy"] - r["fci_energy"]) * 1000.0, "iterations": r["iterations"]}
        if noise_profile:
            if prob.n_qubits > max_noisy_qubits:
                row["noisy_skipped"] = f"{prob.n_qubits} qubits > max_noisy_qubits={max_noisy_qubits}"
            else:
                nz = noisy_vqe_point(prob, r["params"], v, noise_profile, fold_scales, engine)
                row.update(circuit_gates=nz["gates"], circuit_two_qubit_gates=nz["two_qubit_gates"], e_noisy=nz["raw"], e_zne=nz["zne_linear"], e_zne_richardson=nz["zne_richardson"],
                           noisy_error_mHa=(nz["raw"] - r["fci_energy"]) * 1000.0, zne_error_mHa=(nz["zne_linear"] - r["fci_energy"]) * 1000.0)
        if verbose:
            print(f"  R={R:.3f}  HF={row['e_hf']:.5f}  FCI={row['e_exact']:.5f}  VQE={row['e_vqe']:.5f}", row.get("e_noisy"))
        rows.append(row)
    out = {"system": system if atoms is None else "custom geometry", "basis": basis, "noise_profile": noise_profile, "fold_scales": list(fold_scales),
           "points": rows, "seconds": time.time() - t0}
    # curve descriptors (equilibrium = cubic-spline minimum of the exact curve; dissociation energy to the last point)
    xs = np.array([r["R_angstrom"] for r in rows]); ex = np.array([r["e_exact"] for r in rows]); vq = np.array([r["e_vqe"] for r in rows])
    if len(rows) >= 3:
        i = int(np.argmin(ex))
        if 0 < i < len(xs) - 1:                                   # cubic-spline minimum between the neighbours of the grid minimum
            from scipy.interpolate import CubicSpline
            from scipy.optimize import minimize_scalar
            cs = CubicSpline(xs, ex)
            out["equilibrium_bond_angstrom"] = float(minimize_scalar(cs, bounds=(xs[i - 1], xs[i + 1]), method="bounded").x)
        else:
            out["equilibrium_bond_angstrom"] = float(xs[i])
        out["dissociation_energy_exact_kcal_mol"] = float((ex[-1] - ex.min()) * HARTREE_TO_KCAL)
        out["dissociation_energy_vqe_kcal_mol"] = float((vq[-1] - vq.min()) * HARTREE_TO_KCAL)
        out["max_vqe_error_mHa"] = float(np.max(np.abs(vq - ex)) * 1000)
        out["rows_with_noise"] = sum("e_noisy" in r for r in rows)
        if out["rows_with_noise"]:
            nz = [r for r in rows if "e_noisy" in r]
            out["mean_abs_noisy_error_mHa"] = float(np.mean([abs(r["noisy_error_mHa"]) for r in nz]))
            out["mean_abs_zne_error_mHa"] = float(np.mean([abs(r["zne_error_mHa"]) for r in nz]))
    return out


def noise_profile_sweep(system="H2", bond=0.735, profiles=("ideal", "ionq_forte_enterprise", "ibm_fez", "ibm_sherbrooke", "noisy_nisq"), fold_scales=(1, 3, 5)):
    """Energy error of one geometry across hardware profiles (hardware selection evidence for a pilot)."""
    prob = _molecule(system, bond)
    v, r = solve_ground_state(prob)
    rows = []
    for p in profiles:
        nz = noisy_vqe_point(prob, r["params"], v, p, fold_scales)
        circ = {"gates": nz["gates"], "two_qubit_gates": nz["two_qubit_gates"], "ansatz": nz["ansatz"]}
        rows.append({"profile": p, "e_noisy": nz["raw"], "e_zne": nz["zne_linear"], "noisy_error_mHa": (nz["raw"] - r["fci_energy"]) * 1000,
                     "zne_error_mHa": (nz["zne_linear"] - r["fci_energy"]) * 1000,
                     "chemical_accuracy_after_zne": bool(abs(nz["zne_linear"] - r["fci_energy"]) < CHEMICAL_ACCURACY)})
    return {"system": system, "bond": bond, "exact": r["fci_energy"], "circuit": circ, "profiles": rows}


def drug_target_demo(ncas=4, noise_profile="ionq_forte_enterprise"):
    """End-to-end demo: H2O ligand fragment binding to an HF target fragment + noisy H2 dissociation curve."""
    be = binding_energy("water_hf_complex", "water", "hf", ncas=ncas)
    curve = dissociation_curve("H2", noise_profile=noise_profile)
    return {"binding": be, "dissociation_H2": curve, "noise_sweep": noise_profile_sweep()}


def drug_markdown(res):
    L = ["# Bio-Pharma: VQE binding energies & noisy dissociation curves -- proof report", "", f"> {DISCLAIMER}", ""]
    b = res["binding"]
    L += ["## 1. Ligand-fragment binding energy (H2O ... HF hydrogen bond, model of a ligand-target H-bond)", "",
          f"STO-3G, {b['active_orbitals']} active orbitals per system ({2 * b['active_orbitals']} qubits).", "",
          md_table([{"system": k, **v} for k, v in b["fragments"].items()], ["system", "atoms", "active_space", "qubits", "pauli_terms", "e_hf", "e_exact", "e_vqe", "vqe_error_mHa", "iterations"],
                   ["System", "Atoms", "Active space", "Qubits", "Pauli terms", "E(HF) Ha", "E(exact CAS) Ha", "E(VQE) Ha", "VQE error (mHa)", "Iterations"]), "",
          md_table([{"method": "Hartree-Fock", "kcal": b["binding_hartree_fock_kcal_mol"]}, {"method": "Exact active space (CASCI)", "kcal": b["binding_exact_active_space_kcal_mol"]},
                    {"method": "VQE (UCCSD)", "kcal": b["binding_vqe_kcal_mol"]}], ["method", "kcal"], ["Method", "Binding energy (kcal/mol)"]), "",
          f"**Reading this table:** {b['headline_note']}", "",
          f"VQE vs exact active space: {fmt(b['vqe_vs_exact_kcal_mol'])} kcal/mol (chemical accuracy 1.0 kcal/mol: {fmt(b['chemical_accuracy_vqe_vs_exact'])}). "
          f"Correlation contribution to binding: {fmt(b['correlation_contribution_kcal_mol'])} kcal/mol.", ""]
    L += ["Caveats:", ""] + [f"* {c}" for c in b["caveats"]] + [""]
    c = res["dissociation_H2"]
    L += [f"## 2. H2 dissociation curve{' under noise profile `' + c['noise_profile'] + '`' if c['noise_profile'] else ''}", "",
          md_table(c["points"], ["R_angstrom", "e_hf", "e_exact", "e_vqe", "vqe_error_mHa"] + (["e_noisy", "noisy_error_mHa", "e_zne", "zne_error_mHa"] if c["noise_profile"] else []),
                   ["R (A)", "HF", "Exact", "VQE", "VQE err (mHa)"] + (["Noisy VQE", "Noisy err (mHa)", "ZNE VQE", "ZNE err (mHa)"] if c["noise_profile"] else [])), "",
          f"Equilibrium bond (fit): {fmt(c.get('equilibrium_bond_angstrom'))} A; max noiseless VQE error {fmt(c.get('max_vqe_error_mHa'))} mHa."
          + (f" Mean |error|: noisy {fmt(c.get('mean_abs_noisy_error_mHa'))} mHa -> ZNE {fmt(c.get('mean_abs_zne_error_mHa'))} mHa." if c["noise_profile"] else ""), ""]
    n = res["noise_sweep"]
    L += [f"## 3. Hardware-profile sweep ({n['system']}, R={n['bond']} A, circuit: {n['circuit']['ansatz']}, {n['circuit']['gates']} gates / {n['circuit']['two_qubit_gates']} two-qubit)", "",
          md_table(n["profiles"], ["profile", "noisy_error_mHa", "zne_error_mHa", "chemical_accuracy_after_zne"], ["Profile", "Noisy error (mHa)", "After ZNE (mHa)", "Within 1.6 mHa after ZNE"]), "",
          "Interpretation: even the compact doubles-only UCCSD circuit is deep for today's two-qubit error rates -- the sweep quantifies how far, and which hardware profile is closest to usable.", ""]
    return "\n".join(L)
