# Bio-Pharma: VQE binding energies & noisy dissociation curves -- proof report

> These results come from a classical simulation of quantum algorithms and from published resource-estimation models. They are decision-support evidence for a pilot, not a certification, not investment/medical/legal advice and not a claim of quantum advantage on production data.

## 1. Ligand-fragment binding energy (H2O ... HF hydrogen bond, model of a ligand-target H-bond)

STO-3G, 4 active orbitals per system (8 qubits).

| System | Atoms | Active space | Qubits | Pauli terms | E(HF) Ha | E(exact CAS) Ha | E(VQE) Ha | VQE error (mHa) | Iterations |
|---|---|---|---|---|---|---|---|---|---|
| complex | 5 | (4e, 4o) | 8 | 105 | -173.5 | -173.5 | -173.5 | 1.990e-10 | 4 |
| ligand | 3 | (4e, 4o) | 8 | 105 | -74.96 | -74.97 | -74.97 | 2.937e-04 | 7 |
| target | 2 | (6e, 4o) | 8 | 105 | -98.57 | -98.59 | -98.59 | -2.132e-10 | 6 |

| Method | Binding energy (kcal/mol) |
|---|---|
| Hartree-Fock | -7.494 |
| Exact active space (CASCI) | 9.451 |
| VQE (UCCSD) | 9.451 |

**Reading this table:** The Hartree-Fock binding energy is the physically meaningful number here. The CAS/VQE value adds correlation computed in DIFFERENT active spaces for complex, ligand and target, so the correlation increment is not size-consistent (it is dominated by how much correlation each active space captures). Use the VQE-vs-exact difference per system to validate the quantum solver, not the absolute CAS binding energy to predict affinity.

VQE vs exact active space: -1.843e-04 kcal/mol (chemical accuracy 1.0 kcal/mol: yes). Correlation contribution to binding: 16.94 kcal/mol.

Caveats:

* No basis-set-superposition-error correction; STO-3G over-binds/under-binds hydrogen bonds qualitatively.
* Fragments use equal-size active spaces around their own HOMO-LUMO gap; the HF part dominates the binding energy.
* Binding energies are electronic energies at fixed geometries (no ZPE, thermal or solvation terms).

## 2. H2 dissociation curve under noise profile `ionq_forte_enterprise`

| R (A) | HF | Exact | VQE | VQE err (mHa) | Noisy VQE | Noisy err (mHa) | ZNE VQE | ZNE err (mHa) |
|---|---|---|---|---|---|---|---|---|
| 0.5 | -1.043 | -1.055 | -1.055 | 8.882e-13 | -0.7683 | 286.9 | -0.9001 | 155 |
| 0.735 | -1.117 | -1.137 | -1.137 | 2.220e-13 | -0.9266 | 210.7 | -1.023 | 114.3 |
| 1.5 | -0.9109 | -0.9981 | -0.9981 | 2.545e-10 | -0.8893 | 108.9 | -0.9368 | 61.38 |

Equilibrium bond (fit): 0.9464 A; max noiseless VQE error 2.545e-10 mHa. Mean |error|: noisy 202.2 mHa -> ZNE 110.2 mHa.

## 3. Hardware-profile sweep (H2, R=0.735 A, circuit: doubles-only UCCSD, 142 gates / 48 two-qubit)

| Profile | Noisy error (mHa) | After ZNE (mHa) | Within 1.6 mHa after ZNE |
|---|---|---|---|
| ideal | 1.088e-11 | 9.770e-12 | yes |
| ionq_forte_enterprise | 210.7 | 114.3 | no |
| ibm_fez | 166.4 | 79.99 | no |
| ibm_sherbrooke | 440.1 | 354 | no |
| noisy_nisq | 964.4 | 956.8 | no |

Interpretation: even the compact doubles-only UCCSD circuit is deep for today's two-qubit error rates -- the sweep quantifies how far, and which hardware profile is closest to usable.
