# my_quantum_core

A from-scratch quantum circuit simulator — statevector + matrix-product-state (MPS) engines, hardware-calibrated noise models, QKD (BB84), VQE, and an OpenQASM front-end. Built with **zero external quantum SDKs** (no Qiskit, no Cirq) — only NumPy/SciPy for the reference engine, with an optional C++17/Eigen/OpenMP core for speed.

> **Noise presets calibrated from official public hardware datasheets and IBM Quantum backend telemetry.**

---

## New in 3.7

Two additive stacks, built **without touching any C++/CUDA kernel in `core_engine/native_cpp` or any existing algorithm/benchmark**
(all of it is new Python on top of the existing engines). Details: [VERTICALS.md](VERTICALS.md), [QUANTUM_INTERNET.md](QUANTUM_INTERNET.md),
[CHANGELOG_3.7.md](CHANGELOG_3.7.md), measured evidence in [QUANTUM_MEMORY_REPORT.md](QUANTUM_MEMORY_REPORT.md). Simulation / resource estimation only.

**1. Commercial vertical packs (`verticals/`)**

* **Banking & Financial Security Suite** (`verticals/banking/`)
  * `crypto_risk_audit.py` -- Shor resource model for RSA / ECC (Gidney-Ekera and Roetteler gate counts, surface-code overhead calibrated to the published
    RSA-2048 headline), Mosca / harvest-now-decrypt-later risk per asset, PQC migration plan (FIPS 203/204/205), decoy-BB84 QKD inter-branch link readiness
    (trusted-node planning, key-demand coverage, failover simulation) and an RBI Q-SAFE / SAMA readiness matrix -> **Quantum-Safe Migration & QKD Link Readiness Report**.
  * `portfolio_qaoa.py` -- cardinality-constrained portfolio selection with `algorithms/qaoa.py` and a quantum-inspired bifurcation solver vs classical baselines
    (in-sample and out-of-sample Sharpe improvements) + credit-default risk by maximum-likelihood **amplitude estimation** vs Monte Carlo at equal oracle budget.
* **Bio-Pharma & Drug Discovery Suite** (`verticals/biopharma/`)
  * `drug_vqe.py` -- load `.xyz` geometries or JSON Hamiltonians, ligand-fragment binding energies (VQE vs exact vs HF), dissociation curves under realistic hardware
    noise (Kraus models, `qcore_noise.hpp` path when built) with zero-noise extrapolation, hardware-profile sweep. Shipped caches run without PySCF.
  * `protein_folding_qaoa.py` -- 2D HP lattice protein folding (turn encoding, DFS-verified) and rigid-ligand docking / virtual screening optimised with QAOA.
* **REST**: `POST /api/v3/verticals/banking`, `POST /api/v3/verticals/biopharma` (also under `/v3/...`); **CLI**: `python -m verticals.run_demo` writes JSON + Markdown proof reports.

**2. Quantum memory + quantum repeater / quantum internet stack**

* `core_engine/quantum_memory.py` -- NV-diamond, trapped-ion / neutral-atom cavity and rare-earth AFC/EIT memory models: T1 (amplitude damping) and T2 / T2* (dephasing) by Kraus operators and
  Lindblad evolution (`qcore_lindblad.hpp` / `qcore_noise.hpp` paths when built), `eta_write` / `eta_read`, dark counts, `N_modes` multiplexing, NV attempt-induced dephasing,
  and a **surface-code-protected logical memory** (`algorithms/surface_code.py`) with a calibrated logical-error law.
* `algorithms/quantum_repeater.py` -- fiber (0.2 dB/km) and LEO/MEO/GEO satellite channels (turbulence, beam wander, scintillation), heralded / DLCZ / satellite-pair link generation,
  **BBPSSW and DEJMPS distillation** (closed form cross-checked by exact density-matrix simulation, F_in -> F_out > 0.98), **nested entanglement swapping** with BSM success, visibility,
  classical-communication delay and memory cut-off `tau_cutoff`, BBM92 secret-key rate, PLOB bound.
* `algorithms/quantum_internet_router.py` -- multi-node topologies (Delhi-Mumbai-Bengaluru backbone, satellite-to-ground), repeater planner, end-to-end key rate / fidelity /
  latency / memory-coherence utilisation vs unassisted fiber and the PLOB bound.
* **REST**: `POST /api/v3/quantum-memory/simulate`, `POST /api/v3/quantum-repeater/network`; **validation**: `python benchmarks/validate_quantum_memory.py` -> `QUANTUM_MEMORY_REPORT.md` + JSON.

```bash
# Build/refresh native C++17/OpenMP core and run numerical parity tests
python build_cpp.py --no-kernels
python -m pytest tests/test_cpp_parity.py -q

# Vertical solution packs (uses shipped sample data & Hamiltonian caches; no PySCF required)
python -m verticals.run_demo --profile quick                       # seconds; --profile standard for the full proof pack
# Banking reference CBOM / fiber / market / credit JSON templates: verticals/banking/sample_data/
# Bio-pharma reference .xyz geometries (H2, LiH, BeH2, H2O, aspirin/caffeine fragments): verticals/biopharma/molecules/

# Quantum memory & repeater validation (peer-reviewed NV / ion / rare-earth presets + ITU-T G.652 + Micius LEO)
python benchmarks/validate_quantum_memory.py --quick               # analytic T1/T2, distillation, swapping, PLOB, QEC checks
python -m algorithms.quantum_internet_router --src Delhi --dst Mumbai --memory trapped_ion_cavity_projected
curl -X POST localhost:8000/api/v3/quantum-memory/simulate -H 'content-type: application/json' -d '{"platform":"rare_earth_afc"}'
```

Honest limits: the repeater results beating the PLOB bound over 600 - 1400 km use `trapped_ion_cavity_projected`, a **roadmap-level** parameter set (demonstrated-class ion nodes
do not reach that distance in this model -- see the report); RBI Q-SAFE items are *recommendations under consultation*; HP folding and docking are toy lattice models; binding energies from
tiny active spaces validate the pipeline, not drug affinities.

---

## New in 3.6

* **Multi-hop trusted-node QKD network simulator** (10-50+ nodes) with fiber / free-space loss models,
  decoy-state key rates, eavesdropping attacks and failover. See [QKD_NETWORK.md](QKD_NETWORK.md) and
  [CHANGELOG_3.6.md](CHANGELOG_3.6.md). Simulation only.

```bash
python -m public_api.quantum_core qkd-net --nodes 25 --topology mesh --loss-db 26 --eavesdropper none
python -m public_api.quantum_core qkd-link --preset chandipur_trial
```

## New in 3.5

* `qsim` command line, Docker, standalone executable: see [LAB_QUICKSTART.md](LAB_QUICKSTART.md) and
  [CHANGELOG_3.5.md](CHANGELOG_3.5.md).

## New in 3.4

* **Gate fusion + SIMD cache-blocked statevector engine** and **quantum sensing suite** (Lindblad solver, NV /
  clock / Rydberg models, pulse protocols, Bayesian decoder, NV current-sensor demo). Simulation only.
* See [SENSING_AND_FUSION.md](SENSING_AND_FUSION.md) and [CHANGELOG_3.4.md](CHANGELOG_3.4.md); measured
  benchmarks are in [performance/](performance/oss_beat_report.md).

---

## Highlights

- **Statevector engine** — custom gate matrices, Bell/GHZ entanglement, Grover's search, QFT, Shor's algorithm, quantum error correction, pulse-level control
- **Matrix-product-state (MPS) engine** — memory-efficient tensor-network representation; simulates 100+ qubit circuits on 8 GB RAM
- **Verified hardware noise models** — `ibm_fez`, `ibm_marrakesh` (IBM Heron r2), `ionq_forte_enterprise` (IonQ trapped-ion), `qpiai_indus_25q` (QpiAI superconducting) — T1/T2 relaxation, depolarizing gate errors, and readout error taken exactly from public datasheets / telemetry
- **C++17 / Eigen / OpenMP core** — fused MPS contraction + SVD truncation, Kraus noise kernels, and a batched BB84 kernel, exposed to Python via pybind11; falls back cleanly to NumPy when not built
- **QKD** — BB84 / decoy-state / B92 / E91, Cascade and LDPC reconciliation, privacy amplification, lossy fiber and free-space links, trusted-node network simulation
- **VQE** — from-scratch variational quantum eigensolver (H2 ground-state energy, STO-3G)
- **OpenQASM 2.0/3.0 parser** — run `.qasm` circuits directly
- **Vertical solution packs** — banking (quantum-safe migration audit, QKD readiness, portfolio QAOA, credit amplitude estimation) and bio-pharma (VQE binding energies under noise, HP folding/docking); see *New in 3.7*
- **Quantum memory & repeater network** — NV / ion / rare-earth memory models, BBPSSW/DEJMPS distillation, nested swapping, fiber + satellite links, PLOB-bound benchmarking
- **REST API** (FastAPI) + web dashboard for interactive noise/circuit exploration
- **Closed-source wheel packaging** — optional pipeline to ship a compiled, IP-protected distribution

---

## Quick start

```bash
pip install -r requirements.txt          # numpy, scipy, fastapi, uvicorn, psutil
python -m pytest -q                       # run the test suite





from core_engine.circuit import QuantumCircuit

qc = QuantumCircuit(3)
qc.h(0).cnot(0, 1).cnot(1, 2)             # 3-qubit GHZ state
result = qc.run(shots=1000)
print(result["counts"])                   # {'000': ~500, '111': ~500}





from core_engine.mps_engine import MPSState

m = MPSState(100)
m.h(0)
for i in range(99):
    m.cnot(i, i + 1)
print(m.sample(1000, seed=1))             # {'000...0': ~500, '111...1': ~500}






from noise_channel.kraus import NoiseModel, run_noisy_kraus

model = NoiseModel.from_profile("ibm_fez")          # exact T1/T2/gate-error/readout
result = run_noisy_kraus(qc, model, shots=2000, method="density")
print(result["fidelity_to_ideal"], result["counts"])






from algorithms.qkd_bb84 import simulate_bb84

clean = simulate_bb84(5000, eavesdropper=False, seed=1)
attacked = simulate_bb84(5000, eavesdropper=True, seed=1)
print(clean["qber"], attacked["qber"], attacked["eavesdropper_detected"])
