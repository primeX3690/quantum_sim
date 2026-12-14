# my_quantum_core

A from-scratch quantum circuit simulator — statevector + matrix-product-state (MPS) engines, hardware-calibrated noise models, QKD (BB84), VQE, and an OpenQASM front-end. Built with **zero external quantum SDKs** (no Qiskit, no Cirq) — only NumPy/SciPy for the reference engine, with an optional C++17/Eigen/OpenMP core for speed.

> **Noise presets calibrated from official public hardware datasheets and IBM Quantum backend telemetry.**

---

## Highlights

- **Statevector engine** — custom gate matrices, Bell/GHZ entanglement, Grover's search, QFT, Shor's algorithm, quantum error correction, pulse-level control
- **Matrix-product-state (MPS) engine** — memory-efficient tensor-network representation; simulates 100+ qubit circuits on 8 GB RAM
- **Verified hardware noise models** — `ibm_fez`, `ibm_marrakesh` (IBM Heron r2), `ionq_forte_enterprise` (IonQ trapped-ion), `qpiai_indus_25q` (QpiAI superconducting) — T1/T2 relaxation, depolarizing gate errors, and readout error taken exactly from public datasheets / telemetry
- **C++17 / Eigen / OpenMP core** — fused MPS contraction + SVD truncation, Kraus noise kernels, and a batched BB84 kernel, exposed to Python via pybind11; falls back cleanly to NumPy when not built
- **QKD** — BB84 with a real intercept-resend eavesdropper model, QBER estimation, key sifting
- **VQE** — from-scratch variational quantum eigensolver (H2 ground-state energy, STO-3G)
- **OpenQASM 2.0/3.0 parser** — run `.qasm` circuits directly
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
