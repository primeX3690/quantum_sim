# my_quantum_core - Performance Benchmark Report

_Generated 2026-12-20 19:03:57 by `benchmarks/performance_report.py` (--quick); 3 repeats per fast case (median reported)._

> Noise presets calibrated from official public hardware datasheets and IBM Quantum backend telemetry.

## Machine these numbers were measured on

| Item | Value |
|---|---|
| CPU | Intel(R) Xeon(R) Processor |
| Cores (logical / physical) | 1 / 1 |
| RAM total / free at start (GB) | 4.19 / 3.82 |
| OS | Linux-6.18.44-fc-v3140-x86_64-with-glibc2.39 |
| Python / NumPy | 3.12.3 / 2.5.4 |
| Gate kernel backend | native - native C (loaded, 1 thread(s)) |
| Max dense qubits that fit in free RAM | 26 |

> These are measurements of **this machine only**. Re-run `python benchmarks/performance_report.py` on yours before quoting them.

## Demo 13 - MPS GHZ

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| GHZ-20 | mps | 20 | 20 | 20 | 0.3 ms | 0.3 ms | 0.1 ms | 2.4 KiB | bond dim 2; dense would need 0.0168 GB |
| GHZ-50 | mps | 50 | 50 | 50 | 0.6 ms | 0.6 ms | 0.0 ms | 6.1 KiB | bond dim 2; dense would need 1.8e+07 GB |
| GHZ-100 | mps | 100 | 100 | 100 | 1.3 ms | 1.2 ms | 0.0 ms | 12.4 KiB | bond dim 2; dense would need 2.03e+22 GB |

## MPS vs circuit complexity

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| brick-wall 16q x 1 layers | mps (chi<=64) | 16 | 40 | 3 | 0.8 ms | 0.8 ms | 0.0 ms | 1.0 KiB | bond dim 2; est. fidelity 1.0000; dense would need 0.00105 GB |
| brick-wall 16q x 2 layers | mps (chi<=64) | 16 | 79 | 6 | 0.9 ms | 0.9 ms | 0.0 ms | 1.9 KiB | bond dim 2; est. fidelity 1.0000; dense would need 0.00105 GB |
| brick-wall 16q x 4 layers | mps (chi<=64) | 16 | 158 | 12 | 1.9 ms | 1.9 ms | 0.0 ms | 6.6 KiB | bond dim 4; est. fidelity 1.0000; dense would need 0.00105 GB |

## Demo 18 - adaptive backend

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| GHZ-8 | statevector | 8 | 8 | 8 | 0.4 ms | 0.4 ms | 0.2 ms | - | 8 qubits: dense is instant |
| GHZ-30 | mps | 30 | 30 | 30 | 0.6 ms | 0.6 ms | 0.0 ms | - | 30 qubits does not fit a dense state here: MPS |
| GHZ-80 | mps | 80 | 80 | 80 | 1.3 ms | 1.3 ms | 0.0 ms | - | 80 qubits does not fit a dense state here: MPS |

## Demo 18 - noisy trajectories (20 traj)

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| noisy GHZ-6 | density | 6 | 6 | 6 | 9.4 ms | 9.3 ms | 0.3 ms | - | density matrix would need 6.55e-05 GB; fidelity vs ideal 0.959 |
| noisy GHZ-16 | trajectories/statevector | 16 | 16 | 16 | 823.8 ms | 763.1 ms | 35.8 ms | - | density matrix would need 68.7 GB; fidelity vs ideal 0.727 |

## Dense statevector scaling

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| QFT-style 10q | statevector | 10 | 55 | 19 | 0.4 ms | 0.4 ms | 0.0 ms | 16.0 KiB | peak RSS 46 MiB |
| QFT-style 14q | statevector | 14 | 105 | 27 | 1.5 ms | 1.5 ms | 0.0 ms | 256.0 KiB | peak RSS 46 MiB |
| QFT-style 18q | statevector | 18 | 171 | 35 | 14.8 ms | 14.8 ms | 0.0 ms | 4.0 MiB | peak RSS 51 MiB |

## Gate kernel (H gate)

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| H on 18q | numpy | 18 | 1 | 1 | 1.8 ms | 1.8 ms | 0.6 ms | 4.0 MiB |  |
| H on 18q | native C | 18 | 1 | 1 | 0.5 ms | 0.5 ms | 0.0 ms | 4.0 MiB |  |

## How to read this

- **MPS cost is set by entanglement, not qubit count.** GHZ / low-depth circuits stay at bond dimension 2, so 100-500 qubits are cheap. The 'MPS vs circuit complexity' table shows the other side: deeper random circuits grow the bond dimension and the cost, and with a bond cap the estimated fidelity drops. That is physics, not a bug.
- 'State memory' for MPS is the exact size of the tensors; for dense it is 2^n x 16 bytes. 'Peak RSS' is the whole process measured in a fresh interpreter.
- Noisy rows use 20 Monte-Carlo trajectories; the density-matrix equivalent is shown only to illustrate why it is not used.
- No Qiskit/Cirq timing comparison is included: none was measured, so none is claimed.
