# my_quantum_core - Performance Benchmark Report

_Generated 2026-10-13 08:41:44 by `benchmarks/performance_report.py`; 5 repeats per fast case (median reported)._

## Machine these numbers were measured on

| Item | Value |
|---|---|
| CPU | Intel(R) Xeon(R) Processor @ 2.80GHz |
| Cores (logical / physical) | 1 / 1 |
| RAM total / free at start (GB) | 4.19 / 3.9 |
| OS | Linux-6.18.44-fc-v114-x86_64-with-glibc2.39 |
| Python / NumPy | 3.12.3 / 2.4.4 |
| Gate kernel backend | native - native C (loaded, 1 thread(s)) |
| Max dense qubits that fit in free RAM | 26 |

> These are measurements of **this machine only**. Re-run `python benchmarks/performance_report.py` on yours before quoting them.

## Demo 13 - MPS GHZ

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| GHZ-20 | mps | 20 | 20 | 20 | 1.5 ms | 1.3 ms | 0.3 ms | 2.4 KiB | bond dim 2; dense would need 0.0168 GB |
| GHZ-50 | mps | 50 | 50 | 50 | 3.8 ms | 3.6 ms | 0.5 ms | 6.1 KiB | bond dim 2; dense would need 1.8e+07 GB |
| GHZ-100 | mps | 100 | 100 | 100 | 8.2 ms | 7.8 ms | 1.1 ms | 12.4 KiB | bond dim 2; dense would need 2.03e+22 GB |
| GHZ-200 | mps | 200 | 200 | 200 | 21.0 ms | 17.5 ms | 2.0 ms | 24.9 KiB | bond dim 2; dense would need 2.57e+52 GB |
| GHZ-500 | mps | 500 | 500 | 500 | 38.7 ms | 37.0 ms | 1.6 ms | 62.4 KiB | bond dim 2; dense would need 5.24e+142 GB |

## MPS vs circuit complexity

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| brick-wall 24q x 1 layers | mps (chi<=64) | 24 | 60 | 3 | 1.7 ms | 1.5 ms | 0.2 ms | 1.5 KiB | bond dim 2; est. fidelity 1.0000; dense would need 0.268 GB |
| brick-wall 24q x 2 layers | mps (chi<=64) | 24 | 119 | 6 | 4.1 ms | 4.0 ms | 0.1 ms | 2.9 KiB | bond dim 2; est. fidelity 1.0000; dense would need 0.268 GB |
| brick-wall 24q x 4 layers | mps (chi<=64) | 24 | 238 | 12 | 9.9 ms | 9.7 ms | 0.2 ms | 10.6 KiB | bond dim 4; est. fidelity 1.0000; dense would need 0.268 GB |
| brick-wall 24q x 6 layers | mps (chi<=64) | 24 | 357 | 18 | 17.2 ms | 16.3 ms | 0.4 ms | 38.6 KiB | bond dim 8; est. fidelity 1.0000; dense would need 0.268 GB |

## Demo 18 - adaptive backend

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| GHZ-8 | statevector | 8 | 8 | 8 | 0.5 ms | 0.5 ms | 0.4 ms | - | 8 qubits: dense is instant |
| GHZ-30 | mps | 30 | 30 | 30 | 34.9 ms | 34.6 ms | 2.1 ms | - | 30 qubits does not fit a dense state here: MPS |
| GHZ-80 | mps | 80 | 80 | 80 | 103.5 ms | 99.2 ms | 19.3 ms | - | 80 qubits does not fit a dense state here: MPS |

## Demo 18 - noisy trajectories (20 traj)

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| noisy GHZ-6 | density | 6 | 6 | 6 | 16.4 ms | 16.0 ms | 0.6 ms | - | density matrix would need 6.55e-05 GB; fidelity vs ideal 0.959 |
| noisy GHZ-16 | trajectories/statevector | 16 | 16 | 16 | 1.07 s | 1.05 s | 9.8 ms | - | density matrix would need 68.7 GB; fidelity vs ideal 0.727 |
| noisy GHZ-40 | trajectories/mps | 40 | 40 | 40 | 817.5 ms | 620.0 ms | 188.9 ms | - | density matrix would need 1.93e+16 GB; fidelity vs ideal 0.362 |

## Dense statevector scaling

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| QFT-style 10q | statevector | 10 | 55 | 19 | 1.4 ms | 1.4 ms | 0.1 ms | 16.0 KiB | peak RSS 44 MiB |
| QFT-style 14q | statevector | 14 | 105 | 27 | 4.3 ms | 4.1 ms | 0.6 ms | 256.0 KiB | peak RSS 44 MiB |
| QFT-style 16q | statevector | 16 | 136 | 31 | 13.3 ms | 12.8 ms | 1.4 ms | 1.0 MiB | peak RSS 44 MiB |
| QFT-style 18q | statevector | 18 | 171 | 35 | 88.1 ms | 74.4 ms | 7.0 ms | 4.0 MiB | peak RSS 55 MiB |
| QFT-style 20q | statevector | 20 | 210 | 39 | 274.8 ms | 274.8 ms | 0.0 ms | 16.0 MiB | peak RSS 87 MiB |
| QFT-style 22q | statevector | 22 | 253 | 43 | 1.44 s | 1.44 s | 0.0 ms | 64.0 MiB | peak RSS 199 MiB |

## Gate kernel (H gate)

| Circuit | Backend | Qubits | Gates | Depth | Median | Min | Stdev | State memory | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| H on 22q | numpy | 22 | 1 | 1 | 49.6 ms | 49.2 ms | 2.2 ms | 64.0 MiB |  |
| H on 22q | native C | 22 | 1 | 1 | 10.5 ms | 10.5 ms | 0.1 ms | 64.0 MiB |  |

## How to read this

- **MPS cost is set by entanglement, not qubit count.** GHZ / low-depth circuits stay at bond dimension 2, so 100-500 qubits are cheap. The 'MPS vs circuit complexity' table shows the other side: deeper random circuits grow the bond dimension and the cost, and with a bond cap the estimated fidelity drops. That is physics, not a bug.
- 'State memory' for MPS is the exact size of the tensors; for dense it is 2^n x 16 bytes. 'Peak RSS' is the whole process measured in a fresh interpreter.
- Noisy rows use 20 Monte-Carlo trajectories; the density-matrix equivalent is shown only to illustrate why it is not used.
- No Qiskit/Cirq timing comparison is included: none was measured, so none is claimed.
