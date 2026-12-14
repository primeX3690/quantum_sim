# Lab Validation Dossier - my_quantum_core v3.5.0

Generated 2026-12-13 00:50:33Z by `validation/make_validation_report.py` on **Intel(R) Xeon(R) Processor @ 2.10GHz** (1 logical core(s), 3.9 GB RAM), Python 3.12.3, NumPy 2.5.4, g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0.

**Result: 41 checks PASS, 0 FAIL, 1 NOT RUN** (lab + release checks) - plus the existing cross-checks, the test suite and the benchmark pass below. Everything in this document was produced by that single run; raw numbers are in `VALIDATION_DOSSIER.json`.

> **Scope statement.** The engine is validated against (a) closed-form / analytical results, (b) an independent textbook NumPy simulator that shares no code with it, (c) exhaustive or brute-force enumeration where the problem is small enough, and (d) a published formula for MPS memory. It has **not** been compared against Qiskit in this run (PENDING, needs Qiskit installed) and **not** executed on an NVIDIA GPU or a real QPU. Items in that category are listed explicitly in the last section.

## 1. Environment and artefact fingerprints

| Host item | Value |
|---|---|
| CPU | Intel(R) Xeon(R) Processor @ 2.10GHz |
| Cores | 1 logical, 1 physical |
| RAM | 3.9 GiB |
| OS | Ubuntu 24.04.5 LTS (kernel 6.18.44-fc-v1607) |

**Verified on this host (CPU / C++):** every check table below with status PASS. **Hardware-dependent, NOT verified:** execution on a real NVIDIA GPU, execution on a real QPU, and agreement of the noise presets with any live device.

- C++ core: `C++ core loaded (OpenMP, 1 thread(s))` (version 3.4.0, features statevector, pauli, mps, noise, bb84, stabilizer, damping, crosstalk, fusion, lindblad)
- CUDA backend: `unavailable (CuPy not installed)`; engine used for GPU-API calls here: **C++ core**

SHA-256 of the files that produced these results:

| File | SHA-256 |
|---|---|
| `core_engine/native_cpp/qcore_stabilizer.hpp` | `c1a00943eae78049...2dd07cb4` |
| `core_engine/native_cpp/qcore_noise.hpp` | `0f95bae6a2350d32...86b58e0b` |
| `core_engine/native_cpp/qcore_cpp.cpp` | `f62b1896d2320939...18edccb1` |
| `core_engine/native_cuda/qcore_cuda.cu` | `bfe723f7fd3388ca...a3bfe324` |
| `core_engine/cuda_backend.py` | `e87a08a582bf0400...7f708421` |
| `core_engine/stabilizer.py` | `8bfc541e5646bbea...65b3977c` |
| `core_engine/dynamic.py` | `f2949268c4541837...fcee2534` |
| `core_engine/circuit.py` | `d155dfc0b56f8683...1de2a54c` |
| `core_engine/mps_engine.py` | `9b9309be1844e860...9cf25f47` |
| `core_engine/measurement_channel.py` | `624de2974eb1614b...b19130a2` |
| `algorithms/surface_code.py` | `c459dbf15db2e638...cf224d4b` |
| `algorithms/error_correction.py` | `e3df92d73972e449...0deec9a8` |
| `qasm/openqasm.py` | `d9a3e010692c0292...dd42f288` |
| `noise_channel/calibration_noise.py` | `7e58ddb03e256bf6...264b321a` |
| `noise_channel/hardware_presets.json` | `150849674ecaa177...1b6a1f5c` |
| `noise_channel/cached_ibm_calibration.json` | `346355a08e079ad8...86bb85ec` |
| `validation/lab_checks.py` | `ddd78e64824a4319...1c7de677` |
| `validation/make_validation_report.py` | `e37a14e06e7393e3...71bf9647` |
| `validation/release_checks.py` | `7a6cd52b7cde80af...df49091d` |
| `core_engine/native_cpp/qcore_fusion.hpp` | `6e70fa77da930841...4f835836` |
| `core_engine/fusion.py` | `ad4a00f48c096dae...5b6f67bc` |
| `sensing/signal_processor.py` | `1a5bf0afed03f7a6...2ce29c14` |
| `public_api/quantum_core/cli.py` | `3c9d0595d0b71509...2d38a9d9` |
| `public_api/quantum_core/runner.py` | `ce1435544ac710ca...aa0048e4` |

## 2. Pre-existing cross-checks (re-run)

| Script | Result | Time |
|---|---|---:|
| `validation/reference_cross_check.py` | PASS (exit 0): wrote validation/results/reference_cross_check.json | 0.66 s |
| `validation/algorithm_cross_check.py` | PASS (exit 0): 34/34 passed; wrote validation/results/algorithm_cross_check.json | 17.24 s |
| `validation/external_reference_comparison.py` | PASS (exit 0): 4 sizes, all within the published bound | 0.0 s |

External anchor (published MPS memory formula, Chatelain et al. 2024, arXiv:2602.10830 App. A):

| Qubits | max bond dim chi | MPS bytes | published upper bound at that chi | within bound |
|---:|---:|---:|---:|---|
| 10 | 2 | 1,152 | 1,280 | yes |
| 16 | 2 | 1,920 | 2,048 | yes |
| 20 | 2 | 2,432 | 2,560 | yes |
| 24 | 2 | 2,944 | 3,072 | yes |

Independent NumPy reference: 78/78 checks, worst amplitude error 1.38e-13 (threshold 1e-09).
QFT / VQE vs independent implementations: 34/34 checks.

## 3. Stabilizer (Clifford tableau) simulator

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| A1 | Every tableau stabilizer generator has <P> = +1 on the dense statevector | 1.22e-15 max \|1-<P>\| | 0 | 1e-10 | **PASS** |
| A2 | Sampled joint measurement distribution vs exact dense probabilities | 0.014 total-variation distance | 0 | 0.03 | **PASS** |
| A3 | C++ tableau and independent NumPy tableau give bit-identical records (noise included) | 1  | 1 | 0 | **PASS** |
| A4 | GHZ-100 prepare + full readout (1 shot) | 0.2238 ms | - | - | **PASS** |

- **A1** 40 random Clifford circuits (2-7 qubits, 50 gates), 167 generators, dense reference = core_engine statevector
- **A2** 20000 shots each; statistical floor ~0.01
- **A3** 300 shots, same SplitMix64 stream, 7 qubits, 80 random ops
- **A4** best of 5; requirement: 100+ qubits in milliseconds - GHZ-256: 1.55 ms

## 4. Rotated surface code + decoders

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| B1 | Stabilizers commute; logical X/Z commute with stabilizers and anticommute with each other (d=3,5,7) | 1  | 1 | 0 | **PASS** |
| B2 | Noiseless syndrome extraction (full circuit on the tableau): zero detection events, zero logical flips | 0 events | 0 | 0 | **PASS** |
| B3d3 | d=3: every X-error pattern of weight <= 1 is corrected by MWPM (exhaustive) | 0 failures | 0 | 0 | **PASS** |
| B3d5 | d=5: every X-error pattern of weight <= 2 is corrected by MWPM (exhaustive) | 0 failures | 0 | 0 | **PASS** |
| B4 | MWPM total weight equals exhaustive-search minimum | 0 mismatches | 0 | 0 | **PASS** |
| B5 | Code-capacity (perfect syndrome, independent X noise): logical error falls with distance below threshold | 1  | 1 | 0 | **PASS** |
| B6 | Circuit-level memory (depolarizing gates, resets, measurement flips; d rounds), weighted MWPM: d=5 beats d=3 below threshold | 1  | 1 | 0 | **PASS** |
| B6b | Non-uniform (hook-aware) weights vs unit weights on IDENTICAL shots: logical error-rate reduction factor | 2.977 x (worst of d=3,5 at p=0.002,0.004) | - | - | **PASS** |
| B8 | d=5 circuit-level fault model: every single fault and 3000 random fault pairs decoded correctly | 0 mis-decoded | 0 | 0 | **PASS** |
| B9 | Non-uniform per-qubit noise (30% of qubits at 12%, rest 1%), d=5 code capacity: weighted vs unit-weight MWPM | 0.0051 logical error rate (unit-weight rate given as 'reference') | 0.007567 | - | **PASS** |
| B7 | d=3 lookup decoder (noiseless measurement), p=0.002, 1 round | 0 logical error rate | - | - | **PASS** |

- **B1** GF(2) parity-check algebra; d^2-1 stabilizers each
- **B2** d=3 and d=5, d rounds, 300 shots each
- **B3d3** 10 patterns enumerated
- **B3d5** 326 patterns enumerated
- **B4** random defect sets (1-8 defects) on the d=5, 3-round space-time graph
- **B5** MWPM; columns d=3,5,7 - p=0.02: 0.0083, 0.0018, 0.0004; p=0.05: 0.0380, 0.0232, 0.0169; p=0.08: 0.0813, 0.0761, 0.0732
- **B6** full syndrome-extraction circuit on the Clifford tableau, 12000 shots per point - weighted MWPM: p=0.001: d3=0.0011, d5=0.0002; p=0.002: d3=0.0025, d5=0.0008; p=0.004: d3=0.0109, d5=0.0068; p=0.006: d3=0.0219, d5=0.0203; p=0.008: d3=0.0385, d5=0.0437; clusters that needed the greedy fallback: 24
- **B6b** same circuits, same seeds; only the matching weights differ - uniform -> weighted: p=0.001: d3 0.0068->0.0011, d5 0.0022->0.0002; p=0.002: d3 0.0151->0.0025, d5 0.0056->0.0008; p=0.004: d3 0.0325->0.0109, d5 0.0238->0.0068; p=0.006: d3 0.0522->0.0219, d5 0.0524->0.0203; p=0.008: d3 0.0729->0.0385, d5 0.0918->0.0437
- **B8** faults enumerated by exact Pauli-frame propagation through the Clifford circuit (no sampling) - 4210 elementary faults -> 189 distinct mechanisms, 69 edges beyond the unit-weight graph (hook / mid-round faults), undecomposed=0, undetectable logical probability=0.0
- **B9** 30000 shots, same errors
- **B7** 100% of syndromes covered by the table

## 5. Readout error mitigation

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| C-inverse | GHZ-4 with asymmetric readout error, inverse: TV distance to the ideal distribution | 0.002002 TV (raw error given as 'reference') | 0.1973 | - | **PASS** |
| C-ibu | GHZ-4 with asymmetric readout error, ibu: TV distance to the ideal distribution | 0.002929 TV (raw error given as 'reference') | 0.1973 | - | **PASS** |
| C-exact | Exact inversion of the expected (infinite-shot) distribution | 5.55e-17 max \|p_mitigated - p_true\| | 0 | 1e-09 | **PASS** |
| C-zz | <Z0 Z1> of GHZ-4 after mitigation | 1.003  | 1 | 0.01 | **PASS** |

- **C-inverse** calibrated from 2 simulated calibration circuits (200k shots); error rates 2-10%
- **C-ibu** calibrated from 2 simulated calibration circuits (200k shots); error rates 2-10%
- **C-exact** no sampling noise: isolates the algebra
- **C-zz** analytic value 1; unmitigated value is lower

## 6. Dynamic circuits and OpenQASM

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| D1 | Teleportation with classical feed-forward (QASM3 `if`): P(out=1) vs sin^2(theta/2) | 0.001493 max abs error | 0 | 0.01 | **PASS** |
| D2 | Same teleportation circuit on the MPS backend (Monte-Carlo trajectories) | 0.2737 P(out=1) | 0.2732 | 0.03 | **PASS** |
| D3 | Mid-circuit reset of an entangled qubit: c[0] is always 0 | 0 violating shots | 0 | 0 | **PASS** |
| D4 | Export -> re-import round trip: to_qasm3(), to_qasm2(), to_qasm2(strict=True) | 2.22e-15 max (1 - \|overlap\|) | 0 | 1e-10 | **PASS** |
| D5 | Dynamic circuit (measure/reset/if) QASM3 round trip preserves the classical distribution | 0 TV distance | 0 | 0.01 | **PASS** |
| D6 | Noisy dynamic circuit (gate errors + T1/T2 + readout, mid-circuit measurement) vs exact density-matrix reference | 0.006506 TV distance | 0 | 0.04 | **PASS** |
| D7 | Feed-forward latency: idle qubit \|1> waiting for a mid-circuit measurement result decays as exp(-t/T1) | 0.9015  | 0.9048 | 0.01 | **PASS** |

- **D1** 5 angles, exact branching + 200000 shots; Bob's qubit after if-corrections
- **D2** 6000 trajectories; statistical error ~0.006 - method=monte-carlo
- **D3** Bell pair, reset q[0], measure
- **D4** 60 round trips of random circuits, all gate types, statevector overlap
- **D5** 100000 shots each, exact branching
- **D6** 20000 quantum trajectories vs run_noisy_kraus(method='density') on the equivalent unitary circuit; 'noisy_nisq' profile
- **D7** T1 = 30 us, latency 3 us, 20000 trajectories

## 7. T1/T2 damping and ZZ crosstalk from calibration data

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| E1 | T1 relaxation: <Z>(t) of \|1> vs 1 - 2 exp(-t/T1) | 4.44e-16 max abs error | 0 | 1e-12 | **PASS** |
| E2 | T2 dephasing: <X>(t) of \|+> vs exp(-t/T2) | 1.11e-16 max abs error | 0 | 1e-12 | **PASS** |
| E3 | Amplitude+phase damping channel equals the independent thermal_relaxation channel (superoperator) | 2.22e-16 max \|S1 - S2\| | 0 | 1e-12 | **PASS** |
| E4 | ZZ crosstalk (C++ kernel): conditional Ramsey phase vs 2*pi*xi*t | 1.11e-16 rad | 0 | 1e-12 | **PASS** |
| E5 | ZZ model end-to-end through run_noisy_kraus: fidelity of \|++> vs cos^2(phi/4) | 0.9755  | 0.9755 | 1e-12 | **PASS** |
| E6 | Preset numbers are used exactly as written in hardware_presets.json | -  | - | - | **INFO** |

- **E1** per-qubit T1/T2 from cached_ibm_calibration.json (5 qubits), t = 0.1-250 us - cached_ibm_calibration.json (cached reference values, not a live pull)
- **E2** same qubits and times
- **E3** 3 (T1, T2, t) combinations incl. T2 > T1 and T2 < T1
- **E4** 3 (xi, t) pairs; qubit A Ramsey with qubit B in |0> then |1>
- **E5** density-matrix engine, xi = 2 MHz, 50 ns
- **E6**  - ibm_fez: T1=147.53 us, T2=100.76 us, 1q err=0.0003105, 2q err=0.002471, readout=0.01117. ZZ={(0, 1): 30.0, (1, 2): 30.0} kHz is USER-SUPPLIED (neither JSON file contains ZZ data).

## 8. CUDA backend

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| F1 | Every CUDA kernel in qcore_cuda.cu, compiled unchanged on the CPU, matches NumPy | 0 failing test groups | 0 | 0 | **PASS** |
| F2 | cuda_backend.py (fusion, dispatch, device sampling, Kraus, measurement, fallback) vs reference | 0 failing tests | 0 | 0 | **PASS** |
| F3 | Execution on a real NVIDIA GPU | -  | - | - | **NOT RUN** |

- **F1** 6 groups; 4 (grid, block) shapes each incl. 1x1 and 3x5 to force the grid-stride loops
- **F2** 10 tests against a CuPy stand-in running the CPU-compiled kernels
- **F3**  - unavailable (CuPy not installed). Fallback engine in use: C++ core. Run `python -c "from core_engine import cuda_backend as g; g.self_test()"` on a GPU machine.

## 9. Multi-gate fusion

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| H1 | Fused C++ execution equals gate-by-gate application on random circuits | 1.51e-16 max \|amp diff\| | 0 | 1e-10 | **PASS** |

- **H1** 30 circuits, 3-10 qubits

## 10. Quantum sensing (NV diamond, simulation)

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| I1 | Bayesian Ramsey estimator scatter vs Cramer-Rao bound | 1.175 std/CRB | 1 | 0.3 | **PASS** |

- **I1** 300 Monte-Carlo repeats, detuning 50 kHz, 2000000 shots per setting

## 11. Noisy dynamic circuits

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| J1 | Mid-circuit readout error rate equals the preset value | 0.01112 P(c0=1) | 0.0135 | 0.006451 | **PASS** |
| J2 | Noiseless feed-forward: branch not taken gives only 00 | 200 shots | 200 | 0 | **PASS** |

- **J1** |0> measured, 8000 shots, 5 sigma

## 12. IonQ and IBM noise profiles

| ID | Check | Measured | Reference | Tolerance | Status |
|---|---|---:|---:|---:|---|
| K1 | ibm_fez: GHZ-5 state fidelity under the preset | 0.9849 fidelity | - | - | **PASS** |
| K2 | ibm_sherbrooke: GHZ-5 state fidelity under the preset | 0.9507 fidelity | - | - | **PASS** |
| K3 | ionq_aria: GHZ-5 state fidelity under the preset | 0.9791 fidelity | - | - | **PASS** |
| K4 | ionq_forte: GHZ-5 state fidelity under the preset | 0.9779 fidelity | - | - | **PASS** |

- **K1** exact density matrix; sanity range (0.8, 1). This checks the model, NOT a real device - IBM Quantum Platform Official Telemetry (ibm_fez, Heron r2)
- **K2** exact density matrix; sanity range (0.8, 1). This checks the model, NOT a real device - Historical snapshot 2024-08-01 (arXiv:2410.00916); 533 ns ECR from arXiv:2309.02863; 57 ns SX is nominal; device retired
- **K3** exact density matrix; sanity range (0.8, 1). This checks the model, NOT a real device - IonQ published Aria figures (ionq.com/resources/ionq-aria-practical-performance; Azure Quantum IonQ page); T1 lower bound of 10-100 s
- **K4** exact density matrix; sanity range (0.8, 1). This checks the model, NOT a real device - IonQ Forte page (ionq.com/quantum-systems/forte) errors; 130/970 us durations from arXiv:2502.06471 and 2506.07866

## 13. Test suite

`pytest tests` -> 356 passed, 1 skipped, 1 warning in 191.79s (0:03:11) (192.2 s, exit 0). Not run: tests/test_api_endpoints.py, tests/test_api_v3.py, tests/test_webapp.py (web stack, not part of the engine).

## 14. Benchmarks (this machine only)

| Benchmark | Median time |
|---|---:|
| stabilizer GHZ-100 prepare+readout, 1 shot | 0.24 ms |
| stabilizer GHZ-256 prepare+readout, 1 shot | 1.47 ms |
| stabilizer GHZ-1000 prepare+readout, 1 shot | 55.40 ms |
| surface code d=3: 2000 shots x 3 rounds, sampling + MWPM decode (p=0.002) | 59.58 ms |
| surface code d=5: 2000 shots x 5 rounds, sampling + MWPM decode (p=0.002) | 1.13 s |
| CPU-fallback engine (C++ core), 18 qubits, 2880 gates, fusion=off | 2.00 s |
| CPU-fallback engine (C++ core), 18 qubits, 2880 gates, fusion=on | 660.26 ms |

Existing `benchmarks/performance_report.py --quick`: exit 0; full tables in `reports/performance/performance_report.md` (hardware-stamped).

## 15. What this dossier does NOT establish

1. **No NVIDIA GPU was available.** The CUDA kernels are verified by compiling `qcore_cuda.cu` unchanged for the CPU (grid-stride loops, index maths, binary search, reductions) and the Python layer is exercised against a stand-in; CUDA memory-model behaviour, real atomics and speed are unverified. `GPUState` self-tests against NumPy on first use and refuses to run on a mismatch.
2. **No Qiskit comparison in this run** (PENDING; run `validation/qiskit_report_runner.py` where Qiskit is installed).
3. **No real-QPU run.** `to_qasm2()/to_qasm3()` output is verified by re-parsing with this project's own parser; a vendor toolchain may impose extra constraints (basis gates, connectivity).
4. **ZZ crosstalk values are user inputs.** Neither `hardware_presets.json` nor `cached_ibm_calibration.json` publishes ZZ data; the dossier checks the physics of the channel, not any device's true crosstalk.
5. Calibration numbers are single published median/datasheet values (presets; ibm_sherbrooke is a historical 2024 snapshot, IonQ figures are vendor-published) or cached reference values (`cached_ibm_calibration.json`, `fetched_at` unset), not a live pull.
6. MWPM is exact via memoised DP per defect cluster (clusters <= 18 defects; B6 reports how many clusters, if any, used the greedy fallback in this run). Edge weights come from the circuit's own single-fault model (hook errors included) assuming the decoder knows the noise rates; weights are static per run (no drift tracking), correlated two-fault mechanisms are not modelled, and only the X-error/Z-detector half is decoded (Y errors are treated as their X part).
7. OpenQASM 2.0 can only branch on `register == integer`; other conditions need `to_qasm3()`. `while`, `switch`, subroutines remain unsupported.
8. Noisy dynamic circuits run as quantum trajectories (one Monte-Carlo run per shot, statevector or MPS): cost scales with shots, there is no exact branching with noise, `reset` is ideal, and measurement/feed-forward latency decoheres the qubits only if `model.measure_ns` / `model.reset_ns` are set (default 0). The GPU backend defers noisy dynamic circuits to the CPU trajectory engine.

## Reproduce

```bash
PYTHONPATH=. python3 build_cpp.py                       # C++ core (g++, pybind11; Eigen bundled)
PYTHONPATH=. python3 validation/make_validation_report.py  # this dossier
```
