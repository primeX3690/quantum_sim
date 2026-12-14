# Roadmap status (3-phase plan) -- what is done, what is partial, what cannot be done here

Legend: **DONE** = implemented and tested here. **PARTIAL** = works, with a stated limit. **NOT VERIFIED** = written but never run on the needed hardware/OS.

## Phase 1 -- core engine
| Item | Status | Notes |
|---|---|---|
| C++ core with pybind11 + Eigen + OpenMP | **DONE** | gate multiply (1/2/k qubits), Pauli-sum expectation, Pauli rotation, SVD, 2-site contraction. Tested vs NumPy. `python build_cpp.py` |
| "20x-50x speedup" | **PARTIAL** | Measured on 1 core: gates 2-4.5x vs NumPy (memory-bound; same as the older C kernel), **Pauli-sum expectation 71x**, Eigen SVD 0.3x (slower than LAPACK -> not used for MPS). Multi-core scaling NOT measured (sandbox has 1 core). Run `python benchmarks/cpp_vs_numpy.py` |
| Wired into the default path | **PARTIAL** | k>=3-qubit gates and large Pauli sums use it automatically when built; 1-2 qubit gates keep the existing C kernel (equal speed) |
| CUDA | **NOT VERIFIED** | `cuda_backend.py` + `native_cuda/qcore_cuda.cu` (CuPy/NVRTC). No GPU here. Runs a self-test against NumPy on first use and refuses to run if it disagrees |
| Kraus noise, depolarizing, T1/T2, readout error | **DONE** | `noise_channel/kraus.py`; checked against closed forms; scheduled idle relaxation; calibration-JSON loader; density-matrix (<=11 qubits) + trajectory simulators; `circuit.run(noise=NoiseModel)` |
| Real-chip noise numbers (IBM / IonQ / QpiAI) | **PARTIAL** | Presets are *illustrative* values in the published range; the cached IBM calibration file loads. QpiAI data is not public -> supply your own calibration JSON |
| OpenQASM 3.0 parser | **DONE** | `qasm/`; stdgates, modifiers, loops, custom gates, QASM 2 syntax, exporter + round trip. **Not supported (clear error):** mid-circuit measurement, classical feedback, subroutines, timing |

## Phase 2 -- sector modules
| Item | Status | Notes |
|---|---|---|
| QKD: BB84, B92, E91, decoy-state | **DONE** | `algorithms/qkd_suite.py` |
| Fibre loss, satellite channel, Eve / PNS / MITM | **DONE** | MITM with Carter-Wegman authentication; Cascade + Toeplitz privacy amplification |
| QKD security level | **PARTIAL** | Asymptotic / large-N rates, no composable finite-key proof, no detector side channels. A design/benchmark tool, not a security certification |
| VQE, Pauli parser, Hamiltonian simulation | **DONE** | own Jordan-Wigner (matches PySCF FCI to 1e-8), UCCSD with analytic gradient, Trotter 1st/2nd order |
| LiH, H2O | **DONE** (STO-3G, frozen core) | LiH exact (10 qubits); H2O 12 qubits within 0.1 mHa of FCI. Bigger basis sets / active spaces need PySCF on Linux/WSL |
| 1D/2D spin chains, Ising, Heisenberg | **DONE** | own two-site DMRG on the MPS side; 100-site chains at chi=32 in ~1 min on this sandbox; 2D via snake mapping (thin ladders) |
| QAOA: routes, portfolio, power grid | **DONE** | MaxCut / TSP / portfolio / unit commitment, <=20 variables, exact gradients; classical baselines are printed next to the QAOA result. No advantage claimed |

## Phase 3 -- product
| Item | Status | Notes |
|---|---|---|
| Closed-source wheel (Cython) | **DONE** | `python build_protected.py`; the wheel contains no `.py` except empty package stubs; 170 tests pass against it. Platform-specific (built here: Linux, CPython 3.12). Not encryption |
| Docker | **NOT VERIFIED** | `Dockerfile` + `docker-compose.yml` written; no Docker in the sandbox. The commands inside it were run outside Docker |
| REST API + Cloud features | **DONE** (self-hosted) | `/v3/*`, background jobs, API-key auth, size caps, CSV/JSON export. No multi-tenant billing/accounts, no persistent job store, no TLS (put it behind nginx/Caddy) |
| Web dashboard | **DONE** | `/dashboard`: OpenAPI-free single page; driven end-to-end in jsdom against the live API (all 6 tabs). Not looked at in a real browser by the author |

## What still needs YOU or hardware
* Windows build of the C++ core (MinGW + Eigen) and the Windows path of everything compiled -- never run on Windows.
* CUDA kernels on a real NVIDIA GPU; multi-core scaling numbers (needs your CPU).
* Real device calibration data (your IBM/IonQ/QpiAI access) to replace the illustrative noise presets.
* Docker build, a multi-platform wheel matrix (cibuildwheel), `auditwheel repair` for PyPI-style Linux wheels.
* Customers' real problem data for QAOA/VQE beyond the built-in examples; larger molecules (PySCF on Linux/WSL).
