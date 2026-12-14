# Audit & Fix Report, round 2 (2026-12-12)

Supersedes the round-1 overlay. Everything from round 1 is included.

## What was audited
Your v3.3 zip is an overlay (changed files only). The missing base files came from
github.com/primeX3690/quantum_sim (v3.2.0), arranged in the package layout. If your local
v3.2.0 differs from GitHub, review `audit.patch` before copying.

| Area | Coverage |
|---|---|
| Round 1 | circuit, mps_engine, kraus, custom_gates, statevector, kernels, dynamic, cuda_backend, openqasm, cpp_backend, qkernels.c, qk_impl.h, qcore_cpp.cpp, qcore_common/statevector/mps/noise/stabilizer.hpp, qcore_cuda.cu |
| Round 2, read in full | api/main.py, api/v3.py, webapp/serve.py, webapp/demo_logic.py, algorithms/* (all 12 files), chemistry/pauli.py, molecules.py, vqe.py |
| Round 2, skimmed | chemistry/lattice.py and fermion.py (allocation and size limits only), validation/ (structure and how the dossier runs), dashboard/index HTML (fetch and innerHTML use) |
| Not reviewed | core_engine/optimizer.py, measurement_channel.py, optimize_utils.py; noise_channel/calibration_noise.py, pulse_noise.py, hardware_presets.py, ibm_calibration.py, trajectories.py; hardware_validation/; chemistry/build_data.py; most of stabilizer.py and dynamic_noise.py |

## Results
| Check | Result |
|---|---|
| Full suite | 336 passed, 1 skipped (CPU-only sandbox; GPU test skipped) |
| Hardening tests | 43 (core) + 14 (API, algorithms, web, build) |
| AddressSanitizer + UBSan (round 1) | no errors, 99 native-heavy tests |
| ThreadSanitizer (clang 18 + libomp + Archer), 4 OpenMP threads | no data races (see below) |
| Validation dossier | PASS: 33 lab checks pass, 1 NOT RUN (real GPU), 1 INFO row |

## Round 2 fixes
| Severity | Problem | Fix |
|---|---|---|
| High | `/v3/optimize/qaoa` allocated an n x n matrix from user numbers (`edges=[[0,1000000000]]` or a 400x400 distance matrix) before checking the size | limits checked before allocation; QUBO capped at 2048 variables |
| High | Pauli parser: `Z999999999` built a billion-entry list | limit 4096 qubits; `1e999` rejected |
| High | Job queue unbounded; `/jobs` listing iterated the dict without the lock (RuntimeError under load); job records mutated unlocked; MemoryError escaped the worker | queue limit (50, `QCORE_MAX_PENDING`, HTTP 429), locking, `BaseException` caught |
| High | `QCORE_API_KEY` protected only `/v3` and `/jobs`; `/run/*`, `/qml/train`, `/qkd`, `/network` stayed open | same key check on every compute route (no change when the variable is unset) |
| High | `Content-Length: -1` made the demo server block forever | rejected with 400 |
| Medium | `/qml/train` could run hours of CPU (restarts x iters x layers x points) | work cap, HTTP 400 |
| Medium | NaN/Infinity input turned into HTTP 500 (FastAPI could not serialise its own 422) | finite-number types plus a safe 422 handler |
| Medium | Shor: base that is a multiple of N returned the "factors" (1, N); N < 4 unchecked | skipped, N validated |
| Medium | Decoy QKD: `nu >= mu` divided by zero; invalid pulse fractions; no memory check (measured ~72 B/pulse) | validated; memory pre-check (100 B/pulse) |
| Medium | Surface code: unlimited rounds (dense all-pairs table), shots, `max_exact` (2^k memo), lookup weight | limits |
| Medium | Grover: no iteration or memory limit; QAOA maxcut accepted self-loops, negative vertices, NaN weights; TSP with all-zero distances gave penalty 0 (constraints off); unit commitment accepted zero capacity | validated |
| Low | Web demo `int(7.9)` silently became 7; `inf` gave HTTP 500; QEC accepted an ancilla as a "data" error | strict integers |

## Build tooling
`build_cpp.py` now removes stale binaries before rebuilding:
- Deletes `libqkernels_*` (and `.failed` markers, `.build_failed`) older than `qkernels.c` / `qk_impl.h`, in `core_engine/native/`, `~/.cache/my_quantum_core` and the temp dir; removes the C++ module if it is older than any `.cpp/.hpp`.
- Never deletes anything unless a compiler exists to replace it; the new C++ module is built to a temp name and swapped in atomically.
- Options: `--force` (delete all binaries), `--clean-only`, `--no-kernels`.
- Also fixed the root cause: the loader compared the library only with `qkernels.c`, so editing `qk_impl.h` never triggered a rebuild. `kernels.py` now checks both, and `cpp_backend.py` rebuilds a stale module before its first import.

## ThreadSanitizer
C++ core and C kernels built with `clang++ -fsanitize=thread -fopenmp` against libomp, with the Archer
runtime (`OMP_TOOL_LIBRARIES=libarcher.so`, `ignore_noninstrumented_modules=1`), 4 OpenMP threads.
Workload: 1/2/3/4-qubit gates on 16 qubits, Pauli expectation, MPS gates, overlap and 3000-shot sampling,
density-matrix and trajectory noise, BB84, stabilizer sampling (all parallel paths).
- Result: no reports. The only report seen without `ignore_noninstrumented_modules=1` came from libomp's own mutex setup, the known false positive.
- Detector check: a deliberate race in a small OpenMP program was reported with the same settings.
- Limits: the sandbox has 1 core, so threads interleave less than on real hardware; the Python interpreter is not instrumented. Results with 1, 4 and 8 threads were bit-identical on a 16-qubit circuit.

## Validation dossier
`VALIDATION_DOSSIER.md/.json` regenerated on this sandbox (1 logical core Xeon, 3.9 GB), not your laptop.
The test-suite stage (309 passed, 1 skipped, excluding the API/web tests as the script does) was run in a
separate call because of a 300 s tool limit, then its result was passed to the generator; the API/web tests
(84, including hardening) passed separately. Regenerate on your machine with `python validation/make_validation_report.py`.

## Behaviour changes to know about
- Non-unitary matrices are rejected by `apply_gate` / MPS `apply_1q/2q` (`check_unitary=False` to override).
- With `QCORE_API_KEY` set, the `/run`, `/qml`, `/qkd`, `/network`, `/optimize`, `/gates`, `/system` routes now need `X-API-Key`; the bundled dashboard already sends it.
- Surface code distance is limited to 3..31, QUBO to 2048 variables, Pauli sums to 4096 qubits.

## Remaining
- **I can do:** review the files listed as "Not reviewed"; run the same sanitizer builds on the stabilizer and dynamic-noise paths with a wider workload.
- **Needs you:** your local v3.2.0/v3.3 tree to confirm the merge; the dossier regenerated on your laptop.
- **Cannot be done here:** real GPU run, a many-core race test, Windows build, real QPU.

## Apply
Copy the overlay over your tree, then `python build_cpp.py` (it removes stale binaries itself), then `pytest tests`.
