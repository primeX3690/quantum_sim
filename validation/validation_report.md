# my_quantum_core - Validation Report

_Generated 2026-12-05 20:50:05 by `validation/make_validation_report.py` from the JSON files in `validation/results/`._

> Noise presets calibrated from official public hardware datasheets and IBM Quantum backend telemetry.

## Summary

| Comparison | Status | Checks passed | Worst amplitude / value error | Reference |
|---|---|---:|---:|---|
| Engine vs **independent NumPy reference** (full-unitary, re-derived gates) | PASS | 78/78 | 1.4e-13 | `validation/reference_cross_check.py` |
| Engine vs Qiskit Statevector | **PENDING - not run yet** (Qiskit is dev-only and was not available where this report was generated) | - | - | `validation/qiskit_report_runner.py` |
| QFT + VQE vs independent implementations | PASS | 34/34 | see section 3 | `validation/algorithm_cross_check.py` |

> **Honesty note.** The statement "as accurate as Qiskit" is supported here only through the independent NumPy reference above. To add the real Qiskit comparison run, on any machine with internet:
> ```
> pip install -r requirements-dev.txt
> PYTHONPATH=. python3 validation/qiskit_report_runner.py
> PYTHONPATH=. python3 validation/make_validation_report.py
> ```

## 1. Engine vs independent NumPy reference

Reference: textbook full-unitary NumPy simulator (validation/reference_cross_check.py). Python 3.12.3, NumPy 2.4.4. Pass threshold: max amplitude error < 1e-09 after removing the unobservable global phase.

| Category | Checks | Passed | Qubits | Backends | Worst amplitude error | Worst infidelity (1 - F) |
|---|---:|---:|---|---|---:|---:|
| Entangled states | 12 | 12 | 2-10 | mps, statevector | 0 (bit-exact) | 0.0e+00 |
| Random circuits (all gates, non-adjacent) | 40 | 40 | 3-8 | mps, statevector | 4.45e-15 | 4.4e-16 |
| Toffoli (ccx) | 1 | 1 | 3-3 | statevector | 4.14e-16 | 4.4e-16 |
| QFT | 14 | 14 | 2-8 | statevector | 1.38e-13 | 1.4e-13 |
| Grover | 4 | 4 | 3-8 | statevector | 3.33e-16 | 3.3e-16 |
| Grover (public run_grover output, 6-decimal rounding) | 4 | 4 | 3-8 | statevector | 5.00e-07 | 5.0e-07 |
| Deutsch-Jozsa | 3 | 3 | 3-5 | statevector | 1.55e-15 | 1.6e-15 |

Random circuits use every gate in the engine's gate set (including non-adjacent two-qubit gates, iSWAP, u3, sx) on both the dense statevector and the MPS engine (no truncation).

## 2. Engine vs Qiskit

**PENDING.** No `validation/results/qiskit_cross_check.json` exists, so no Qiskit numbers are shown. Run `validation/qiskit_report_runner.py` where Qiskit is installed, then regenerate this report.

## 3. QFT and VQE vs independent implementations

| Algorithm | Check | Engine | Reference | Abs. error | Tolerance | Result |
|---|---|---:|---:|---:|---:|---|
| QFT | n=2: circuit vs closed-form DFT matrix | - | - | 2.29e-16 | 1e-09 | PASS |
| QFT | n=2: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 1.57e-16 | 1e-09 | PASS |
| QFT | n=3: circuit vs closed-form DFT matrix | - | - | 9.16e-16 | 1e-09 | PASS |
| QFT | n=3: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 2.78e-16 | 1e-09 | PASS |
| QFT | n=4: circuit vs closed-form DFT matrix | - | - | 1.36e-15 | 1e-09 | PASS |
| QFT | n=4: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 3.34e-16 | 1e-09 | PASS |
| QFT | n=5: circuit vs closed-form DFT matrix | - | - | 2.67e-15 | 1e-09 | PASS |
| QFT | n=5: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 2.37e-16 | 1e-09 | PASS |
| QFT | n=6: circuit vs closed-form DFT matrix | - | - | 4.01e-15 | 1e-09 | PASS |
| QFT | n=6: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 1.96e-16 | 1e-09 | PASS |
| QFT | n=7: circuit vs closed-form DFT matrix | - | - | 5.27e-15 | 1e-09 | PASS |
| QFT | n=7: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 1.96e-16 | 1e-09 | PASS |
| QFT | n=8: circuit vs closed-form DFT matrix | - | - | 8.27e-15 | 1e-09 | PASS |
| QFT | n=8: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 1.42e-16 | 1e-09 | PASS |
| QFT | n=9: circuit vs closed-form DFT matrix | - | - | 1.16e-14 | 1e-09 | PASS |
| QFT | n=9: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 1.31e-16 | 1e-09 | PASS |
| QFT | n=10: circuit vs closed-form DFT matrix | - | - | 1.83e-14 | 1e-09 | PASS |
| QFT | n=10: circuit vs numpy.fft.ifft*sqrt(N) | - | - | 9.31e-17 | 1e-09 | PASS |
| QFT | n=4: QFT|5> vs analytic exp(2*pi*i*j*k/N)/sqrt(N) | - | - | 7.34e-16 | 1e-09 | PASS |
| QFT | n=6: QFT|37> vs analytic exp(2*pi*i*j*k/N)/sqrt(N) | - | - | 3.97e-15 | 1e-09 | PASS |
| QFT | n=8: QFT|201> vs analytic exp(2*pi*i*j*k/N)/sqrt(N) | - | - | 1.15e-14 | 1e-09 | PASS |
| QFT | n=3: engine vs independent full-unitary QFT circuit | - | - | 2.78e-17 | 1e-09 | PASS |
| QFT | n=5: engine vs independent full-unitary QFT circuit | - | - | 9.13e-17 | 1e-09 | PASS |
| QFT | n=7: engine vs independent full-unitary QFT circuit | - | - | 5.72e-17 | 1e-09 | PASS |
| QFT | n=6: MPS backend vs analytic and numpy.fft | - | - | 2.70e-15 | 1e-09 | PASS |
| QFT | n=10: MPS backend vs analytic and numpy.fft | - | - | 1.08e-14 | 1e-09 | PASS |
| QFT | n=12: MPS backend vs analytic and numpy.fft | - | - | 2.16e-14 | 1e-09 | PASS |
| QFT | n=8: comb of period 4 peaks only at multiples of N/r (Shor property) | - | - | 0.00e+00 | 0.5 | PASS |
| VQE | exact ground energy: engine vs independently-built Hamiltonian (eigh) | -1.857274977 | -1.857274977 | 0.00e+00 | 1e-12 | PASS |
| VQE | exact ground energy vs closed-form 2x2 block eigenvalue | -1.857274977 | -1.857274977 | 2.22e-16 | 1e-12 | PASS |
| VQE | energy_of(params) vs <psi|H|psi> matrix expectation (25 random params) | - | - | 3.33e-15 | 1e-12 | PASS |
| VQE | from-scratch Adam+parameter-shift energy (5 seeds, worst) vs exact | -1.857274964 | -1.857274977 | 1.34e-08 | 1e-06 | PASS |
| VQE | from-scratch optimizer vs independent scipy BFGS on independent ansatz | -1.857274975 | -1.857274977 | 2.36e-09 | 1e-06 | PASS |
| VQE | electronic + nuclear repulsion (0.719969 Ha) vs published H2 total energy | -1.137305983 | -1.137306036 | 5.32e-08 | 1e-05 | PASS |

VQE ground-state energy (exact, electronic): **-1.85727498 Ha**; from-scratch VQE over 5 seeds: min -1.85727497, max -1.85727496 Ha. Independent optimizer: scipy BFGS (8 restarts).

Total H2 energy = -1.857275 + 0.719969 (1/R, R = 0.735 A) = **-1.137306 Ha** vs the published -1.1373060358 Ha quoted in `algorithms/vqe_toy.py` (cited, not re-fetched offline).

_Scope: one molecule (H2, STO-3G) at one bond length. Matching a published number checks the Hamiltonian coefficients; it does not show the engine can do larger molecules._

## Reproduce

```bash
PYTHONPATH=. python3 validation/reference_cross_check.py      # NumPy only, ~10 s
PYTHONPATH=. python3 validation/algorithm_cross_check.py     # QFT + VQE (scipy used only as independent reference)
PYTHONPATH=. python3 validation/qiskit_report_runner.py      # needs: pip install -r requirements-dev.txt
PYTHONPATH=. python3 validation/make_validation_report.py
```
