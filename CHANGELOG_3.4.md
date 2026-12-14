# Changelog 3.4.0

## Added
* Gate fusion + cache-blocked, SIMD-dispatched statevector execution (`qcore_fusion.hpp`, `qcore_simd*.{hpp,inc}`,
  `core_engine/fusion.py`); fused MPS programs (`MPSState.apply_program`).
* C++ Lindblad solver (`qcore_lindblad.hpp`) and the `sensing/` package.
* `benchmark_vs_oss.py`, `performance/`, `reports/sensing/`.
* `tests/test_fusion.py`, `tests/test_quantum_sensing.py`.
* `requirements.txt` (the README referred to it but it did not exist), `requirements-benchmark.txt`.

## Changed
* `QuantumCircuit` statevector and MPS runs use fusion when the C++ core is built (same results to rounding).
* Build: `-fcx-limited-range -ffp-contract=fast`; MinGW flags on Windows (untested there); `.inc` files count for
  stale-binary detection.
* C++ module version 3.4.0.

## Not done
* CUDA backend unchanged; no GPU was available.
* Multi-thread scaling not measured (one CPU).
* `VALIDATION_DOSSIER.*` still describes 3.3.0; regenerate with `python validation/make_validation_report.py`.
