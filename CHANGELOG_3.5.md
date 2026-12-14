# Changelog 3.5.0 (lab packaging)

## Added
* `qsim` CLI (`public_api/quantum_core/`): run, sense, bench, validate; auto-MPS memory guard.
* Presets `ionq_aria`, `ionq_forte`, `ibm_sherbrooke` (existing four presets unchanged).
* `Dockerfile`, `docker-compose.yml`, `LAB_QUICKSTART.md`, `build_standalone.py`, `examples/bell.qasm`.
* `validation/release_checks.py`, `tests/test_lab_qasm_dropin.py`.

## Changed
* Dossier records host metadata and separates verified from hardware-dependent items; steps that cannot run in a
  packaged runtime are NOT RUN instead of crashing.
* GHZ comparison scripts and preset tests include the three new presets.

## Not done / not verified
* The Docker image was not built here (no Docker available): build and size (< 350 MB target) are unverified.
* No GPU, no real QPU, no Qiskit comparison. One CPU core, so OpenMP scaling is unmeasured.
* IonQ native gates GPI/GPI2/MS are not parsed or modelled natively.
* `ionq_forte_enterprise` keeps its original 135/600 us timings (owner-pinned values), while `ionq_forte` uses
  the published 130/970 us. Please check which you want for Forte Enterprise.
