# 3.2.0 -- C++ core, verified hardware noise, closed-source packaging

## Phase 1: verified hardware noise
* `noise_channel/hardware_presets.json` + `hardware_presets.py`: single, validated source of truth for ibm_fez, ibm_marrakesh,
  ionq_forte_enterprise, qpiai_indus_25q -- the exact numbers given, nothing rounded or re-estimated.
* `noise_channel/kraus.py`: T1/T2 relaxation now uses `expm1` (stable for trapped-ion gate times where t/T1 ~ 1e-8);
  `NoiseModel.from_profile()` builds the model straight from the preset; `engine="auto"|"numpy"|"cpp"` on every noise builder.
* `noise_channel/pulse_noise.py`, `hardware_profiles.py`: same four presets added, pulse RK4 integration skipped when there
  are no coherent pulse errors (datasheets do not publish amplitude/detuning/crosstalk numbers) -- this also fixes a
  multi-minute hang on the 135 us IonQ gate time.
* README / API / dashboard updated with the calibration statement; `generic_superconducting` (unsourced) removed;
  `ibm_like` / `ionq_like` kept as aliases.
* `benchmarks/hardware_ghz_comparison.py`: 5-qubit GHZ fidelity table across all four presets + CSV/JSON/Markdown report.
* `tests/test_hardware_presets.py` (11 tests): exact values, T1/T2 and depolarizing formulas, readout, NumPy==C++ parity,
  density/trajectory engines agree, GHZ ordering, calibration statement present everywhere required.

## Phase 2 step 1: C++17 / Eigen / OpenMP core
* `core_engine/native_cpp/qcore_{common,statevector,mps,noise}.hpp` + `qcore_cpp.cpp`: gate kernels, Pauli kernels,
  fused MPS two-site contract/SVD/truncate, QR gauge sweeps, overlap/expectation/amplitude/sampling, Kraus-jump weights,
  T1/T2 + depolarizing Kraus builders, in-place density-matrix superoperator, readout, batched BB84.
* `core_engine/cpp_backend.py`, `mps_engine.py`, `kraus.py`, `algorithms/qkd_bb84.py`: dispatch to C++ when available,
  identical Python API (`engine=`/`backend=`, default `"auto"`), `QCORE_CPP=0` to force NumPy.
* Eigen vendored (`third_party/eigen`, MPL-2.0, unmodified); `build_cpp.py` (dev), `setup.py` (pip install), `CMakeLists.txt`.
* `tests/test_cpp_parity.py` (10 tests): every kernel vs the NumPy engine, 1e-12/1e-10; input validation tests. Run clean
  under AddressSanitizer (UBSan not available in the sandbox).

## Phase 2 step 2: benchmark
* `benchmarks/_backend_worker.py` + `tests/test_backend_benchmark.py`: 100-qubit GHZ, BB84 (400 / 5,000 qubits, with/without
  eavesdropper) and an SVD-heavy MPS brickwork circuit, each backend in its own process (peak RSS via `/proc/self/status`
  VmHWM, reset between runs). All outputs match to 1e-10 (counts/keys exactly). Report: `reports/backend_benchmark.md`.
  Measured in-sandbox (1 core): 100-990x on GHZ/BB84 (mostly the removed per-photon Python loop), ~6x on the brickwork circuit.

## Phase 2 step 3: closed-source wheel
* `packaging/`: `build_wheel.py` stages a namespaced copy (`quantum_core._impl.*`), compiles every internal module with
  Cython and the C++ core with pybind11, leaves only the public API (`quantum_core/__init__.py`, `_api.py`, `cli.py`,
  `__main__.py`, ~100 lines) as readable Python. `verify_wheel.py` installs the wheel into a clean venv and checks
  (1) no source inside, (2) install works, (3)-(4) public API smoke test + NumPy/C++ parity, (5) nothing leaked on disk,
  (6) no identifying comments survived in the binaries.
* Built, repaired to `manylinux_2_38_x86_64` (bundles libgomp), and verified end to end in the sandbox: 45 binary modules,
  4.1 MB wheel, C++ core loads, OpenQASM/BB84/MPS/VQE run through `import quantum_core` only.
* `.github/workflows/build_wheels.yml` (cibuildwheel) for Windows/.pyd and macOS -- **not run** in this sandbox (Linux-only).
* `LICENSE_PROPRIETARY.txt` is a **template**; the repo's own `LICENSE` is still MIT -- have this reviewed, and keep the
  source repository private, or an MIT-licensed closed wheel is not meaningful.
