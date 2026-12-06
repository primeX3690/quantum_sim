# 3.1.0 -- three-phase upgrade (C++ core, noise/OpenQASM, QKD/chemistry/QAOA, packaging/API/dashboard)

See `docs/ROADMAP_STATUS.md` for the item-by-item status. Summary of file changes:

**Modified (small, backward compatible):** `core_engine/circuit.py` (`run(noise=NoiseModel)` dispatches to the Kraus simulators),
`api/main.py` (mounts v3 router, `/dashboard`, version 3.1), `algorithms/qml_classifier.py` (one line rewritten to dodge a Cython 3.3 compiler crash),
`pyproject.toml`, `README.md`, `requirements.txt`, tests (`_skip` helper; one source-reading test skips on compiled builds).

**New:** `core_engine/native_cpp/qcore_cpp.cpp`, `core_engine/cpp_backend.py`, `build_cpp.py`, `core_engine/cuda_backend.py` + `native_cuda/qcore_cuda.cu` (untested on GPU),
`noise_channel/kraus.py`, `qasm/`, `algorithms/qkd_suite.py`, `algorithms/qaoa.py`, `chemistry/` (`pauli`, `fermion`, `molecules`, `vqe`, `lattice`, `data/*.json`, `build_data.py`),
`api/v3.py`, `webapp/static/dashboard.html`, `build_protected.py`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `benchmarks/cpp_vs_numpy.py`,
tests `test_cpp_backend`, `test_noise_kraus`, `test_openqasm`, `test_chemistry`, `test_lattice_dmrg`, `test_qaoa`, `test_qkd_suite`, `test_api_v3` (79 new tests; suite is 180).

---

# What changed in this round (Point A + Point B)

## Existing files modified (6) - small, backward compatible
| File | Change |
|---|---|
| `README.md` | New top section (demo GIF, 2-minute run, evidence links, verified / not-verified table); test counts corrected (was 95, real is 101 + 15 API tests); stale cleanup note and the hardware claim row corrected. Everything else kept. |
| `core_engine/kernels.py` | Windows: register compiler/`libgomp` DLL folders before loading the native library; clearer load-failure hint; one extra compiler name. No change on Linux/macOS. |
| `algorithms/vqe_toy.py` | Comment fix only: nuclear repulsion is ~0.7200 Ha (was 0.7055). |
| `hardware_validation/run_on_real_ibm_device.py` | After a real run, saves job id + raw counts to `hardware_validation/results/`. |
| `run_tests.py` | Reports skipped tests (missing optional packages) instead of counting them as passed. |
| `requirements-dev.txt` | Added matplotlib, scipy, pillow, streamlit (dev-only). |

## New files
* `validation/`: `reference_cross_check.py`, `algorithm_cross_check.py` (QFT + VQE), `qiskit_report_runner.py`, `make_validation_report.py`, `native_kernel_report.py`, `results/*.json`
* `benchmarks/performance_report.py`
* `reports/`: `validation/` (report + chart), `performance/` (report, CSV, JSON, 4 charts), `native/` (Linux report)
* `webapp/`: `demo_logic.py`, `serve.py` (stdlib server), `static/index.html`, `streamlit_app.py`
* `hardware_validation/status.py`
* `tests/`: `test_api_endpoints.py`, `test_webapp.py`, `test_native_fallback.py`, `test_hardware_status.py`
* `docs/`: `pitch/quantum_pitch_deck.pptx`, `assets/cli_demo.gif|png`, `make_cli_gif.py`, `WINDOWS_NATIVE.md`, `CHANGES.md`

## Not done / needs your machine
* Qiskit comparison numbers (Qiskit not installable in the build sandbox) -> run `validation/qiskit_report_runner.py`
* Real IBM hardware run -> needs your IBM token; claim stays "not validated" until a result file exists
* Native kernel on Windows -> run `validation/native_kernel_report.py` there
* API tests were run against an offline stand-in for FastAPI, not real FastAPI -> run `pytest tests/test_api_endpoints.py` after `pip install fastapi httpx`
* Streamlit page was syntax-checked only; the stdlib web demo (`webapp/serve.py`) is the tested one
* All timings come from a 1-core 4 GB sandbox; re-run `benchmarks/performance_report.py` on your Ryzen 3
