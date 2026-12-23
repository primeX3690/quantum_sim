# Changelog 3.7 (vertical packs, quantum memory, quantum repeater network)

No C++/CUDA kernel, existing algorithm, existing benchmark or existing test was modified. New code only, plus three additive edits:
`api/v3.py` (new routes appended at the end), `api/main.py` (mounts `compat_router`, lists the new routes), `README.md`.
Version bumped to **3.7.0** (python `__version__`, packaging files, the `QCORE_VERSION` default macro in `qcore_cpp.cpp` -- one line, no kernel logic changed; C++ core rebuilt).

## Added
* `verticals/` -- `common.py`, `run_demo.py` (`python -m verticals.run_demo`), `banking/{crypto_risk_audit,portfolio_qaoa}.py`,
  `biopharma/{drug_vqe,protein_folding_qaoa}.py`, sample data and Hamiltonian caches in `verticals/biopharma/data/`.
* `core_engine/quantum_memory.py` -- memory platforms, T1/T2 channels (Kraus + Lindblad), efficiencies, dark counts, multimode capacity, `LogicalMemory`.
* `algorithms/quantum_repeater.py` -- links (fiber, satellite, heralded / DLCZ / pair source), Bell-diagonal algebra, BBPSSW / DEJMPS, nested swapping Monte Carlo, analytic estimator, PLOB.
* `algorithms/quantum_internet_router.py` -- topologies, planner, route / network / satellite reports.
* `algorithms/data/surface_code_calibration.json` -- logical-error law fitted to `algorithms/surface_code.py` circuit-level Monte Carlo.
* REST: `/api/v3/verticals/{banking,biopharma}`, `/api/v3/quantum-memory/{simulate,platforms}`, `/api/v3/quantum-repeater/{network,scenarios}`, `/api/v3/verticals` (all also under `/v3/...`).
* `benchmarks/validate_quantum_memory.py` -> `QUANTUM_MEMORY_REPORT.md`, `benchmarks/quantum_memory_benchmark.json`.
* Tests: `tests/test_verticals.py`, `tests/test_quantum_memory.py`, `tests/test_quantum_repeater.py`.
* Docs: `VERTICALS.md`, `QUANTUM_INTERNET.md`.

## Not done / not verified
* No quantum hardware, no QKD hardware, no field data. All numbers are simulations or published-model resource estimates.
* The C++ core was not built in the validation sandbox: Kraus/Lindblad checks ran on the NumPy fallbacks (identical equations); the `qcore_*.hpp` paths are exercised only if you build the core.
* RBI Q-SAFE / SAMA content was taken from secondary reporting (Dec 2026); verify against the primary documents. The matrix is not a compliance opinion.
* Platform parameters are representative literature-order values; `trapped_ion_cavity_projected` is a roadmap target, not a device.
* `VALIDATION_DOSSIER.*` regenerated for 3.7.0 (432 tests pass, 43 lab checks, 0 failures); `dist/qsim` standalone (Linux x86-64, 68.9 MB) built and smoke-tested (`--help`, `qmemory`, `verticals`, `repeater`).
* Docker image was NOT built (no docker in the build sandbox): run `docker build -t qsim .` on your machine; `COPY . .` already includes `verticals/`.
* Pitch deck: `PRIME_Quantum_Suite_Pitch_Deck.pptx` (market figures cited on its last slide; SAM/SOM, prices and revenue scenario are assumptions).
