# Vertical solution packs (3.7)

Commercial B2B packs built on top of the simulator. Nothing in `core_engine/` or the existing algorithm / chemistry modules was changed.

```
python -m verticals.run_demo --profile quick        # seconds
python -m verticals.run_demo --profile standard     # full proof pack -> reports/verticals/*.json + *.md
python -m verticals.run_demo --suite banking --no-qaoa
```

REST (API key rules as the rest of `/v3`): `GET /api/v3/verticals`, `POST /api/v3/verticals/banking`, `POST /api/v3/verticals/biopharma`.
`profile: quick` answers synchronously; `profile: standard` (or `background: true`) returns a job id to poll at `/jobs/{id}`. `include_markdown: true` returns the client report text.

## 1. Banking & Financial Security Suite -- `verticals/banking/`

### `crypto_risk_audit.py` -- Quantum-Safe Migration & QKD Inter-Branch Link Readiness Report
| Part | What it computes | Basis |
|---|---|---|
| Shor resource model | logical qubits, Toffoli count, code distance, physical qubits, runtime for RSA-2048/3072/4096 and ECC-256/384/521, swept over physical error rate and cycle time | Gidney-Ekera 2021 (RSA), Roetteler et al. 2017 (ECDLP); overhead calibrated so RSA-2048 at p=1e-3, 1 us gives ~20 M qubits / ~8 h |
| Simulator demo | `algorithms/shor.py` factors 15 ... 91; memory wall of statevector simulation for real key sizes | repo engine |
| Inventory risk | Mosca inequality X+Y>Z per asset under aggressive / central / conservative CRQC scenarios, harvest-now-decrypt-later and trust-now-forge-later flags, priority score, PQC replacement (FIPS 203/204/205), phased plan | scenario years are **inputs, not predictions** |
| QKD readiness | decoy-state BB84 rate per branch link (`algorithms/qkd_suite.py`), trusted-node hops, key-demand coverage, Monte-Carlo cross-check, fiber-cut failover on a 6-site mesh (`algorithms/qkd_network_sim.py`) | asymptotic, ideal-detector model |
| Regulatory matrix | requirement-by-requirement status for RBI Q-SAFE / SETU and the SAMA quantum-risk circular | see caveat |

**Regulatory caveat.** Built from secondary reporting as of Dec 2026: the RBI Q-SAFE committee's SETU recommendations (foundations Dec 2027, high-priority systems Dec 2028, broad adoption Dec 2029) were released for consultation and are *not yet binding directions*;
SAMA circular 482021280 (27 Aug 2026) is reported to require a cryptographic-asset inventory by 31 Dec 2026 and an enterprise quantum-risk assessment with action plans by 31 Mar 2027. Verify against the primary texts. Software can evidence inventory, risk assessment and the
migration plan; governance, board approval and vendor oversight are marked *institution action required*. The report is not a compliance opinion.

Custom inventory: pass `inventory` (list of dicts with `asset, algorithm, bits, purpose, shelf_life_years, migration_years, exposure, criticality`) and `branch_links` (`name, km`) to `run_audit` or the API.

### `portfolio_qaoa.py`
* Selection QUBO from `algorithms.qaoa.portfolio`; solvers: QAOA (`algorithms/qaoa.py`), ballistic simulated bifurcation (quantum-inspired, scales to 100+ assets), top-K Sharpe, greedy descent, exact enumeration, equal weight; weights by long-only max-Sharpe.
* Output: in-sample and **out-of-sample** Sharpe for every method and the percentage improvement of quantum / quantum-inspired selection over each classical baseline. The numbers are reported as measured -- on small universes exact classical search ties or wins.
* Credit-default amplitude estimation: one-factor Gaussian copula, exact loss distribution on 2^m levels, Grover operator applied to the full statevector (rotation `sin^2((2k+1) theta)` verified), maximum-likelihood AE, VaR by bisection, RMSE vs classical Monte Carlo at equal oracle queries.
* Use your data: `market_from_returns(returns_matrix)` and `CreditPortfolio(pd, exposure, lgd, rho)`.

## 2. Bio-Pharma & Drug Discovery Suite -- `verticals/biopharma/`

### `drug_vqe.py`
* Inputs: `.xyz` geometry (`read_xyz`, `hamiltonian_from_geometry`) or JSON Hamiltonian (`load_hamiltonian_json`: repo `MolecularProblem` schema or `{"n_qubits","n_alpha","n_beta","terms":[["XXYY",c],...]}`; example in `verticals/biopharma/data/`). New geometries need PySCF once (`pip install pyscf`); results are cached in `verticals/biopharma/data/cache/`, so the shipped demos run without it.
* `binding_energy(complex, ligand, target)` -> HF, exact active-space and VQE binding energies (Ha, kcal/mol). **Important:** CAS energies are not size-consistent across systems with different active spaces; the report says so and treats the HF value as the physical number and the per-system VQE-vs-exact error as the solver validation.
* `dissociation_curve` with optional hardware noise: the UCCSD circuit is compiled to H/S/CNOT/RZ and run on the exact density-matrix simulator with the Kraus noise models (`noise_channel/kraus.py` -> `qcore_noise.hpp` when built); zero-noise extrapolation by CNOT folding (1x/3x/5x). `noise_profile_sweep` compares hardware presets.
* Reality check printed in the report: with current two-qubit error rates even H2 needs far better hardware than today to reach chemical accuracy.

### `protein_folding_qaoa.py`
* 2D HP lattice folding: turn encoding (`1 + 2(N-3)` qubits), diagonal energy over all conformations, QAOA through the repo kernels, independent DFS verification, simulated-annealing baseline, ASCII fold.
* Docking / virtual screening of rigid ligands against the folded receptor (all lattice poses, binary pose register, HP interaction energy with clash penalty), ranked list.
* Toy lattice model: classical enumeration is instant at these sizes; the figure of merit reported is QAOA's enhancement over random sampling.

## Tests
`tests/test_verticals.py` (14 tests: published-resource headlines, Mosca logic, QKD planning, regulatory matrix, QAOA / bSB vs exact, amplitude-estimation exactness, xyz / JSON IO, VQE vs exact, noisy-circuit consistency, DFS vs encoding, CLI files, REST).
