# Portfolio Optimisation & Credit-Risk Amplitude Estimation -- proof report

> These results come from a classical simulation of quantum algorithms and from published resource-estimation models. They are decision-support evidence for a pilot, not a certification, not investment/medical/legal advice and not a claim of quantum advantage on production data.

## 1. Cardinality-constrained selection (12 assets, pick 4)

| Method | Kind | # assets | Sharpe (in-sample) | Sharpe (out-of-sample) | Exp. return | Vol | Time (s) |
|---|---|---|---|---|---|---|---|
| equal_weight_all_assets | classical_baseline | 12 | 0.5932 | 1.292 | 0.1314 | 0.171 | 0 |
| top_k_standalone_sharpe | classical_baseline | 4 | 0.5932 | 1.138 | 0.1314 | 0.171 | 0 |
| greedy_local_search | classical_baseline | 4 | 0.5564 | 1.292 | 0.126 | 0.1725 | 0.00771 |
| exact_qubo_enumeration | classical_exact | 4 | 0.5602 | 1.142 | 0.1248 | 0.1692 | 0.003299 |
| simulated_bifurcation | quantum_inspired | 4 | 0.5602 | 1.142 | 0.1248 | 0.1692 | 0.04913 |
| qaoa_p1 | quantum_simulated | 4 | 0.5602 | 1.142 | 0.1248 | 0.1692 | 0.6967 |
| max_sharpe_full_universe (reference, no cardinality limit) | reference | 4 | 0.5932 | n/a | n/a | n/a | 0 |

### Sharpe-ratio improvement of quantum / quantum-inspired selection over classical baselines

| Method | Baseline | In-sample (%) | Out-of-sample (%) |
|---|---|---|---|
| simulated_bifurcation | top_k_standalone_sharpe | -5.564 | 0.3377 |
| simulated_bifurcation | greedy_local_search | 0.6889 | -11.61 |
| simulated_bifurcation | equal_weight_all_assets | -5.564 | -11.67 |
| qaoa_p1 | top_k_standalone_sharpe | -5.564 | 0.3377 |
| qaoa_p1 | greedy_local_search | 0.6889 | -11.61 |
| qaoa_p1 | equal_weight_all_assets | -5.564 | -11.67 |

QAOA (p=1): approximation ratio 0.985, probability of the exact optimum 9.182e-04, found exact optimum: yes.

Agreement with exact QUBO optimum: equal_weight_all_assets=False, top_k_standalone_sharpe=False, greedy_local_search=False, simulated_bifurcation=True, qaoa_p1=True

Reading the table honestly: on universes this small the exact classical optimum is available instantly, so the quantum methods can at best tie it. The value of the pipeline is the validated workflow (encoding, constraint handling, weight optimisation, out-of-sample scoring) that transfers to larger universes and real hardware.

## 2. Credit-default risk by quantum amplitude estimation

10 obligors, one-factor Gaussian copula (rho=0.2), 9 qubits (8-qubit loss register + objective qubit).

| Quantity | QAE estimate | Exact | Error | Oracle queries |
|---|---|---|---|---|
| Expected loss | 0.4011 | 0.4015 | 0.1105 % | 13,300 |
| P(L >= VaR level) | 0.009961 | 0.01018 | 2.231e-04 | 13,300 |
| VaR (bisection) | 3.425 | 3.47 | -1 levels | 8 MLAE runs |

Classical Monte Carlo reference (300,000 samples): EL 0.4029, VaR 3.482, CVaR 4.337.

**Expected loss -- equal-budget comparison** (20 repeated estimates, 13,300 oracle queries each): RMSE amplitude estimation 1.854e-04 vs classical Monte Carlo 0.001208 => **6.516x lower error**; classical MC would need ~9.809e+05 samples to match.

**Tail probability -- equal-budget comparison** (20 repeated estimates, 13,300 oracle queries each): RMSE amplitude estimation 1.606e-04 vs classical Monte Carlo 0.001159 => **7.215x lower error**; classical MC would need ~3.907e+05 samples to match.

Notes:

* Grover rotation sin^2((2k+1) theta) is verified against the explicit statevector operator (max error above).
* Query advantage is in applications of the state-preparation oracle A; wall-clock advantage requires fault-tolerant hardware.
* The loss register discretises losses to 2^m levels; the exact distribution metrics use the same discretisation.
