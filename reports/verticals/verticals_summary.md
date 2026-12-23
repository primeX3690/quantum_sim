# Vertical solution packs -- executive summary

Generated 2026-12-20T19:06:36Z

> These results come from a classical simulation of quantum algorithms and from published resource-estimation models. They are decision-support evidence for a pilot, not a certification, not investment/medical/legal advice and not a claim of quantum advantage on production data.

## Banking & Financial Security Suite

* RSA-2048 break cost (Gidney-Ekera calibrated): 2.000e+07 physical qubits, 7.778 h.
* 9/12 inventoried assets quantum-vulnerable; 8 breach the Mosca inequality (central scenario).
* QKD readiness: 5 ready / 0 marginal / 0 not ready links.
* Portfolio: 12 assets, best method Sharpe exact_qubo_enumeration 0.5602, simulated_bifurcation 0.5602, qaoa_p2 0.5602.
* Credit risk QAE: expected-loss error 0.1105 %, 5.551x lower RMSE than Monte Carlo at equal oracle queries.

## Bio-Pharma & Drug Discovery Suite

* H2O...HF binding: Hartree-Fock -7.494 kcal/mol (CAS/VQE 9.451 is NOT size-consistent, see report); VQE reproduces the exact active-space energy of each fragment to < 2.937e-04 mHa.
* H2 curve under `ionq_forte_enterprise` noise: mean |error| 180.2 mHa raw -> 99.37 mHa after zero-noise extrapolation.
* HP folding `HPHPPHHPHH`: exact optimum 4 contacts (DFS-verified); QAOA found optimum: yes, 3.393x over random.
