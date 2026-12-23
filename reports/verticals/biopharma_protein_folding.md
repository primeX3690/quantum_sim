# HP protein folding & docking (QAOA) -- proof report

> These results come from a classical simulation of quantum algorithms and from published resource-estimation models. They are decision-support evidence for a pilot, not a certification, not investment/medical/legal advice and not a claim of quantum advantage on production data.

## 1. Folding: `HPHPPHHPHH` (10 residues, 15 qubits, 32,768 encoded conformations)

* Exact ground state (full enumeration of the encoded diagonal): **4 H-H contacts**, energy -4, 3 degenerate encodings (rotations/reflections not fully removed).
* Independent DFS over 4,067 self-avoiding walks: ground energy -4 -> agrees: **yes** (0.02202 s).
* Classical simulated annealing: energy -3, reached optimum: no (0.03826 s).
* QAOA p=3: approximation ratio 0.932, P(optimal fold) = 3.107e-04 vs 9.155e-05 for random guessing (**3.393x** enhancement), best sampled fold has 4 contacts, found the optimum: **yes** (2.121 s).

Best fold (H/P residues, `-`/`|` bonds):

```
    P-P
    | |
P-H-H H
|     |
H-H H-P
```

## 2. Docking / virtual screening against the folded receptor

| Rank | Ligand | Poses | Qubits | Best energy (exact) | QAOA energy | QAOA found optimum | P(opt) QAOA | P(opt) random |
|---|---|---|---|---|---|---|---|---|
| 1 | HHH-chain | 1,456 | 11 | -3 | -3 | yes | 0.01003 | 0.001953 |
| 2 | HHP-chain | 1,456 | 11 | -2.3 | -2.3 | yes | 0.001922 | 9.766e-04 |
| 3 | HH-chain | 1,456 | 11 | -2 | -2 | yes | 0.007557 | 0.003906 |
| 4 | HPH-bent | 1,456 | 11 | -2 | -2 | yes | 6.059e-04 | 9.766e-04 |
| 5 | HHP-bent | 1,456 | 11 | -2 | -2 | yes | 0.002067 | 0.001953 |
| 6 | HHH-bent | 1,456 | 11 | -2 | -2 | yes | 0.008167 | 0.004883 |
| 7 | HPH-chain | 1,456 | 11 | -1.7 | -1.7 | yes | 0.002322 | 0.001953 |
| 8 | HPPH-bent | 1,456 | 11 | -1.7 | -1.7 | yes | 7.290e-04 | 4.883e-04 |
| 9 | PHP-chain | 1,456 | 11 | -1.6 | -1.6 | yes | 0.003305 | 0.001953 |
| 10 | HP-chain | 1,456 | 11 | -1.3 | -1.3 | yes | 0.01311 | 0.003906 |
| 11 | PHP-bent | 1,456 | 11 | -1.3 | -1.3 | yes | 0.003499 | 0.003906 |
| 12 | HPPH-chain | 1,456 | 11 | -1.3 | -1.3 | yes | 0.06482 | 0.007812 |
| 13 | PP-chain | 1,456 | 11 | -0.6 | -0.6 | yes | 0.00299 | 0.001953 |

Energies: H-H contact -1.0, P-P polar contact -0.3, H-P mismatch +0.3, clash +10. Lower is better.

Honest reading: classical enumeration solves every instance here instantly; QAOA's measured enhancement over random sampling is the relevant figure of merit for a hardware roadmap.
