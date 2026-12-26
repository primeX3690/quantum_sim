# HP protein folding & docking (QAOA) -- proof report

> These results come from a classical simulation of quantum algorithms and from published resource-estimation models. They are decision-support evidence for a pilot, not a certification, not investment/medical/legal advice and not a claim of quantum advantage on production data.

## 1. Folding: `HPHPPHHP` (8 residues, 11 qubits, 2,048 encoded conformations)

* Exact ground state (full enumeration of the encoded diagonal): **2 H-H contacts**, energy -2, 3 degenerate encodings (rotations/reflections not fully removed).
* Independent DFS over 543 self-avoiding walks: ground energy -2 -> agrees: **yes** (0.01057 s).
* Classical simulated annealing: energy -1, reached optimum: no (0.1489 s).
* QAOA p=1: approximation ratio 0.8671, P(optimal fold) = 0.007817 vs 0.001465 for random guessing (**5.337x** enhancement), best sampled fold has 2 contacts, found the optimum: **yes** (0.1979 s).

Best fold (H/P residues, `-`/`|` bonds):

```
    P-P
    | |
P-H-H H
      |
    H-P
```

## 2. Docking / virtual screening against the folded receptor

| Rank | Ligand | Poses | Qubits | Best energy (exact) | QAOA energy | QAOA found optimum | P(opt) QAOA | P(opt) random |
|---|---|---|---|---|---|---|---|---|
| 1 | HPH-bent | 1,456 | 11 | -3 | -3 | yes | 4.752e-04 | 9.766e-04 |
| 2 | HHH-bent | 1,456 | 11 | -3 | -3 | yes | 0.001139 | 9.766e-04 |
| 3 | HP-chain | 1,456 | 11 | -2.3 | -2.3 | yes | 9.334e-04 | 9.766e-04 |
| 4 | HPH-chain | 1,456 | 11 | -2.3 | -2.3 | yes | 0.003749 | 0.001953 |
| 5 | HHP-bent | 1,456 | 11 | -2.3 | -2.3 | yes | 0.001018 | 4.883e-04 |
| 6 | PHP-bent | 1,456 | 11 | -2.3 | -2.3 | yes | 0.00109 | 9.766e-04 |
| 7 | HPPH-chain | 1,456 | 11 | -2.3 | -2.3 | yes | 0.002507 | 0.001953 |
| 8 | HPPH-bent | 1,456 | 11 | -2.3 | -2.3 | yes | 9.156e-04 | 9.766e-04 |
| 9 | HH-chain | 1,456 | 11 | -2 | -2 | yes | 0.002901 | 0.001953 |
| 10 | HHP-chain | 1,456 | 11 | -2 | -2 | yes | 0.001364 | 9.766e-04 |
| 11 | HHH-chain | 1,456 | 11 | -2 | -2 | yes | 0.002415 | 0.001953 |
| 12 | PHP-chain | 1,456 | 11 | -1.6 | -1.6 | yes | 0.002137 | 0.001953 |
| 13 | PP-chain | 1,456 | 11 | -0.6 | -0.6 | yes | 0.003189 | 0.001953 |

Energies: H-H contact -1.0, P-P polar contact -0.3, H-P mismatch +0.3, clash +10. Lower is better.

Honest reading: classical enumeration solves every instance here instantly; QAOA's measured enhancement over random sampling is the relevant figure of merit for a hardware roadmap.
