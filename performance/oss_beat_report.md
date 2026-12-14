# qcore vs Qiskit Aer / QuTiP: measured results

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 1 logical CPU(s), Linux; threads used: 1; qcore SIMD: avx512. Qiskit 2.6.3, Aer 0.18.4, QuTiP 5.3.1.

These numbers describe THIS machine only. Re-run `python benchmark_vs_oss.py` on the target hardware before quoting them.

## Statevector circuits

Speed-up = best Aer time / qcore time (> 1 means qcore is faster). Memory = peak resident set of the whole process (libraries included).

| qubits | workload | gates | qcore | Aer (best) | speed-up | QuTiP | fidelity | qcore MB | Aer MB | RAM passes |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | qaoa | 92 | 0.2 ms | 2.1 ms | 13.0x | 19.6 ms | 1.0000000000 | 169 | 169 | 1 (99% fewer) |
| 4 | qft | 16 | 0.0 ms | 1.0 ms | 46.8x | 3.5 ms | 1.0000000000 | 169 | 169 | 1 (94% fewer) |
| 4 | random | 110 | 0.2 ms | 2.4 ms | 13.0x | 17.0 ms | 1.0000000000 | 169 | 169 | 1 (99% fewer) |
| 8 | qaoa | 184 | 0.3 ms | 3.7 ms | 13.3x | 48.5 ms | 1.0000000000 | 169 | 169 | 1 (99% fewer) |
| 8 | qft | 48 | 0.1 ms | 3.3 ms | 44.1x | 15.0 ms | 1.0000000000 | 169 | 169 | 1 (98% fewer) |
| 8 | random | 230 | 0.4 ms | 4.6 ms | 12.7x | 43.0 ms | 1.0000000000 | 169 | 169 | 1 (100% fewer) |
| 12 | qaoa | 276 | 0.7 ms | 8.1 ms | 11.9x | 102.1 ms | 1.0000000000 | 169 | 169 | 1 (100% fewer) |
| 12 | qft | 96 | 0.3 ms | 5.1 ms | 17.0x | 48.0 ms | 1.0000000000 | 169 | 169 | 1 (99% fewer) |
| 12 | random | 350 | 0.9 ms | 11.2 ms | 13.0x | 108.9 ms | 1.0000000000 | 169 | 169 | 1 (100% fewer) |
| 16 | qaoa | 368 | 6.6 ms | 37.1 ms | 5.6x | - | 1.0000000000 | 171 | 171 | 6 (98% fewer) |
| 16 | qft | 160 | 4.5 ms | 30.5 ms | 6.8x | - | 1.0000000000 | 171 | 171 | 4 (98% fewer) |
| 16 | random | 470 | 8.0 ms | 76.2 ms | 9.5x | - | 1.0000000000 | 169 | 169 | 11 (98% fewer) |
| 18 | qaoa | 414 | 25.6 ms | 144.1 ms | 5.6x | - | 1.0000000000 | 177 | 177 | 8 (98% fewer) |
| 18 | qft | 198 | 22.9 ms | 120.9 ms | 5.3x | - | 1.0000000000 | 177 | 177 | 4 (98% fewer) |
| 18 | random | 530 | 38.3 ms | 319.3 ms | 8.3x | - | 1.0000000000 | 171 | 171 | 14 (97% fewer) |
| 20 | qaoa | 460 | 122.0 ms | 639.5 ms | 5.2x | - | 1.0000000000 | 201 | 201 | 10 (98% fewer) |
| 20 | qft | 240 | 109.5 ms | 536.5 ms | 4.9x | - | 1.0000000000 | 201 | 201 | 6 (98% fewer) |
| 20 | random | 590 | 175.3 ms | 1383.6 ms | 7.9x | - | 1.0000000000 | 177 | 177 | 17 (97% fewer) |
| 22 | qaoa | 506 | 545.2 ms | 2854.0 ms | 5.2x | - | 1.0000000000 | 297 | 297 | 12 (98% fewer) |
| 22 | qft | 286 | 532.9 ms | 2306.8 ms | 4.3x | - | 1.0000000000 | 297 | 297 | 6 (98% fewer) |
| 22 | random | 650 | 874.5 ms | 6035.8 ms | 6.9x | - | 1.0000000000 | 201 | 225 | 22 (97% fewer) |
| 24 | qaoa | 552 | 3343.4 ms | 12528.1 ms | 3.7x | - | 1.0000000000 | 681 | 681 | 16 (97% fewer) |
| 24 | qft | 336 | 2287.7 ms | 12217.5 ms | 5.3x | - | 1.0000000000 | 681 | 681 | 8 (98% fewer) |
| 24 | random | 710 | 4503.1 ms | 26674.7 ms | 5.9x | - | 1.0000000000 | 295 | 613 | 26 (96% fewer) |

**Summary:** qcore was faster than Aer in 24 of 24 cases. Median speed-up at 18+ qubits: 5.3x.

Small sizes (below ~14 qubits) mostly measure library overhead, not simulation speed.

## Lindblad master equation (time-dependent H)

| problem | qcore | qcore error | QuTiP variant | QuTiP | QuTiP error | speed-up |
|---|---|---|---|---|---|---|
| qubit, driven + T1/T2 (rotating frame, 20 us) | 1.12 ms | 4.8e-07 | python function coefficient | 15.0 ms | 3.4e-08 | 13x |
| qubit, driven + T1/T2 (rotating frame, 20 us) | 1.12 ms | 4.8e-07 | sampled array coefficient | 13.7 ms | 7.7e-08 | 12x |
| NV spin-1, lab-frame GHz drive (100 ns) | 11.16 ms | 2.1e-06 | python function coefficient | 146.7 ms | 1.4e-05 | 13x |
| NV spin-1, lab-frame GHz drive (100 ns) | 11.16 ms | 2.1e-06 | sampled array coefficient | 94.1 ms | 5.4e-06 | 8x |

Errors are the maximum deviation of an expectation value from a 4x finer qcore reference. QuTiP's compiled string coefficients need a C compiler with Cython at run time and are not included.

## What this does not show

* GPU simulators, other Aer methods (MPS, stabilizer) and single precision are not compared.
* With one CPU the multi-thread scaling of either engine is not measured.
* QuTiP is not a circuit simulator; its column is a reference point, not a competitor.
