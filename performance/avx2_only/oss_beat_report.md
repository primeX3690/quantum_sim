# qcore vs Qiskit Aer / QuTiP: measured results

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 1 logical CPU(s), Linux; threads used: 1; qcore SIMD: avx2. Qiskit 2.6.3, Aer 0.18.4, QuTiP 5.3.1.

These numbers describe THIS machine only. Re-run `python benchmark_vs_oss.py` on the target hardware before quoting them.

## Statevector circuits

Speed-up = best Aer time / qcore time (> 1 means qcore is faster). Memory = peak resident set of the whole process (libraries included).

| qubits | workload | gates | qcore | Aer (best) | speed-up | QuTiP | fidelity | qcore MB | Aer MB | RAM passes |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | qaoa | 368 | 7.7 ms | 37.3 ms | 4.9x | - | 1.0000000000 | 171 | 171 | 6 (98% fewer) |
| 16 | qft | 160 | 6.4 ms | 30.1 ms | 4.7x | - | 1.0000000000 | 171 | 171 | 4 (98% fewer) |
| 16 | random | 470 | 12.1 ms | 79.6 ms | 6.6x | - | 1.0000000000 | 169 | 169 | 11 (98% fewer) |
| 20 | qaoa | 460 | 165.2 ms | 608.6 ms | 3.7x | - | 1.0000000000 | 201 | 201 | 10 (98% fewer) |
| 20 | qft | 240 | 150.6 ms | 486.3 ms | 3.2x | - | 1.0000000000 | 201 | 201 | 6 (98% fewer) |
| 20 | random | 590 | 252.9 ms | 1317.1 ms | 5.2x | - | 1.0000000000 | 171 | 171 | 17 (97% fewer) |
| 22 | qaoa | 506 | 761.0 ms | 2701.9 ms | 3.6x | - | 1.0000000000 | 297 | 297 | 12 (98% fewer) |
| 22 | qft | 286 | 710.3 ms | 2293.2 ms | 3.2x | - | 1.0000000000 | 297 | 297 | 6 (98% fewer) |
| 22 | random | 650 | 1227.5 ms | 5815.8 ms | 4.7x | - | 1.0000000000 | 201 | 225 | 22 (97% fewer) |

**Summary:** qcore was faster than Aer in 9 of 9 cases. Median speed-up at 18+ qubits: 3.6x.

Small sizes (below ~14 qubits) mostly measure library overhead, not simulation speed.

## Lindblad master equation (time-dependent H)

| problem | qcore | qcore error | QuTiP variant | QuTiP | QuTiP error | speed-up |
|---|---|---|---|---|---|---|
| qubit, driven + T1/T2 (rotating frame, 20 us) | 1.14 ms | 4.8e-07 | python function coefficient | 13.9 ms | 3.4e-08 | 12x |
| qubit, driven + T1/T2 (rotating frame, 20 us) | 1.14 ms | 4.8e-07 | sampled array coefficient | 12.5 ms | 7.7e-08 | 11x |
| NV spin-1, lab-frame GHz drive (100 ns) | 11.20 ms | 2.1e-06 | python function coefficient | 119.7 ms | 1.4e-05 | 11x |
| NV spin-1, lab-frame GHz drive (100 ns) | 11.20 ms | 2.1e-06 | sampled array coefficient | 73.1 ms | 5.4e-06 | 7x |

Errors are the maximum deviation of an expectation value from a 4x finer qcore reference. QuTiP's compiled string coefficients need a C compiler with Cython at run time and are not included.

## What this does not show

* GPU simulators, other Aer methods (MPS, stabilizer) and single precision are not compared.
* With one CPU the multi-thread scaling of either engine is not measured.
* QuTiP is not a circuit simulator; its column is a reference point, not a competitor.
