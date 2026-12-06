# C++ (pybind11/Eigen/OpenMP) vs pure Python/NumPy backend

| workload | NumPy | C++ | speed-up | peak RAM NumPy | peak RAM C++ | RAM above baseline NumPy / C++ |
|---|---:|---:|---:|---:|---:|---:|
| 100-qubit GHZ (MPS) + 1000 shots | 569.85 ms | 3.66 ms | 155.7x | 36,484 KiB (35.6 MB) | 38,292 KiB (37.4 MB) | 4 / 788 KiB |
| BB84 400 qubits | 6.44 ms | 0.06 ms | 99.1x | 36,420 KiB (35.6 MB) | 38,660 KiB (37.8 MB) | 0 / 0 KiB |
| BB84 400 qubits + Eve | 12.84 ms | 0.07 ms | 176.6x | 36,384 KiB (35.5 MB) | 38,444 KiB (37.5 MB) | 0 / 0 KiB |
| BB84 5,000 qubits | 79.65 ms | 0.37 ms | 213.4x | 36,608 KiB (35.8 MB) | 38,732 KiB (37.8 MB) | 28 / 76 KiB |
| BB84 5,000 qubits + Eve | 161.77 ms | 0.27 ms | 592.2x | 36,608 KiB (35.8 MB) | 38,812 KiB (37.9 MB) | 20 / 112 KiB |
| MPS brickwork 24q, chi<=96 (extra) | 5788.19 ms | 988.53 ms | 5.9x | 48,364 KiB (47.2 MB) | 46,772 KiB (45.7 MB) | 96 / 7,124 KiB |

best of 5 (brickwork: 1 run), fresh process per backend, C++ threads: 1. Peak RAM = whole-process peak RSS (interpreter + NumPy ~40 MB dominate small workloads); 'delta' columns in the JSON/MD report = peak above the post-warm-up baseline. Speed-up of the BB84 rows comes mostly from replacing the per-photon Python loop by one batched C++ call.

All deterministic outputs (fidelity, probabilities, QBER, keys, counts, bond dimensions, truncation error) agree within 1e-10. Measured on a build sandbox, not your PC: re-run `python -m pytest tests/test_backend_benchmark.py -s`.
