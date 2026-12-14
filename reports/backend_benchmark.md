# C++ (pybind11/Eigen/OpenMP) vs pure Python/NumPy backend

| workload | NumPy | C++ | speed-up | peak RAM NumPy | peak RAM C++ | RAM above baseline NumPy / C++ |
|---|---:|---:|---:|---:|---:|---:|
| 100-qubit GHZ (MPS) + 1000 shots | 2866.45 ms | 10.61 ms | 270.2x | 37,484 KiB (36.6 MB) | 39,648 KiB (38.7 MB) | 76 / 908 KiB |
| BB84 400 qubits | 125.77 ms | 0.28 ms | 450.2x | 37,612 KiB (36.7 MB) | 38,792 KiB (37.9 MB) | 4 / 4 KiB |
| BB84 400 qubits + Eve | 240.10 ms | 0.61 ms | 395.2x | 37,776 KiB (36.9 MB) | 38,608 KiB (37.7 MB) | 4 / 4 KiB |
| BB84 5,000 qubits | 1546.62 ms | 0.85 ms | 1821.5x | 37,964 KiB (37.1 MB) | 39,536 KiB (38.6 MB) | 28 / 328 KiB |
| BB84 5,000 qubits + Eve | 3147.03 ms | 0.90 ms | 3488.9x | 38,104 KiB (37.2 MB) | 39,640 KiB (38.7 MB) | 16 / 324 KiB |
| MPS brickwork 24q, chi<=96 (extra) | 24946.38 ms | 4626.70 ms | 5.4x | 50,332 KiB (49.2 MB) | 49,752 KiB (48.6 MB) | 10,328 / 10,340 KiB |

best of 5 (brickwork: 1 run), fresh process per backend, C++ threads: 8. Peak RAM = whole-process peak RSS (interpreter + NumPy ~40 MB dominate small workloads); 'delta' columns in the JSON/MD report = peak above the post-warm-up baseline. Speed-up of the BB84 rows comes mostly from replacing the per-photon Python loop by one batched C++ call.

All deterministic outputs (fidelity, probabilities, QBER, keys, counts, bond dimensions, truncation error) agree within 1e-10. Measured on a build sandbox, not your PC: re-run `python -m pytest tests/test_backend_benchmark.py -s`.
