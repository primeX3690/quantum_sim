# C++ (pybind11/Eigen/OpenMP) vs pure Python/NumPy backend

| workload | NumPy | C++ | speed-up | peak RAM NumPy | peak RAM C++ | RAM above baseline NumPy / C++ |
|---|---:|---:|---:|---:|---:|---:|
| 100-qubit GHZ (MPS) + 1000 shots | 558.78 ms | 3.86 ms | 144.9x | 36,308 KiB (35.5 MB) | 38,992 KiB (38.1 MB) | 0 / 784 KiB |
| BB84 400 qubits | 29.28 ms | 0.07 ms | 450.5x | 37,352 KiB (36.5 MB) | 38,676 KiB (37.8 MB) | 0 / 0 KiB |
| BB84 400 qubits + Eve | 57.41 ms | 0.07 ms | 793.3x | 37,504 KiB (36.6 MB) | 38,636 KiB (37.7 MB) | 0 / 0 KiB |
| BB84 5,000 qubits | 371.65 ms | 0.23 ms | 1589.7x | 37,576 KiB (36.7 MB) | 38,952 KiB (38.0 MB) | 32 / 80 KiB |
| BB84 5,000 qubits + Eve | 711.03 ms | 0.28 ms | 2571.7x | 37,684 KiB (36.8 MB) | 38,936 KiB (38.0 MB) | 32 / 80 KiB |
| MPS brickwork 24q, chi<=96 (extra) | 5583.01 ms | 984.73 ms | 5.7x | 48,260 KiB (47.1 MB) | 47,928 KiB (46.8 MB) | 7,788 / 2,376 KiB |

best of 5 (brickwork: 1 run), fresh process per backend, C++ threads: 1. Peak RAM = whole-process peak RSS (interpreter + NumPy ~40 MB dominate small workloads); 'delta' columns in the JSON/MD report = peak above the post-warm-up baseline. Speed-up of the BB84 rows comes mostly from replacing the per-photon Python loop by one batched C++ call.

All deterministic outputs (fidelity, probabilities, QBER, keys, counts, bond dimensions, truncation error) agree within 1e-10. Measured on a build sandbox, not your PC: re-run `python -m pytest tests/test_backend_benchmark.py -s`.
