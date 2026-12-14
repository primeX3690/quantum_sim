# v3.4: gate fusion engine and quantum sensing suite

## Run

```bash
pip install -r requirements.txt
python build_cpp.py
python -m pytest -q
python -m sensing.demo_nv_grid_sensor                      # writes reports/sensing/
python -m sensing.signal_processor sensing/data/example_ramsey_counts.csv --rabi 2e7 --bright 1000 --dark 700 --t2star 1e-6
pip install -r requirements-benchmark.txt                  # optional
python benchmark_vs_oss.py                                 # writes performance/
```

Windows (PowerShell) uses the same commands with MinGW-w64 `g++` on PATH. The Windows-specific compiler flags in
`build_cpp.py` have NOT been tested on a Windows machine.

## Part A: performance

| Piece | File |
|---|---|
| Gate fusion (DAG), sweep scheduler, cache-blocked executor | `core_engine/native_cpp/qcore_fusion.hpp` |
| Scalar / AVX2 / AVX-512 kernels, chosen at run time | `qcore_simd.hpp`, `qcore_simd_impl.inc` |
| Python front-end | `core_engine/fusion.py` |
| Fused MPS program (one SVD per run of gates on a pair) | `MPSState.apply_program`, `qcore_mps.hpp` |

`QuantumCircuit` uses fusion automatically for unitary circuits of 10+ qubits (statevector, complex128) and for
MPS with the C++ engine. Switches: `QCORE_FUSION=0`, `QCORE_SIMD=scalar|avx2|avx512`, `OMP_NUM_THREADS`.
Measured results and their limits: `performance/oss_beat_report.md` (AVX-512) and `performance/avx2_only/`.
The CUDA backend is unchanged.

## Part B: sensing

| Module | Content |
|---|---|
| `sensing/solver.py`, `qcore_lindblad.hpp` | Lindblad equation, RK4 and Krylov, steady state, parallel sweeps, NumPy fallback |
| `sensing/sensors.py` | NV centre (spin-1, 14N/13C, temperature, strain, electric field, 7-level optics), Rb/Cs clock, Rydberg EIT/Autler-Townes |
| `sensing/protocols.py` | CW/pulsed ODMR, Ramsey, Hahn, CPMG, XY8, OU noise, noise spectroscopy |
| `sensing/signal_processor.py` | Bayesian estimator with adaptive settings, Fisher/CRB/QFI, Kalman, readout unfolding, measured-count CSV |
| `sensing/demo_nv_grid_sensor.py` | 50 Hz current and fault sensing, simulated |

### Modelling choices

* **T2\* is not a Lindblad channel.** It is quasi-static noise (ensemble average), so that an echo can refocus it.
* **T1/T2** are Markovian collapse operators; a thermal bath is set by temperature and transition frequency.
* **Pulse amplitude errors** are waveform amplitudes; detuning errors are exact in the 2x2 propagators.
* **RF electrometry needs four levels.** Three levels give EIT only.
* **Temperature drift, AC fields, strain ramps** are time-dependent terms: `solver.sampled(values, dt)`.
* **The NV current sensor needs a bias field and frequency tracking**, otherwise the two resonances cross at every
  current zero and a fault throws the signal out of the measurement window. The demo tracks with a polynomial
  predictor and re-acquires with a sweep; `HarmonicKalman` is available but not inside the demo loop.
* **Calibration comes first** in the demo: T2* and pulse error are fitted, then bias field and tesla-per-ampere.

### Not validated

Nothing here was compared with laboratory data. Optical rates, T2*, photon numbers and the Rydberg dipole moment
are example or literature-typical values and must be replaced by measured ones.

## Targets from the request, as measured

| Target | Result |
|---|---|
| Up to 70% fewer statevector passes | 94-100% fewer passes than one per gate, on the benchmark circuits |
| Faster than Qiskit Aer | Yes in every measured case on the one test machine (1 CPU) |
| 20x faster than QuTiP (Lindblad) | **Not met in general**: about 7-13x on the full benchmark problems |
| 4-28 qubits | Measured to 24; 26/28 not run (test machine had 3 GB RAM) |
