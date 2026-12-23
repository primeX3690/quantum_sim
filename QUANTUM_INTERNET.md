# Quantum memory, entanglement distillation and repeater networks (3.7)

```
core_engine/quantum_memory.py            memory hardware models + QEC logical memory
algorithms/quantum_repeater.py           links, Bell algebra, BBPSSW / DEJMPS, nested swapping, chain Monte Carlo, PLOB
algorithms/quantum_internet_router.py    topologies, planner, route / network / satellite reports
benchmarks/validate_quantum_memory.py    validation -> QUANTUM_MEMORY_REPORT.md + benchmarks/quantum_memory_benchmark.json
```

## Memory models (`core_engine/quantum_memory.py`)
| Key | Platform | Notes |
|---|---|---|
| `nv_diamond`, `nv_diamond_cavity` | NV centre, 13C nuclear-spin register | spin-photon interface; nuclear spins dephased by every link attempt (`attempt_dephasing`) |
| `trapped_ion_cavity`, `neutral_atom_cavity` | hyperfine clock-state qubit in a cavity | long T2, gate-based BSM |
| `rare_earth_afc`, `rare_earth_eit` | Eu/Pr:YSO AFC (multimode) / EIT | `N_modes` multiplexing, spin-wave efficiency `eta_w eta_r exp(-2 (t/T2)^beta)` |
| `trapped_ion_cavity_projected` | roadmap parameters | **not a device**; used to show what continental distances require |
| `ideal` | lossless | reference |

All parameters (`t1_s, t2_s, t2_star_s, eta_write, eta_read, dark_rate_hz, read_window_s, n_modes, ...`) can be overridden. Decoherence: Kraus maps (`noise_channel.calibration_noise.t1t2_damping_kraus`, which uses `qcore_noise.hpp` when the C++ core is built), a Lindblad master equation (`sensing.solver.solve`, `qcore_lindblad.hpp` when built), stretched echo and Gaussian free-induction envelopes, all checked against closed forms.
`LogicalMemory(platform, distance, cycle_time_s, p_gate)` -- surface-code memory with `p_L = A (p/p_th)^((d+1)/2)` fitted to the circuit-level Monte Carlo of `algorithms/surface_code.py` (`algorithms/data/surface_code_calibration.json`; recalibrate with `core_engine.quantum_memory.calibrate_surface_code`). Above threshold the model reports that QEC makes memory worse.

## Repeater stack (`algorithms/quantum_repeater.py`)
* **Links**: `FiberLink` (0.2 dB/km), `SatelliteLink` (slant geometry, HV5/7 turbulence, Fried parameter, beam wander, aperture-averaged scintillation, Vasylyev transmittance law; uplink vs downlink), `heralded_fiber_link` (midpoint BSM), `dlcz_fiber_link`, `satellite_pair_link`.
* **Distillation**: `purify`, `distill` -- BBPSSW and DEJMPS; noisy gate/measurement operations are simulated exactly on 4-qubit density matrices and cached as a 4x16 linear map.
* **Swapping / chain**: `RepeaterChain(links, memory, bsm, purification, tau_cutoff_s, logical)` -- balanced nested swapping with optional purification after every level, BSM success/visibility, classical-communication delays, memory cut-off, exact recursive Monte Carlo (`simulate`) and a fast mean-field estimate (`analytic`).
* **Rates**: `bbm92_key_fraction`, `plob_bits_per_use`, `plob_rate_bps`, `direct_decoy_bb84_rate_bps`.

## Router (`algorithms/quantum_internet_router.py`)
`india_backbone()` (Delhi-Mumbai-Bengaluru, optional Hyderabad/Chennai/Ahmedabad/Pune), `evaluate_route`, `network_report`, `satellite_ground_scenario`, `hybrid_scenario`, `plan_route`. Fiber length = great-circle x 1.25 (an assumption; not surveyed cable). Reported per route: secret-key rate, end-to-end fidelity, latency (mean / p95), memory-coherence utilisation, PLOB comparison, speed-up over practical decoy BB84.

## REST
`POST /api/v3/quantum-memory/simulate` (`platform`, `overrides`, `times_s`, `mode`, `logical`), `GET /api/v3/quantum-memory/platforms`,
`POST /api/v3/quantum-repeater/network` (`scenario`: `fiber_route | chain | satellite | distillation | network`), `GET /api/v3/quantum-repeater/scenarios`.

## What the validation shows (see QUANTUM_MEMORY_REPORT.md for the live numbers)
Analytic T1/T2 curves reproduced to machine precision; DEJMPS reaches F > 0.98 from 0.75 in 4 rounds (BBPSSW needs 9 and ~50x more raw pairs); the nested-swapping Monte Carlo matches the exact two-segment mean time; repeater chains exceed the PLOB bound where it is
meaningful -- with the projected ion-node parameters at 600 - 1435 km, but **not** with demonstrated-class parameters beyond a few hundred km, where error accumulation over many swaps, not loss, is the limit. QEC memory yields orders of magnitude only for short-lived memories and larger code distances.

## Limits
Twirled-depolarising memory decoherence for Bell pairs; independent memory resources per segment; throughput = 1/E[T] without pipelining; asymptotic key rate; satellite model = symmetric overhead pass with duty-cycle averaging; the QEC logical memory assumes a perfect encoding interface.
