# Changelog 3.3.0

## Added
* **Stabilizer simulator** - `native_cpp/qcore_stabilizer.hpp`, `core_engine/stabilizer.py`: Clifford tableau, measurement/reset, multi-shot noisy circuits; bit-identical pure-NumPy fallback. 100-qubit GHZ prepare + full readout in ~0.2 ms on the dev machine.
* **Rotated surface code** d=3,5,7,... - `algorithms/surface_code.py`: syndrome-extraction circuits with the standard 4-step CNOT schedule, X/Z stabilizer measurement cycles, circuit-level noise, space-time MWPM decoder (from scratch, exact per defect cluster) and d=3 lookup decoder.
* **Hook-error-aware, non-uniform MWPM weights** - `SurfaceCode.fault_mechanisms()` enumerates every single fault of the noisy circuit by exact Pauli-frame propagation (detector error model), `matching_graph(rounds, noise=...)` turns it into weighted edges `w = ln((1-p)/p)` including the diagonal space-time edges produced by hook errors; Dijkstra distances replace BFS. `run_memory_experiment(..., weighting="circuit")` is now the default (`"uniform"` = old decoder). `code_capacity_logical_error_rate(..., qubit_probs=, weighted=True)` for non-uniform per-qubit noise. Measured on identical shots (see dossier B6b): logical error rate reduced by about 3-7x at p=0.002-0.004 for d=3 and d=5 (more at p=0.001, less near threshold).
* **Noise + dynamic circuits** - `noise_channel/dynamic_noise.py` + `core_engine/dynamic.py`: `QuantumCircuit.run(noise=model)` / `execute(circuit, noise=model)` now work with mid-circuit measure / reset / `if`. Quantum trajectories on the statevector or MPS backend; gate errors, T1/T2 idle relaxation, optional ZZ crosstalk, readout error applied to the RECORDED bit (feed-forward sees the noisy bit), feed-forward waits for the classical result (idle decoherence charged), `model.measure_ns` / `model.reset_ns` for measurement latency, shorter `if` branch padded to the longer one. `algorithms/error_correction.py` re-exports it; the old repetition/Shor demos are unchanged.
* **Readout error mitigation** - `core_engine/measurement_channel.py`: `ReadoutCalibration` (tensor or full confusion matrix; matrix inversion, Iterative Bayesian Unfolding, simplex projection), `apply_readout_error`, `simulated_readout_runner`.
* **Dynamic circuits** - mid-circuit `measure`, `reset`, classical feed-forward (`if (c[0] == 1) x q[1];`, `if (c == 3) {...} else {...}`, QASM 2 `if(c==1) ...`) in `qasm/openqasm.py` and `QuantumCircuit.measure/reset/c_if/if_block/add_creg`; executed by `core_engine/dynamic.py` on the statevector (exact branching, Monte-Carlo fallback) and MPS (`MPSState.measure_qubit/reset_qubit/copy`).
* **Export** - `QuantumCircuit.to_qasm3()`, `to_qasm2(strict=False)`; `qasm.dumps_qasm2`.
* **CUDA backend** - full kernel set, 2-qubit gate fusion, device CDF sampling, Kraus noise, measurement, CPU fallback (see `CPP_CORE_AND_PACKAGING.md`).
* **Noise** - `qcore_noise.hpp`: amplitude damping, phase damping, T1/T2 idle channel, ZZ crosstalk (statevector + density matrix); `noise_channel/calibration_noise.py`: `device_from_preset`, `device_from_ibm_cache`, `CrosstalkNoiseModel` (plugs into `run_noisy_kraus`).
* **Validation** - `python validation/make_validation_report.py` now runs everything and writes `VALIDATION_DOSSIER.md` / `.json`; `validation/lab_checks.py`; `build_cpp.py`.

## Changed
* OpenQASM: "gate after measurement", `reset` after gates and `if` are no longer rejected - they run as dynamic circuits. `while`, `switch`, subroutines remain unsupported. `tests/test_openqasm.py` updated accordingly.
* `QuantumCircuit.to_dict/from_dict` carry classical bits, registers and dynamic ops.
* `cuda_backend.GPUState` API extended (old `apply_1q/apply_2q/pauli_expectation/to_host` signatures unchanged).

## Not done / not verified
* No NVIDIA GPU run, no Qiskit comparison, no real-QPU run (see the last section of the dossier).
* Noisy dynamic circuits are Monte-Carlo only (no exact branching with noise), `reset` is ideal, latency decoheres qubits only if `measure_ns`/`reset_ns` are set; on the GPU backend they run on the CPU trajectory engine; MPS supports 1-qubit channels and unitary-mixture 2-qubit channels.
* MWPM weights assume the decoder knows the noise rates; only the X-error/Z-detector half is decoded; correlated two-fault mechanisms are not modelled.
