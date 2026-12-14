# QEC and dynamic circuits - quick guide (v3.3)

## Surface code with hook-aware weighted MWPM
```python
from algorithms.surface_code import SurfaceCode, run_memory_experiment, code_capacity_logical_error_rate

# circuit-level memory experiment: d rounds, depolarizing gates/idle, reset + measurement errors
run_memory_experiment(5, 5, p=0.002, shots=20000, weighting="circuit")   # default: non-uniform weights from the fault model
run_memory_experiment(5, 5, p=0.002, shots=20000, weighting="uniform")   # v3.2 unit-weight decoder, for comparison

code = SurfaceCode(5)
mech, info = code.fault_mechanisms(rounds=5, p=0.002)      # {(detector tuple, logical flip): probability}
g = code.matching_graph(5, noise=dict(p=0.002))            # weighted graph, g.stats has hook-edge / decomposition counts

# non-uniform per-qubit noise (code capacity)
code_capacity_logical_error_rate(5, 0, 30000, qubit_probs=pq, weighted=True)
```
How the weights are built: every elementary fault (each Pauli of each depolarizing channel, each reset error, each measurement
flip) is propagated exactly through the Clifford circuit as a Pauli frame; the detectors it flips give an edge, its probability
gives `w = ln((1-p)/p)`. Mechanisms from the middle of a CNOT round (hook errors) appear automatically as diagonal space-time
edges. Mechanisms flipping 3-4 detectors are decomposed into existing edges; undecomposable ones are counted in `g.stats`.

## Noise + mid-circuit measurement / reset / feed-forward
```python
from noise_channel import kraus as K
from noise_channel.calibration_noise import CrosstalkNoiseModel, device_from_preset

model = CrosstalkNoiseModel.from_device(device_from_preset("ibm_fez", 3, zz_khz=30.0))   # or K.NoiseModel.from_profile(...)
model.measure_ns = 1200.0        # measurement + classical feed-forward latency (default 0): idle qubits decohere meanwhile

qc = QuantumCircuit(2)
qc.h(0).measure(0, 0).c_if("x", [1], bits=[0], value=1).measure(1, 1)
qc.run(shots=5000, noise=model)                  # statevector trajectories; backend="mps" also works
```
Semantics: the state collapses to the TRUE outcome, the recorded classical bit is flipped with the qubit's readout error, and
`if` conditions read the recorded (noisy) bits. A feed-forward block waits for the classical result (waiting time is charged as
T1/T2 idle noise on the qubits it acts on); the shorter branch is padded so both branches end at the same time.
