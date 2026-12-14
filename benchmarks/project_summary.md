# my_quantum_core — Project Summary

A quantum circuit simulator built entirely from first principles using
NumPy — no Qiskit, no Cirq, no external quantum SDK.

## What it implements
- Statevector simulation engine with custom gate matrices (now O(2^n)
  tensor-reshape application, not O(4^n) Kronecker matrices)
- Bell state & GHZ state entanglement (verified against theory)
- Grover's search algorithm (2 & 3 qubit, matches theoretical formula)
- Deutsch-Jozsa, Quantum Fourier Transform, and a toy VQE
- Noise/decoherence modeling via density matrices (bit-flip, amplitude
  damping, phase damping), including a real-hardware-calibrated
  variant driven by actual IBM Quantum T1/T2/gate-error numbers
- Matrix Product State (MPS) compression for low-entanglement states,
  with automatic singular-value truncation

## External validation (added on top of the from-scratch core)
- Statevectors cross-checked against Qiskit for Bell/GHZ/Grover/
  Deutsch-Jozsa/QFT (fidelity 1.0 on 4 of 5, machine precision)
- Noise model driven by real IBM Quantum backend calibration data
  (live API or cached fallback), not hand-picked presets
- MPS memory-savings claim anchored against a published external
  formula (arXiv:2602.10830) run on an actual circuit -- this also
  surfaced and fixed a real bug where the SVD path wasn't truncating
  near-zero singular values by default, so it never saved memory
  until fixed
- A real-hardware run script (`hardware_validation/`) that submits to
  actual IBM Quantum devices via the free Open Plan and compares
  against this engine's calibrated prediction

See README.md's "External Validation & Real-Hardware Anchoring"
section for the full breakdown and how to run each piece.

## Why built from scratch
To gain a first-principles understanding of quantum simulation at the
matrix-mathematics level, independent of existing frameworks. The
validation layer above exists to prove that first-principles
understanding matches reality, not just internal self-consistency.

## Built by
[Raghavendra pratap singh] — self-taught, Uttar Pradesh, India. No formal CS degree.

## v2.0 additions (all six roadmap gaps closed)
1. **MPS engine that applies gates on tensors** (`core_engine/mps_engine.py`):
   no dense statevector ever; canonical-gauge truncation, sampling,
   expectation values, entanglement entropy. 100-qubit GHZ in ~12 KiB.
2. **Real syndrome error correction** (`algorithms/error_correction.py`):
   ancilla parity checks, only ancillas measured (new partial projective
   measurement in `QuantumState`), bit- and phase-flip codes, Monte Carlo
   logical error rate matches 3p^2 - 2p^3.
3. **Scalable Shor** (`algorithms/shor.py`): permutation modexp + axis QFT,
   factors up to N=255 on a laptop; integrated into `run_my_core.py`.
4. **General circuit builder / CLI / API** (`core_engine/circuit.py`,
   `cli.py`, `api/main.py`): JSON + text formats, statevector / MPS / noisy
   backends, validated + size-capped HTTP endpoints.
5. **Tests + packaging** (`tests/`, `run_tests.py`, `pyproject.toml`):
   43 tests; dependency-free runner; pip-installable.
6. **Pulse-level physics -> noise model** (`core_engine/pulse_control.py`,
   `noise_channel/pulse_noise.py`): drive error, detuning, leaked-drive
   crosstalk, ZZ coupling, T1/T2, readout error, on a density matrix.

Bugs found and fixed while building these (kept for the record):
- MPS truncation drifted the norm because local SVDs were not taken in
  canonical gauge; fixed by tracking the orthogonality centre.
- QEC Monte Carlo initially reported 0 failures: the failure threshold
  (fidelity < 0.5) was wrong for a non-equal superposition; now < 0.99.
- `QuantumCircuit.from_text` raised TypeError instead of ValueError on
  malformed input.

Known limits: MPS cost grows with entanglement; QEC handles one error
type at a time with noiseless ancillas; pulse parameters are illustrative,
not calibrated to a specific chip; noisy backend is density-matrix (<=9
qubits); Shor is a classical simulation (exponential in bit-length).

## Round-2 additions
- Grover rewritten to act on the statevector (no dense matrices), multi-target, up to 22-24 qubits; API cap raised to 20.
- `measure_shots` no longer re-seeds NumPy's global RNG; supports marginal counts.
- Extra gates: tdg, sx, p, u3, iswap, Toffoli (ccx, decomposed); wired through statevector, MPS and pulse-noise backends.

## Round-3 additions (memory, speed, native code, noise scaling)
- `core_engine/kernels.py` + `core_engine/native/`: in-place gate kernels, C/OpenMP built on the user's machine (self-tested, NumPy fallback, user-cache fallback for read-only installs). Peak RAM per gate at 24 qubits: 3.14x -> 1.14x the state.
- Dense limit computed from free RAM (`dense_limit`), optional complex64 (`precision="single"`).
- `QuantumState`: no dense-operator fallback, vectorised sampling/dict (were Python loops over 2^n), partial-measure in place, Kraus jumps.
- Adaptive `auto` backend with an MPS bond guard (dense <-> MPS).
- `noise_channel/trajectories.py`: trajectory noise on dense or MPS, validated against the exact density matrix.
- Bugs found on the way: rho off-diagonal transposed in the first Kraus-jump draft (caught by the channel-average test); an old test that expected MemoryError for 12-qubit noise (behaviour intentionally changed); 3-qubit gates in the old `expand_gate_to_n_qubits` were never supported, so that fallback was dead code.
- Not measured: multi-core speed-up (sandbox has 1 core); MSVC build path untested.

## Round-4 additions (VQE optimizer, circuit optimizer)
- `algorithms/vqe_toy.py`: scipy removed. Parameter-shift rule (exact gradient for RY-generated rotations) + a from-scratch Adam optimizer. Ground-state error ~1e-8 across seeds (test needs < 1e-3). **Simulation core is now zero-dependency beyond NumPy** (psutil only for benchmarks, scipy/fastapi fully optional).
- `core_engine/optimizer.py`: peephole gate cancellation (mutual inverses) + rotation fusion (angle addition), via a per-qubit wire-stack so correctness doesn't depend on reordering. Verified equivalent (overlap 1.0 to 1e-9) on 15 random circuits with injected redundancy, idempotent, non-mutating. Wired into `circuit.run(optimize=True)`, `.optimized()`, `cli.py optimize`, and `POST /optimize`.
- Confirmed from round-3: noise on MPS via quantum trajectories (`noise_channel/trajectories.py` already supports `engine="mps"`) -- no new gap there, just documentation.
- Bug caught by the optimizer's own equivalence test before shipping: the pass logic cancelled/merged the PREVIOUS gate but forgot to mark the CURRENT gate as consumed, so every pair left one copy behind instead of zero (caught because `test_random_circuits_preserve_statevector_exactly` initially failed with overlap 0.0).

## Round-5 additions (QKD, quantum networking, QML)
- `core_engine/optimize_utils.py`: parameter-shift + Adam extracted from vqe_toy.py into shared code; vqe_toy.py refactored onto it with zero behavior change (verified: same ~1e-8 error across seeds).
- `algorithms/qkd_bb84.py`: BB84 with a real intercept-resend Eve. No-eve: 100% key match. With Eve: QBER ~24-25% (theory 25%), always detected at the standard ~11% threshold.
- `algorithms/quantum_networking.py`: teleportation (fidelity 1.0 over 40 random states), entanglement swapping (genuine Bell pair every trial), superdense coding (all 4 bit combos correct).
- `algorithms/qml_classifier.py`: 2-qubit trainable VQC, angle encoding + RY/CNOT ansatz, trained via the shared optimizer. XOR learned to 100% accuracy (needs entanglement -- not linearly separable). Generalizes above chance to held-out circle-dataset points.
- Wired into cli.py (qkd/teleport/qml commands), api/main.py (/qkd/bb84, /network/*, /qml/train), run_my_core.py (demos 20-22), 95 quantum tests total.
- Honest gap noted: QML training is slow at even ~35 points (pure-Python per-sample circuit construction dominates at this tiny 2-qubit scale) -- a real speed win would need vectorising many samples through one batched statevector call, not yet done.

## Round-6: VQE Hamiltonian is the real H2 molecule (not a toy)
Cross-checked the existing 5-term Pauli Hamiltonian (II, ZI, IZ, ZZ, XX) against three independent published sources via web search: a VQE benchmarking paper reporting VQE energy -1.857274 Ha at r_e=0.735 A (matches this engine's exact diagonalization, -1.857274977, to 6 decimals), an independent from-scratch Qiskit-Nature repository confirming the same system's total energy -1.1373060358 Ha (electronic + nuclear repulsion -- consistent, not contradictory, since this project's coefficients are electronic-only), and a stabilizer-approximation paper with matching coefficients to 2-3 sig figs. Conclusion: this was already the real, published H2/STO-3G/0.735-Angstrom-bond-length qubit Hamiltonian, not an invented toy -- the previous docstring's "illustrative constants" framing was overly cautious and has been corrected. Added H2_BOND_LENGTH_ANGSTROM/H2_BASIS_SET constants and a literature cross-check test. No functional code change, only documentation and one new test -- 95 tests total.

