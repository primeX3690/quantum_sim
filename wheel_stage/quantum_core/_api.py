"""Thin public wrapper. No algorithms live here: every call forwards to the compiled engine."""
__version__ = "3.2.0"

from quantum_core._impl.noise_channel.hardware_presets import CALIBRATION_STATEMENT


def info():
    """Version and backend status (which compiled kernels are active)."""
    from quantum_core._impl.core_engine import cpp_backend, kernels
    return {"version": __version__, "cpp_core": cpp_backend.info(), "c_kernels": kernels.info(),
            "noise_presets": CALIBRATION_STATEMENT}


def hardware_presets():
    """{name: dict} of the verified hardware calibration presets (T1/T2, gate times, errors, readout)."""
    from quantum_core._impl.noise_channel.hardware_presets import load_presets
    return {k: dict(v) for k, v in load_presets().items()}


def noise_model(preset="ibm_fez", engine="auto"):
    """Kraus noise model (T1/T2 relaxation + depolarizing + readout) for a preset name."""
    from quantum_core._impl.noise_channel.kraus import NoiseModel
    return NoiseModel.from_profile(preset, engine=engine)


def run_qasm(text, shots=1024, seed=None, noise=None, backend="auto"):
    """Run OpenQASM 2/3 source. `noise` may be a preset name (e.g. 'ibm_fez') or a NoiseModel."""
    from quantum_core._impl.qasm.openqasm import run_qasm as _run
    if isinstance(noise, str):
        noise = noise_model(noise)
    return _run(text, shots=shots, seed=seed, noise=noise, backend=backend)


def ghz_mps(n_qubits=100, shots=1000, seed=1, engine="auto"):
    """GHZ state on the matrix-product-state engine; returns counts and exact diagnostics."""
    import numpy as np
    from quantum_core._impl.core_engine.mps_engine import MPSState
    m = MPSState(n_qubits, engine=engine)
    m.h(0)
    for i in range(n_qubits - 1):
        m.cnot(i, i + 1)
    a0, a1 = m.amplitude("0" * n_qubits), m.amplitude("1" * n_qubits)
    return {"counts": m.sample(shots, seed=seed), "fidelity": float(abs((a0 + a1) / np.sqrt(2)) ** 2),
            "max_bond": m.max_bond(), "memory_bytes": m.memory_bytes(), "engine": m.engine}


def bb84(num_qubits=400, eavesdropper=False, seed=None, backend="auto"):
    """BB84 quantum key distribution (optionally with an intercept-resend eavesdropper)."""
    from quantum_core._impl.algorithms.qkd_bb84 import simulate_bb84
    return simulate_bb84(num_qubits, eavesdropper=eavesdropper, seed=seed, backend=backend)


def noisy_ghz_fidelity(preset="ibm_fez", n_qubits=5, engine="auto"):
    """<GHZ|rho|GHZ> after an n-qubit GHZ circuit under a verified hardware preset (exact density matrix)."""
    from quantum_core._impl.core_engine.circuit import QuantumCircuit
    from quantum_core._impl.noise_channel.kraus import NoiseModel, run_noisy_kraus
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cnot(i, i + 1)
    r = run_noisy_kraus(qc, NoiseModel.from_profile(preset, engine=engine), shots=1, method="density", seed=0, engine=engine)
    return float(r["fidelity_to_ideal"])


def vqe_h2(seed=0, restarts=6, iters=150):
    """Ground-state energy of H2 (STO-3G, 2 qubits) with the from-scratch VQE."""
    from quantum_core._impl.algorithms.vqe_toy import run_vqe
    return run_vqe(seed=seed, restarts=restarts, iters=iters)
