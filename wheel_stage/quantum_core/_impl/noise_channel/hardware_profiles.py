"""
hardware_profiles.py
-----------------------
Per-layer bit-flip / amplitude-damping presets for the simple density-matrix helper
``apply_profile_to_density_matrix``.

The four hardware profiles (ibm_fez, ibm_marrakesh, ionq_forte_enterprise, qpiai_indus_25q) are DERIVED
from the verified numbers in noise_channel/hardware_presets.json -- "Noise presets calibrated from
official public hardware datasheets and IBM Quantum backend telemetry." -- one layer being a 2-qubit-gate
time slot:

    damping_gamma = 1 - exp(-t_2q / T1)       (amplitude damping over one 2Q gate time)
    bit_flip_p    = readout_error             (symmetric assignment error)

For the full gate-by-gate model (T1/T2 relaxation, depolarizing errors, readout) use
noise_channel.kraus.NoiseModel.from_profile(name). ``ideal`` is noiseless; ``noisy_nisq`` and
``superconducting_typical`` keep their old SYNTHETIC values (stress-test profiles, not hardware).
"""
import numpy as np

from quantum_core._impl.noise_channel.hardware_presets import load_presets


def _derive(p):
    return {"bit_flip_p": float(p["readout_error"]),
            "damping_gamma": float(-np.expm1(-(p["gate_time_2q_ns"] * 1e-3) / p["t1_us"]))}


HARDWARE_PROFILES = {
    "ideal": {"bit_flip_p": 0.0, "damping_gamma": 0.0},
    # synthetic stress-test profiles (NOT hardware specs)
    "superconducting_typical": {"bit_flip_p": 0.01, "damping_gamma": 0.03},
    "noisy_nisq": {"bit_flip_p": 0.05, "damping_gamma": 0.08},
}
for _name, _p in load_presets().items():
    HARDWARE_PROFILES[_name] = _derive(_p)
_ALIASES = {"ibm_like": "ibm_fez", "ionq_like": "ionq_forte_enterprise"}


def get_profile(name):
    name = _ALIASES.get(name, name)
    if name not in HARDWARE_PROFILES:
        raise ValueError(f"Unknown profile '{name}'. Options: {list(HARDWARE_PROFILES.keys())}")
    return HARDWARE_PROFILES[name]


def apply_profile_to_density_matrix(rho, profile_name, n_qubits):
    from quantum_core._impl.noise_channel.decoherence import bit_flip_channel, amplitude_damping_channel
    profile = get_profile(profile_name)
    for q in range(n_qubits):
        rho = bit_flip_channel(rho, profile["bit_flip_p"], q, n_qubits)
        rho = amplitude_damping_channel(rho, profile["damping_gamma"], q, n_qubits)
    return rho


def get_pulse_noise_model(name):
    """Pulse-derived noise model (T1/T2, drive error, crosstalk) for a profile
    name: ideal, superconducting, noisy_nisq or any verified hardware preset.
    See noise_channel/pulse_noise.py."""
    from quantum_core._impl.noise_channel.pulse_noise import PulseNoiseModel
    return PulseNoiseModel.from_profile(name)
