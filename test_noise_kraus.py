"""Kraus channels, T1/T2, depolarizing, readout error, NoiseModel and simulators -- checked against
closed-form results (not against themselves)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from noise_channel import kraus as K
from core_engine.circuit import QuantumCircuit


def _apply(ops, rho):
    return sum(k @ rho @ k.conj().T for k in ops)


def test_every_channel_is_trace_preserving():
    chans = [K.depolarizing(0.1, 1), K.depolarizing(0.2, 2), K.bit_flip(.1), K.phase_flip(.2), K.bit_phase_flip(.05),
             K.amplitude_damping(.3), K.phase_damping(.4), K.generalized_amplitude_damping(.3, .2),
             K.thermal_relaxation(100, 80, 5, .1), K.thermal_relaxation(100, 200, 5)]
    for c in chans:
        assert K.is_cptp(c)


def test_t1_decay_and_t2_dephasing_follow_exponentials():
    t1, t2, t = 100.0, 60.0, 37.0
    ops = K.thermal_relaxation(t1, t2, t)
    excited = np.diag([0, 1]).astype(complex)
    assert abs(_apply(ops, excited)[1, 1].real - np.exp(-t / t1)) < 1e-12
    plus = np.full((2, 2), .5, dtype=complex)
    assert abs(abs(_apply(ops, plus)[0, 1]) - .5 * np.exp(-t / t2)) < 1e-12


def test_thermal_steady_state_population():
    ops = K.thermal_relaxation(10, 10, 1e4, p_excited=0.2)
    assert abs(_apply(ops, np.diag([0, 1]).astype(complex))[1, 1].real - 0.2) < 1e-9


def test_unphysical_t2_is_rejected():
    try:
        K.thermal_relaxation(10, 25, 1)
        assert False
    except ValueError:
        pass


def test_depolarizing_matches_average_gate_fidelity():
    for r in (0.001, 0.01, 0.1):
        assert abs(K.average_gate_fidelity(K.depolarizing_from_gate_error(r, 1)) - (1 - r)) < 1e-12
        assert abs(K.average_gate_fidelity(K.depolarizing_from_gate_error(r, 2)) - (1 - r)) < 1e-12


def test_density_simulation_matches_analytic_two_qubit_depolarizing():
    lam = 0.2
    m = K.NoiseModel().add_gate_error(K.depolarizing(lam, 2), gates=["cnot"])
    res = QuantumCircuit(2).h(0).cnot(0, 1).run(shots=2000, noise=m, seed=1, noise_method="density")
    # Bell state fidelity after a 2q depolarizing channel: 1 - lam*(1 - 1/4)
    assert abs(res["fidelity_to_ideal"] - (1 - lam * 0.75)) < 1e-9
    assert res["purity"] < 1


def test_trajectory_agrees_with_density_within_sampling_error():
    m = K.NoiseModel.from_profile("noisy_nisq")
    qc = QuantumCircuit(2).h(0).cnot(0, 1)
    d = qc.run(shots=1, noise=m, seed=1, noise_method="density")["fidelity_to_ideal"]
    t = qc.run(shots=2000, noise=m, seed=2, noise_method="trajectory", trajectories=600)["fidelity_to_ideal"]
    assert abs(d - t) < 0.03, (d, t)


def test_readout_error_statistics_and_mitigation():
    ro = K.ReadoutError(0.05, 0.08)
    probs = np.array([.5, 0, 0, .5])
    noisy = K.apply_readout_to_probs(probs, ro, 2)
    assert abs(noisy.sum() - 1) < 1e-12 and abs(noisy[0] - .5 * .95 * .95 - .5 * .08 * .08) < 1e-12
    assert np.allclose(K.mitigate_readout(noisy, ro, 2), probs, atol=1e-12)
    m = K.NoiseModel().set_readout_error(0.1)
    res = QuantumCircuit(1).run(shots=40000, noise=m, seed=3)       # |0> read as 1 with p=0.1
    assert abs(res["counts"].get("1", 0) / 40000 - 0.1) < 0.01


def test_idle_qubits_relax_during_scheduled_gates():
    m = K.NoiseModel().set_relaxation(5.0, 5.0).set_durations(t_1q_ns=50.0, t_2q_ns=2000.0)
    qc = QuantumCircuit(3).x(2)
    for _ in range(10):
        qc.cnot(0, 1)                                      # qubit 2 idles for 10 x 2 us = 20 us >> T1
    qc.x(2)                                                # forces the idle gap onto qubit 2
    steps = m.compile_circuit(qc)
    relax_on_q2 = [s for s in steps if s[0] == "kraus" and s[2] == (2,)]
    assert relax_on_q2, "idle relaxation should be scheduled for the waiting qubit"


def test_profiles_and_calibration_loading():
    for name in K.PRESETS:
        K.NoiseModel.from_profile(name)
    try:
        K.NoiseModel.from_profile("nope")
        assert False
    except ValueError:
        pass
    import json
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "noise_channel", "cached_ibm_calibration.json")
    if os.path.exists(path):
        m = K.NoiseModel.from_calibration(json.load(open(path)))
        res = QuantumCircuit(2).h(0).cnot(0, 1).run(shots=200, noise=m, seed=1)
        assert sum(res["counts"].values()) == 200
