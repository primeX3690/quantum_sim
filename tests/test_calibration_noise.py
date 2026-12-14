"""T1/T2 amplitude+phase damping and ZZ crosstalk, checked against closed-form results and against the existing
thermal_relaxation channel; C++ kernels vs NumPy."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core_engine import cpp_backend as cb
from core_engine.circuit import QuantumCircuit
from core_engine.statevector import QuantumState
from noise_channel import kraus as K
from noise_channel.calibration_noise import (damping_parameters, t1t2_damping_kraus, zz_phase, zz_unitary,
                                             device_from_preset, device_from_ibm_cache, CrosstalkNoiseModel)

X = np.array([[0, 1], [1, 0]], dtype=complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1.]).astype(complex)


def _apply(rho, ops):
    return sum(k @ rho @ k.conj().T for k in ops)


def _superop(ops):
    return sum(np.kron(k, k.conj()) for k in ops)


def test_t1_population_decay_and_t2_coherence_decay():
    t1, t2 = 120.0, 90.0                                     # microseconds
    for t_ns in (0.0, 500.0, 20000.0, 150000.0):
        ops = t1t2_damping_kraus(t1, t2, t_ns)
        assert K.is_cptp(ops)
        one = np.diag([0, 1]).astype(complex)
        assert abs(np.trace(Z @ _apply(one, ops)).real - (1 - 2 * np.exp(-t_ns / 1000 / t1))) < 1e-12   # <Z> = 1-2 P1
        plus = 0.5 * np.array([[1, 1], [1, 1]], dtype=complex)
        assert abs(np.trace(X @ _apply(plus, ops)).real - np.exp(-t_ns / 1000 / t2)) < 1e-12


def test_matches_existing_thermal_relaxation_channel_and_numpy_path():
    for t1, t2, t in ((100.0, 80.0, 3.0), (60.0, 120.0, 10.0), (50.0, 20.0, 0.5)):
        mine = t1t2_damping_kraus(t1, t2, t * 1000)
        ref = K.thermal_relaxation(t1, t2, t, 0.0, engine="numpy")
        assert np.allclose(_superop(mine), _superop(ref), atol=1e-12)
        g, l = damping_parameters(t1, t2, t * 1000)
        a = K.compose(K.amplitude_damping(g), K.phase_damping(l))
        assert np.allclose(_superop(a), _superop(mine), atol=1e-12)


def test_rejects_unphysical_t2():
    try:
        damping_parameters(10.0, 25.0, 100.0)
    except ValueError:
        return
    raise AssertionError("T2 > 2 T1 accepted")


def test_zz_cpp_kernels_match_numpy_and_conditional_phase():
    if not (cb.available() and cb.has("crosstalk")):
        return
    n = 3
    rng = np.random.default_rng(0)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8); psi /= np.linalg.norm(psi)
    phi = np.array([0.7, -0.3])
    pairs = [(0, 1), (1, 2)]
    s = psi.copy()
    cb._mod.zz_crosstalk_sv(s, n, [p[0] for p in pairs], [p[1] for p in pairs], phi)
    ref = psi.copy()
    for (a, b), f in zip(pairs, phi):
        U = zz_unitary(f)
        qs = QuantumState(n); qs.state = ref.copy(); qs.apply_gate(U, [a, b]); ref = qs.state
    assert np.abs(s - ref).max() < 1e-13
    rho = np.outer(psi, psi.conj()).astype(complex)
    r = np.ascontiguousarray(rho.reshape(-1))                  # kernel takes the flat 4^n array
    cb._mod.zz_crosstalk_dm(r, n, [p[0] for p in pairs], [p[1] for p in pairs], phi)
    assert np.abs(r.reshape(8, 8) - np.outer(ref, ref.conj())).max() < 1e-13
    # conditional phase: qubit A Ramsey, <Y_A> = +/- sin(phi/2) depending on qubit B  -> phase difference = phi
    xi_khz, t_ns = 400.0, 300.0
    ph = zz_phase(xi_khz, t_ns)
    out = []
    for bval in (0, 1):
        st = np.zeros(4, dtype=complex)
        plus = np.array([1, 1]) / np.sqrt(2)
        b = np.array([1, 0]) if bval == 0 else np.array([0, 1])
        st = np.kron(plus, b).astype(complex)
        cb._mod.zz_crosstalk_sv(st, 2, [0], [1], np.array([ph]))
        rho_a = np.einsum("ab,cb->ac", st.reshape(2, 2), st.reshape(2, 2).conj())
        out.append(np.arctan2(np.trace(Y @ rho_a).real, np.trace(X @ rho_a).real))
    assert abs((out[0] - out[1]) - ph) < 1e-12


def test_device_loaders_use_json_values_exactly():
    d = device_from_preset("ibm_fez", 3, zz_khz=30.0)
    assert d.t1_us == [147.53] * 3 and d.err_2q == 0.002471 and d.readout == [0.01117] * 3
    assert d.zz_khz == {(0, 1): 30.0, (1, 2): 30.0} and "user-supplied" in d.zz_source
    assert device_from_preset("ibm_fez", 3).zz_khz == {}
    c = device_from_ibm_cache()
    assert c.n_qubits == 5 and c.t1_us[0] == 231.4 and c.t2_us[0] == 152.7 and c.readout[1] == 0.019
    try:
        device_from_preset("ibm_fez", 3, coupling=[(0, 1)], zz_khz={(0, 2): 5.0})
    except ValueError:
        pass
    else:
        raise AssertionError("ZZ on an uncoupled pair accepted")


def test_crosstalk_model_end_to_end_matches_closed_form():
    xi_khz = 2000.0
    m = CrosstalkNoiseModel("zz-only")
    m.set_durations(50.0, 300.0)
    m.zz = {(0, 1): xi_khz}
    qc = QuantumCircuit(2)
    qc.h(0).h(1)                                            # ASAP: wall-clock advances 50 ns in total
    phi = zz_phase(xi_khz, 50.0)
    want = np.cos(phi / 4) ** 2                             # |<++| exp(-i phi/4 ZZ) |++>|^2
    r = K.run_noisy_kraus(qc, m, shots=64, method="density", seed=1)
    assert abs(r["fidelity_to_ideal"] - want) < 1e-12
    r2 = K.run_noisy_kraus(qc, m, shots=64, method="trajectory", seed=1, trajectories=4)
    assert abs(r2["fidelity_to_ideal"] - want) < 1e-12


def test_calibrated_device_model_runs_and_crosstalk_lowers_fidelity():
    qc = QuantumCircuit(3)
    qc.h(0).cnot(0, 1).cnot(1, 2)
    base = CrosstalkNoiseModel.from_device(device_from_ibm_cache(coupling=[(0, 1), (1, 2)]))
    zz = CrosstalkNoiseModel.from_device(device_from_ibm_cache(coupling=[(0, 1), (1, 2)], zz_khz=300.0))
    f0 = K.run_noisy_kraus(qc, base, shots=64, method="density", seed=2)["fidelity_to_ideal"]
    f1 = K.run_noisy_kraus(qc, zz, shots=64, method="density", seed=2)["fidelity_to_ideal"]
    assert 0.9 < f1 < f0 < 1.0
