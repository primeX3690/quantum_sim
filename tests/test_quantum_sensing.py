"""Quantum sensing suite: Lindblad solver, sensor models, pulse protocols, decoder, NV demo."""
import numpy as np
from sensing import solver, sensors, protocols
from sensing import signal_processor as sp
from sensing import demo_nv_grid_sensor as demo
from sensing.solver import TWO_PI
from tests._skip import skip

SX, SY, SZ = protocols.SX, protocols.SY, protocols.SZ
BACKENDS = ["numpy"] + (["cpp"] if solver.cpp_available() else [])


# ------------------------------------------------------------------------------------------- solver
def test_t1_and_t2_decay_match_analytics():
    t1, t2 = 20e-6, 12e-6
    t = np.linspace(0, 30e-6, 7)
    for backend in BACKENDS:
        ops = solver.qubit_collapse_ops(t1, t2)
        r = solver.solve(np.zeros((2, 2)), np.diag([0.0, 1]), t, c_ops=ops, e_ops=[np.diag([0.0, 1])],
                         dt=2e-7, backend=backend)
        assert np.allclose(r.expect[:, 0].real, np.exp(-t / t1), atol=1e-8)
        plus = np.array([1, 1]) / np.sqrt(2)
        r = solver.solve(np.zeros((2, 2)), plus, t, c_ops=ops, e_ops=[SX], dt=2e-7, backend=backend)
        assert np.allclose(r.expect[:, 0].real, np.exp(-t / t2), atol=1e-8)


def test_rk4_krylov_and_time_dependence():
    H0 = TWO_PI * 1e6 * SZ / 2
    terms = [(SX / 2, solver.cosine(TWO_PI * 0.5e6, 1e6))]
    ops = solver.qubit_collapse_ops(8e-6, 5e-6)
    t = np.linspace(0, 4e-6, 5)
    ref = None
    for backend in BACKENDS:
        a = solver.solve(H0, np.diag([1.0, 0]), t, H_terms=terms, c_ops=ops, e_ops=[SZ], dt=2e-9, backend=backend)
        ref = a.expect if ref is None else ref
        assert np.abs(a.expect - ref).max() < 1e-9
        k = solver.solve(H0, np.diag([1.0, 0]), t, H_terms=terms, c_ops=ops, e_ops=[SZ], dt=2e-9,
                         method="krylov", backend=backend)
        assert np.abs(k.expect - a.expect).max() < 2e-4
    # constant generator: Krylov with one huge step must be exact
    exact = solver.solve(H0, np.diag([1.0, 0]), [0, 3e-6], c_ops=ops, e_ops=[SZ], method="krylov")
    fine = solver.solve(H0, np.diag([1.0, 0]), [0, 3e-6], c_ops=ops, e_ops=[SZ], dt=1e-9)
    assert abs(exact.expect[-1, 0] - fine.expect[-1, 0]) < 1e-8


def test_rk4_is_fourth_order():
    H0 = TWO_PI * 1e6 * SZ / 2
    terms = [(SX / 2, solver.cosine(TWO_PI * 2e6, 0.7e6))]
    run = lambda dt: solver.solve(H0, np.diag([1.0, 0]), [0, 2e-6], H_terms=terms, dt=dt).final_state
    ref = run(2e-10)
    e1, e2 = np.abs(run(4e-8) - ref).max(), np.abs(run(2e-8) - ref).max()
    assert 12 < e1 / e2 < 20


def test_square_pulse_edges_and_all_waveforms():
    for backend in BACKENDS:
        r = solver.solve(np.zeros((2, 2)), np.diag([1.0, 0]), [0, 1e-6],
                         H_terms=[(SX / 2, solver.square(np.pi / 137e-9, 311e-9, 448e-9))], dt=5e-9, backend=backend)
        assert abs(r.final_state[1, 1].real - 1) < 1e-6
        area = np.pi / (np.sqrt(TWO_PI) * 50e-9)
        for w in (solver.gaussian(area, 500e-9, 50e-9),
                  solver.sampled(np.r_[0, np.full(99, np.pi / 1e-6), 0], 1e-8)):
            r = solver.solve(np.zeros((2, 2)), np.diag([1.0, 0]), [0, 1e-6], H_terms=[(SX / 2, w)], dt=1e-9,
                             backend=backend)
            assert r.final_state[1, 1].real > 0.999


def test_sweep_steady_state_and_thermal_bath():
    ops = solver.qubit_collapse_ops(1e-6, 1e-6, temperature_k=0.3, freq_hz=5e9)
    n = solver.thermal_occupation(5e9, 0.3)
    rho = solver.steady_state(np.zeros((2, 2)), ops)
    assert abs(rho[1, 1].real - n / (2 * n + 1)) < 1e-10
    offs, w = solver.quasi_static_ensemble(1e-6, 41)
    t = 0.8e-6
    plus = np.array([1, 1]) / np.sqrt(2)
    r = solver.solve(np.zeros((2, 2)), plus, [0, t], e_ops=[SX], sweep_op=np.pi * SZ, sweep_values=offs, dt=5e-9)
    assert abs(np.dot(w, r.expect[:, -1, 0].real) - np.exp(-(t / 1e-6) ** 2)) < 1e-6


def test_solver_rejects_bad_input():
    bad = [dict(H0=np.array([[0, 1], [0, 0]]), rho0=np.diag([1.0, 0])),
           dict(H0=np.eye(2), rho0=np.diag([1.0, 1.0]))]
    if not solver.cpp_available():
        skip("validation lives in the C++ solver")
    for kw in bad:
        try:
            solver.solve(tlist=[0, 1e-9], **kw)
        except (ValueError, RuntimeError):
            continue
        raise AssertionError("bad input accepted")


# ------------------------------------------------------------------------------------------- sensors
def test_nv_zeeman_temperature_and_field_inversion():
    nv = sensors.NVCenter()
    fm, fp = nv.transition_frequencies((0, 0, 1e-3))
    assert abs((fp - fm) - 2 * sensors.GAMMA_E * 1e-3) < 1
    assert abs(0.5 * (fp + fm) - 2.87e9) < 1
    assert abs(sensors.NVCenter(temperature_k=310).zfs() - (2.87e9 - 742e3)) < 1
    b = (3e-3, 1e-3, 4e-3)
    assert abs(nv.field_magnitude(*nv.transition_frequencies(b)) - np.linalg.norm(b)) < 1e-9


def test_nv_hyperfine_dimensions_and_triplet():
    nv = sensors.NVCenter(nitrogen14=True, carbon13_hz=(130e6, 120e6))
    H = nv.hamiltonian((0, 0, 5e-3))
    assert H.shape == (18, 18) and np.allclose(H, H.conj().T)
    assert nv.collapse_ops()[0].shape == (18, 18)


def test_optical_readout_and_cw_odmr():
    nv = sensors.NVCenter()
    c = nv.readout_contrast()
    assert c["photons_ms0"] > c["photons_ms1"] and 0.2 < c["contrast"] < 0.7
    fm, fp = nv.transition_frequencies((0, 0, 1e-3))
    f = fm + np.linspace(-6e6, 6e6, 41)
    y = nv.cw_odmr(f, (0, 0, 1e-3))
    assert abs(f[y.argmin()] - fm) < 0.5e6 and y.min() < 0.9


def test_rydberg_autler_townes_and_clock():
    r = sensors.RydbergElectrometer()
    d = np.linspace(-15e6, 15e6, 601)
    split = r.autler_townes_splitting(d, r.absorption(d, 6e6))
    assert abs(split - 6e6) < 0.1e6
    E = r.field_from_splitting(split)
    assert abs(r.rabi_from_field(E) - split) < 1e-3
    clock = sensors.AtomicClock("Rb87", atoms=10_000)
    y = clock.simulate_lock(cycles=40000, gain=1.0, seed=2)[500:]
    tau, adev = sensors.allan_deviation(y, 2 * clock.cycle_time)
    i = int(np.argmin(np.abs(tau - 1.28)))
    assert 0.6 < adev[i] / clock.qpn_allan_deviation(tau[i]) < 1.8


# ------------------------------------------------------------------------------------------- protocols
def test_finite_pulse_ramsey_matches_master_equation():
    for d, tau, ph in ((1.3e6, 4e-7, 0.7), (-3e6, 2e-7, 0.0), (8e6, 1e-7, 2.0)):
        a = protocols.ramsey_probability(d, tau, 20e6, ph, 0.05)
        b = protocols.ramsey_lindblad(d, tau, 20e6, ph, 0.05)
        assert abs(a - b) < 1e-7


def test_pulsed_odmr_and_echo_refocuses_static_noise():
    assert abs(protocols.pulsed_odmr_probability(0.0, 5e6, 100e-9) - 1) < 1e-12
    f = np.linspace(2.86e9, 2.88e9, 201)
    assert abs(f[protocols.odmr_pulsed(f, [2.871e9]).argmin()] - 2.871e9) < 2e5
    w = protocols.dd_coherence("hahn", 20e-6, t2_star=1e-6, instantaneous=True, samples=4000, seed=1)
    assert abs(w - 1) < 1e-9


def test_dd_matches_exact_ou_and_scales_with_pulse_number():
    T, b, tc = 40e-6, 5e4, 20e-6
    exact = protocols.ou_coherence(protocols.dd_sequence("cpmg", T, 8)[0], T, b, tc)
    mc = protocols.dd_coherence("cpmg", T, 8, noise_hz=b, noise_tau_c=tc, instantaneous=True, samples=20000,
                                substeps=16, seed=4)
    assert abs(mc.real - exact) < 0.015
    t2 = []
    for n in (8, 64):
        ts = np.linspace(2e-5, 4e-4, 80)
        w = [protocols.ou_coherence(protocols.dd_sequence("cpmg", t, n)[0], t, b, 100e-6) for t in ts]
        t2.append(protocols.fit_stretched_exponential(ts, w)[0])
    assert abs(t2[1] / t2[0] - 8 ** (2 / 3)) < 0.6          # slow bath: T2 ~ N^(2/3)


def test_xy8_tolerates_pulse_errors_in_both_quadratures():
    for phase in (0.0, np.pi / 2):
        w = protocols.dd_coherence("xy8", 40e-6, 64, amp_error=0.05, prep_phase=phase, samples=1)
        assert w.real > 0.98
    bad = protocols.dd_coherence("cpmg", 40e-6, 64, amp_error=0.05, prep_phase=np.pi / 2, samples=1)
    assert bad.real < 0.5


def test_ac_lockin_and_noise_spectroscopy():
    f, T = 250e3, 32e-6
    n = int(round(2 * f * T))
    on = protocols.ac_phase("cpmg", T, n, 1e4, f)
    assert abs(abs(on) - 4 * 1e4 * T) < 1e-6               # 2 pi A T (2/pi)
    assert abs(protocols.ac_phase("cpmg", T, n, 1e4, f, np.pi / 2)) < 1e-9
    b, tc, N = 2e4, 5e-6, 64
    spacing = np.array([0.5e-6, 1e-6, 2e-6])
    w = [protocols.ou_coherence(protocols.dd_sequence("cpmg", s * N, N)[0], s * N, b, tc) for s in spacing]
    omega, S = protocols.noise_spectrum(spacing, w, N)
    true = 2 * (TWO_PI * b) ** 2 * tc / (1 + (omega * tc) ** 2)
    assert np.all(np.abs(S / true - 1) < 0.3)


# ------------------------------------------------------------------------------------------- decoder
def _estimator(rng):
    ph = sp.PhotonModel(1000.0, 700.0)
    model = lambda d, s: protocols.ramsey_probability(d, s[0], 20e6, s[1])
    return sp.BayesianFieldEstimator(np.linspace(-6e6, 6e6, 2401), model, ph), model, ph


def test_bayesian_estimator_reaches_cramer_rao_bound():
    rng = np.random.default_rng(1)
    est, model, ph = _estimator(rng)
    settings = [(30e-9, 0.0), (30e-9, np.pi / 2), (400e-9, 0.0), (400e-9, np.pi / 2)]
    truth, errors = 0.7e6, []
    for _ in range(200):
        est.reset()
        for s in settings:
            est.update(s, rng.poisson(ph.mean(model(np.array(truth), s), 500)), 500)
        errors.append(est.mean() - truth)
    crb = sp.cramer_rao_std(sp.fisher_information(model, truth, settings, 500, ph, step=100.0))
    assert 0.8 < np.std(errors) / crb < 1.25


def test_adaptive_choice_narrows_posterior():
    rng = np.random.default_rng(2)
    est, model, ph = _estimator(rng)
    cands = [(t, p) for t in (30e-9, 80e-9, 200e-9, 500e-9, 900e-9) for p in (0.0, np.pi / 2)]
    truth, taus = -2.1e6, []
    for _ in range(20):
        s = est.choose_setting(cands, 100)
        taus.append(s[0])
        est.update(s, rng.poisson(ph.mean(model(np.array(truth), s), 100)), 100)
    assert abs(est.mean() - truth) < 5 * est.std() + 1e3 and est.std() < 3e4
    assert max(taus) > taus[0]


def test_qfi_and_quantum_limit():
    tau = 1e-6
    psi = lambda d: np.array([1, np.exp(1j * TWO_PI * d * tau)]) / np.sqrt(2)
    rho = lambda d: np.outer(psi(d), psi(d).conj())
    h = 10.0
    F = sp.quantum_fisher_information(rho(1e5), (rho(1e5 + h) - rho(1e5 - h)) / (2 * h))
    assert abs(F / (TWO_PI * tau) ** 2 - 1) < 1e-6
    eta = sp.spin_projection_limit(tau)
    assert abs(eta - 1 / (TWO_PI * sensors.GAMMA_E * np.sqrt(tau))) / eta < 1e-9


def test_kalman_tracking_and_readout_unfolding():
    rng = np.random.default_rng(3)
    kf = sp.HarmonicKalman([50.0, 150.0], 1.0, 1e-5)
    for t in np.arange(400) * 2e-4:
        z = 0.2 + np.cos(TWO_PI * 50 * t + 0.4) + 0.1 * np.cos(TWO_PI * 150 * t) + 0.01 * rng.standard_normal()
        kf.update(t, z, 1e-4)
    a = kf.amplitudes()
    assert abs(a[50.0][0] - 1) < 0.01 and abs(a[50.0][1] - 0.4) < 0.01 and abs(a[150.0][0] - 0.1) < 0.01
    M = sp.confusion_matrix([[9500, 500], [1200, 8800]])
    seen = M @ np.array([0.3, 0.7])
    for method in ("ibu", "lsq"):
        assert np.allclose(sp.unfold_counts(seen, M, method), [0.3, 0.7], atol=1e-4)


def test_shot_count_file_round_trip():
    import os
    path = os.path.join(os.path.dirname(demo.__file__), "data", "example_ramsey_counts.csv")
    r = sp.estimate_from_shot_counts(sp.load_shot_counts(path), sp.PhotonModel(1000, 700), 20e6, t2_star=1e-6)
    assert abs(r["detuning_hz"] - 1.3e6) < 5 * r["detuning_std_hz"] and not r["at_grid_edge"]


# ------------------------------------------------------------------------------------------- end to end
def test_nv_grid_demo_recovers_waveform_and_fault():
    m, trace = demo.run(demo.Config(duration=0.16), seed=2)
    assert m["load_current_rms_error_a"] < 0.3                 # out of 566 A peak
    assert m["false_alarms_before_fault"] == 0
    assert m["fault_detection_latency_ms"] <= 0.6
    assert m["fault_current_rms_error_a"] < 1.0
    assert abs(m["thd_measured"] - m["thd_true"]) < 0.002
    assert 0.9 < m["rms_error_over_crb"] < 1.8
    assert m["valid_samples"] > 0.95 * m["samples"]


def test_nv_electric_field_stark_shifts():
    nv = sensors.NVCenter()
    b = (0, 0, 1e-6)
    f0 = nv.transition_frequencies(b)
    axial = nv.transition_frequencies(b, e_v_per_m=(0, 0, 1e7))
    assert np.allclose(np.subtract(axial, f0), sensors.D_PAR * 1e7, atol=1e-2)
    zero = nv.transition_frequencies((0, 0, 0), e_v_per_m=(1e6, 0, 0))
    assert abs((zero[1] - zero[0]) - 2 * sensors.D_PERP * 1e6) < 1
