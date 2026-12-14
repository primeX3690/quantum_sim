"""
protocols.py -- quantum sensing pulse sequences with finite pulse duration, detuning and amplitude errors.

Rotating frame of the microwave drive, two levels |0> (ms = 0) and |1> (one of ms = +-1):
    H / hbar = pi ( Omega cos(phi) sx + Omega sin(phi) sy - delta sz ),
delta = f_transition - f_microwave (Hz), Omega = Rabi frequency (Hz). A pi pulse lasts 1/(2 Omega).

    odmr_cw, odmr_pulsed     spectra
    ramsey_probability       closed-form finite-pulse Ramsey (vectorised; used by the decoders)
    ramsey_lindblad          the same sequence through the master equation (cross-check)
    dd_coherence             Hahn echo / CPMG / XY8 ensemble simulation with AC signal and OU noise
    ou_coherence             exact analytic coherence under Ornstein-Uhlenbeck noise
    noise_spectrum           PSD from dynamical-decoupling decay
"""
import numpy as np
from sensing import solver
from sensing.solver import TWO_PI

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0, -1.0]).astype(complex)
XY8_PHASES = np.pi / 2 * np.array([0, 1, 0, 1, 1, 0, 1, 0])


def pulse_unitary(rabi_hz, duration, detuning_hz=0.0, phase=0.0):
    """exp(-i H t); broadcasts over detuning_hz, result shape (..., 2, 2)."""
    d = np.asarray(detuning_hz, float)
    ox, oy = rabi_hz * np.cos(phase), rabi_hz * np.sin(phase)
    norm = np.sqrt(rabi_hz ** 2 + d ** 2)
    th = np.pi * duration * norm
    c = np.cos(th)
    k = np.where(norm > 0, np.sin(th) / np.where(norm > 0, norm, 1.0), 0.0)
    U = np.empty(d.shape + (2, 2), complex)
    U[..., 0, 0] = c + 1j * k * d
    U[..., 1, 1] = c - 1j * k * d
    U[..., 0, 1] = -1j * k * (ox - 1j * oy)
    U[..., 1, 0] = -1j * k * (ox + 1j * oy)
    return U


def pulsed_odmr_probability(detuning_hz, rabi_hz, duration, amp_error=0.0):
    """Flip probability of one rectangular pulse."""
    d = np.asarray(detuning_hz, float)
    om = rabi_hz * (1 + amp_error)
    w2 = om ** 2 + d ** 2
    return om ** 2 / w2 * np.sin(np.pi * duration * np.sqrt(w2)) ** 2


def ramsey_probability(detuning_hz, tau, rabi_hz, phase=0.0, amp_error=0.0, t2_star=np.inf, t2=np.inf,
                       offsets_hz=(0.0,)):
    """P(|1>) after  pi/2(0) - free(tau) - pi/2(phase), pulses of finite duration.

    The interference term is damped by exp(-(tau/T2*)^2 - tau/T2). `offsets_hz` averages equally weighted
    hyperfine lines (14N: (-2.16e6, 0, 2.16e6))."""
    delta = np.asarray(detuning_hz, float)
    duration = 1.0 / (4 * rabi_hz)                                       # nominal pi/2
    om = rabi_hz * (1 + amp_error)
    envelope = np.exp(-(tau / t2_star) ** 2 - tau / t2)
    total = 0.0
    for off in offsets_hz:
        d = delta + off
        U1 = pulse_unitary(om, duration, d, 0.0)
        U2 = pulse_unitary(om, duration, d, phase)
        a = U2[..., 1, 0] * U1[..., 0, 0] * np.exp(1j * np.pi * d * tau)     # path through |0>
        b = U2[..., 1, 1] * U1[..., 1, 0] * np.exp(-1j * np.pi * d * tau)    # path through |1>
        total = total + np.abs(a) ** 2 + np.abs(b) ** 2 + 2 * envelope * np.real(a * np.conj(b))
    return total / len(offsets_hz)


def ramsey_lindblad(detuning_hz, tau, rabi_hz, phase=0.0, amp_error=0.0, t1=None, t2=None, backend="auto"):
    """The same sequence through the Lindblad solver (dissipation acts during the pulses too)."""
    tp = 1.0 / (4 * rabi_hz)
    om = TWO_PI * rabi_hz * (1 + amp_error)
    H0 = -np.pi * detuning_hz * SZ
    end = 2 * tp + tau
    terms = [(SX / 2, solver.square(om, 0, tp)),
             (SX / 2, solver.square(om * np.cos(phase), tp + tau, end + tp)),
             (SY / 2, solver.square(om * np.sin(phase), tp + tau, end + tp))]
    step = min(tp / 40, 0.05 / max(abs(detuning_hz) * TWO_PI, om))
    r = solver.solve(H0, np.diag([1.0, 0]), [0.0, end], H_terms=terms,
                     c_ops=solver.qubit_collapse_ops(t1, t2), dt=step, backend=backend)
    return float(r.final_state[1, 1].real)


def odmr_pulsed(mw_freqs, resonances, rabi_hz=5e6, contrast=0.02, offsets_hz=(0.0,), amp_error=0.0):
    """Normalised fluorescence versus microwave frequency after a pi pulse."""
    f = np.asarray(mw_freqs, float)
    dip = np.zeros(f.shape)
    for res in np.atleast_1d(resonances):
        for off in offsets_hz:
            dip += pulsed_odmr_probability(res + off - f, rabi_hz, 0.5 / rabi_hz, amp_error) / len(offsets_hz)
    return 1.0 - contrast * dip


def odmr_cw(nv, mw_freqs, b_tesla, rabi_hz=1e6, pump_rate=3e6):
    """Continuous-wave ODMR of an NVCenter (7-level steady state)."""
    return nv.cw_odmr(mw_freqs, b_tesla, rabi_hz, pump_rate)


# ------------------------------------------------------------------------------- dynamical decoupling
def dd_sequence(kind, total_time, n_pulses=8):
    """(pulse centre times, pulse phases) for 'hahn', 'cpmg' or 'xy8'."""
    kind = kind.lower()
    if kind == "hahn":
        n_pulses = 1
    elif kind == "xy8":
        if n_pulses % 8:
            raise ValueError("xy8 needs a multiple of 8 pulses")
    elif kind != "cpmg":
        raise ValueError("kind must be 'hahn', 'cpmg' or 'xy8'")
    times = (np.arange(n_pulses) + 0.5) * total_time / n_pulses
    phases = np.tile(XY8_PHASES, n_pulses // 8) if kind == "xy8" else np.full(n_pulses, np.pi / 2)
    return times, phases


def dd_coherence(kind, total_time, n_pulses=8, rabi_hz=25e6, amp_error=0.0, detuning_hz=0.0, t2_star=np.inf,
                 signal=None, noise_hz=0.0, noise_tau_c=1e-5, t2_markov=np.inf, prep_phase=0.0, samples=2000,
                 substeps=8, instantaneous=False, seed=None):
    """Ensemble simulation of  pi/2(prep_phase) - [decoupling pulses] - readout.

    detuning_hz : static offset (Hz)          t2_star : quasi-static Gaussian spread of the offset
    signal      : f(t_array) -> detuning in Hz from the field to be sensed (e.g. an AC magnetic field)
    noise_hz, noise_tau_c : rms and correlation time of Ornstein-Uhlenbeck frequency noise (bath)
    Returns complex coherence relative to the ideal error-free sequence: real part = surviving signal,
    imaginary part = accumulated phase."""
    rng = np.random.default_rng(seed)
    times, phases = dd_sequence(kind, total_time, n_pulses)
    n = times.size
    om = rabi_hz * (1 + amp_error)
    tpi = 0.0 if instantaneous else 0.5 / rabi_hz
    if tpi >= total_time / n:
        raise ValueError("pulses do not fit: lower n_pulses, raise rabi_hz or lengthen total_time")
    static = detuning_hz + (rng.standard_normal(samples) / (np.sqrt(2) * np.pi * t2_star)
                            if np.isfinite(t2_star) else np.zeros(samples))
    ou = noise_hz * rng.standard_normal(samples)

    def free(a, b, ou):
        """Integrated phase (cycles) over [a, b]; OU is advanced with its exact transition density."""
        h = (b - a) / substeps
        decay = np.exp(-h / noise_tau_c)
        kick = noise_hz * np.sqrt(1 - decay ** 2)
        cycles = static * (b - a)
        for s in range(substeps):
            new = ou * decay + kick * rng.standard_normal(samples)
            cycles = cycles + 0.5 * (ou + new) * h
            if signal is not None:
                cycles = cycles + float(signal(np.array(a + (s + 0.5) * h))) * h
            ou = new
        return cycles, ou

    psi = np.empty((samples, 2), complex)
    half = 0.0 if instantaneous else 0.25 / rabi_hz
    U0 = pulse_unitary(1.0, 0.25, 0.0, prep_phase) if instantaneous else None
    psi[:] = U0[:, 0] if instantaneous else pulse_unitary(om, half, 0.0, prep_phase)[:, 0]
    ideal = pulse_unitary(1.0, 0.25, 0.0, prep_phase)[:, 0]
    now = 0.0
    for centre, ph in zip(times, phases):
        cycles, ou = free(now, centre - tpi / 2, ou)
        psi[:, 0] *= np.exp(1j * np.pi * cycles)
        psi[:, 1] *= np.exp(-1j * np.pi * cycles)
        if instantaneous:
            U = pulse_unitary(1.0 + amp_error, 0.5, 0.0, ph)
            psi = psi @ U.T
        else:
            d = static + ou + (float(signal(np.array(centre))) if signal is not None else 0.0)
            psi = np.einsum("sij,sj->si", pulse_unitary(om, tpi, d, ph), psi)
        ideal = pulse_unitary(1.0, 0.5, 0.0, ph) @ ideal
        now = centre + tpi / 2
    cycles, ou = free(now, total_time, ou)
    psi[:, 0] *= np.exp(1j * np.pi * cycles)
    psi[:, 1] *= np.exp(-1j * np.pi * cycles)
    coh = np.mean(psi[:, 0] * np.conj(psi[:, 1]))
    ref = ideal[0] * np.conj(ideal[1])
    return complex(coh / ref * np.exp(-total_time / t2_markov))


def ou_coherence(pulse_times, total_time, noise_hz, tau_c):
    """Exact <cos phi> for instantaneous pi pulses and Gaussian OU frequency noise
    C(s) = (2 pi noise_hz)^2 exp(-|s|/tau_c):  chi = 1/2 int int y(t) y(t') C(t-t')."""
    edges = np.concatenate([[0.0], np.asarray(pulse_times, float), [total_time]])
    a, b = edges[:-1], edges[1:]
    sign = (-1.0) ** np.arange(a.size)
    L = b - a
    same = 2 * (tau_c * L - tau_c ** 2 * (1 - np.exp(-L / tau_c)))
    chi = same.sum()
    edge = 1 - np.exp(-L / tau_c)
    for i in range(a.size - 1):
        gap = a[i + 1:] - b[i]
        chi += 2 * sign[i] * np.sum(sign[i + 1:] * tau_c ** 2 * edge[i] * edge[i + 1:] * np.exp(-gap / tau_c))
    return float(np.exp(-0.5 * (TWO_PI * noise_hz) ** 2 * chi))


def ac_phase(kind, total_time, n_pulses, amplitude_hz, freq_hz, phase=0.0):
    """Phase (rad) accumulated from delta(t) = amplitude_hz cos(2 pi f t + phase), instantaneous pulses.
    Lock-in condition: pulse spacing = 1/(2 f)."""
    times, _ = dd_sequence(kind, total_time, n_pulses)
    edges = np.concatenate([[0.0], times, [total_time]])
    w = TWO_PI * freq_hz
    seg = (np.sin(w * edges[1:] + phase) - np.sin(w * edges[:-1] + phase)) / w
    return float(TWO_PI * amplitude_hz * np.sum(seg * (-1.0) ** np.arange(seg.size)))


def noise_spectrum(pulse_spacings, coherences, n_pulses):
    """Two-sided PSD S(omega) [(rad/s)^2 / Hz] at omega = pi/spacing from CPMG/XY8 coherences W = exp(-chi),
    using the leading filter harmonic: S ~ pi^2 chi / (4 T). Higher harmonics bias the estimate by a few
    percent to tens of percent for steep spectra."""
    tau = np.asarray(pulse_spacings, float)
    w = np.clip(np.real(coherences), 1e-12, 1 - 1e-12)
    total = tau * n_pulses
    return np.pi / tau, np.pi ** 2 * (-np.log(w)) / (4 * total)


def fit_stretched_exponential(times, coherence):
    """Fit W(t) = exp(-(t/T2)^p). Returns (T2, p)."""
    t, w = np.asarray(times, float), np.real(coherence)
    keep = (w > 0.02) & (w < 0.98) & (t > 0)
    if keep.sum() < 2:
        raise ValueError("need at least two points with 0.02 < coherence < 0.98")
    p, c = np.polyfit(np.log(t[keep]), np.log(-np.log(w[keep])), 1)
    return float(np.exp(-c / p)), float(p)
