"""`qsim sense`: simulated quantum-sensing experiments on top of the sensing/ package.

Everything here is a SIMULATION with literature-typical parameters, not a device calibration.
"""
import numpy as np

from sensing import protocols
from sensing import signal_processor as sp
from sensing.sensors import GAMMA_E, NVCenter, RydbergElectrometer

SENSORS = ("nv_diamond", "rydberg_rf")
PROTOCOLS = ("odmr", "ramsey", "hahn_echo", "cpmg")
RABI_HZ = 10e6
# "shots" = total centre-shots (ensemble size x repetitions)
PHOTONS = sp.PhotonModel(bright=0.03, dark=0.021)     # mean photons per centre per shot (30 % contrast)


def _finite(v, what):
    if v is None or not np.isfinite(v):
        raise ValueError(f"{what} must be a finite number")
    return float(v)


def run_sense(sensor, protocol, field_nt=None, field_v_per_m=None, shots=10_000_000_000, seed=0):
    if sensor not in SENSORS:
        raise ValueError(f"unknown sensor '{sensor}'. Options: {', '.join(SENSORS)}")
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol '{protocol}'. Options: {', '.join(PROTOCOLS)}")
    if shots < 1:
        raise ValueError("shots must be >= 1")
    if sensor == "rydberg_rf":
        return _rydberg(protocol, field_nt, field_v_per_m)
    if field_v_per_m is not None:
        raise ValueError("nv_diamond here senses a magnetic field: use --field-nt")
    b = _finite(50.0 if field_nt is None else field_nt, "--field-nt") * 1e-9
    head = {"sensor": sensor, "protocol": protocol, "true_field_nt": b * 1e9, "simulation": True}
    rng = np.random.default_rng(seed)
    if protocol == "odmr":
        return {**head, **_odmr(b)}
    if protocol == "ramsey":
        return {**head, **_ramsey(b, shots, rng)}
    return {**head, **_echo(protocol, b, shots, rng)}


def _odmr(b):
    nv = NVCenter()
    fm, fp = nv.transition_frequencies((0.0, 0.0, b))
    splitting = fp - fm
    linewidth = 1.0 / (np.pi * nv.t2_star)
    return {"f_minus_hz": fm, "f_plus_hz": fp, "splitting_hz": splitting,
            "recovered_field_nt": splitting / (2 * GAMMA_E) * 1e9, "linewidth_hz_approx": linewidth,
            "resolved_by_spectrum": bool(splitting > linewidth),
            "note": "recovered_field_nt inverts the exact eigenfrequencies (no noise). If the splitting is below "
                    "the linewidth a real ODMR spectrum cannot resolve it: use ramsey."}


def _ramsey(b, shots, rng):
    nv = NVCenter()
    tau = nv.t2_star
    truth = GAMMA_E * b
    limit = 0.4 / tau
    if abs(truth) > 0.8 * limit:
        raise ValueError(f"|field| too large for this single-tau Ramsey (max about {0.8 * limit / GAMMA_E * 1e9:.0f} nT)")

    def model(d, s):
        return protocols.ramsey_probability(d, s[0], RABI_HZ, s[1], t2_star=nv.t2_star)

    settings = [(tau, np.pi / 2), (tau, -np.pi / 2)]
    half = max(shots // 2, 1)
    est = sp.BayesianFieldEstimator(np.linspace(-limit, limit, 8001), model, PHOTONS)
    for s in settings:
        counts = rng.poisson(PHOTONS.mean(model(np.asarray(truth), s), half))
        est.update(s, counts, half)
    crb = sp.cramer_rao_std(sp.fisher_information(model, truth, settings, half, PHOTONS, step=100.0))
    return {"tau_s": tau, "shots": half * 2, "estimated_field_nt": est.mean() / GAMMA_E * 1e9,
            "posterior_std_nt": est.std() / GAMMA_E * 1e9, "cramer_rao_std_nt": crb / GAMMA_E * 1e9}


def _echo(protocol, b, shots, rng):
    """AC magnetometry: a cosine field of amplitude `b` matched to the pulse spacing (lock-in condition).
    A static field is refocused by these sequences, so they cannot measure DC."""
    kind, n = ("hahn", 1) if protocol == "hahn_echo" else ("cpmg", 8)
    nv = NVCenter()
    total = 20e-6
    freq = n / (2 * total)
    phase = np.pi / 2 if n == 1 else 0.0

    def best(p):
        return abs(protocols.ac_phase(kind, total, n, 1.0, freq, p))

    phase = max((0.0, np.pi / 2), key=best)
    per_hz = protocols.ac_phase(kind, total, n, 1.0, freq, phase)          # rad per Hz of amplitude
    k = per_hz * GAMMA_E                                                   # rad per tesla
    envelope = np.exp(-total / nv.t2)
    phi = k * b
    if abs(phi) > 0.45 * np.pi:
        raise ValueError(f"|field| too large: accumulated phase {phi:.2f} rad is ambiguous "
                         f"(max about {0.45 * np.pi / abs(k) * 1e9:.0f} nT)")
    half = max(shots // 2, 1)
    c_plus = rng.poisson(PHOTONS.mean(0.5 * (1 + envelope * np.sin(phi)), half))
    c_minus = rng.poisson(PHOTONS.mean(0.5 * (1 - envelope * np.sin(phi)), half))
    diff = float(PHOTONS.p1(c_plus, half) - PHOTONS.p1(c_minus, half))
    sin_phi = float(np.clip(diff / envelope, -1, 1))
    est = np.arcsin(sin_phi) / k

    def mean_counts(x, sign):
        return PHOTONS.mean(0.5 * (1 + sign * envelope * np.sin(k * x)), half)

    step = 1e-10
    info = sum(((mean_counts(b + step, s) - mean_counts(b - step, s)) / (2 * step)) ** 2 / mean_counts(b, s)
               for s in (1, -1))
    return {"signal": "AC cosine, field is its amplitude", "ac_frequency_hz": freq, "n_pi_pulses": n,
            "total_time_s": total, "coherence_envelope": float(envelope), "accumulated_phase_rad": float(phi),
            "shots": half * 2, "estimated_field_nt": float(est) * 1e9,
            "cramer_rao_std_nt": sp.cramer_rao_std(info) * 1e9,
            "note": "ideal instantaneous pulses; a DC field is cancelled by this sequence. Hahn and CPMG use the same "
                    "Markovian T2 here, so CPMG's bath-noise advantage is not modelled in this command"}


def _rydberg(protocol, field_nt, field_v_per_m):
    if field_nt is not None:
        raise ValueError("rydberg_rf senses an RF ELECTRIC field, not a magnetic field: use --field-v-per-m")
    if protocol != "odmr":
        raise ValueError("rydberg_rf supports only --protocol odmr (EIT / Autler-Townes spectroscopy); "
                         "ramsey, hahn_echo and cpmg are spin sequences for nv_diamond")
    e = _finite(0.05 if field_v_per_m is None else field_v_per_m, "--field-v-per-m")
    if e <= 0:
        raise ValueError("--field-v-per-m must be positive")
    ry = RydbergElectrometer()
    rabi = ry.rabi_from_field(e)
    span = max(2.0 * rabi, 10e6)
    det = np.linspace(-span, span, 801)
    split = ry.autler_townes_splitting(det, ry.absorption(det, rabi_rf_hz=rabi))
    return {"sensor": "rydberg_rf", "protocol": protocol, "simulation": True, "true_field_v_per_m": e,
            "rf_rabi_hz": rabi, "autler_townes_splitting_hz": split, "resolved": bool(split > 0),
            "estimated_field_v_per_m": ry.field_from_splitting(split) if split > 0 else None,
            "note": "default dipole moment is an example value; set it for your Rydberg states"}
