"""
qkd_channel.py - physical link models, secret-key-rate budget and attack analysis for decoy-state BB84.

Builds on qkd_suite.Channel so every link works with the existing Monte-Carlo sessions.
NumPy only.

Secret-key rate (GLLP with vacuum + weak decoy, per emitted pulse):

    R = p_s * q * [ Q1 (1 - H2(e1)) - f Q_mu H2(E_mu) ]

Note: the shortcut  q Q_mu [1 - f H2(E_mu) - H2(E_mu)]  assumes every click came from a single photon.
That is not true for a laser (weak coherent) source, so it is reported only as
`skr_single_photon_bound_bps`, an upper reference, never as the key rate.

Finite-key figures use Gaussian bounds on the decoy counts, a sampling correction on the phase error
and a composable-style overhead term. They are engineering estimates, not a security proof.
"""
from functools import lru_cache

import numpy as np

from algorithms import qkd_suite as Q

QBER_ABORT = 0.11
ATTACKS = ("none", "intercept_resend", "pns", "beam_splitting")
WEATHER_DB_PER_KM = {"clear": 0.2, "haze": 2.5, "rain": 6.0, "fog": 30.0}   # representative, override per site
SKY_RADIANCE = {"night": 1e-5, "day": 1.0}                                  # W m^-2 sr^-1 um^-1 near 1550 nm
_H, _C = 6.62607015e-34, 2.99792458e8


def _nonneg(name, value):
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value}")


def _prob(name, value):
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


def _make(loss_db, detector_eff, dark_count, misalignment, name, info):
    _nonneg("loss_db", loss_db)
    for n, v in (("detector_eff", detector_eff), ("dark_count", dark_count), ("misalignment", misalignment)):
        _prob(n, v)
    ch = Q.Channel(loss_db=float(loss_db), detector_eff=detector_eff, dark_count=dark_count,
                   misalignment=misalignment, name=name)
    ch.info = {"total_loss_db": float(loss_db), **info}
    return ch


def channel_from_loss(loss_db, detector_eff=0.2, dark_count=1e-6, misalignment=0.015, distance_km=None,
                      medium="fiber"):
    """A link specified directly by its measured total optical loss."""
    km = loss_db / 0.2 if distance_km is None else distance_km
    return _make(loss_db, detector_eff, dark_count, misalignment, f"{medium} {loss_db:g} dB",
                 {"medium": medium, "distance_km": float(km)})


def fiber_channel(distance_km, alpha_db_per_km=0.2, splices=None, splice_loss_db=0.05, connectors=2,
                  connector_loss_db=0.5, detector_eff=0.2, dark_count=1e-6, misalignment=0.015):
    """Telecom fiber at 1550 nm: alpha*L + splices (default one per full 4 km reel) + connectors."""
    _nonneg("distance_km", distance_km)
    splices = int(distance_km // 4) if splices is None else splices
    att, spl, con = alpha_db_per_km * distance_km, splices * splice_loss_db, connectors * connector_loss_db
    return _make(att + spl + con, detector_eff, dark_count, misalignment, f"fiber {distance_km:g} km",
                 {"medium": "fiber", "distance_km": float(distance_km), "attenuation_db": att,
                  "splice_db": spl, "connector_db": con})


def rytov_variance(distance_km, cn2, wavelength_nm=1550.0):
    """Plane-wave Rytov variance 1.23 Cn^2 k^(7/6) L^(11/6), horizontal path with constant Cn^2."""
    k = 2 * np.pi / (wavelength_nm * 1e-9)
    return float(1.23 * cn2 * k ** (7 / 6) * (distance_km * 1e3) ** (11 / 6))


def scintillation_index(rytov):
    """Andrews-Phillips plane-wave scintillation index, valid from weak to strong turbulence."""
    r = rytov ** (6 / 5)
    return float(np.exp(0.49 * rytov / (1 + 1.11 * r) ** (7 / 6)
                        + 0.51 * rytov / (1 + 0.69 * r) ** (5 / 6)) - 1)


def fso_channel(distance_km, weather="clear", cn2=1e-15, daytime=False, altitude_km=0.0,
                wavelength_nm=1550.0, tx_aperture_m=0.1, rx_aperture_m=0.3, divergence_urad=50.0,
                pointing_jitter_urad=10.0, system_loss_db=3.0, attenuation_db_per_km=None,
                detector_eff=0.2, dark_count=1e-6, misalignment=0.02, fov_urad=100.0,
                filter_nm=0.5, gate_ns=1.0):
    """Tactical free-space link: ground-ground (altitude_km=0) or ground-drone (altitude_km>0).
    For satellite passes use qkd_suite.SatelliteChannel."""
    if weather not in WEATHER_DB_PER_KM:
        raise ValueError(f"weather must be one of {sorted(WEATHER_DB_PER_KM)}")
    _nonneg("distance_km", distance_km)
    _nonneg("altitude_km", altitude_km)
    slant = float(np.hypot(distance_km, altitude_km))
    L = slant * 1e3
    lam = wavelength_nm * 1e-9
    k = 2 * np.pi / lam
    # turbulence beam spread from the Fried parameter, added in quadrature with divergence and jitter
    r0 = (0.423 * k ** 2 * cn2 * L) ** (-3 / 5) if cn2 > 0 and L > 0 else np.inf
    theta = np.sqrt((divergence_urad * 1e-6) ** 2 + (pointing_jitter_urad * 1e-6) ** 2 + (lam / r0) ** 2)
    spot = tx_aperture_m + theta * L
    geo = min(1.0, (rx_aperture_m / spot) ** 2)
    geo_db = float(-10 * np.log10(geo)) + 0.0            # + 0.0 turns -0.0 into 0.0
    att = WEATHER_DB_PER_KM[weather] if attenuation_db_per_km is None else attenuation_db_per_km
    # weather layer assumed to fill the whole path (conservative for elevated links)
    atm_db = float(att * slant)
    ry = rytov_variance(slant, cn2, wavelength_nm)
    si = scintillation_index(ry) if ry > 0 else 0.0
    scint_db = float(10 / np.log(10) * np.log1p(si) / 2)          # log-normal median fade
    # solar / sky background photons per detection gate
    radiance = SKY_RADIANCE["day" if daytime else "night"]
    solid = np.pi * (fov_urad * 1e-6 / 2) ** 2
    power = radiance * solid * np.pi * (rx_aperture_m / 2) ** 2 * filter_nm * 1e-3
    background = float(min(power * gate_ns * 1e-9 / (_H * _C / lam) * detector_eff, 1.0))
    total = geo_db + atm_db + scint_db + system_loss_db
    return _make(total, detector_eff, min(dark_count + background, 1.0), misalignment,
                 f"fso {slant:g} km {weather} {'day' if daytime else 'night'}",
                 {"medium": "fso", "distance_km": slant, "geometric_loss_db": geo_db,
                  "weather_loss_db": atm_db, "scintillation_loss_db": scint_db, "system_loss_db": system_loss_db,
                  "rytov_variance": ry, "scintillation_index": si, "background_prob_per_gate": background})


def _decoy_rate(ch, mu, nu, stats, f_ec, p_signal, p_decoy, pulses, n_sigma, eps_sec, eps_cor):
    """stats = (Qmu, Emu, Qnu, Enu, Y0). pulses=None gives the asymptotic rate."""
    Qmu, Emu, Qnu, Enu, Y0 = stats
    Qmu_hi, Qnu_lo, EQnu_hi, Y0_hi, Y0_lo = Qmu, Qnu, Enu * Qnu, Y0, Y0
    if pulses:
        def dev(p, n):
            return n_sigma * np.sqrt(max(p, 1e-15) / max(n, 1.0))
        n_s, n_d, n_v = pulses * p_signal, pulses * p_decoy, pulses * (1 - p_signal - p_decoy)
        Qmu_hi = Qmu + dev(Qmu, n_s)
        Qnu_lo = max(Qnu - dev(Qnu, n_d), 0.0)
        EQnu_hi = Enu * Qnu + dev(Enu * Qnu, n_d)
        Y0_hi, Y0_lo = Y0 + dev(Y0, n_v), max(Y0 - dev(Y0, n_v), 0.0)
    # Y1 lower bound falls with Qmu and Y0 and rises with Qnu, so each takes its pessimistic side
    Y1 = (mu / (mu * nu - nu ** 2)) * (Qnu_lo * np.exp(nu) - Qmu_hi * np.exp(mu) * (nu / mu) ** 2
                                       - (1 - (nu / mu) ** 2) * Y0_hi)
    Y1 = max(float(Y1), 0.0)
    e1 = (EQnu_hi * np.exp(nu) - 0.5 * Y0_lo) / (Y1 * nu) if Y1 > 0 else 0.5
    e1 = float(min(max(e1, 0.0), 0.5))
    Q1 = Y1 * mu * np.exp(-mu)
    e1_ph, overhead = e1, 0.0
    if pulses:
        n1 = pulses * p_signal * 0.5 * Q1
        e1_ph = min(e1 + np.sqrt(np.log(1 / eps_sec) / (2 * max(n1, 1.0))), 0.5)
        overhead = (6 * np.log2(21 / eps_sec) + np.log2(2 / eps_cor)) / pulses
    r = p_signal * 0.5 * (Q1 * (1 - float(Q.h2(e1_ph))) - f_ec * Qmu * float(Q.h2(Emu))) - overhead
    return max(float(r), 0.0), {"Y1_lower": Y1, "e1_upper": float(e1_ph), "Q1": float(Q1)}


def _clean_stats(ch, mu, nu):
    Qmu, Emu = Q.gain_and_qber(mu, ch)
    Qnu, Enu = Q.gain_and_qber(nu, ch)
    return (Qmu, Emu, Qnu, Enu, ch.dark_count)


def link_budget(ch, rep_rate_hz=1e9, mu=None, nu=0.05, p_signal=0.8, p_decoy=0.1, f_ec=1.16,
                block_pulses=1e11, n_sigma=5.0, eps_sec=1e-10, eps_cor=1e-15):
    """Loss, sifted rate, QBER and asymptotic + finite-key SKR. mu=None optimises the finite-key rate."""
    if not (0 < p_signal and 0 < p_decoy and p_signal + p_decoy < 1):
        raise ValueError("p_signal and p_decoy must be positive and sum to less than 1")
    if rep_rate_hz <= 0 or block_pulses <= 0:
        raise ValueError("rep_rate_hz and block_pulses must be positive")

    def evaluate(m):
        st = _clean_stats(ch, m, nu)
        args = (ch, m, nu, st, f_ec, p_signal, p_decoy)
        fin = _decoy_rate(*args, block_pulses, n_sigma, eps_sec, eps_cor)
        asy = _decoy_rate(*args, None, n_sigma, eps_sec, eps_cor)
        return fin, asy, st

    if mu is None:
        grid = np.linspace(max(2 * nu, 0.1), 0.8, 36)
        scored = [(evaluate(m), m) for m in grid]
        _, mu = max(scored, key=lambda s: (s[0][0][0], s[0][1][0]))
    if not 0 < nu < mu:
        raise ValueError("intensities must satisfy 0 < nu < mu")
    (r_fin, fin), (r_asy, asy), st = evaluate(float(mu))
    Qmu, Emu = st[0], st[1]
    abort = bool(Emu > QBER_ABORT)
    ideal = max(0.5 * p_signal * Qmu * (1 - (f_ec + 1) * float(Q.h2(Emu))), 0.0)
    return {"channel": ch.name, "total_loss_db": float(ch.loss_db), "mu": float(mu), "nu": float(nu),
            "rep_rate_hz": float(rep_rate_hz), "gain": float(Qmu), "qber_percent": 100 * float(Emu),
            "sifted_key_rate_bps": float(rep_rate_hz * p_signal * 0.5 * Qmu),
            "skr_asymptotic_bps": 0.0 if abort else r_asy * rep_rate_hz,
            "skr_finite_bps": 0.0 if abort else r_fin * rep_rate_hz,
            "skr_single_photon_bound_bps": 0.0 if abort else ideal * rep_rate_hz,
            "Y1_lower": fin["Y1_lower"], "e1_upper": fin["e1_upper"], "Q1_over_Q": fin["Q1"] / Qmu if Qmu else 0.0,
            "block_pulses": float(block_pulses), "aborted": abort}


def evaluate_attack(ch, kind="none", fraction=1.0, mu=0.5, nu=0.05, qber_threshold=QBER_ABORT):
    """Expected observables with Eve on the link, and whether Alice and Bob would notice.

    fraction: share of pulses intercepted (intercept_resend) or share of the light tapped (beam_splitting)."""
    if kind not in ATTACKS:
        raise ValueError(f"attack must be one of {ATTACKS}")
    _prob("fraction", fraction)
    base = _clean_stats(ch, mu, nu)
    stats, eve_info, hidden = list(base), 0.0, True
    Y0, ed = ch.dark_count, ch.misalignment
    if kind == "intercept_resend":
        err = (1 - fraction) * ed + fraction * (0.25 + ed / 2)
        for qi, ei in ((0, 1), (2, 3)):
            stats[ei] = (0.5 * Y0 + err * (stats[qi] - Y0)) / stats[qi]
        eve_info = 0.5 * fraction
    elif kind == "pns":
        T, hidden = Q._pns_transmission(mu, ch)
        for m, qi, ei in ((mu, 0, 1), (nu, 2, 3)):
            p = Q.poisson_pmf(m)
            n = np.arange(len(p))
            y = np.where(n >= 2, 1 - (1 - Y0) * (1 - T * ch.detector_eff) ** np.maximum(n - 1, 0), Y0)
            g = float(np.dot(p, y))
            stats[qi], stats[ei] = g, (0.5 * Y0 + ed * (g - Y0)) / g if g > 0 else 0.5
        eve_info = 1.0
    elif kind == "beam_splitting":
        T = 10 ** (-ch.loss_db / 10)
        hidden = bool(fraction <= 1 - T)
        if not hidden:                                           # tap too large to hide inside line loss
            scale = (1 - fraction) / T
            weak = Q.Channel(loss_db=ch.loss_db - 10 * np.log10(max(scale, 1e-12)),
                             detector_eff=ch.detector_eff, dark_count=Y0, misalignment=ed)
            stats = list(_clean_stats(weak, mu, nu))
        eve_info = float(1 - np.exp(-mu * fraction))
    stats = tuple(float(s) for s in stats)
    _, bound = _decoy_rate(ch, mu, nu, stats, 1.16, 0.8, 0.1, None, 0, 1e-10, 1e-15)
    expected_y1 = Q.yield_n(1, ch)
    qber_alarm = bool(stats[1] > qber_threshold)
    decoy_alarm = bool(bound["Y1_lower"] < 0.5 * expected_y1
                       or abs(stats[0] - base[0]) > 0.2 * base[0] or abs(stats[2] - base[2]) > 0.2 * base[2])
    return {"attack": kind, "fraction": float(fraction), "qber_percent": 100 * stats[1],
            "clean_qber_percent": 100 * base[1], "gain_signal": stats[0], "gain_decoy": stats[2],
            "Y1_lower": bound["Y1_lower"], "Y1_expected": float(expected_y1),
            "qber_alarm": qber_alarm, "decoy_alarm": decoy_alarm, "key_aborted": qber_alarm or decoy_alarm,
            "eve_information_fraction": float(eve_info), "hidden_in_line_loss": bool(hidden)}


def qber_timeline(ch, kind="intercept_resend", fraction=1.0, blocks=20, attack_start=10, sample_bits=2000,
                  qber_threshold=QBER_ABORT, seed=0):
    """Block-by-block QBER as sampled by Alice and Bob; the link aborts at the first alarm."""
    if blocks < 1 or sample_bits < 1:
        raise ValueError("blocks and sample_bits must be >= 1")
    rng = np.random.default_rng(seed)
    clean, bad = evaluate_attack(ch, "none"), evaluate_attack(ch, kind, fraction)
    rows, aborted = [], False
    for i in range(blocks):
        active = i >= attack_start and kind != "none"
        cur = bad if active else clean
        q = float(rng.binomial(sample_bits, cur["qber_percent"] / 100) / sample_bits)
        aborted = aborted or q > qber_threshold or cur["decoy_alarm"]
        rows.append({"block": i, "eve_active": active, "qber_percent": 100 * q, "aborted": bool(aborted)})
    return rows


@lru_cache(maxsize=4096)
def cached_budget(loss_db, detector_eff, dark_count, misalignment, rep_rate_hz):
    ch = Q.Channel(loss_db=loss_db, detector_eff=detector_eff, dark_count=dark_count,
                   misalignment=misalignment, name=f"{loss_db:g} dB")
    return link_budget(ch, rep_rate_hz)
