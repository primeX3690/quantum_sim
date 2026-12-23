"""
quantum_repeater.py -- memory-based multi-hop quantum repeater architecture (fiber + satellite links).

Building blocks
    Links         FiberLink (0.2 dB/km), SatelliteLink (LEO/MEO/GEO free-space with turbulence + beam wander +
                  scintillation probability-of-transmittance model), and three entanglement-generation protocols:
                  heralded two-photon midpoint BSM (Barrett-Kok style), DLCZ single-click ensembles, and an
                  entangled-pair source on a satellite (dual downlink into two ground memories).
    Bell-diagonal algebra     states are 4-vectors (A, B, C, D) = (Phi+, Psi-, Psi+, Phi-); entanglement swapping is the
                  XOR-convolution of the Pauli labels; memory decoherence is the twirled depolarising factor
                  lambda(t) = (2 c(t) + e^{-t/T1}) / 3 of core_engine.quantum_memory.
    Distillation  BBPSSW and DEJMPS recurrence protocols. Ideal rounds use the closed forms; noisy rounds are computed EXACTLY
                  with a 4-qubit density-matrix simulation of the bilateral-CNOT circuit (depolarising gate noise + measurement
                  flips) and cached as a linear 4x16 map, so the closed forms are cross-checked by simulation.
    Swapping      nested (balanced binary) entanglement swapping with Bell-state-measurement success probability p_bsm,
                  visibility, classical-communication delays and the memory cut-off time tau_cutoff.
    Chain simulation   exact recursive Monte Carlo of the nested protocol (geometric attempt counts, regeneration after
                  cut-off expiry or failed BSM / purification) plus a fast analytic mean-field estimator for design scans.
    Key rate      BBM92 asymptotic secret fraction from the delivered Bell-diagonal state; PLOB bound comparison.
    Logical memory   optional QEC-protected memory (core_engine.quantum_memory.LogicalMemory -> algorithms/surface_code.py).

Scope (honest): independent memory resources per segment (no contention), twirled-depolarising memory decoherence, effective
link physics (no spectral/temporal mode shapes), asymptotic key rate (no finite-key analysis). Satellite and fiber numbers are
design-study values, not measurements of any deployed system.
"""
import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from core_engine.quantum_memory import (QuantumMemory, LogicalMemory, C_FIBER_KM_S, werner_param, fidelity_from_werner,
                                        get_platform)
from algorithms import qkd_suite as _qkd

EARTH_R_KM = 6371.0
C_LIGHT_KM_S = 299792.458
EPS = 1e-300


# ================================================================================================== Bell algebra
BELL_ORDER = ("Phi+", "Psi-", "Psi+", "Phi-")          # (A, B, C, D)
_PAULI_IDX = np.array([0, 3, 2, 1])                    # Phi+ -> I, Psi- -> XZ, Psi+ -> X, Phi- -> Z  (as 2-bit labels)


def werner_state(F):
    """Bell-diagonal vector of a Werner state with fidelity F to Phi+."""
    F = float(F)
    return np.array([F, (1 - F) / 3, (1 - F) / 3, (1 - F) / 3])


def normalise(b):
    b = np.clip(np.asarray(b, float), 0, None)
    s = b.sum()
    return b / s if s > 0 else np.full(4, 0.25)


def twirl_werner(b):
    return werner_state(b[0])


def depolarise(b, lam):
    """Bell-diagonal state after a depolarising-equivalent factor lam in [0, 1] (lam = 1: untouched)."""
    lam = min(max(float(lam), 0.0), 1.0)
    return lam * np.asarray(b, float) + (1 - lam) * 0.25


def swap_bell(b1, b2, visibility=1.0):
    """Ideal-BSM entanglement swapping of Bell-diagonal pairs (Pauli-label convolution), optional BSM depolarisation."""
    p1 = np.zeros(4); p2 = np.zeros(4)
    p1[_PAULI_IDX] = b1
    p2[_PAULI_IDX] = b2
    out = np.zeros(4)
    for i, j in itertools.product(range(4), range(4)):
        out[i ^ j] += p1[i] * p2[j]
    res = out[_PAULI_IDX]
    return depolarise(res, visibility)


def swap_werner_fidelity(F1, F2):
    """Closed form: F = F1 F2 + (1-F1)(1-F2)/3."""
    return F1 * F2 + (1 - F1) * (1 - F2) / 3.0


def bbpssw_closed_form(F):
    """BBPSSW on two Werner pairs: returns (F', p_success)."""
    n = F * F + 2 * F * (1 - F) / 3.0 + 5 * ((1 - F) / 3.0) ** 2
    return (F * F + ((1 - F) / 3.0) ** 2) / n, n


def dejmps_closed_form(b1, b2):
    """DEJMPS on two Bell-diagonal pairs (A, B, C, D) (Deutsch et al. 1996): returns (b', p_success)."""
    A1, B1, C1, D1 = b1
    A2, B2, C2, D2 = b2
    N = (A1 + B1) * (A2 + B2) + (C1 + D1) * (C2 + D2)
    out = np.array([A1 * A2 + B1 * B2, C1 * D2 + D1 * C2, C1 * C2 + D1 * D2, A1 * B2 + B1 * A2]) / N
    return out, N


def qber_from_bell(b):
    """(e_z, e_x) of Bell-diagonal state: Z correlations flipped by Psi+/Psi-, X correlations by Psi-/Phi-."""
    return float(b[1] + b[2]), float(b[1] + b[3])


def binary_entropy(x):
    return float(_qkd.h2(x))


def bbm92_key_fraction(b, f_ec=1.16):
    """Asymptotic secret fraction per sifted pair: 1 - f h(e_z) - h(e_x)  (Shor-Preskill / BBM92)."""
    ez, ex = qber_from_bell(b)
    return max(0.0, 1.0 - f_ec * binary_entropy(ez) - binary_entropy(ex))


# ================================================================================================== purification (exact DM)
_BELL_VECS = None
_PURIF_CACHE = {}


def _bell_vectors():
    global _BELL_VECS
    if _BELL_VECS is None:
        s = 1 / np.sqrt(2)
        _BELL_VECS = [np.array([s, 0, 0, s], complex),      # Phi+
                      np.array([0, s, -s, 0], complex),     # Psi-
                      np.array([0, s, s, 0], complex),      # Psi+
                      np.array([s, 0, 0, -s], complex)]     # Phi-
    return _BELL_VECS


def _embed(n, U, qubits):
    """Full 2^n x 2^n matrix of a gate U acting on `qubits` (qubit 0 = most significant)."""
    k = len(qubits)
    dim = 1 << n
    M = np.zeros((dim, dim), complex)
    for col in range(dim):
        bits = [(col >> (n - 1 - q)) & 1 for q in range(n)]
        sub_in = 0
        for q in qubits:
            sub_in = (sub_in << 1) | bits[q]
        for sub_out in range(1 << k):
            amp = U[sub_out, sub_in]
            if amp == 0:
                continue
            nb = list(bits)
            for idx, q in enumerate(qubits):
                nb[q] = (sub_out >> (k - 1 - idx)) & 1
            row = 0
            for q in range(n):
                row = (row << 1) | nb[q]
            M[row, col] += amp
    return M


_P = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], complex),
      "Y": np.array([[0, -1j], [1j, 0]], complex), "Z": np.diag([1, -1]).astype(complex)}
_CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)


def _rx(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], complex)


def _depol2(rho, n, qa, qb, p):
    """Two-qubit depolarising channel of strength p (p/15 on each non-identity two-qubit Pauli)."""
    if p <= 0:
        return rho
    out = (1 - p) * rho
    for a, b in itertools.product("IXYZ", repeat=2):
        if a == "I" and b == "I":
            continue
        P = _embed(n, np.kron(_P[a], _P[b]), [qa, qb])
        out = out + (p / 15.0) * (P @ rho @ P.conj().T)
    return out


def _depol1(rho, n, q, p):
    if p <= 0:
        return rho
    out = (1 - p) * rho
    for a in "XYZ":
        P = _embed(n, _P[a], [q])
        out = out + (p / 3.0) * (P @ rho @ P.conj().T)
    return out


def purification_map(protocol="dejmps", p_gate=0.0, p_meas=0.0, p_1q=None, rotation_sign=+1):
    """Linear map M (4 x 16): unnormalised success-branch Bell-diagonal output for inputs b1 (x) b2.
    Built by simulating the bilateral CNOT purification circuit on 4 qubits with depolarising CNOT noise p_gate,
    single-qubit gate noise p_1q (default p_gate/10) and measurement flip probability p_meas.
    Qubits: 0,1 = kept pair (Alice, Bob); 2,3 = sacrificed pair. DEJMPS adds Rx(+-pi/2) rotations; BBPSSW does not."""
    if protocol not in ("dejmps", "bbpssw"):
        raise ValueError("protocol must be 'dejmps' or 'bbpssw'")
    p_1q = p_gate / 10.0 if p_1q is None else p_1q
    key = (protocol, round(p_gate, 12), round(p_meas, 12), round(p_1q, 12), rotation_sign)
    if key in _PURIF_CACHE:
        return _PURIF_CACHE[key]
    n = 4
    bells = _bell_vectors()
    rot = []
    if protocol == "dejmps":
        rot = [(_rx(rotation_sign * np.pi / 2), 0), (_rx(-rotation_sign * np.pi / 2), 1),
               (_rx(rotation_sign * np.pi / 2), 2), (_rx(-rotation_sign * np.pi / 2), 3)]
    rot_m = [(_embed(n, U, [q]), q) for U, q in rot]
    cn = [_embed(n, _CNOT, [0, 2]), _embed(n, _CNOT, [1, 3])]
    wt = {True: (1 - p_meas) ** 2 + p_meas ** 2, False: 2 * p_meas * (1 - p_meas)}     # P(outcomes look equal | true equal / unequal)
    M = np.zeros((4, 16))
    out_proj = [np.outer(b, b.conj()) for b in bells]
    for i in range(4):
        for j in range(4):
            psi = np.kron(bells[i], bells[j])
            rho = np.outer(psi, psi.conj())
            for U, q in rot_m:
                rho = U @ rho @ U.conj().T
                rho = _depol1(rho, n, q, p_1q)
            for k, (C, (qa, qb)) in enumerate(zip(cn, ((0, 2), (1, 3)))):
                rho = C @ rho @ C.conj().T
                rho = _depol2(rho, n, qa, qb, p_gate)
            acc = np.zeros((4, 4), complex)
            r = rho.reshape(4, 4, 4, 4)                       # (q0q1) (q2q3) (q0q1)' (q2q3)'
            for a in range(2):
                for b in range(2):
                    s = a * 2 + b
                    w = wt[a == b]
                    acc += w * r[:, s, :, s]
            for k, P in enumerate(out_proj):
                M[k, i * 4 + j] = float(np.real(np.trace(P @ acc)))
    _PURIF_CACHE[key] = M
    return M


def purify(b1, b2, protocol="dejmps", p_gate=0.0, p_meas=0.0, p_1q=None):
    """One purification round on two Bell-diagonal pairs. Returns (b_out, p_success).
    BBPSSW twirls inputs and output to Werner form (as the original protocol does)."""
    b1 = normalise(b1); b2 = normalise(b2)
    if protocol == "bbpssw":
        b1, b2 = twirl_werner(b1), twirl_werner(b2)
    M = purification_map(protocol, p_gate, p_meas, p_1q)
    o = M @ np.kron(b1, b2)
    p = float(o.sum())
    if p <= 0:
        return np.full(4, 0.25), 0.0
    out = o / p
    if protocol == "bbpssw":
        out = twirl_werner(out)
    return out, p


def distill(F_in, protocol="dejmps", rounds=None, target=0.98, p_gate=0.0, p_meas=0.0, max_rounds=40, start_state=None):
    """Recurrence distillation of identical pairs. Stops at `target` fidelity (or after `rounds`).
    Returns fidelity trajectory, per-round success probabilities and the expected number of raw pairs consumed
    per distilled pair (N_{k+1} = 2 N_k / p_k)."""
    b = np.asarray(start_state, float) if start_state is not None else werner_state(F_in)
    traj, probs, cost = [float(b[0])], [], [1.0]
    n_rounds = rounds if rounds is not None else max_rounds
    for _ in range(n_rounds):
        nb, p = purify(b, b, protocol, p_gate, p_meas)
        if p <= 0:
            break
        if rounds is None and nb[0] <= b[0] + 1e-12:
            break                                           # fixed point: gate noise caps the achievable fidelity
        b = nb
        traj.append(float(b[0])); probs.append(p); cost.append(cost[-1] * 2.0 / p)
        if rounds is None and b[0] >= target:
            break
    return {"protocol": protocol, "F_in": float(F_in), "F_out": float(b[0]), "rounds": len(probs), "fidelity_trajectory": traj,
            "success_probabilities": probs, "raw_pairs_per_output": cost[-1], "target": target,
            "target_reached": bool(b[0] >= target), "p_gate": p_gate, "p_meas": p_meas, "state": [float(x) for x in b]}


# ================================================================================================== channels
@dataclass
class FiberLink:
    length_km: float
    alpha_db_per_km: float = 0.2
    connector_db: float = 0.0
    refractive_index: float = 1.468

    def loss_db(self):
        return self.alpha_db_per_km * self.length_km + self.connector_db

    def transmittance(self):
        return 10 ** (-self.loss_db() / 10)

    def delay_s(self):
        return self.length_km * self.refractive_index / C_LIGHT_KM_S


# Hufnagel-Valley 5/7 turbulence profile -------------------------------------------------------------------------------
def _cn2_hv(h_m, wind_rms=21.0, a0=1.7e-14):
    return (0.00594 * (wind_rms / 27.0) ** 2 * (1e-5 * h_m) ** 10 * np.exp(-h_m / 1000.0)
            + 2.7e-16 * np.exp(-h_m / 1500.0) + a0 * np.exp(-h_m / 100.0))


def _trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


@dataclass
class SatelliteLink:
    """Free-space optical link satellite <-> ground station (single arm of a dual-downlink or an up/down link)."""
    altitude_km: float = 500.0
    zenith_deg: float = 30.0
    wavelength_nm: float = 810.0
    tx_aperture_m: float = 0.3
    rx_aperture_m: float = 1.0
    pointing_jitter_urad: float = 1.0
    direction: str = "downlink"
    atm_zenith_transmission: float = 0.8
    system_loss_db: float = 3.0
    ground_cn2: float = 1.7e-14
    wind_rms: float = 21.0
    daytime: bool = False
    pass_duration_s: float = 300.0
    passes_per_day: float = 3.0

    def __post_init__(self):
        if self.direction not in ("downlink", "uplink"):
            raise ValueError("direction must be 'downlink' or 'uplink'")
        if not 0 <= self.zenith_deg < 85:
            raise ValueError("zenith_deg must be in [0, 85)")
        if self.altitude_km <= 0:
            raise ValueError("altitude_km must be > 0")

    # geometry ---------------------------------------------------------------------------------------------------------
    def slant_range_km(self):
        z = np.deg2rad(self.zenith_deg)
        return float(-EARTH_R_KM * np.cos(z) + np.sqrt((EARTH_R_KM * np.cos(z)) ** 2 + 2 * EARTH_R_KM * self.altitude_km + self.altitude_km ** 2))

    def delay_s(self):
        return self.slant_range_km() / C_LIGHT_KM_S

    def duty_cycle(self):
        return min(1.0, self.pass_duration_s * self.passes_per_day / 86400.0)

    # turbulence integrals -------------------------------------------------------------------------------------------------
    def _integrals(self):
        H = min(self.altitude_km, 40.0) * 1e3
        h = np.linspace(0.0, H, 4000)
        cn2 = _cn2_hv(h, self.wind_rms, self.ground_cn2)
        frac = h / (self.altitude_km * 1e3)
        mu0 = _trapz(cn2, h)
        mu_up = _trapz(cn2 * np.clip(1 - frac, 0, 1) ** (5 / 3), h)
        mu2_up = _trapz(cn2 * np.clip(1 - frac, 0, 1) ** 2, h)
        mu56 = _trapz(cn2 * np.maximum(h, 1.0) ** (5 / 6), h)
        mu2_down = _trapz(cn2 * h ** 2, h)
        return mu0, mu_up, mu2_up, mu56, mu2_down

    def budget(self):
        """Mean-transmittance budget + turbulence parameters (all SI inside)."""
        z = np.deg2rad(self.zenith_deg)
        L = self.slant_range_km() * 1e3
        lam = self.wavelength_nm * 1e-9
        k = 2 * np.pi / lam
        sec = 1.0 / np.cos(z)
        mu0, mu_up, mu2_up, mu56, mu2_down = self._integrals()
        w0 = self.tx_aperture_m / 2.0                                    # launched 1/e^2 beam radius
        theta_diff = lam / (np.pi * w0)                                    # Gaussian divergence half-angle
        w_geo = np.sqrt(w0 ** 2 + (theta_diff * L) ** 2)                   # diffraction-limited spot radius at receiver
        if self.direction == "uplink":
            r0 = (0.423 * k ** 2 * sec * mu_up) ** (-3.0 / 5.0)
            w_turb2 = (2.0 * lam * L / (np.pi * r0)) ** 2 * 0.5            # long-term broadening (r0-limited coherent patch)
            wander2 = 2.42 * sec ** 3 * L ** 2 * mu2_up * w0 ** (-1.0 / 3.0)
        else:
            r0 = (0.423 * k ** 2 * sec * mu0) ** (-3.0 / 5.0)
            w_turb2 = 0.0                                                  # beam already >> r0 when it enters the atmosphere
            wander2 = 2.42 * sec ** 3 * mu2_down * w_geo ** (-1.0 / 3.0)
        sigma_p = self.pointing_jitter_urad * 1e-6 * L
        w_lt = np.sqrt(w_geo ** 2 + w_turb2)
        sigma_axis = np.sqrt(wander2 / 2.0 + sigma_p ** 2)
        a = self.rx_aperture_m / 2.0
        atm = self.atm_zenith_transmission ** sec
        sys_t = 10 ** (-self.system_loss_db / 10)
        # scintillation (weak-fluctuation Rytov, plane wave) with aperture averaging
        rytov2 = 1.23 * k ** (7.0 / 6.0) * sec ** (11.0 / 6.0) * mu56
        aper = (1 + 1.062 * k * self.rx_aperture_m ** 2 / (4.0 * 20e3 * sec)) ** (-7.0 / 6.0)
        sigma_i2 = max(min(np.exp(0.49 * rytov2 * aper ** 0.5) - 1.0, 5.0), 0.0) if rytov2 > 0 else 0.0
        t0 = 1 - np.exp(-2 * a ** 2 / w_lt ** 2)
        return {"slant_range_km": L / 1e3, "wavelength_nm": self.wavelength_nm, "fried_r0_m": float(r0),
                "beam_radius_at_rx_m": float(w_lt), "beam_wander_sigma_axis_m": float(np.sqrt(wander2 / 2.0)),
                "pointing_sigma_axis_m": float(sigma_p), "total_sigma_axis_m": float(sigma_axis),
                "rytov_variance": float(rytov2), "scintillation_index": float(sigma_i2), "aperture_capture_T0": float(t0),
                "atmosphere_T": float(atm), "system_T": float(sys_t), "_w": w_lt, "_a": a, "_sigma": sigma_axis,
                "_sigma_i2": sigma_i2, "_T_fixed": atm * sys_t}

    @staticmethod
    def _vasylyev(a, w):
        """Beam-wander transmittance law T(r) = T0 exp(-(r/R)^lambda) (Vasylyev, Semenov, Vogel, PRL 108, 220501)."""
        from scipy.special import ive, i1e
        x = 4 * a ** 2 / w ** 2
        T0 = 1 - np.exp(-2 * a ** 2 / w ** 2)
        denom = 1 - ive(0, x)
        lnterm = np.log(2 * T0 / max(denom, 1e-300))
        lam = 8 * (a ** 2 / w ** 2) * i1e(x) / max(denom, 1e-300) / max(lnterm, 1e-12)
        R = a * max(lnterm, 1e-12) ** (-1.0 / lam)
        return T0, lam, R

    def transmittance_samples(self, n=20000, seed=0):
        """Probability distribution of the transmittance (PDT): beam wander x log-normal scintillation."""
        rng = np.random.default_rng(seed)
        b = self.budget()
        T0, lam, R = self._vasylyev(b["_a"], b["_w"])
        r = rng.rayleigh(scale=max(b["_sigma"], 1e-12), size=n)
        T = T0 * np.exp(-(r / R) ** lam)
        s2 = np.log1p(b["_sigma_i2"])
        scint = np.exp(rng.normal(-s2 / 2.0, np.sqrt(s2), size=n)) if s2 > 0 else 1.0
        return np.clip(T * scint, 0.0, 1.0) * b["_T_fixed"]

    def transmittance(self, n=20000, seed=0):
        return float(np.mean(self.transmittance_samples(n, seed)))

    def loss_db(self, n=20000, seed=0):
        return float(-10 * np.log10(max(self.transmittance(n, seed), 1e-300)))

    def pdt_summary(self, n=20000, seed=0):
        s = self.transmittance_samples(n, seed)
        b = self.budget()
        return {"mean": float(s.mean()), "std": float(s.std()), "p05": float(np.percentile(s, 5)), "p50": float(np.median(s)),
                "p95": float(np.percentile(s, 95)), "mean_loss_db": float(-10 * np.log10(max(s.mean(), 1e-300))),
                "diffraction_only_loss_db": float(_qkd.satellite_loss_db(self.altitude_km, self.zenith_deg, self.wavelength_nm,
                                                                         self.tx_aperture_m, self.rx_aperture_m,
                                                                         pointing_jitter_urad=self.pointing_jitter_urad,
                                                                         zenith_atm_transmission=self.atm_zenith_transmission,
                                                                         system_loss_db=self.system_loss_db)[0]),
                **{k: v for k, v in b.items() if not k.startswith("_")}}

    def background_prob(self, window_s=1e-9, fov_urad=50.0):
        """Noise-click probability per detection window (sky radiance x aperture x FOV; order-of-magnitude)."""
        rate = (2e4 if self.daytime else 50.0) * (self.rx_aperture_m / 1.0) ** 2 * (fov_urad / 50.0) ** 2
        return float(-math.expm1(-rate * window_s))


# ================================================================================================== link generation protocols
@dataclass
class LinkSpec:
    """Elementary entanglement-generation link as seen by the repeater chain."""
    kind: str
    length_km: float
    p_attempt: float            # success probability of ONE attempt (one mode)
    n_modes: int                # attempts per round (multiplexing)
    t_round_s: float            # duration of one round (emission of all modes + heralding round trip)
    F0: float                   # fidelity of the heralded pair (Werner-equivalent) at creation
    eta_channel: float          # end-to-end channel transmittance (for PLOB comparison)
    duty_cycle: float = 1.0
    details: dict = field(default_factory=dict)

    @property
    def p_round(self):
        if self.p_attempt >= 1:
            return 1.0
        return float(-math.expm1(self.n_modes * math.log1p(-max(self.p_attempt, 0.0))))

    def mean_time_s(self):
        pr = self.p_round
        return self.t_round_s / pr if pr > 0 else float("inf")

    def summary(self):
        return {"kind": self.kind, "length_km": self.length_km, "p_attempt": self.p_attempt, "n_modes": self.n_modes,
                "p_round": self.p_round, "t_round_s": self.t_round_s, "F0": self.F0, "eta_channel": self.eta_channel,
                "mean_generation_time_s": self.mean_time_s(), "duty_cycle": self.duty_cycle, **self.details}


def heralded_fiber_link(length_km, memory: QuantumMemory, alpha_db_per_km=0.2, eta_det=0.9, hom_visibility=0.98,
                        emitter_fidelity=None, p_dark_window=1e-6, bsm=None, classical_speed_km_s=C_FIBER_KM_S):
    """Memory-assisted two-photon heralded entanglement (Barrett-Kok / double-click) with the BSM at the midpoint.

    Per attempt: p = 1/2 * (eta_w eta_det T(L/2))^2   [linear-optics BSM, max 50 %]  or  1 * (...)^2 with a deterministic BSM.
    Fidelity (Werner-equivalent): w = V_HOM * w_emit^2 corrected for dark-count false heralds (first order)."""
    fib = FiberLink(length_km, alpha_db_per_km)
    T_arm = 10 ** (-alpha_db_per_km * length_km / 2 / 10)
    ea = memory.p.eta_write * eta_det * T_arm
    emitter_fidelity = memory.p.emitter_fidelity if emitter_fidelity is None else emitter_fidelity
    bsm = bsm or "linear_optics"
    p_true = (0.5 if bsm == "linear_optics" else 1.0) * ea * ea
    pd = 2.0 * p_dark_window                                          # two detectors
    p_false = pd * (ea + ea) + pd * pd
    w_emit = werner_param(emitter_fidelity)
    w = hom_visibility * w_emit ** 2
    F_true = fidelity_from_werner(max(w, 0.0))
    F0 = (p_true * F_true + p_false * 0.25) / (p_true + p_false) if p_true + p_false > 0 else 0.25
    n = memory.n_modes
    # round trip classical heralding: photon travels L/2 to the midpoint, result returns L/2  ->  L / c
    t_round = n * memory.p.attempt_time_s + length_km / classical_speed_km_s
    return LinkSpec("heralded_fiber", length_km, p_true + p_false, n, t_round, F0, fib.transmittance(),
                    details={"protocol": "double-click midpoint BSM", "eta_arm": ea, "p_false_herald": p_false,
                             "alpha_db_per_km": alpha_db_per_km, "loss_db": fib.loss_db()})


def dlcz_fiber_link(length_km, memory: QuantumMemory, chi=0.02, alpha_db_per_km=0.2, eta_det=0.9, p_dark_window=1e-6,
                    phase_noise_rad=0.1, classical_speed_km_s=C_FIBER_KM_S):
    """DLCZ-type single-click ensemble link (Sangouard et al., RMP 83, 33 (2011), analytic first-order model).

    Each ensemble emits a Stokes photon with probability chi (collective excitation stored). A click at the midpoint heralds
    one shared excitation: p ~ 2 chi eta_s (single-photon detection), dominant error is the two-excitation component
    chi (1 - eta_s) and dark clicks; fiber phase noise sigma_phi reduces the visibility by exp(-sigma^2/2)."""
    fib = FiberLink(length_km, alpha_db_per_km)
    T_arm = 10 ** (-alpha_db_per_km * length_km / 2 / 10)
    eta_s = memory.p.eta_write * eta_det * T_arm
    p_sig = 2.0 * chi * eta_s * (1 - chi)
    p_dark = 2.0 * p_dark_window
    err = chi * (1.0 - eta_s) + (p_dark / (p_sig + p_dark) if p_sig + p_dark > 0 else 0.0)
    vis = math.exp(-phase_noise_rad ** 2 / 2.0)
    w = vis * max(1.0 - 4.0 / 3.0 * err, 0.0)
    F0 = fidelity_from_werner(w)
    n = memory.n_modes
    t_round = n * memory.p.attempt_time_s + length_km / classical_speed_km_s
    return LinkSpec("dlcz", length_km, p_sig + p_dark, n, t_round, F0, fib.transmittance(),
                    details={"protocol": "DLCZ single-click", "chi": chi, "eta_s": eta_s, "two_excitation_error": chi * (1 - eta_s)})


def satellite_pair_link(sat_a: SatelliteLink, sat_b: SatelliteLink, ground_distance_km, memory: QuantumMemory, source_rate_hz=1e8,
                        source_visibility=0.97, eta_det=0.85, coincidence_window_s=1e-9, n_samples=4000, seed=0,
                        classical_speed_km_s=C_LIGHT_KM_S):
    """Entangled-pair source on a satellite, dual downlink into two ground memories.

    Pair success per emitted pair: eta_w^2 T_A T_B (mean transmittance product; fading is averaged per pair, which is
    exact for independent pairs). Accidental coincidences from background + uncorrelated singles lower the visibility.
    The mean rate counts only the pass duty cycle (reported separately)."""
    sa = sat_a.transmittance_samples(n_samples, seed)
    sb = sat_b.transmittance_samples(n_samples, seed + 1)
    TA, TB = float(sa.mean()), float(sb.mean())
    pair = float(np.mean(sa * sb))
    ew = memory.p.eta_write * eta_det
    p_pair = ew * ew * pair
    sing_a = source_rate_hz * ew * TA + (2e4 if sat_a.daytime else 50.0)
    sing_b = source_rate_hz * ew * TB + (2e4 if sat_b.daytime else 50.0)
    r_true = source_rate_hz * p_pair
    r_acc = sing_a * sing_b * coincidence_window_s
    snr = r_true / (r_true + r_acc) if r_true + r_acc > 0 else 0.0
    w = source_visibility * snr
    F0 = fidelity_from_werner(w)
    delay = max(sat_a.delay_s(), sat_b.delay_s())
    t_round = 1.0 / source_rate_hz * max(memory.n_modes, 1) + delay        # each round: n_modes pairs, herald after the slant range
    duty = min(sat_a.duty_cycle(), sat_b.duty_cycle())
    return LinkSpec("satellite_pair_source", ground_distance_km, p_pair, memory.n_modes, t_round, F0, TA * TB, duty_cycle=duty,
                    details={"protocol": "entangled-pair source on satellite, dual downlink",
                             "T_A_mean": TA, "T_B_mean": TB, "loss_A_db": float(-10 * np.log10(max(TA, 1e-300))),
                             "loss_B_db": float(-10 * np.log10(max(TB, 1e-300))), "snr_true_over_total": snr,
                             "slant_A_km": sat_a.slant_range_km(), "slant_B_km": sat_b.slant_range_km(),
                             "source_rate_hz": source_rate_hz, "pass_duty_cycle": duty,
                             "classical_speed_km_s": classical_speed_km_s})


# ================================================================================================== BSM / policies
@dataclass
class BSMSpec:
    p_success: float = 0.5
    visibility: float = 0.98
    duration_s: float = 1e-6
    kind: str = "linear_optics"

    @staticmethod
    def from_memory(mem: QuantumMemory, eta_det=0.9, hom_visibility=0.98, p_meas=0.0):
        p = mem.p
        if p.gate_bsm_possible:
            v = max(0.0, (1 - 16.0 / 15.0 * p.p_gate_error) * (1 - 2 * p_meas) ** 2)
            return BSMSpec(1.0, v, 1e-5, "gate_based")
        return BSMSpec(0.5 * (p.eta_read * eta_det) ** 2, hom_visibility, 1e-6, "linear_optics")


@dataclass
class PurificationPolicy:
    rounds: int = 0                    # purification rounds applied to every elementary link before swapping
    swap_rounds: int = 0               # purification rounds applied after every swapping level (nested purification)
    protocol: str = "dejmps"
    p_gate: float = 0.0
    p_meas: float = 0.0
    duration_s: float = 1e-5


# ================================================================================================== chain
@dataclass
class _Pair:
    b: np.ndarray
    t_ref: float            # time at which b is valid
    t_avail: float          # time all end nodes KNOW about the pair
    born_a: float           # when end qubit A started storing (for cut-off)
    born_b: float
    mem_a: QuantumMemory
    mem_b: QuantumMemory
    attempts: float = 0.0


class RepeaterChain:
    """Linear (or nested balanced-tree) repeater chain over a list of elementary links."""

    def __init__(self, links, memory="nv_diamond", bsm=None, purification=None, tau_cutoff_s=None, logical=None,
                 classical_speed_km_s=C_FIBER_KM_S, attempt_dephasing_aware=True, node_memories=None):
        if not links:
            raise ValueError("need at least one elementary link")
        self.links = list(links)
        base = memory if isinstance(memory, QuantumMemory) else QuantumMemory(memory)
        self.logical = logical
        if logical is not None:
            lm = logical if isinstance(logical, LogicalMemory) else LogicalMemory(base.p, **logical)
            base = lm.as_memory()
            self.logical_summary = lm.summary()
        else:
            self.logical_summary = None
        self.memory = base
        n_nodes = len(self.links) + 1
        self.node_mem = list(node_memories) if node_memories else [base] * n_nodes
        if len(self.node_mem) != n_nodes:
            raise ValueError("node_memories must have len(links)+1 entries")
        if attempt_dephasing_aware and logical is None:
            self.node_mem = [m.with_attempt_dephasing(1.0 / max(self.links[min(i, len(self.links) - 1)].t_round_s, 1e-12))
                             for i, m in enumerate(self.node_mem)]
        self.bsm = bsm or BSMSpec.from_memory(self.memory)
        self.pur = purification or PurificationPolicy()
        self.tau_cutoff = tau_cutoff_s
        self.c_class = classical_speed_km_s
        self.max_ops = 400000
        self.total_km = float(sum(l.length_km for l in self.links))
        self.positions = np.concatenate([[0.0], np.cumsum([l.length_km for l in self.links])])

    # --- helpers ---------------------------------------------------------------------------------------------------
    @property
    def n_segments(self):
        return len(self.links)

    def nesting_levels(self):
        return int(math.ceil(math.log2(self.n_segments))) if self.n_segments > 1 else 0

    def _decay_to(self, pair: _Pair, t):
        dt = max(t - pair.t_ref, 0.0)
        if dt > 0:
            lam = float(pair.mem_a.werner_decay(dt)) * float(pair.mem_b.werner_decay(dt))
            pair.b = depolarise(pair.b, lam)
            pair.t_ref = t
        return pair

    def _expiry(self, pair: _Pair):
        return float("inf") if self.tau_cutoff is None else min(pair.born_a, pair.born_b) + self.tau_cutoff

    def _comm(self, lo, hi):
        return (self.positions[hi] - self.positions[lo]) / self.c_class

    # --- recursive generation ---------------------------------------------------------------------------------------
    def _raw_link(self, i, t0, rng, st):
        link = self.links[i]
        pr = link.p_round
        if pr <= 1e-18:
            raise RuntimeError(f"link {i} ({link.kind}, {link.length_km:.0f} km) has per-round success {pr:.3g}: unusable")
        k = int(rng.geometric(min(pr, 1.0)))
        st["attempts"] += k * link.n_modes
        t = t0 + k * link.t_round_s
        return _Pair(werner_state(link.F0), t, t, t, t, self.node_mem[i], self.node_mem[i + 1])

    def _span_pair(self, lo, hi, t0, rng, st, depth=None):
        """Pair spanning nodes lo..hi: elementary links get `pur.rounds` purification rounds, longer spans get
        `pur.swap_rounds` rounds after their swap (nested purification). Each round consumes two independent copies."""
        if depth is None:
            depth = self.pur.rounds if hi - lo == 1 else self.pur.swap_rounds
        if depth > 0:
            return self._combine(lambda t: self._span_pair(lo, hi, t, rng, st, depth - 1),
                                 lambda t: self._span_pair(lo, hi, t, rng, st, depth - 1),
                                 t0, rng, st, op="purify", span=(lo, hi))
        if hi - lo == 1:
            return self._raw_link(lo, t0, rng, st)
        mid = lo + (hi - lo) // 2
        return self._combine(lambda t: self._span_pair(lo, mid, t, rng, st),
                             lambda t: self._span_pair(mid, hi, t, rng, st),
                             t0, rng, st, op="swap", span=(lo, hi))

    def _combine(self, gen_l, gen_r, t0, rng, st, op, span):
        L = gen_l(t0)
        R = gen_r(t0)
        guard = 0
        while True:
            guard += 1
            st["ops"] += 1
            if guard > 100000 or st["ops"] > self.max_ops:
                raise RuntimeError("repeater simulation exceeded its operation budget (parameters make success practically impossible)")
            t_meet = max(L.t_avail, R.t_avail)
            eL, eR = self._expiry(L), self._expiry(R)
            if eL < t_meet or eR < t_meet:                    # cut-off: a stored qubit expired before the partner was ready
                st["cutoffs"] += 1
                if eL < t_meet:
                    L = gen_l(eL)
                if eR < t_meet:
                    R = gen_r(eR)
                continue
            self._decay_to(L, t_meet); self._decay_to(R, t_meet)
            # storage-time statistics (utilisation of the coherence budget)
            for pair in (L, R):
                st["storage"].append(max(t_meet - min(pair.born_a, pair.born_b), 0.0))
            if op == "swap":
                st["swap_attempts"] += 1
                ok = rng.random() < self.bsm.p_success
                dur = self.bsm.duration_s
                new_b = swap_bell(L.b, R.b, self.bsm.visibility)
                d = self._comm(*span)
                born_a, born_b, ma, mb = L.born_a, R.born_b, L.mem_a, R.mem_b
            else:
                st["purif_attempts"] += 1
                new_b, p = purify(L.b, R.b, self.pur.protocol, self.pur.p_gate, self.pur.p_meas)
                ok = rng.random() < p
                dur = self.pur.duration_s
                d = self._comm(*span)
                born_a, born_b, ma, mb = L.born_a, L.born_b, L.mem_a, L.mem_b
            t_done = t_meet + dur
            if ok:
                st["ok_ops"] += 1
                return _Pair(new_b, t_done, t_done + d, born_a, born_b, ma, mb)
            st["failed_ops"] += 1
            L = gen_l(t_done + d)
            R = gen_r(t_done + d)

    def simulate_once(self, rng):
        st = {"ops": 0, "attempts": 0.0, "cutoffs": 0, "swap_attempts": 0, "purif_attempts": 0, "ok_ops": 0, "failed_ops": 0, "storage": []}
        pair = self._span_pair(0, self.n_segments, 0.0, rng, st)
        self._decay_to(pair, pair.t_avail)
        return pair, st

    def simulate(self, n_trials=2000, seed=0, key_f_ec=1.16):
        rng = np.random.default_rng(seed)
        times, bs, attempts, storage_max, storage_mean, cut = [], [], [], [], [], 0
        for _ in range(n_trials):
            pair, st = self.simulate_once(rng)
            times.append(pair.t_avail); bs.append(pair.b); attempts.append(st["attempts"]); cut += st["cutoffs"]
            storage_max.append(max(st["storage"]) if st["storage"] else 0.0)
            storage_mean.append(float(np.mean(st["storage"])) if st["storage"] else 0.0)
        times = np.array(times); bs = np.array(bs)
        b_mean = bs.mean(axis=0)
        F_mean = float(b_mean[0])
        mean_t = float(times.mean())
        duty = min(l.duty_cycle for l in self.links)
        r = bbm92_key_fraction(b_mean, key_f_ec)
        mem = self.memory.p
        t2_ref = min(m.p.t2_s for m in self.node_mem)
        eta_total = float(np.prod([l.eta_channel for l in self.links])) if len(self.links) == 1 else self.direct_eta()
        sem = float(times.std(ddof=1) / math.sqrt(len(times))) if len(times) > 1 else 0.0
        ent_rate = duty / mean_t if mean_t > 0 else 0.0
        key_rate = ent_rate * r
        mean_att = float(np.mean(attempts))
        return {
            "n_trials": n_trials, "n_segments": self.n_segments, "nesting_levels": self.nesting_levels(),
            "total_km": self.total_km, "mean_latency_s": mean_t, "latency_sem_s": sem,
            "latency_p50_s": float(np.percentile(times, 50)), "latency_p95_s": float(np.percentile(times, 95)),
            "entanglement_rate_hz": ent_rate, "end_to_end_fidelity": F_mean,
            "fidelity_p05": float(np.percentile(bs[:, 0], 5)), "fidelity_p95": float(np.percentile(bs[:, 0], 95)),
            "bell_diagonal_mean": [float(x) for x in b_mean], "qber_z": qber_from_bell(b_mean)[0], "qber_x": qber_from_bell(b_mean)[1],
            "key_fraction_per_pair": r, "secret_key_rate_bps": key_rate, "key_rate_peak_during_pass_bps": (1.0 / mean_t * r if mean_t > 0 else 0.0),
            "pass_duty_cycle": duty, "mean_elementary_attempts_per_pair": mean_att,
            "secret_key_bits_per_channel_use": (r / mean_att if mean_att > 0 else 0.0),
            "mean_cutoff_events_per_pair": cut / n_trials,
            "memory_utilisation_mean": float(np.mean(storage_mean) / t2_ref), "memory_utilisation_max_mean": float(np.mean(storage_max) / t2_ref),
            "mean_storage_time_s": float(np.mean(storage_mean)), "mean_max_storage_time_s": float(np.mean(storage_max)),
            "classical_limit_fidelity": 0.5, "entangled": bool(b_mean[0] > 0.5),
            "memory": mem.key, "bsm": {"kind": self.bsm.kind, "p_success": self.bsm.p_success, "visibility": self.bsm.visibility},
            "purification_rounds": self.pur.rounds, "tau_cutoff_s": self.tau_cutoff,
            "logical_memory": self.logical_summary,
        }

    def direct_eta(self):
        """Transmittance of ONE channel use over the whole distance (product of segment transmittances)."""
        return float(np.prod([l.eta_channel for l in self.links]))

    # --- analytic mean-field estimator ------------------------------------------------------------------------------------
    def analytic(self):
        """Fast mean-field estimate (no cut-off): E[max of two geometric/exp waiting times] = 3/2 T, expected wait of the
        first-ready pair = T/2, restart after a failed BSM. Used for design scans and as a cross-check of the Monte Carlo."""
        def leaf(i):
            l = self.links[i]
            T = l.mean_time_s()
            b = werner_state(l.F0)
            ma, mb = self.node_mem[i], self.node_mem[i + 1]
            for _ in range(self.pur.rounds):
                lam = float(ma.werner_decay(0.5 * T)) * float(mb.werner_decay(0.5 * T))
                bd = depolarise(b, lam)
                nb, p = purify(bd, bd, self.pur.protocol, self.pur.p_gate, self.pur.p_meas)
                if p <= 0:
                    return float("inf"), nb
                T = 1.5 * T / p + self.pur.duration_s + l.length_km / self.c_class
                b = nb
            return T, b

        def rec(lo, hi):
            if hi - lo == 1:
                T, b = leaf(lo)
                return T, b
            mid = lo + (hi - lo) // 2
            Tl, bl = rec(lo, mid); Tr, br = rec(mid, hi)
            Tm = max(Tl, Tr)
            wait = 0.5 * (Tl + Tr) / 2.0
            ma, mb = self.node_mem[lo], self.node_mem[hi]
            lam = float(ma.werner_decay(wait)) * float(mb.werner_decay(wait))
            lam_in = float(self.node_mem[mid].werner_decay(wait)) ** 2
            b = swap_bell(depolarise(bl, lam ** 0.5 * lam_in ** 0.5), depolarise(br, lam ** 0.5 * lam_in ** 0.5), self.bsm.visibility)
            T = (1.5 * Tm + self.bsm.duration_s) / self.bsm.p_success + self._comm(lo, hi)
            for _ in range(self.pur.swap_rounds):
                lamp = float(ma.werner_decay(0.5 * T)) * float(mb.werner_decay(0.5 * T))
                bd = depolarise(b, lamp)
                nb, p = purify(bd, bd, self.pur.protocol, self.pur.p_gate, self.pur.p_meas)
                if p <= 0:
                    return float("inf"), nb
                T = 1.5 * T / p + self.pur.duration_s + self._comm(lo, hi)
                b = nb
            return T, b
        T, b = rec(0, self.n_segments)
        duty = min(l.duty_cycle for l in self.links)
        r = bbm92_key_fraction(b)
        return {"mean_latency_s": T, "entanglement_rate_hz": duty / T if T > 0 and math.isfinite(T) else 0.0,
                "end_to_end_fidelity": float(b[0]), "key_fraction_per_pair": r,
                "secret_key_rate_bps": (duty / T * r if T > 0 and math.isfinite(T) else 0.0), "bell_diagonal": [float(x) for x in b]}


# ================================================================================================== bounds & baselines
def plob_bits_per_use(eta):
    """PLOB (Pirandola-Laurenza-Ottaviani-Banchi) repeaterless secret-key capacity of a pure-loss channel: -log2(1 - eta)."""
    eta = min(max(float(eta), 0.0), 1.0)
    return float(-math.log1p(-eta) / math.log(2.0)) if eta < 1.0 else float("inf")


def plob_rate_bps(length_km, alpha_db_per_km=0.2, clock_hz=1e9):
    eta = 10 ** (-alpha_db_per_km * length_km / 10)
    return plob_bits_per_use(eta) * clock_hz


def direct_decoy_bb84_rate_bps(length_km, clock_hz=1e9, alpha_db_per_km=0.2):
    """Practical unassisted baseline: decoy-state BB84 over the same fiber at the same clock (asymptotic)."""
    r = _qkd.key_rate_curve([length_km], "decoy", make_channel=lambda d: _qkd.FiberChannel(d, alpha_db_per_km))[0]
    return float(r * clock_hz)


def build_fiber_chain(total_km, n_segments, memory="nv_diamond", protocol="heralded", purification_rounds=0, swap_rounds=0,
                      purification_protocol="dejmps", tau_cutoff_s=None, logical=None, alpha_db_per_km=0.2,
                      p_gate_purif=None, p_meas=0.0, link_kwargs=None, bsm=None, **memory_overrides):
    """Convenience: equally spaced fiber chain."""
    mem = memory if isinstance(memory, QuantumMemory) else QuantumMemory(memory, **memory_overrides)
    seg = total_km / n_segments
    lk = dict(link_kwargs or {})
    mk = (lambda: heralded_fiber_link(seg, mem, alpha_db_per_km, **lk)) if protocol == "heralded" else \
         (lambda: dlcz_fiber_link(seg, mem, alpha_db_per_km=alpha_db_per_km, **lk))
    links = [mk() for _ in range(n_segments)]
    pg = mem.p.p_gate_error if p_gate_purif is None else p_gate_purif
    pol = PurificationPolicy(purification_rounds, swap_rounds, purification_protocol, pg, p_meas)
    return RepeaterChain(links, mem, bsm=bsm, purification=pol, tau_cutoff_s=tau_cutoff_s, logical=logical)


def exact_two_segment_mean_time(p_round, t_round, p_bsm, comm_s=0.0, bsm_s=0.0):
    """Exact mean generation time of ONE swap of two i.i.d. geometric links (no cut-off, ideal memories):
    E[max(G1, G2)] t_round / p_bsm with E[max] = (3 - 2p) / (p (2 - p))."""
    emax = (3 - 2 * p_round) / (p_round * (2 - p_round))
    return (emax * t_round + bsm_s) / p_bsm + comm_s
