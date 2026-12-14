"""
qkd_suite.py
-------------
Quantum key distribution suite for telecom / defence / banking scenarios:
BB84 (weak coherent pulses), B92, E91 (entanglement + CHSH), decoy-state BB84,
realistic fiber and satellite-to-ground channels, and eavesdropping attacks
(intercept-resend, photon-number-splitting, man-in-the-middle).

Layers
    Channel / FiberChannel / SatelliteChannel   loss (dB/km, geometry, atmosphere), detector
                                                efficiency, dark counts, misalignment
    bb84_session(...)      full pipeline: pulses -> sifting -> QBER estimate -> Cascade error
                           correction -> Toeplitz privacy amplification -> identical keys
    b92_session(...)       two-state protocol with conclusive-outcome sifting
    e91_session(...)       Bell pairs, CHSH violation test, key from matched angles
    decoy_session(...)     signal + decoy + vacuum pulses, Lo-Ma-Chen bounds for Y1/e1
    mitm_demo(...)         unauthenticated vs Carter-Wegman-authenticated classical channel
    key_rate_curve(...)    asymptotic secret-key rate vs distance (no Monte-Carlo)

Models are photon-level Monte-Carlo with exact Born-rule statistics for the qubit parts.
Scope (honest): asymptotic or large-N rates with explicit statistical-fluctuation options;
no finite-key composable security proof, no detector side-channel modelling. Use for design
studies, teaching and protocol benchmarking, not as a certified security analysis.
NumPy only.
"""
import hashlib
import numpy as np
from dataclasses import dataclass, field, replace

EARTH_R_KM = 6371.0


def h2(x):
    x = np.clip(np.asarray(x, dtype=float), 1e-15, 1 - 1e-15)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------
@dataclass
class Channel:
    """Generic photonic channel + receiver. All losses in dB."""
    loss_db: float = 0.0                 # total channel loss
    detector_eff: float = 0.2            # Bob's detector efficiency
    dark_count: float = 1e-6             # background click probability per pulse slot (Y0)
    misalignment: float = 0.015          # intrinsic optical error e_d
    name: str = "channel"

    @property
    def eta(self):
        """Total single-photon transmittance to a click (channel x detector)."""
        return 10 ** (-self.loss_db / 10) * self.detector_eff


def FiberChannel(km, alpha_db_per_km=0.2, connector_db=0.0, **kw):
    """Telecom fiber: 0.2 dB/km at 1550 nm (standard SMF-28 figure)."""
    ch = Channel(loss_db=alpha_db_per_km * km + connector_db, name=f"fiber {km:g} km", **kw)
    return ch


def satellite_loss_db(altitude_km=500.0, zenith_deg=30.0, wavelength_nm=785.0, tx_aperture_m=0.3,
                      rx_aperture_m=1.2, divergence_urad=None, pointing_jitter_urad=1.0,
                      zenith_atm_transmission=0.8, system_loss_db=3.0):
    """Downlink loss budget (dB). Geometric loss from beam divergence, atmosphere via the sec(zenith) law."""
    z = np.deg2rad(zenith_deg)
    L = -EARTH_R_KM * np.cos(z) + np.sqrt((EARTH_R_KM * np.cos(z)) ** 2 + 2 * EARTH_R_KM * altitude_km + altitude_km ** 2)
    L_m = L * 1e3
    lam = wavelength_nm * 1e-9
    theta = divergence_urad * 1e-6 if divergence_urad else 1.22 * lam / tx_aperture_m * 1.5   # diffraction x beam-quality 1.5
    theta_eff = np.sqrt(theta ** 2 + (pointing_jitter_urad * 1e-6) ** 2)
    spot_d = theta_eff * L_m
    geo = min(1.0, (rx_aperture_m / spot_d) ** 2)
    atm = zenith_atm_transmission ** (1 / np.cos(z))
    total = geo * atm
    return float(-10 * np.log10(total) + system_loss_db), {"slant_range_km": float(L), "spot_diameter_m": float(spot_d),
                                                           "geometric_loss_db": float(-10 * np.log10(geo)),
                                                           "atmosphere_loss_db": float(-10 * np.log10(atm))}


def SatelliteChannel(daytime=False, **kw):
    """Satellite-to-ground channel. Night: low background; day: ~100x more background clicks."""
    det = {k: kw.pop(k) for k in ("detector_eff", "misalignment") if k in kw}
    loss, info = satellite_loss_db(**kw)
    dark = 1e-4 if daytime else 5e-7
    ch = Channel(loss_db=loss, dark_count=dark, name=f"satellite ({'day' if daytime else 'night'})",
                 **{"detector_eff": 0.5, "misalignment": 0.02, **det})
    ch.info = info
    return ch


# ---------------------------------------------------------------------------
# Photon statistics and analytic yields / key rates
# ---------------------------------------------------------------------------
def poisson_pmf(mu, nmax=40):
    n = np.arange(nmax + 1)
    from math import lgamma
    logp = n * np.log(max(mu, 1e-300)) - mu - np.array([lgamma(k + 1) for k in n])
    p = np.exp(logp)
    return p if mu > 0 else np.eye(1, nmax + 1)[0]


def yield_n(n, ch):
    return 1 - (1 - ch.dark_count) * (1 - ch.eta) ** n


def gain_and_qber(mu, ch, nmax=40):
    """Expected gain Q_mu and QBER E_mu of a Poissonian source through the channel."""
    p = poisson_pmf(mu, nmax)
    n = np.arange(nmax + 1)
    Y = yield_n(n, ch)
    Q = float(np.dot(p, Y))
    e = (0.5 * ch.dark_count + ch.misalignment * (Q - ch.dark_count)) / Q if Q > 0 else 0.5
    return Q, float(e)


def lmc_bounds(Qmu, Qnu, Q0, Emu, Enu, mu, nu):
    """Lo-Ma-Chen vacuum + weak decoy bounds on single-photon yield Y1 (lower) and error e1 (upper)."""
    Y0 = Q0
    Y1 = (mu / (mu * nu - nu ** 2)) * (Qnu * np.exp(nu) - Qmu * np.exp(mu) * nu ** 2 / mu ** 2
                                        - (mu ** 2 - nu ** 2) / mu ** 2 * Y0)
    Y1 = max(float(Y1), 0.0)
    e1 = (Enu * Qnu * np.exp(nu) - 0.5 * Y0) / (Y1 * nu) if Y1 > 0 else 0.5
    return Y1, float(min(max(e1, 0.0), 0.5))


def rate_decoy(mu, nu, ch, f_ec=1.16, q_sift=0.5, nmax=40):
    """Asymptotic secret key per pulse (GLLP with LMC decoy bounds)."""
    Qmu, Emu = gain_and_qber(mu, ch, nmax)
    Qnu, Enu = gain_and_qber(nu, ch, nmax)
    Q0 = ch.dark_count
    Y1, e1 = lmc_bounds(Qmu, Qnu, Q0, Emu, Enu, mu, nu)
    Q1 = Y1 * mu * np.exp(-mu)
    r = q_sift * (-Qmu * f_ec * float(h2(Emu)) + Q1 * (1 - float(h2(e1))))
    return max(r, 0.0), {"Qmu": Qmu, "Emu": Emu, "Y1_lower": Y1, "e1_upper": e1, "Q1": Q1}


def rate_gllp_no_decoy(mu, ch, f_ec=1.16, q_sift=0.5, nmax=40):
    """Asymptotic key per pulse for plain weak-coherent BB84 (GLLP). Worst case: Eve blocks single-photon
    pulses and forwards every multi-photon pulse losslessly (photon-number splitting), so the insecure
    share of the gain is  Delta = P(n >= 2) / Q  (emission probability, not yield)."""
    Q, E = gain_and_qber(mu, ch, nmax)
    p_multi = 1.0 - np.exp(-mu) * (1.0 + mu)
    delta = min(p_multi / Q, 1.0) if Q > 0 else 1.0
    if delta >= 1.0:
        return 0.0, {"Q": Q, "E": E, "multiphoton_fraction": 1.0}
    r = q_sift * (-Q * f_ec * float(h2(E)) + Q * (1 - delta) * (1 - float(h2(min(E / (1 - delta), 0.5)))))
    return max(r, 0.0), {"Q": Q, "E": E, "multiphoton_fraction": float(delta)}


def optimal_mu(ch, f_ec=1.16):
    """Best fixed mean photon number for plain BB84 on this channel (GLLP)."""
    mus = np.geomspace(1e-4, 0.8, 60)
    rates = [rate_gllp_no_decoy(m, ch, f_ec)[0] for m in mus]
    return float(mus[int(np.argmax(rates))])


def key_rate_curve(distances_km, protocol="decoy", mu=0.5, nu=0.1, make_channel=None, **kw):
    """Key bits per pulse vs fiber distance. protocol: 'decoy' | 'bb84' (weak coherent, no decoy) |
    'ideal_single_photon' (upper reference)."""
    make_channel = make_channel or (lambda d: FiberChannel(d))
    out = []
    for d in distances_km:
        ch = make_channel(d)
        if protocol == "decoy":
            out.append(rate_decoy(mu, nu, ch, **kw)[0])
        elif protocol == "bb84":                       # best fixed intensity for plain weak-coherent BB84
            out.append(rate_gllp_no_decoy(optimal_mu(ch), ch, **kw)[0])
        else:
            Q, E = ch.eta * 1.0 + ch.dark_count, ch.misalignment
            out.append(max(0.5 * (Q * (1 - 2 * float(h2(E)))), 0.0))
    return np.array(out)


def max_distance(protocol="decoy", step=5.0, limit=500.0, **kw):
    d, last = 0.0, 0.0
    while d <= limit:
        if key_rate_curve([d], protocol, **kw)[0] > 1e-12:
            last = d
        d += step
    return last


# ---------------------------------------------------------------------------
# Classical post-processing
# ---------------------------------------------------------------------------
def cascade(alice, bob, qber, rng, passes=4):
    """Cascade error correction (Brassard-Salvail) with backtracking. Returns (corrected_bob, leaked_bits);
    every revealed parity counts as one leaked bit."""
    n = len(alice)
    bob = bob.copy()
    leak = 0
    k = max(4, int(np.ceil(0.73 / max(qber, 1e-3))))
    blocks, block_of = [], []
    for p in range(passes):
        perm = np.arange(n) if p == 0 else rng.permutation(n)
        bl = [perm[i:i + k] for i in range(0, n, k)]
        bo = np.empty(n, dtype=np.int64)
        for bi, idx in enumerate(bl):
            bo[idx] = bi
        blocks.append(bl)
        block_of.append(bo)
        for bi, idx in enumerate(bl):
            leak += 1
            if alice[idx].sum() % 2 != bob[idx].sum() % 2:
                flipped, lk = _binary_fix(alice, bob, idx)
                leak += lk
                queue = [flipped]
                while queue:                                   # a flip re-opens earlier-pass blocks
                    i = queue.pop()
                    for q in range(p):
                        idx2 = blocks[q][block_of[q][i]]
                        leak += 1
                        if alice[idx2].sum() % 2 != bob[idx2].sum() % 2:
                            j, lk2 = _binary_fix(alice, bob, idx2)
                            leak += lk2
                            queue.append(j)
        k *= 2
    return bob, leak


def _binary_fix(alice, bob, idx):
    lo, hi, leaked = 0, len(idx), 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        leaked += 1
        if alice[idx[lo:mid]].sum() % 2 != bob[idx[lo:mid]].sum() % 2:
            hi = mid
        else:
            lo = mid
    bob[idx[lo]] ^= 1
    return int(idx[lo]), leaked


def toeplitz_hash(bits, out_len, seed):
    """Privacy amplification: y = T x over GF(2), T a random out_len x n Toeplitz matrix (FFT multiply)."""
    n = len(bits)
    if out_len <= 0:
        return np.zeros(0, dtype=np.int8)
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 2, n + out_len - 1).astype(np.float64)       # Toeplitz diagonals
    x = bits.astype(np.float64)
    size = 1 << int(np.ceil(np.log2(len(t) + n)))
    conv = np.fft.irfft(np.fft.rfft(t, size) * np.fft.rfft(x[::-1], size), size)
    y = np.rint(conv[n - 1:n - 1 + out_len]).astype(np.int64) % 2
    return y.astype(np.int8)


def verify_hash(a, b, bits=64):
    ha = hashlib.sha256(np.packbits(a).tobytes()).digest()[:bits // 8]
    hb = hashlib.sha256(np.packbits(b).tobytes()).digest()[:bits // 8]
    return ha == hb


def _finish(alice_sift, bob_sift, ch_name, rng, sample_frac=0.1, f_ec_target=None, extra_leak=0,
            secret_fraction=None, seed=0, label=""):
    """QBER estimate -> Cascade -> verification -> privacy amplification. secret_fraction(Q) gives
    the per-bit secret fraction; default 1 - h2(Q) - leak_ec/n."""
    n = len(alice_sift)
    out = {"sifted_bits": int(n)}
    if n < 200:
        out.update({"aborted": True, "reason": "too few sifted bits", "final_key_length": 0})
        return out
    m = max(50, int(n * sample_frac))
    sel = rng.choice(n, m, replace=False)
    mask = np.ones(n, bool); mask[sel] = False
    q_est = float(np.mean(alice_sift[sel] != bob_sift[sel]))
    a, b = alice_sift[mask], bob_sift[mask]
    out["qber_estimate"] = q_est
    out["qber_true_remaining"] = float(np.mean(a != b))
    if q_est > 0.11:
        out.update({"aborted": True, "reason": f"QBER {q_est:.3f} above the 11% BB84 security threshold",
                    "final_key_length": 0})
        return out
    b_fixed, leak = cascade(a, b, max(q_est, 0.005), rng)
    ok = verify_hash(a, b_fixed)
    out.update({"error_correction_leak_bits": int(leak), "ec_efficiency": float(leak / (len(a) * float(h2(max(q_est, 1e-3))))),
                "keys_match_after_ec": bool(ok)})
    if not ok:
        out.update({"aborted": True, "reason": "verification hash mismatch after Cascade", "final_key_length": 0})
        return out
    frac = secret_fraction(q_est) if secret_fraction else 1 - float(h2(q_est))
    final_len = int(max(0, np.floor(len(a) * frac - leak - 64 - extra_leak)))
    ka, kb = toeplitz_hash(a, final_len, seed + 1), toeplitz_hash(b_fixed, final_len, seed + 1)
    out.update({"aborted": False, "final_key_length": final_len, "final_keys_identical": bool(np.array_equal(ka, kb)),
                "alice_key_preview": "".join(map(str, ka[:32])), "secret_fraction_used": float(frac)})
    out["_alice_key"], out["_bob_key"] = ka, kb
    return out


# ---------------------------------------------------------------------------
# Pulse-level Monte Carlo (shared by BB84 and decoy BB84)
# ---------------------------------------------------------------------------
@dataclass
class Attack:
    kind: str = "none"          # none | intercept_resend | pns | beam_splitting
    fraction: float = 1.0       # pulses attacked (intercept_resend) or light tapped (beam_splitting)

    @staticmethod
    def intercept_resend(fraction=1.0):
        return Attack("intercept_resend", fraction)

    @staticmethod
    def pns():
        return Attack("pns")

    @staticmethod
    def beam_splitting(fraction=0.5):
        if not 0 <= fraction <= 1:
            raise ValueError("beam-splitting fraction must be between 0 and 1")
        return Attack("beam_splitting", fraction)


def _pns_transmission(mu, ch):
    """Transmission T Eve applies to multi-photon pulses so that the overall gain at intensity mu
    matches what Bob expects (she blocks every single-photon pulse)."""
    Qtarget, _ = gain_and_qber(mu, ch)
    p = poisson_pmf(mu)
    n = np.arange(len(p))
    def gain(T):
        y = 1 - (1 - ch.dark_count) * (1 - T * ch.detector_eff) ** (n - 1)
        y = np.where(n >= 2, y, ch.dark_count)
        return float(np.dot(p, y))
    if gain(1.0) < Qtarget:                    # cannot hide: even lossless forwarding is too weak
        return 1.0, False
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gain(mid) < Qtarget else (lo, mid)
    return (lo + hi) / 2, True


def _check_pulses(N):
    from core_engine import guards
    N = guards.as_index(N, "pulses")      # measured peak: ~72 bytes per pulse (2M pulses -> 167 MB RSS); 100 leaves margin
    if N < 1:
        raise ValueError("pulses must be >= 1")
    guards.require_memory(N * 100, f"a {N:,}-pulse QKD simulation", hint="reduce the pulse count")


def simulate_pulses(N, intensities, probs, ch, attack=None, rng=None):
    _check_pulses(N)
    """Returns dict of per-pulse arrays. intensities: Poisson means (0 = vacuum)."""
    rng = rng or np.random.default_rng(0)
    attack = attack or Attack()
    probs = np.asarray(probs, float) / np.sum(probs)
    iidx = rng.choice(len(intensities), N, p=probs)
    mu = np.asarray(intensities)[iidx]
    nph = rng.poisson(mu)
    abit = rng.integers(0, 2, N).astype(np.int8)
    abas = rng.integers(0, 2, N).astype(np.int8)
    bbas = rng.integers(0, 2, N).astype(np.int8)
    eve_knows = np.zeros(N, bool)
    eve_bit = abit.copy()
    cur_bit, cur_bas = abit.copy(), abas.copy()                 # state Bob effectively receives
    mask_att = np.zeros(N, bool)
    if attack.kind == "intercept_resend":
        mask_att = (rng.random(N) < attack.fraction) & (nph >= 1)
        ebas = rng.integers(0, 2, N).astype(np.int8)
        ebit = np.where(ebas == abas, abit, rng.integers(0, 2, N)).astype(np.int8)
        cur_bit = np.where(mask_att, ebit, cur_bit)
        cur_bas = np.where(mask_att, ebas, cur_bas)
        eve_bit = np.where(mask_att, ebit, eve_bit)
    click_p = yield_n(nph, ch).astype(float)
    if attack.kind == "pns":
        Tpns, hidden = _pns_transmission(float(np.max(intensities)), ch)
        multi = nph >= 2
        click_p = np.where(multi, 1 - (1 - ch.dark_count) * (1 - Tpns * ch.detector_eff) ** (nph - 1), ch.dark_count)
        eve_knows = multi                                       # she keeps one photon and measures it after basis reveal
        mask_att = multi | (nph == 1)
    if attack.kind == "beam_splitting":
        # Eve taps a share of the light and hides it inside the line loss when she can (no QBER change).
        # Bob only ever sees the photons she did not take, so her hits are independent of his clicks.
        T = 10 ** (-ch.loss_db / 10)
        r = attack.fraction
        taken = rng.binomial(nph, r)
        eta_rest = min(T, 1 - r) / (1 - r) * ch.detector_eff if r < 1 else 0.0
        click_p = 1 - (1 - ch.dark_count) * (1 - eta_rest) ** (nph - taken)
        eve_knows = taken >= 1
    click = rng.random(N) < click_p
    dark_only = rng.random(N) < np.where(click_p > 0, ch.dark_count / np.maximum(click_p, 1e-30), 0)
    same = bbas == cur_bas
    flip = rng.random(N) < ch.misalignment
    bbit = np.where(same, cur_bit ^ flip, rng.integers(0, 2, N)).astype(np.int8)
    bbit = np.where(dark_only | (nph == 0), rng.integers(0, 2, N), bbit).astype(np.int8)
    return {"intensity_idx": iidx, "mu": mu, "n_photons": nph, "alice_bit": abit, "alice_basis": abas,
            "bob_basis": bbas, "bob_bit": bbit, "click": click, "eve_knows": eve_knows, "eve_bit": eve_bit,
            "attacked": mask_att}


def bb84_session(N=2_000_000, mu=None, channel=None, attack=None, seed=0, f_sample=0.1, use_decoy_security=False):
    """Full BB84 with weak coherent pulses. The secret fraction accounts for multi-photon pulses
    (GLLP) so the returned key is secure against PNS even without decoys, at a reduced rate."""
    ch = channel or FiberChannel(20)
    mu = optimal_mu(ch) if mu is None else mu                  # GLLP-optimal intensity unless given
    rng = np.random.default_rng(seed)
    sim = simulate_pulses(N, [mu], [1.0], ch, attack, rng)
    sift = sim["click"] & (sim["alice_basis"] == sim["bob_basis"])
    a, b = sim["alice_bit"][sift], sim["bob_bit"][sift]
    res = {"protocol": "BB84", "pulses": N, "mu": mu, "channel": ch.name, "loss_db": ch.loss_db,
           "clicks": int(sim["click"].sum()), "gain": float(sim["click"].mean()),
           "attack": (attack or Attack()).kind}
    if attack is not None and attack.kind != "none":
        res["eve_information_fraction_of_sifted"] = float(np.mean((sim["eve_bit"][sift] == a) & (sim["attacked"][sift] | sim["eve_knows"][sift]))) if sift.any() else 0.0
        res["eve_knows_fraction_multiphoton"] = float(sim["eve_knows"][sift].mean()) if sift.any() else 0.0
    _, info = rate_gllp_no_decoy(mu, ch)
    delta = info["multiphoton_fraction"]
    def frac(q):
        qq = min(q / max(1 - delta, 1e-9), 0.5)
        return (1 - delta) * (1 - float(h2(qq)))
    out = _finish(a, b, ch.name, rng, f_sample, secret_fraction=frac, seed=seed)
    res.update(out)
    res["multiphoton_fraction_assumed_insecure"] = delta
    res["secret_key_rate_per_pulse"] = out["final_key_length"] / N
    return res


# ---------------------------------------------------------------------------
# Decoy-state BB84
# ---------------------------------------------------------------------------
def decoy_session(N=5_000_000, mu=0.5, nu=0.1, p_signal=0.8, p_decoy=0.1, channel=None, attack=None, seed=0,
                  f_ec=1.16, sigma=0.0):
    """Signal / weak decoy / vacuum pulses. Y1 and e1 are bounded from the observed gains and QBERs
    (Lo-Ma-Chen). sigma > 0 widens the bounds by sigma standard deviations of the counting statistics."""
    ch = channel or FiberChannel(50)
    if not 0 < nu < mu:                    # the Lo-Ma-Chen bound divides by mu*nu - nu^2
        raise ValueError("decoy intensity must satisfy 0 < nu < mu")
    if p_signal <= 0 or p_decoy <= 0 or p_signal + p_decoy >= 1:
        raise ValueError("p_signal and p_decoy must be positive and sum to less than 1 (the rest is vacuum)")
    _check_pulses(N)
    rng = np.random.default_rng(seed)
    p_vac = 1 - p_signal - p_decoy
    sim = simulate_pulses(N, [mu, nu, 0.0], [p_signal, p_decoy, p_vac], ch, attack, rng)
    iid, click = sim["intensity_idx"], sim["click"]
    same = sim["alice_basis"] == sim["bob_basis"]
    res = {"protocol": "decoy-state BB84", "pulses": N, "mu": mu, "nu": nu, "channel": ch.name,
           "loss_db": ch.loss_db, "attack": (attack or Attack()).kind}
    stats = {}
    for k, name in enumerate(["signal", "decoy", "vacuum"]):
        m = iid == k
        nk = int(m.sum())
        gain = click[m].mean() if nk else 0.0
        sel = m & click & same
        err = (sim["alice_bit"][sel] != sim["bob_bit"][sel]).mean() if sel.sum() else 0.5
        stats[name] = (gain, err, nk)
    Qmu, Emu, n_mu = stats["signal"]
    Qnu, Enu, n_nu = stats["decoy"]
    Q0 = stats["vacuum"][0]
    if sigma > 0:                                     # conservative statistical bounds (Gaussian)
        # Y1 lower bound falls with Qmu and Q0 and rises with Qnu: take the pessimistic side of each
        Qmu_hi = Qmu + sigma * np.sqrt(max(Qmu * (1 - Qmu), 0) / max(n_mu, 1))
        Qnu_lo = max(Qnu - sigma * np.sqrt(max(Qnu * (1 - Qnu), 0) / max(n_nu, 1)), 0.0)
        Q0_hi = Q0 + sigma * np.sqrt(max(Q0 * (1 - Q0), 1e-12) / max(stats["vacuum"][2], 1))
    if sigma > 0:
        Y1 = lmc_bounds(Qmu_hi, Qnu_lo, Q0_hi, Emu, Enu, mu, nu)[0]
        eq_hi = Enu * Qnu + sigma * np.sqrt(max(Enu * Qnu, 1e-12) / max(n_nu, 1))
        e1 = float(min(max((eq_hi * np.exp(nu) - 0.5 * Q0) / (Y1 * nu), 0.0), 0.5)) if Y1 > 0 else 0.5
    else:
        Y1, e1 = lmc_bounds(Qmu, Qnu, Q0, Emu, Enu, mu, nu)
    Q1 = Y1 * mu * np.exp(-mu)
    r = 0.5 * (-Qmu * f_ec * float(h2(Emu)) + Q1 * (1 - float(h2(e1))))
    r = max(float(r), 0.0)
    res.update({"gain_signal": float(stats["signal"][0]), "gain_decoy": float(Qnu), "gain_vacuum": float(Q0),
                "qber_signal": float(Emu), "qber_decoy": float(Enu),
                "Y1_lower_bound": Y1, "e1_upper_bound": e1,
                "secret_key_rate_per_pulse": r, "secret_key_bits_expected": r * N, "aborted": r <= 0})
    # expected (no-attack) reference for the same channel
    res["Y1_true_expected"] = float(yield_n(1, ch))
    res["attack_indicated"] = bool(Y1 < 0.5 * yield_n(1, ch)) if r <= 0 or attack and attack.kind != "none" else False
    # for the signal-state-only sanity comparison
    res["rate_no_decoy_gllp"] = rate_gllp_no_decoy(optimal_mu(ch), ch, f_ec)[0]
    return res


# ---------------------------------------------------------------------------
# B92
# ---------------------------------------------------------------------------
def b92_session(N=1_000_000, channel=None, seed=0, mu=None):
    """B92: bit 0 -> |0>, bit 1 -> |+>. Bob measures in Z or X at random. A Z-result |1> proves Alice sent
    |+> (bit 1); an X-result |-> proves |0> (bit 0); everything else is inconclusive and discarded.
    Probabilities are exact Born-rule values for states on the X-Z great circle (angle phi from |0>);
    channel misalignment rotates every state by eps with sin^2(eps/2) = e_d / 2 (so QBER ~ e_d).
    Single-photon source unless `mu` (Poisson mean) is given. Ideal sifting efficiency is 25%."""
    ch = channel or FiberChannel(10)
    rng = np.random.default_rng(seed)
    abit = rng.integers(0, 2, N).astype(np.int8)
    bbas = rng.integers(0, 2, N).astype(np.int8)                      # 0 = Z, 1 = X
    eps = 2 * np.arcsin(np.sqrt(min(ch.misalignment / 2, 1.0)))
    phi = np.where(abit == 0, 0.0, np.pi / 2) + eps                   # Bloch-circle angle of the received state
    p_conc = np.where(bbas == 0, np.sin(phi / 2) ** 2,                 # Z: P(outcome |1>)
                      np.cos((phi - 1.5 * np.pi) / 2) ** 2)           # X: P(outcome |->)
    inferred = np.where(bbas == 0, 1, 0).astype(np.int8)              # Z-conclusive -> 1, X-conclusive -> 0
    nph = np.ones(N, dtype=int) if mu is None else rng.poisson(mu, N)
    yp = yield_n(nph, ch)
    click = rng.random(N) < yp
    dark_only = click & (rng.random(N) < np.where(yp > 0, ch.dark_count / np.maximum(yp, 1e-30), 0))
    conclusive = click & ~dark_only & (rng.random(N) < p_conc)
    dark_conc = dark_only & (rng.random(N) < 0.25)                    # a noise click lands in the "proof" detector
    sift = conclusive | dark_conc
    a = abit[sift]
    b = np.where(conclusive[sift], inferred[sift], rng.integers(0, 2, int(sift.sum()))).astype(np.int8)
    res = {"protocol": "B92", "pulses": N, "channel": ch.name, "sifted_bits": int(sift.sum()),
           "sifting_efficiency": float(sift.mean()), "qber_true": float(np.mean(a != b)) if len(a) else 0.5}
    out = _finish(a, b, ch.name, rng, 0.1, secret_fraction=lambda q: max(1 - 2 * float(h2(q)), 0.0), seed=seed)
    res.update(out)
    res["secret_key_rate_per_pulse"] = res.get("final_key_length", 0) / N
    res["note"] = ("B92 secret fraction uses the conservative 1 - 2*h2(Q); full B92 security with lossy "
                   "channels needs tighter analysis, so rates here are lower bounds for the ideal protocol.")
    return res


# ---------------------------------------------------------------------------
# E91
# ---------------------------------------------------------------------------
_A_ANGLES = np.deg2rad([0.0, 45.0, 90.0])
_B_ANGLES = np.deg2rad([45.0, 90.0, 135.0])
_CHSH_A = np.deg2rad([0.0, 90.0])
_CHSH_B = np.deg2rad([45.0, 135.0])


def _measure_pair(thA, thB, V, rng, eve=None):
    """Sample +/-1 outcomes for measuring cos(t)Z + sin(t)X on |Phi+> (visibility V)."""
    n = len(thA)
    if eve is None:
        E = V * np.cos(thA - thB)
        a = rng.choice([-1, 1], n)
        pb = (1 + a * 1 * E) / 2                              # P(b = +1 | a)
        b = np.where(rng.random(n) < pb, 1, -1)
        return a, b, None
    # intercept-resend on Bob's half: Eve measures at random angle from the key set, resends the collapsed qubit
    the = rng.choice(np.concatenate([_A_ANGLES, _B_ANGLES]), n)
    a = rng.choice([-1, 1], n)
    pe = (1 + a * np.cos(thA - the)) / 2
    e = np.where(rng.random(n) < pe, 1, -1)
    pb = (1 + e * np.cos(the - thB)) / 2
    b = np.where(rng.random(n) < pb, 1, -1)
    return a, b, (the, e)


def e91_session(N=400_000, channel_a=None, channel_b=None, visibility=0.98, eve=False, seed=0):
    """E91 with a symmetric entanglement source between Alice and Bob. channel_a / channel_b are the
    two arms (loss, detectors); pair-detection requires both clicks. `visibility` models source and
    optics noise. eve=True: intercept-resend on Bob's arm."""
    ca = channel_a or FiberChannel(5, detector_eff=0.5)
    cb = channel_b or FiberChannel(5, detector_eff=0.5)
    rng = np.random.default_rng(seed)
    ia, ib = rng.integers(0, 3, N), rng.integers(0, 3, N)
    thA, thB = _A_ANGLES[ia], _B_ANGLES[ib]
    got = (rng.random(N) < ca.eta + ca.dark_count) & (rng.random(N) < cb.eta + cb.dark_count)
    a, b, _ = _measure_pair(thA, thB, visibility, rng, eve="ir" if eve else None)
    a, b, ia, ib = a[got], b[got], ia[got], ib[got]
    # CHSH from the four (a,b) angle pairs {0,90} x {45,135}: indices ia in (0,2), ib in (0,2)
    def corr(i_a, i_b):
        m = (ia == i_a) & (ib == i_b)
        return (a[m] * b[m]).mean() if m.sum() else 0.0, int(m.sum())
    E11, n11 = corr(0, 0); E13, n13 = corr(0, 2); E31, n31 = corr(2, 0); E33, n33 = corr(2, 2)
    S = E11 - E13 + E31 + E33
    # key from equal angles: (A=45, B=45) and (A=90, B=90)
    k1 = (ia == 1) & (ib == 0)
    k2 = (ia == 2) & (ib == 1)
    key = k1 | k2
    # for |Phi+> equal measurement angles give perfectly CORRELATED outcomes
    ka, kb = (a[key] > 0).astype(np.int8), (b[key] > 0).astype(np.int8)
    res = {"protocol": "E91", "pairs": N, "coincidence_rate": float(got.mean()), "visibility": visibility,
           "eve": bool(eve), "chsh_S": float(S), "chsh_violated": bool(S > 2.0), "chsh_ideal_max": 2 * np.sqrt(2),
           "pairs_per_chsh_term": [n11, n13, n31, n33], "sifted_bits": int(key.sum())}
    q = float(np.mean(ka != kb)) if len(ka) else 0.5
    res["qber_key_bases"] = q
    # asymptotic key fraction: 1 - 2 h2(Q); device-independent collective-attack bound as an alternative
    if S > 2:
        di = 1 - float(h2(q)) - float(h2((1 + np.sqrt(max((S / 2) ** 2 - 1, 0))) / 2))
    else:
        di = 0.0
    res["di_key_fraction_bound"] = max(di, 0.0)
    if S <= 2.0:
        res.update({"aborted": True, "reason": "CHSH inequality not violated: entanglement (or the source) cannot be trusted",
                    "final_key_length": 0, "secret_key_rate_per_pair": 0.0})
        return res
    out = _finish(ka, kb, "e91", rng, 0.1, secret_fraction=lambda qq: max(1 - 2 * float(h2(qq)), 0), seed=seed)
    res.update(out)
    res["secret_key_rate_per_pair"] = res.get("final_key_length", 0) / N
    return res


# ---------------------------------------------------------------------------
# Authentication & man-in-the-middle
# ---------------------------------------------------------------------------
_P61 = (1 << 61) - 1


def cw_tag(message_bytes, key):
    """Carter-Wegman one-time polynomial MAC over GF(2^61 - 1): tag = sum m_i r^i + s. key = (r, s)."""
    r, s = key
    acc = 0
    for i in range(0, len(message_bytes), 7):
        word = int.from_bytes(message_bytes[i:i + 7], "big") + 1
        acc = (acc * r + word) % _P61
    return (acc * r + len(message_bytes) + s) % _P61


def mitm_demo(authenticated, N=300_000, seed=0, channel=None):
    """Man-in-the-middle: Eve runs BB84 separately with Alice and with Bob and relays the classical
    messages. With an unauthenticated classical channel nobody can tell; with a Carter-Wegman-authenticated
    channel Eve cannot forge the tag on the sifting transcript and the session aborts."""
    ch = channel or FiberChannel(10)
    rng = np.random.default_rng(seed)
    leg_a = bb84_session(N, None, ch, seed=seed + 1)          # Alice <-> Eve
    leg_b = bb84_session(N, None, ch, seed=seed + 2)           # Eve <-> Bob
    ka, kb = leg_a.get("_alice_key"), leg_b.get("_bob_key")
    eve_a, eve_b = leg_a.get("_bob_key"), leg_b.get("_alice_key")
    res = {"authenticated_classical_channel": bool(authenticated),
           "qber_alice_leg": leg_a.get("qber_estimate"), "qber_bob_leg": leg_b.get("qber_estimate")}
    if ka is None or kb is None or len(ka) == 0 or len(kb) == 0:
        res["error"] = "link too weak to complete the sessions"
        return res
    L = min(len(ka), len(kb))
    res["alice_bob_keys_equal"] = bool(np.array_equal(ka[:L], kb[:L]))
    res["eve_knows_alice_key"] = bool(np.array_equal(ka[:len(eve_a)], eve_a[:len(ka)]))
    res["eve_knows_bob_key"] = bool(np.array_equal(kb[:len(eve_b)], eve_b[:len(kb)]))
    if not authenticated:
        res["attack_detected"] = False
        res["outcome"] = ("Alice and Bob each hold a key shared only with Eve; their QBERs look normal, "
                          "so the attack is invisible without authentication.")
        return res
    # Alice's and Bob's sifting transcripts differ (Eve ran two independent sessions); under authentication
    # each side verifies the peer's tag over the transcript with a pre-shared one-time key.
    key = (int(rng.integers(2, _P61 - 1)), int(rng.integers(0, _P61)))
    transcript_alice = np.packbits(ka[:L]).tobytes()
    transcript_bob = np.packbits(kb[:L]).tobytes()
    tag_alice = cw_tag(transcript_alice, key)
    # Eve does not know `key`; the best she can do is guess a tag.
    forged = int(rng.integers(0, _P61))
    verifies_forged = (cw_tag(transcript_bob, key) == forged)
    verifies_honest = (cw_tag(transcript_alice, key) == tag_alice)
    res.update({"honest_tag_verifies": bool(verifies_honest), "forged_tag_verifies": bool(verifies_forged),
                "attack_detected": not verifies_forged,
                "forgery_probability_bound": float(len(transcript_alice) / 7 / _P61),
                "outcome": "Bob's authentication check fails on Eve's relayed transcript: session aborted."})
    return res


# ---------------------------------------------------------------------------
# LDPC (syndrome) reconciliation
# ---------------------------------------------------------------------------
def ldpc_reconcile(alice, bob, qber, rng, block=10_000, f_design=1.42, max_iter=80):
    """One-way syndrome decoding with a random column-weight-3 code and sum-product decoding.
    Returns (corrected_bob, leaked_bits, all_blocks_converged). A failed block must be discarded.
    Less efficient than Cascade (leaks ~1.4x the Shannon limit) but needs one message instead of many."""
    bob = np.asarray(bob).copy()
    alice = np.asarray(alice)
    q = float(min(max(qber, 0.005), 0.11))
    prior = np.log((1 - q) / q)
    leak, ok = 0, True
    for start in range(0, len(alice), block):
        a, b = alice[start:start + block], bob[start:start + block]
        n = len(a)
        m = min(max(int(np.ceil(f_design * n * float(h2(q)))), 8), n)
        checks = rng.permutation(np.arange(3 * n) % m)            # edge -> check node
        var = np.repeat(np.arange(n), 3)                          # edge -> variable node
        # drop doubled edges (two identical edges cancel over GF(2))
        _, first = np.unique(var.astype(np.int64) * m + checks, return_index=True)
        checks, var = checks[first], var[first]
        synd = (np.bincount(checks, weights=(a ^ b)[var], minlength=m).astype(np.int64)) & 1
        leak += m
        v2c = np.full(len(var), prior)
        err = np.zeros(n, dtype=np.int64)
        done = False
        for _ in range(max_iter):
            t = np.tanh(np.clip(v2c, -30, 30) / 2)
            mag = np.log(np.maximum(np.abs(t), 1e-12))
            neg = (t < 0).astype(np.int64)
            tot_mag = np.bincount(checks, weights=mag, minlength=m)
            tot_neg = np.bincount(checks, weights=neg, minlength=m).astype(np.int64)
            ext = np.exp(np.minimum(tot_mag[checks] - mag, -1e-12))
            sign = 1 - 2 * ((tot_neg[checks] - neg + synd[checks]) & 1)
            c2v = sign * 2 * np.arctanh(ext)
            post = prior + np.bincount(var, weights=c2v, minlength=n)
            v2c = post[var] - c2v
            err = (post < 0).astype(np.int64)
            if np.array_equal(np.bincount(checks, weights=err[var], minlength=m).astype(np.int64) & 1, synd):
                done = True
                break
        ok = ok and done
        bob[start:start + n] = b ^ err.astype(b.dtype)
    return bob, int(leak), bool(ok)


# ---------------------------------------------------------------------------
# Field-trial style benchmark presets
# ---------------------------------------------------------------------------
# Loss and QBER are user-specified design targets. They are NOT published DRDO measurements.
CHANDIPUR_TRIAL = {"spans_km": (40.0, 40.0, 35.0), "alpha_db_per_km": 0.2, "connector_loss_db": 0.5,
                   "connectors_per_span": 2, "detector_eff": 0.2, "dark_count": 1e-6,
                   "misalignment": 0.0575, "rep_rate_hz": 1e9, "block_pulses": 1e11}


def chandipur_channel():
    """Three fiber spans in one passive optical link: 23 dB fiber + 3 dB connectors = 26 dB."""
    p = CHANDIPUR_TRIAL
    km = sum(p["spans_km"])
    loss = p["alpha_db_per_km"] * km + len(p["spans_km"]) * p["connectors_per_span"] * p["connector_loss_db"]
    ch = Channel(loss_db=loss, detector_eff=p["detector_eff"], dark_count=p["dark_count"],
                 misalignment=p["misalignment"], name="chandipur_trial 3-span fiber")
    ch.info = {"medium": "fiber", "distance_km": km, "total_loss_db": loss, "spans_km": list(p["spans_km"])}
    return ch


def chandipur_trial(seed=7, sifted_bits=100_000, reconciliation="cascade"):
    """Link budget -> noisy sifted block -> Cascade or LDPC -> verification -> Toeplitz amplification."""
    from algorithms.qkd_channel import link_budget, QBER_ABORT
    if reconciliation not in ("cascade", "ldpc"):
        raise ValueError("reconciliation must be 'cascade' or 'ldpc'")
    if sifted_bits < 2000:
        raise ValueError("sifted_bits must be >= 2000")
    p = CHANDIPUR_TRIAL
    ch = chandipur_channel()
    budget = link_budget(ch, rep_rate_hz=p["rep_rate_hz"], block_pulses=p["block_pulses"])
    rng = np.random.default_rng(seed)
    n = int(sifted_bits)
    a = rng.integers(0, 2, n).astype(np.int8)
    b = a ^ (rng.random(n) < budget["qber_percent"] / 100).astype(np.int8)
    sel = rng.choice(n, n // 10, replace=False)
    mask = np.ones(n, bool)
    mask[sel] = False
    q_est = float(np.mean(a[sel] != b[sel]))
    a, b = a[mask], b[mask]
    res = {"preset": "chandipur_trial", "reconciliation": reconciliation, **budget,
           "sampled_qber_percent": 100 * q_est, "reconciliation_input_bits": int(len(a))}
    fail = {"final_key_length": 0, "final_keys_identical": False, "aborted": True}
    if q_est > QBER_ABORT or budget["aborted"]:
        return {**res, **fail, "reason": "QBER above threshold"}
    if reconciliation == "cascade":
        fixed, leak = cascade(a, b, q_est, rng)
        converged = True
    else:
        fixed, leak, converged = ldpc_reconcile(a, b, q_est, rng)
    ok = converged and verify_hash(a, fixed)
    res.update({"error_correction_leak_bits": int(leak),
                "ec_efficiency": float(leak / (len(a) * float(h2(q_est))))})
    if not ok:
        return {**res, **fail, "reason": "error correction failed verification"}
    # only the single-photon share is secret; subtract the real leakage and security overheads
    overhead = 64 + int(np.ceil(6 * np.log2(21 / 1e-10) + np.log2(2 / 1e-15)))
    length = int(np.floor(len(a) * budget["Q1_over_Q"] * (1 - float(h2(budget["e1_upper"])))
                          - leak - overhead))
    if length <= 0:
        return {**res, **fail, "reason": "no secret bits left after leakage"}
    ka, kb = toeplitz_hash(a, length, seed + 1), toeplitz_hash(fixed, length, seed + 1)
    return {**res, "aborted": False, "final_key_length": length,
            "final_keys_identical": bool(np.array_equal(ka, kb)),
            "secret_bits_per_reconciled_bit": length / len(a)}


PRESETS = {"chandipur_trial": chandipur_trial}


def run_preset(name, **kw):
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
    return PRESETS[name](**kw)
