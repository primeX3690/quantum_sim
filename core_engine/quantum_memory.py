"""
quantum_memory.py -- physical quantum-memory models for repeater / quantum-internet studies.

Platforms (representative literature-order parameters, every number overridable):
    nv_diamond            NV centre: electron-spin / photon interface + 13C nuclear-spin register
    nv_diamond_cavity     same, Purcell-enhanced ZPL collection
    trapped_ion_cavity    171Yb+ / 40Ca+ hyperfine clock-state qubit in an optical cavity
    neutral_atom_cavity   87Rb / Cs hyperfine clock-state qubit in a high-finesse cavity
    rare_earth_afc        Eu3+/Pr3+:Y2SiO5 atomic-frequency-comb spin-wave memory (multimode)
    rare_earth_eit        rare-earth EIT / gradient-echo style single-mode memory
    ideal                 lossless, infinitely coherent reference

Physics
    * T1 (amplitude damping) and T2 (dephasing) decoherence of the stored qubit as a CPTP map. The
      Markovian map is built from the repo's Kraus noise code -- noise_channel.calibration_noise.t1t2_damping_kraus,
      which dispatches to core_engine/native_cpp/qcore_noise.hpp when the C++ core is built and to the identical
      NumPy equations otherwise -- and it is cross-checked against the Lindblad master-equation solver
      (sensing.solver.solve -> qcore_lindblad.hpp when built).
    * Non-Markovian envelopes: echo / dynamical-decoupling coherence exp(-(t/T2)^beta) and the free-induction
      (Ramsey) envelope exp(-(t/T2*)^2) of an inhomogeneously broadened ensemble.
    * Write / read heralding efficiencies eta_write, eta_read, dark-count noise per mode and read window,
      multi-mode capacity N_modes (temporal / spectral multiplexing), spin-wave retrieval efficiency
      eta_w * eta_r * exp(-2 (t/T2)^beta).
    * NV register: nuclear-spin dephasing caused by every failed entanglement attempt of the electron.
    * LogicalMemory: surface-code protected memory. The logical error per QEC round is fitted to circuit-level
      Monte Carlo of algorithms/surface_code.py (MWPM decoder) and converted into an effective logical T1/T2.

Scope (honest): single-qubit storage channels and effective-rate link physics, not a full microscopic
cavity-QED / spectral-hole-burning solver. Platform numbers are representative of published experiments, not
a specification of any particular device; always override them with measured values for a design study.
"""
import json
import math
import os
from dataclasses import dataclass, replace, asdict, field

import numpy as np

CLASSICAL_FIDELITY_LIMIT = 2.0 / 3.0          # best average fidelity of a measure-and-prepare single-qubit memory
C_FIBER_KM_S = 299792.458 / 1.468            # group velocity in ITU-T G.652 SMF-28 (n_g = 1.468 at 1550 nm)
FIBER_ATTENUATION_DB_KM = 0.20               # ITU-T G.652.D standard single-mode fiber attenuation at 1550 nm (dB/km)
# Micius LEO satellite benchmark reference (Yin et al., Science 356, 1140 (2017); Liao et al., Nature 549, 43 (2017)):
#   altitude ~500 km, wavelength 810 nm (downlink), onboard/ground telescopes ~0.3 m / 1.0 m, total link loss ~64-72 dB dual-downlink.
MICIUS_LEO_ALTITUDE_KM = 500.0
MICIUS_WAVELENGTH_NM = 810.0

# Peer-reviewed experimental citations for the platform presets below:
#   nv_diamond / nv_diamond_cavity:
#     - Hensen et al., Nature 526, 682 (2015) — loophole-free Bell test with NV centres (Delft)
#     - Bradley et al., Phys. Rev. X 9, 031045 (2019) — 10-qubit NV-13C register, T2 ~ 1 s (nuclear spin), T1 ~ minutes-hours
#     - Pompili et al., Science 372, 259 (2021) — 3-node NV quantum network, attempt-induced dephasing ~ 2e-4 per attempt
#     - Hermans et al., Nature 605, 663 (2022) — qubit teleportation between non-neighbouring NV network nodes
#   trapped_ion_cavity / trapped_ion_cavity_projected:
#     - Stephenson et al., Phys. Rev. Lett. 124, 110501 (2020) — high-rate, high-fidelity ion-ion entanglement (Oxford)
#     - Wang et al., Nature Photonics 15, 738 (2021) — 171Yb+ hyperfine clock-state coherence > 1 h with dynamical decoupling
#     - Krutyanskiy et al., Phys. Rev. Lett. 130, 050803 (2023) — 40Ca+ telecom-converted ion-cavity entanglement over 230 m / 50 km (Innsbruck)
#   neutral_atom_cavity:
#     - Daiss et al., Science 371, 614 (2021) — quantum logic gate between distant single 87Rb atoms in cavities (MPQ)
#     - Langenfeld et al., Phys. Rev. Lett. 126, 130502 (2021) — multi-second cavity-coupled Rb memory
#   rare_earth_afc / rare_earth_eit:
#     - Zhong et al., Nature 517, 177 (2015) — 6-hour nuclear-spin coherence in Eu3+:Y2SiO5 (ZEFOZ + decoupling)
#     - Ma et al., Nature Communications 12, 2381 (2021) — 1-hour optical storage in Eu3+:Y2SiO5 (USTC)
#     - Lago-Rivera et al., Nature 594, 37 (2021) — telecom-heralded entanglement with multimode rare-earth AFC memory (Geneva/ICFO)
#     - Liu et al., Nature 594, 41 (2021) — heralded entanglement between absorptive quantum memories (USTC)


# ----------------------------------------------------------------------------------------------- platforms
@dataclass(frozen=True)
class MemoryPlatform:
    key: str
    name: str
    kind: str
    t1_s: float                      # population (amplitude damping) time of the storage qubit
    t2_s: float                      # coherence time with echo / dynamical decoupling (must be <= 2*T1)
    t2_star_s: float                 # free-induction (inhomogeneous) dephasing time
    eta_write: float                 # probability that an attempt yields a usable light-matter excitation/photon
    eta_read: float                  # retrieval / readout efficiency into the photonic mode
    dark_rate_hz: float              # noise-photon rate per mode inside the read window
    read_window_s: float             # detection window per mode
    n_modes: int                     # multiplexing capacity (temporal x spectral x spatial)
    attempt_time_s: float            # minimum time per entanglement attempt (emission cycle)
    wavelength_nm: float = 1550.0    # photon wavelength used for the link (after conversion if any)
    beta: float = 1.0                # stretched exponent of the echo envelope
    retrieval_decays: bool = False   # True for spin-wave memories: efficiency itself decays with the coherence
    gate_bsm_possible: bool = False  # deterministic local two-qubit gate available (gate-based BSM)
    p_gate_error: float = 0.0        # error of a local two-qubit gate / BSM (depolarising)
    attempt_dephasing: float = 0.0   # NV: dephasing probability of a storage qubit per link attempt of the comm. qubit
    emitter_fidelity: float = 0.98   # fidelity of the matter-photon entangled/emitted state (before the BSM)
    notes: str = ""

    def validate(self):
        if not (self.t1_s > 0 and self.t2_s > 0 and self.t2_star_s > 0):
            raise ValueError("T1, T2 and T2* must be positive")
        if self.t2_s > 2 * self.t1_s * (1 + 1e-9):
            raise ValueError(f"unphysical: T2={self.t2_s} s > 2*T1={2 * self.t1_s} s")
        for k in ("eta_write", "eta_read"):
            if not 0 <= getattr(self, k) <= 1:
                raise ValueError(f"{k} must be in [0, 1]")
        if self.dark_rate_hz < 0 or self.read_window_s < 0:
            raise ValueError("dark_rate_hz and read_window_s must be >= 0")
        if int(self.n_modes) != self.n_modes or self.n_modes < 1:
            raise ValueError("n_modes must be a positive integer")
        if self.attempt_time_s <= 0:
            raise ValueError("attempt_time_s must be > 0")
        if not 0.25 <= self.emitter_fidelity <= 1:
            raise ValueError("emitter_fidelity must be in [0.25, 1]")
        if not 0 <= self.p_gate_error <= 0.75:
            raise ValueError("p_gate_error must be in [0, 0.75]")
        return self


PLATFORMS = {
    "nv_diamond": MemoryPlatform(
        key="nv_diamond", name="NV centre in diamond (13C nuclear-spin register, bare ZPL)", kind="nv",
        t1_s=3600.0, t2_s=1.0, t2_star_s=0.02, eta_write=0.05, eta_read=0.9, dark_rate_hz=10.0,
        read_window_s=25e-9, n_modes=1, attempt_time_s=5e-6, wavelength_nm=1550.0, beta=1.0,
        gate_bsm_possible=True, p_gate_error=0.02, attempt_dephasing=2e-4,
        notes="Electron spin = communication qubit (T2* ~ us..ms), 13C nuclear spins = memory register (T2 ~ 1 s with "
              "decoupling). ~3 % of emission goes into the ZPL; collection-limited. Nuclear spins are dephased by every "
              "link attempt (attempt_dephasing). Values are representative of Delft/Harvard-type experiments."),
    "nv_diamond_cavity": MemoryPlatform(
        key="nv_diamond_cavity", name="NV centre in diamond, Purcell-enhanced nanocavity", kind="nv",
        t1_s=3600.0, t2_s=1.0, t2_star_s=0.02, eta_write=0.35, eta_read=0.9, dark_rate_hz=10.0,
        read_window_s=10e-9, n_modes=1, attempt_time_s=2e-6, wavelength_nm=1550.0, beta=1.0,
        gate_bsm_possible=True, p_gate_error=0.02, attempt_dephasing=2e-4,
        notes="Cavity-enhanced ZPL emission/collection (design target of diamond-nanophotonics groups)."),
    "trapped_ion_cavity": MemoryPlatform(
        key="trapped_ion_cavity", name="Trapped-ion (171Yb+ / 40Ca+) hyperfine clock-state qubit in optical cavity",
        kind="ion_cavity", t1_s=1e6, t2_s=10.0, t2_star_s=1.0, eta_write=0.25, eta_read=0.5, dark_rate_hz=5.0,
        read_window_s=1e-6, n_modes=1, attempt_time_s=20e-6, wavelength_nm=1550.0, beta=1.0,
        gate_bsm_possible=True, p_gate_error=0.003, attempt_dephasing=1e-6,
        notes="Clock-state coherence of seconds to ~1 h has been demonstrated with dynamical decoupling; photon "
              "extraction through a cavity is the limiting efficiency."),
    "neutral_atom_cavity": MemoryPlatform(
        key="neutral_atom_cavity", name="Neutral-atom (87Rb / Cs) hyperfine clock-state qubit in a cavity",
        kind="neutral_atom_cavity", t1_s=1e4, t2_s=3.0, t2_star_s=0.1, eta_write=0.30, eta_read=0.6, dark_rate_hz=20.0,
        read_window_s=1e-6, n_modes=1, attempt_time_s=10e-6, wavelength_nm=1550.0, beta=1.0,
        gate_bsm_possible=True, p_gate_error=0.005, attempt_dephasing=5e-6,
        notes="Single atoms or small ensembles in high-finesse cavities; seconds-scale clock-state coherence with "
              "decoupling."),
    "rare_earth_afc": MemoryPlatform(
        key="rare_earth_afc", name="Eu3+/Pr3+:Y2SiO5 AFC spin-wave multimode optical memory", kind="rare_earth_afc",
        t1_s=1e5, t2_s=1.0, t2_star_s=1e-3, eta_write=0.6, eta_read=0.5, dark_rate_hz=200.0,
        read_window_s=100e-9, n_modes=100, attempt_time_s=1e-6, wavelength_nm=1550.0, beta=1.0,
        retrieval_decays=True, gate_bsm_possible=False, p_gate_error=0.0, attempt_dephasing=0.0,
        notes="Photon-in / photon-out memory with pre-programmed AFC delay and spin-wave storage; ~100 temporal modes "
              "are routinely demonstrated and >1000 reported. Hyperfine coherence of hours is possible with ZEFOZ + "
              "decoupling, but retrieval efficiency drops with exp(-2 t/T2). Telecom operation via frequency conversion "
              "or Er3+ materials is folded into eta_write."),
    "rare_earth_eit": MemoryPlatform(
        key="rare_earth_eit", name="Rare-earth EIT single-mode optical memory", kind="rare_earth_eit",
        t1_s=1e4, t2_s=0.1, t2_star_s=5e-4, eta_write=0.7, eta_read=0.6, dark_rate_hz=100.0,
        read_window_s=500e-9, n_modes=1, attempt_time_s=2e-6, wavelength_nm=1550.0, beta=1.0,
        retrieval_decays=True, notes="On-demand read-out (EIT/Raman) but essentially single-mode."),
    "trapped_ion_cavity_projected": MemoryPlatform(
        key="trapped_ion_cavity_projected", name="Trapped-ion cavity node, PROJECTED next-generation parameters",
        kind="ion_cavity", t1_s=1e6, t2_s=60.0, t2_star_s=1.0, eta_write=0.6, eta_read=0.8, dark_rate_hz=1.0,
        read_window_s=1e-6, n_modes=1, attempt_time_s=10e-6, wavelength_nm=1550.0, beta=1.0,
        gate_bsm_possible=True, p_gate_error=5e-4, attempt_dephasing=1e-7, emitter_fidelity=0.998,
        notes="NOT a demonstrated device: roadmap-level targets (cavity extraction 0.6, gate error 5e-4, minute-scale "
              "coherence) used to show what continental-scale repeaters would require."),
    "ideal": MemoryPlatform(
        key="ideal", name="Ideal lossless memory (reference)", kind="ideal", t1_s=1e30, t2_s=1e30, t2_star_s=1e30,
        eta_write=1.0, eta_read=1.0, dark_rate_hz=0.0, read_window_s=0.0, n_modes=1, attempt_time_s=1e-6,
        gate_bsm_possible=True, p_gate_error=0.0, notes="Used for sanity checks and upper bounds."),
}


def register_platform(p: MemoryPlatform):
    PLATFORMS[p.key] = p.validate()
    return p


def get_platform(key_or_platform, **overrides):
    p = key_or_platform if isinstance(key_or_platform, MemoryPlatform) else PLATFORMS.get(str(key_or_platform))
    if p is None:
        raise KeyError(f"unknown memory platform {key_or_platform!r}; available: {sorted(PLATFORMS)}")
    if overrides:
        unknown = set(overrides) - set(MemoryPlatform.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown platform parameter(s): {sorted(unknown)}")
        p = replace(p, **overrides)
    return p.validate()


# ----------------------------------------------------------------------------------------------- channels
def _xp(x, lo=0.0):
    return max(float(x), lo)


def werner_param(F):
    """Werner parameter w = (4F - 1) / 3."""
    return (4.0 * F - 1.0) / 3.0


def fidelity_from_werner(w):
    return (3.0 * w + 1.0) / 4.0


class QuantumMemory:
    """Time-dependent storage model of one memory qubit (or one multimode memory)."""

    def __init__(self, platform="nv_diamond", **overrides):
        self.p = get_platform(platform, **overrides)

    # --- coherence -------------------------------------------------------------------------------
    @property
    def n_modes(self):
        return int(self.p.n_modes)

    def coherence(self, t, mode="echo"):
        """Magnitude of the stored coherence (Bloch x,y contraction). 'echo' = decoupled envelope
        exp(-(t/T2)^beta); 'free' = Ramsey envelope exp(-(t/T2*)^2) of the inhomogeneous ensemble. Both are bounded by
        the T1 limit exp(-t/(2 T1))."""
        t = np.asarray(t, float)
        p = self.p
        t1_lim = np.exp(-t / (2.0 * p.t1_s))
        if mode == "echo":
            c = np.exp(-(t / p.t2_s) ** p.beta)
        elif mode == "free":
            c = np.exp(-(t / p.t2_star_s) ** 2)
        else:
            raise ValueError("mode must be 'echo' or 'free'")
        return np.minimum(c, t1_lim) if mode == "free" else c

    def population_decay(self, t):
        return np.exp(-np.asarray(t, float) / self.p.t1_s)

    def process_fidelity(self, t, mode="echo"):
        """Entanglement (process) fidelity of the storage channel: F_e = (1 + 2 c(t) + e^{-t/T1}) / 4 (analytic)."""
        return (1.0 + 2.0 * self.coherence(t, mode) + self.population_decay(t)) / 4.0

    def average_fidelity(self, t, mode="echo"):
        """Average single-qubit state fidelity (2 F_e + 1) / 3; classical measure-and-prepare limit is 2/3."""
        return (2.0 * self.process_fidelity(t, mode) + 1.0) / 3.0

    def werner_decay(self, t, mode="echo"):
        """Depolarising-equivalent (twirled) decay factor of a Bell pair half stored for time t:
        lambda(t) = (2 c(t) + e^{-t/T1}) / 3. Both halves: lambda_A * lambda_B."""
        return (2.0 * self.coherence(t, mode) + self.population_decay(t)) / 3.0

    def kraus(self, t, mode="echo", engine="auto"):
        """CPTP storage map as Kraus operators.
        Markovian (beta == 1, echo): noise_channel.calibration_noise.t1t2_damping_kraus -> qcore_noise.hpp when built.
        Otherwise amplitude damping followed by the Z-flip that reproduces the requested envelope exactly."""
        from noise_channel import kraus as K
        p = self.p
        t = float(t)
        if t < 0:
            raise ValueError("storage time must be >= 0")
        if t == 0:
            return [np.eye(2, dtype=complex)]
        if mode == "echo" and p.beta == 1.0 and engine != "numpy":
            from noise_channel.calibration_noise import t1t2_damping_kraus
            return [np.asarray(k, dtype=complex) for k in t1t2_damping_kraus(p.t1_s * 1e6, p.t2_s * 1e6, t * 1e9)]
        gamma = -math.expm1(-t / p.t1_s)
        c = float(self.coherence(t, mode))
        f = min(1.0, c / math.sqrt(max(1.0 - gamma, 1e-300)))
        chan = K.amplitude_damping(gamma) if gamma > 0 else [np.eye(2, dtype=complex)]
        pz = (1.0 - f) / 2.0
        if pz > 0:
            chan = K.compose(chan, K.phase_flip(pz))
        return [np.asarray(k, dtype=complex) for k in chan]

    def lindblad(self, rho0, times, detuning_hz=0.0, backend="auto"):
        """Integrate the Markovian T1/T2 master equation (sensing.solver.solve -> qcore_lindblad.hpp when built).
        Times are rescaled internally to units of T2 so that hour-long memories stay numerically well conditioned."""
        from sensing import solver as S
        p = self.p
        tau = p.t2_s
        times = np.asarray(times, float)
        H0 = 2 * np.pi * detuning_hz * tau / 2.0 * np.diag([1.0, -1.0]).astype(complex)
        cops = S.qubit_collapse_ops(t1=p.t1_s / tau, t2=p.t2_s / tau)
        sx = np.array([[0, 1], [1, 0]], complex)
        sy = np.array([[0, -1j], [1j, 0]], complex)
        sz = np.diag([1.0, -1.0]).astype(complex)
        res = S.solve(H0, rho0, times / tau, c_ops=cops, e_ops=[sx, sy, sz], store_states=True, backend=backend)
        return {"states": np.asarray(res.states), "bloch": np.asarray(res.expect), "backend": res.backend}

    # --- efficiencies / noise ----------------------------------------------------------------------
    def efficiency(self, t=0.0):
        """Probability that an excitation written into the memory is retrieved after t.
        Spin-wave memories (retrieval_decays=True): eta_w * eta_r * c(t)^2 ; qubit memories: eta_w * eta_r."""
        eta = self.p.eta_write * self.p.eta_read
        if self.p.retrieval_decays:
            eta = eta * np.asarray(self.coherence(t), float) ** 2
        return eta

    def dark_probability(self):
        """Probability of a noise click in one mode inside the read window."""
        return float(-math.expm1(-self.p.dark_rate_hz * self.p.read_window_s))

    def heralded_fidelity(self, t, mode="echo"):
        """Average fidelity of a heralded, retrieved qubit including uncorrelated dark clicks (those give F = 1/2)."""
        sig = float(self.efficiency(t))
        d = self.dark_probability()
        f = float(self.average_fidelity(t, mode))
        return (sig * f + d * 0.5) / (sig + d) if sig + d > 0 else 0.5

    def snr(self, t=0.0):
        d = self.dark_probability()
        return float(self.efficiency(t)) / d if d > 0 else float("inf")

    def multimode_success(self, p_single, n_modes=None):
        """P(at least one of N temporally multiplexed modes succeeds)."""
        n = int(n_modes or self.n_modes)
        p = min(max(float(p_single), 0.0), 1.0)
        return 1.0 if p >= 1.0 else float(-math.expm1(n * math.log1p(-p)))

    def effective_t2_under_attempts(self, attempt_rate_hz):
        """NV: nuclear-spin coherence while the electron keeps making link attempts:
        1/T2_eff = 1/T2 + 2 * p_dephase_per_attempt * R_attempt  (rate of coherence loss from failed attempts)."""
        rate = 1.0 / self.p.t2_s + 2.0 * self.p.attempt_dephasing * attempt_rate_hz
        return 1.0 / rate

    def with_attempt_dephasing(self, attempt_rate_hz):
        """Memory whose T2 includes the attempt-induced dephasing at the given attempt rate (used by repeater sims)."""
        if self.p.attempt_dephasing <= 0 or attempt_rate_hz <= 0:
            return self
        t2 = min(self.effective_t2_under_attempts(attempt_rate_hz), 2 * self.p.t1_s)
        return QuantumMemory(replace(self.p, t2_s=t2))

    def max_storage_time(self, f_min=CLASSICAL_FIDELITY_LIMIT, mode="echo"):
        """Longest t with average fidelity >= f_min (bisection on the monotone analytic curve)."""
        if self.average_fidelity(0.0, mode) < f_min:
            return 0.0
        lo, hi = 0.0, max(self.p.t2_s, self.p.t1_s, 1e-9)
        while self.average_fidelity(hi, mode) >= f_min and hi < 1e15:
            hi *= 2
        if self.average_fidelity(hi, mode) >= f_min:
            return float("inf")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if self.average_fidelity(mid, mode) >= f_min:
                lo = mid
            else:
                hi = mid
        return lo

    def afc_modes(self, bandwidth_hz, delay_s, comb_teeth=None):
        """Temporal-mode capacity of an AFC memory: N ~ delay x bandwidth, limited by the number of comb teeth."""
        n = int(max(1, math.floor(bandwidth_hz * delay_s)))
        return n if comb_teeth is None else min(n, int(comb_teeth))

    # --- simulation -----------------------------------------------------------------------------------
    def store_retrieve(self, t, rho_in=None, mode="echo", engine="auto"):
        """Apply the storage channel for time t to a qubit state (default |+>) and return fidelity + state."""
        if rho_in is None:
            psi = np.array([1, 1], complex) / np.sqrt(2)
            rho_in = np.outer(psi, psi.conj())
        rho_in = np.asarray(rho_in, complex)
        ops = self.kraus(t, mode, engine)
        rho = sum(K @ rho_in @ K.conj().T for K in ops)
        evals, evecs = np.linalg.eigh(rho_in)
        psi = evecs[:, -1]
        return {"rho_out": rho, "fidelity_to_input": float(np.real(psi.conj() @ rho @ psi)),
                "trace": float(np.real(np.trace(rho)))}

    def info(self):
        p = self.p
        return {"platform": p.key, "name": p.name, "kind": p.kind, "T1_s": p.t1_s, "T2_s": p.t2_s, "T2_star_s": p.t2_star_s,
                "eta_write": p.eta_write, "eta_read": p.eta_read, "eta_total_t0": self.efficiency(0.0),
                "dark_rate_hz": p.dark_rate_hz, "read_window_s": p.read_window_s, "dark_probability_per_mode": self.dark_probability(),
                "N_modes": self.n_modes, "attempt_time_s": p.attempt_time_s, "gate_based_bsm": p.gate_bsm_possible,
                "T_classical_limit_s": self.max_storage_time(), "T_F90_s": self.max_storage_time(0.90),
                "notes": p.notes}

    def simulate(self, times_s=None, mode="echo", check_lindblad=True):
        """Decay curves + analytic cross-checks. Returns a JSON-friendly dict (used by the REST endpoint)."""
        p = self.p
        if times_s is None:
            top = min(max(p.t2_s * 3, 1e-6), 1e12)
            times_s = np.concatenate([[0.0], np.geomspace(top * 1e-4, top, 24)])
        times_s = np.asarray(times_s, float)
        rows, max_err = [], 0.0
        for t in times_s:
            ops = self.kraus(t, mode)
            fe_k = sum(abs(np.trace(K)) ** 2 for K in ops) / 4.0
            fe_a = float(self.process_fidelity(t, mode))
            max_err = max(max_err, abs(fe_k - fe_a))
            rows.append({"t_s": float(t), "coherence": float(self.coherence(t, mode)),
                         "population": float(self.population_decay(t)), "process_fidelity": fe_a,
                         "process_fidelity_kraus": float(fe_k), "avg_fidelity": float(self.average_fidelity(t, mode)),
                         "efficiency": float(self.efficiency(t)), "heralded_fidelity": float(self.heralded_fidelity(t, mode)),
                         "beats_classical_bound": bool(self.average_fidelity(t, mode) > CLASSICAL_FIDELITY_LIMIT)})
        out = {"platform": self.info(), "mode": mode, "curve": rows, "max_kraus_vs_analytic_error": float(max_err)}
        if check_lindblad and mode == "echo" and p.beta == 1.0:
            plus = np.array([1, 1], complex) / np.sqrt(2)
            lt = times_s[times_s > 0][:12]
            lt = np.concatenate([[0.0], lt])
            lr = self.lindblad(np.outer(plus, plus.conj()), lt)
            err = 0.0
            for t, b in zip(lt, lr["bloch"]):
                err = max(err, abs(b[0] - self.coherence(t)))
            out["lindblad_check"] = {"backend": lr["backend"], "max_abs_error_vs_analytic_x": float(err)}
        return out


# ----------------------------------------------------------------------------------------------- QEC memory
_CALIB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "algorithms", "data",
                           "surface_code_calibration.json")
_calib_cache = {}


def _per_round(P_total, rounds):
    """Logical flip probability over `rounds` rounds -> per-round flip probability."""
    x = min(max(P_total, 0.0), 0.499999)
    return 0.5 * (1.0 - (1.0 - 2.0 * x) ** (1.0 / rounds))


def fit_logical_scaling(points):
    """points: [{'d', 'p', 'p_round'}], fit  p_L = A (p/p_th)^((d+1)/2)  (least squares in log space)."""
    pts = [q for q in points if q["p_round"] > 0]
    if len(pts) < 3:
        raise ValueError("need at least 3 points with non-zero logical error to fit")
    u = np.array([(q["d"] + 1) / 2.0 for q in pts])
    lp = np.log([q["p"] for q in pts])
    y = np.log([q["p_round"] for q in pts]) - u * lp
    X = np.column_stack([np.ones_like(u), u])
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"A": float(np.exp(a)), "p_th": float(np.exp(-b))}


def calibrate_surface_code(ds=(3, 5), ps=(0.002, 0.003, 0.004, 0.006), shots=2000, seed=11, save=None):
    """Circuit-level Monte Carlo (algorithms/surface_code.run_memory_experiment, MWPM) -> fitted scaling law."""
    from algorithms.surface_code import run_memory_experiment
    pts = []
    for d in ds:
        for p in ps:
            r = run_memory_experiment(d, d, p, shots, seed=seed + d)
            pts.append({"d": d, "p": p, "rounds": d, "shots": shots, "logical_errors": r["logical_errors"],
                        "P_logical": r["logical_error_rate"], "p_round": _per_round(r["logical_error_rate"], d)})
    fit = fit_logical_scaling(pts)
    out = {"model": "p_L(d, p) = A (p/p_th)^((d+1)/2) per QEC round", **fit, "points": pts,
           "source": "algorithms/surface_code.py circuit-level depolarising noise, MWPM decoder"}
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        with open(save, "w") as f:
            json.dump(out, f, indent=2)
    return out


def load_surface_code_calibration(path=None):
    path = path or _CALIB_PATH
    if path in _calib_cache:
        return _calib_cache[path]
    if os.path.exists(path):
        with open(path) as f:
            _calib_cache[path] = json.load(f)
    else:                                              # conservative textbook values if no calibration file shipped
        _calib_cache[path] = {"A": 0.1, "p_th": 0.007, "points": [], "source": "default (uncalibrated) textbook values"}
    return _calib_cache[path]


class LogicalMemory:
    """Surface-code protected quantum memory built from physical memory qubits of a given platform.

    p_phys per QEC round = p_gate (depolarising per operation) + idle decoherence accumulated in one cycle.
    p_L = A (p_phys/p_th)^((d+1)/2) with A, p_th from circuit-level surface-code Monte Carlo. Above threshold
    (p_phys >= p_th) the code makes things WORSE and the model reports that honestly (gain < 1).
    """

    def __init__(self, platform="trapped_ion_cavity", distance=5, cycle_time_s=1e-3, p_gate=1e-3, calibration=None, **overrides):
        if distance < 3 or distance % 2 == 0:
            raise ValueError("code distance must be an odd integer >= 3")
        if cycle_time_s <= 0 or not 0 <= p_gate < 1:
            raise ValueError("cycle_time_s must be > 0 and p_gate in [0, 1)")
        self.mem = QuantumMemory(platform, **overrides)
        self.d, self.cycle, self.p_gate = int(distance), float(cycle_time_s), float(p_gate)
        self.cal = calibration or load_surface_code_calibration()

    @property
    def physical_qubits(self):
        return 2 * self.d ** 2 - 1                      # d^2 data + (d^2 - 1) stabiliser ancillas

    def p_idle_per_cycle(self):
        # depolarising channel of strength p has process fidelity 1 - 3p/4  ->  p = 4/3 (1 - F_e) of one idle cycle
        fe = float(self.mem.process_fidelity(self.cycle))
        return min(1.0, 4.0 / 3.0 * (1.0 - fe))

    def p_phys(self):
        return min(1.0, self.p_gate + self.p_idle_per_cycle())

    def logical_error_per_round(self, d=None):
        d = d or self.d
        p = self.p_phys()
        return float(min(0.5, self.cal["A"] * (p / self.cal["p_th"]) ** ((d + 1) / 2.0)))

    def effective_times(self):
        pl = self.logical_error_per_round()
        t_l = self.cycle / (2.0 * pl) if pl > 0 else float("inf")      # coherence decays as (1-2 p_L)^n
        raw = self.mem.p.t2_s
        return {"T2_logical_s": t_l, "T2_physical_s": raw, "coherence_gain": t_l / raw if raw > 0 else float("inf")}

    def summary(self):
        eff = self.effective_times()
        p = self.p_phys()
        return {"platform": self.mem.p.key, "distance": self.d, "physical_qubits_per_logical": self.physical_qubits,
                "cycle_time_s": self.cycle, "p_gate": self.p_gate, "p_idle_per_cycle": self.p_idle_per_cycle(),
                "p_phys": p, "p_threshold": self.cal["p_th"], "below_threshold": bool(p < self.cal["p_th"]),
                "logical_error_per_round": self.logical_error_per_round(),
                "logical_error_distance_scan": {int(dd): self.logical_error_per_round(dd) for dd in (3, 5, 7, 9, 11, 13)},
                **eff, "orders_of_magnitude_gain": (math.log10(eff["coherence_gain"]) if eff["coherence_gain"] > 0
                                                    and math.isfinite(eff["coherence_gain"]) else None),
                "calibration_source": self.cal.get("source")}

    def as_memory(self):
        """A QuantumMemory whose T1/T2 are the logical ones (for repeater simulations with logical memories)."""
        eff = self.effective_times()
        t2 = min(eff["T2_logical_s"], 1e30)
        return QuantumMemory(replace(self.mem.p, t2_s=t2, t1_s=max(self.mem.p.t1_s, t2 / 2), t2_star_s=t2,
                                     key=self.mem.p.key + "_logical", name=self.mem.p.name + f" [surface code d={self.d}]"))

    def verify_with_monte_carlo(self, shots=1500, seed=3):
        """Optional direct circuit-level run at this distance / physical error rate (slow for d >= 7)."""
        from algorithms.surface_code import run_memory_experiment
        r = run_memory_experiment(self.d, self.d, self.p_phys(), shots, seed=seed)
        return {"monte_carlo_logical_error_per_round": _per_round(r["logical_error_rate"], self.d), "shots": shots,
                "model_logical_error_per_round": self.logical_error_per_round()}


def platform_table():
    rows = []
    for k, p in PLATFORMS.items():
        m = QuantumMemory(p)
        rows.append({"key": k, "name": p.name, "T1_s": p.t1_s, "T2_s": p.t2_s, "eta_write": p.eta_write,
                     "eta_read": p.eta_read, "N_modes": p.n_modes, "dark_p_per_mode": m.dark_probability()})
    return rows
