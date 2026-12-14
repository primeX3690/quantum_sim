"""
sensors.py -- physical models of three quantum sensors.

    NVCenter            nitrogen-vacancy centre in diamond: spin-1 ground state, 14N / 13C hyperfine,
                        temperature-dependent zero-field splitting, 7-level optical pumping and readout
    AtomicClock         two-level Ramsey frequency standard (87Rb, 133Cs)
    RydbergElectrometer 3-level EIT and 4-level EIT / Autler-Townes microwave electrometer

Frequencies in Hz, magnetic fields in tesla, temperatures in kelvin. Numerical defaults are literature-typical;
rates, T1/T2 and dipole moments are sample / state dependent and must be calibrated for a real device.
"""
from dataclasses import dataclass, field
import numpy as np
from sensing import solver
from sensing.solver import TWO_PI, H_PLANCK

GAMMA_E = 28.024e9          # NV electron gyromagnetic ratio, Hz/T
GAMMA_14N = 3.077e6         # Hz/T
GAMMA_13C = 10.708e6        # Hz/T
D_ZFS_300K = 2.870e9        # Hz
DD_DT = -74.2e3             # Hz/K (Acosta et al. 2010)
D_PAR, D_PERP = 3.5e-3, 0.17  # NV ground-state Stark coefficients, Hz per V/m (Van Oort & Glasbeek; Dolde 2011)
A14_PAR, A14_PERP, P14 = -2.16e6, -2.70e6, -4.95e6
MU_0 = 1.25663706212e-6
E_CHARGE, A_BOHR = 1.602176634e-19, 5.29177210903e-11


def spin_matrices(s):
    """(Sx, Sy, Sz) for spin s, basis m = s, s-1, ..., -s."""
    m = np.arange(s, -s - 1, -1)
    sz = np.diag(m).astype(complex)
    sp = np.zeros((m.size, m.size), complex)
    for i in range(1, m.size):
        sp[i - 1, i] = np.sqrt(s * (s + 1) - m[i] * (m[i] + 1))
    return (sp + sp.conj().T) / 2, (sp - sp.conj().T) / 2j, sz


@dataclass
class NVCenter:
    temperature_k: float = 300.0
    strain_e_hz: float = 0.0             # transverse zero-field splitting E
    nitrogen14: bool = False             # include the 14N nuclear spin
    carbon13_hz: tuple = None            # (A_parallel, A_perp) of one nearby 13C
    t1: float = 5e-3                     # longitudinal relaxation (population)
    t2: float = 200e-6                   # Markovian coherence time (ensemble, Hahn-echo scale)
    t2_star: float = 1e-6                # inhomogeneous dephasing (quasi-static)
    # optical rates, 1/s (ensemble-literature typical; Tetienne et al. 2012)
    k_radiative: float = 66e6
    k_isc_ms0: float = 7.9e6
    k_isc_ms1: float = 53e6
    k_singlet_ms0: float = 2.0e6
    k_singlet_ms1: float = 0.67e6        # into EACH of ms = +1, -1

    def zfs(self, temperature_k=None):
        T = self.temperature_k if temperature_k is None else temperature_k
        return D_ZFS_300K + DD_DT * (T - 300.0)

    # ------------------------------------------------------------------------------ ground-state Hamiltonian
    def hamiltonian(self, b_tesla=(0, 0, 0), temperature_k=None, e_v_per_m=(0, 0, 0)):
        """Full ground-state Hamiltonian in rad/s, z = NV axis. Electron basis ms = +1, 0, -1 (first factor).
        e_v_per_m: electric field; it shifts D (axial part) and mixes ms = +-1 like strain (transverse part)."""
        bx, by, bz = np.broadcast_to(np.asarray(b_tesla, float), (3,)) if np.ndim(b_tesla) else (0.0, 0.0, b_tesla)
        Sx, Sy, Sz = spin_matrices(1)
        He = (self.zfs(temperature_k) * Sz @ Sz + self.strain_e_hz * (Sx @ Sx - Sy @ Sy)
              + GAMMA_E * (bx * Sx + by * Sy + bz * Sz))
        ex, ey, ez = np.asarray(e_v_per_m, float)
        He = He + D_PAR * ez * Sz @ Sz + D_PERP * (ex * (Sx @ Sx - Sy @ Sy) - ey * (Sx @ Sy + Sy @ Sx))
        nuclei = []
        if self.nitrogen14:
            nuclei.append((spin_matrices(1), A14_PAR, A14_PERP, GAMMA_14N, P14))
        if self.carbon13_hz:
            nuclei.append((spin_matrices(0.5), self.carbon13_hz[0], self.carbon13_hz[1], GAMMA_13C, 0.0))
        dims = [3] + [n[0][0].shape[0] for n in nuclei]

        def embed(op, slot):
            out = np.eye(1)
            for i, d in enumerate(dims):
                out = np.kron(out, op if i == slot else np.eye(d))
            return out

        H = embed(He, 0)
        for slot, ((Ix, Iy, Iz), apar, aperp, gn, quad) in enumerate(nuclei, start=1):
            H = H + embed(quad * Iz @ Iz - gn * (bx * Ix + by * Iy + bz * Iz), slot)
            H = H + apar * embed(Sz, 0) @ embed(Iz, slot)
            H = H + aperp * (embed(Sx, 0) @ embed(Ix, slot) + embed(Sy, 0) @ embed(Iy, slot))
        return TWO_PI * H

    def transition_frequencies(self, b_tesla, temperature_k=None, e_v_per_m=(0, 0, 0)):
        """(f_minus, f_plus): the two electron-spin ODMR resonances, exact for any field direction and strain
        (nuclear spins excluded)."""
        bare = NVCenter(temperature_k=self.temperature_k, strain_e_hz=self.strain_e_hz)
        vals, vecs = np.linalg.eigh(bare.hamiltonian(b_tesla, temperature_k, e_v_per_m))
        e = vals / TWO_PI
        ground = int(np.argmax(np.abs(vecs[1]) ** 2))                     # eigenstate closest to ms = 0
        others = [e[i] - e[ground] for i in range(3) if i != ground]
        return tuple(sorted(float(abs(x)) for x in others))

    def field_from_resonances(self, f_minus, f_plus):
        """Invert both resonances for an (approximately) axial field: (B_z [T], zero-field splitting [Hz])."""
        return (f_plus - f_minus) / (2 * GAMMA_E), 0.5 * (f_plus + f_minus)

    def field_magnitude(self, f_minus, f_plus, temperature_k=None):
        """|B| [T] from both resonances for ANY field direction (strain neglected)."""
        D = self.zfs(temperature_k)
        x = (f_plus ** 2 + f_minus ** 2 - f_plus * f_minus - D ** 2) / 3.0
        return float(np.sqrt(max(x, 0.0)) / GAMMA_E)

    def collapse_ops(self):
        """Spin-1 electron channels: isotropic T1 (kT >> h*D, so up and down rates are equal) and pure
        dephasing. With rate G for each 0 <-> +-1 jump the ms = 0 population relaxes at 3G = 1/T1."""
        ops = []
        dims_n = (3 if self.nitrogen14 else 1) * (2 if self.carbon13_hz else 1)
        eye = np.eye(dims_n)
        if self.t1:
            G = 1.0 / (3 * self.t1)
            for a, b in ((0, 1), (1, 0), (2, 1), (1, 2)):
                L = np.zeros((3, 3), complex)
                L[a, b] = np.sqrt(G)
                ops.append(np.kron(L, eye))
        if self.t2:
            tphi = solver.pure_dephasing_time(self.t1 or np.inf, self.t2)
            if np.isfinite(tphi):
                ops.append(np.kron(np.sqrt(2.0 / tphi) * spin_matrices(1)[2], eye))
        return ops

    # ------------------------------------------------------------------------------ optics (7-level model)
    # levels: 0 g(ms=0), 1 g(-1), 2 g(+1), 3 e(0), 4 e(-1), 5 e(+1), 6 singlet
    def optical_ops(self, pump_rate):
        def jump(to, frm, rate):
            L = np.zeros((7, 7), complex)
            L[to, frm] = np.sqrt(rate)
            return L
        ops = []
        for m in range(3):
            if pump_rate > 0:
                ops.append(jump(3 + m, m, pump_rate))
            ops.append(jump(m, 3 + m, self.k_radiative))
        ops.append(jump(6, 3, self.k_isc_ms0))
        ops += [jump(6, 4, self.k_isc_ms1), jump(6, 5, self.k_isc_ms1)]
        ops += [jump(0, 6, self.k_singlet_ms0), jump(1, 6, self.k_singlet_ms1), jump(2, 6, self.k_singlet_ms1)]
        return ops

    def pl_operator(self):
        """Photon emission rate operator (photons / s / centre)."""
        return self.k_radiative * np.diag([0, 0, 0, 1, 1, 1, 0]).astype(complex)

    def readout_contrast(self, pump_rate=40e6, window=300e-9):
        """Photons detected per centre (unit collection efficiency) in `window` after switching on the laser,
        for a spin initially in ms=0 and ms=-1, and the resulting optical contrast."""
        t = np.linspace(0, window, 151)
        H = np.zeros((7, 7))
        out = []
        for level in (0, 1):
            rho = np.zeros((7, 7))
            rho[level, level] = 1
            r = solver.solve(H, rho, t, c_ops=self.optical_ops(pump_rate), e_ops=[self.pl_operator()])
            y = r.expect[:, 0].real
            out.append(float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t))))
        return {"photons_ms0": out[0], "photons_ms1": out[1], "contrast": 1.0 - out[1] / out[0]}

    def cw_odmr(self, mw_freqs, b_tesla, rabi_hz=1e6, pump_rate=3e6, temperature_k=None):
        """Continuous-wave ODMR: steady-state photoluminescence (normalised to the off-resonance level) of the
        7-level optical model with a microwave drive. 14N (if enabled) gives the hyperfine triplet; the
        inhomogeneous width enters as Markovian dephasing 1/T2*."""
        f_minus, f_plus = self.transition_frequencies(b_tesla, temperature_k)
        offsets = [-A14_PAR, 0.0, A14_PAR] if self.nitrogen14 else [0.0]
        optics = self.optical_ops(pump_rate)
        for level in (1, 2):
            L = np.zeros((7, 7), complex)
            L[level, level] = np.sqrt(2.0 / self.t2_star)
            optics.append(L)
        pl = self.pl_operator()

        def signal(f, drive):
            total = 0.0
            for off in offsets:
                H = np.zeros((7, 7), complex)
                H[1, 1] = TWO_PI * (f_minus - off - f)
                H[2, 2] = TWO_PI * (f_plus + off - f)
                H[0, 1] = H[1, 0] = H[0, 2] = H[2, 0] = TWO_PI * drive / 2
                total += np.trace(pl @ solver.steady_state(H, optics)).real
            return total / len(offsets)

        ref = signal(f_minus, 0.0)
        return np.array([signal(f, rabi_hz) / ref for f in np.asarray(mw_freqs, float)])


# ---------------------------------------------------------------------------------------------- atomic clock
CLOCK_SPECIES = {
    # hyperfine clock transition (Hz), quadratic Zeeman coefficient (Hz / T^2)
    "Rb87": (6_834_682_610.904, 575.15e8),
    "Cs133": (9_192_631_770.0, 427.45e8),
}


@dataclass
class AtomicClock:
    species: str = "Rb87"
    ramsey_time: float = 5e-3
    cycle_time: float = 20e-3
    contrast: float = 0.8
    atoms: int = 100_000

    def __post_init__(self):
        if self.species not in CLOCK_SPECIES:
            raise ValueError(f"species must be one of {sorted(CLOCK_SPECIES)}")

    @property
    def frequency(self):
        return CLOCK_SPECIES[self.species][0]

    def zeeman_shift(self, b_tesla):
        return CLOCK_SPECIES[self.species][1] * b_tesla ** 2

    def fringe(self, detuning_hz):
        """Ramsey transition probability near resonance."""
        return 0.5 * (1 + self.contrast * np.cos(TWO_PI * np.asarray(detuning_hz) * self.ramsey_time))

    def qpn_allan_deviation(self, tau):
        """Quantum-projection-noise limited fractional instability for side-of-fringe interrogation."""
        return (np.sqrt(self.cycle_time / np.asarray(tau, float))
                / (TWO_PI * self.frequency * self.ramsey_time * self.contrast * np.sqrt(self.atoms)))

    def simulate_lock(self, cycles=20000, lo_drift_hz_per_s=0.0, lo_noise_hz=0.0, b_tesla=0.0, gain=0.3, seed=None):
        """Closed servo loop: alternate probes on both sides of the fringe, binomial projection noise, integrator
        correction. Returns fractional frequency error of the steered oscillator for each pair of cycles."""
        rng = np.random.default_rng(seed)
        half = 1.0 / (4 * self.ramsey_time)
        corr, lo, out = 0.0, 0.0, np.empty(cycles // 2)
        shift = self.zeeman_shift(b_tesla)
        slope = -np.pi * self.ramsey_time * self.contrast       # dP/df at +half-fringe
        for i in range(out.size):
            p = []
            for side in (+1, -1):
                lo += lo_drift_hz_per_s * self.cycle_time + lo_noise_hz * rng.standard_normal()
                det = lo - corr - shift + side * half
                p.append(rng.binomial(self.atoms, float(self.fringe(det))) / self.atoms)
            corr += gain * (p[0] - p[1]) / (2 * slope)
            out[i] = (lo - corr - shift) / self.frequency
        return out


def allan_deviation(y, dt, taus=None):
    """Overlapping Allan deviation of fractional-frequency samples spaced by dt."""
    y = np.asarray(y, float)
    phase = np.concatenate([[0.0], np.cumsum(y) * dt])
    if taus is None:
        taus = dt * 2 ** np.arange(0, int(np.log2(max(y.size // 4, 2))) + 1)
    used, dev = [], []
    for tau in taus:
        m = max(1, int(round(tau / dt)))
        if 2 * m >= phase.size:
            break
        d = phase[2 * m:] - 2 * phase[m:-m] + phase[:-2 * m]
        used.append(m * dt)
        dev.append(np.sqrt(np.mean(d ** 2) / (2 * (m * dt) ** 2)))
    return np.array(used), np.array(dev)


# ------------------------------------------------------------------------------------- Rydberg electrometer
@dataclass
class RydbergElectrometer:
    """Ladder |1> --probe--> |2> --coupling--> |3> <--RF--> |4> (defaults: 87Rb, 780 nm + 480 nm).

    A 3-level system gives EIT only; sensing a microwave field needs the 4th level (second Rydberg state),
    whose coupling splits the EIT peak by the RF Rabi frequency (Autler-Townes)."""
    rabi_probe_hz: float = 0.5e6
    rabi_coupling_hz: float = 2.0e6
    gamma_2_hz: float = 6.07e6           # intermediate-state linewidth
    gamma_3_hz: float = 10e3
    gamma_4_hz: float = 10e3
    dephasing_hz: float = 100e3          # laser + transit-time dephasing of the Rydberg states
    dipole_ea0: float = 1700.0           # RF transition dipole in e*a0: EXAMPLE value, set for your states
    lambda_probe: float = 780.24e-9
    lambda_coupling: float = 480.0e-9

    def _system(self, dp, dc, drf, rabi_rf):
        n = 4
        H = np.zeros((n, n), complex)
        H[1, 1] = -dp
        H[2, 2] = -(dp + dc)
        H[3, 3] = -(dp + dc + drf)
        for i, om in enumerate((self.rabi_probe_hz, self.rabi_coupling_hz, rabi_rf)):
            H[i, i + 1] = H[i + 1, i] = om / 2
        ops = []
        for to, frm, rate in ((0, 1, self.gamma_2_hz), (1, 2, self.gamma_3_hz), (2, 3, self.gamma_4_hz)):
            L = np.zeros((n, n), complex)
            L[to, frm] = np.sqrt(TWO_PI * rate)
            ops.append(L)
        for lvl in (2, 3):
            L = np.zeros((n, n), complex)
            L[lvl, lvl] = np.sqrt(2 * TWO_PI * self.dephasing_hz)
            ops.append(L)
        return TWO_PI * H, ops

    def absorption(self, coupling_detunings_hz, rabi_rf_hz=0.0, probe_detuning_hz=0.0, rf_detuning_hz=0.0,
                   temperature_k=0.0, velocity_classes=201):
        """Probe absorption Im(rho_12) versus coupling-laser detuning; transmission falls as it rises.
        temperature_k > 0 averages over the 1-D Maxwell velocity distribution (counter-propagating beams)."""
        dets = np.asarray(coupling_detunings_hz, float)
        if temperature_k > 0:
            mass = 1.44316060e-25                                   # 87Rb, kg
            sigma_v = np.sqrt(solver.K_BOLTZMANN * temperature_k / mass)
            # dense uniform grid near the resonant velocity classes (+-30 m/s covers the natural linewidth)
            v = np.linspace(-30.0, 30.0, int(velocity_classes))
            w = np.exp(-0.5 * (v / sigma_v) ** 2)
            w /= w.sum()
        else:
            v, w = np.array([0.0]), np.array([1.0])
        out = np.zeros(dets.size)
        for vel, weight in zip(v, w):
            dp = probe_detuning_hz - vel / self.lambda_probe
            shift_c = vel / self.lambda_coupling
            for i, dc in enumerate(dets):
                H, ops = self._system(dp, dc + shift_c, rf_detuning_hz, rabi_rf_hz)
                out[i] += weight * solver.steady_state(H, ops)[1, 0].imag
        return -out if out.sum() < 0 else out

    def autler_townes_splitting(self, detunings_hz, absorption):
        """Separation (Hz) of the two transparency windows, located as the two deepest absorption minima."""
        x, y = np.asarray(detunings_hz, float), np.asarray(absorption, float)
        idx = [i for i in range(1, y.size - 1) if y[i] <= y[i - 1] and y[i] < y[i + 1]]
        if len(idx) < 2:
            return 0.0                                              # unresolved (field below the linewidth)
        idx = sorted(sorted(idx, key=lambda i: y[i])[:2])

        def refine(i):                                              # parabolic sub-sample interpolation
            a, b, c = y[i - 1], y[i], y[i + 1]
            den = a - 2 * b + c
            return x[i] + (0.5 * (a - c) / den if den else 0.0) * (x[i + 1] - x[i])

        return float(refine(idx[1]) - refine(idx[0]))

    def rabi_from_field(self, e_field_v_per_m):
        return self.dipole_ea0 * E_CHARGE * A_BOHR * e_field_v_per_m / H_PLANCK

    def field_from_splitting(self, splitting_hz):
        """|E_RF| (V/m amplitude) = h * splitting / dipole. Valid for resonant RF and a resolved doublet."""
        return H_PLANCK * splitting_hz / (self.dipole_ea0 * E_CHARGE * A_BOHR)


def wire_field(current_a, distance_m):
    """Magnetic flux density of a long straight conductor, B = mu0 I / (2 pi r)."""
    return MU_0 * np.asarray(current_a) / (2 * np.pi * distance_m)


def current_from_field(b_tesla, distance_m):
    return np.asarray(b_tesla) * 2 * np.pi * distance_m / MU_0
