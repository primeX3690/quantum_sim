"""
signal_processor.py -- photon counts -> physical quantities.

    PhotonModel              mean detected photons versus spin state
    BayesianFieldEstimator   sequential grid posterior, adaptive choice of the next measurement
    fisher_information, cramer_rao_std, sensitivity, quantum_fisher_information
    HarmonicKalman, ScalarKalman                                     tracking and drift
    confusion_matrix, unfold_counts                                  readout-error mitigation
    load_shot_counts, estimate_from_shot_counts                      measured (hardware) data

    python -m sensing.signal_processor counts.csv --rabi 2e7 --bright 1000 --dark 700
"""
import argparse
import csv
import json
from dataclasses import dataclass
import numpy as np
from sensing import protocols
from sensing.sensors import GAMMA_E, DD_DT, D_ZFS_300K


@dataclass
class PhotonModel:
    bright: float            # mean photons per shot for |0>
    dark: float              # mean photons per shot for |1>

    def mean(self, p1, shots=1):
        return shots * (self.bright - (self.bright - self.dark) * p1)

    def p1(self, counts, shots):
        return (self.bright - np.asarray(counts, float) / shots) / (self.bright - self.dark)


# ------------------------------------------------------------------------------------------- Bayesian
class BayesianFieldEstimator:
    """Grid posterior over one unknown x (a detuning in Hz, or a field).

    model(x_array, setting) -> P(|1>) for each grid point; `setting` is whatever the model needs (for Ramsey
    a (tau, phase) tuple). Counts are Poisson. The grid must resolve the narrowest likelihood feature."""

    def __init__(self, grid, model, photons, prior=None):
        self.grid = np.asarray(grid, float)
        self.model, self.photons = model, photons
        self._cache = {}
        self.reset(prior)

    def reset(self, prior=None):
        p = np.ones(self.grid.size) if prior is None else np.asarray(prior, float)
        with np.errstate(divide="ignore"):
            self.log_post = np.log(p / p.sum())
        self.history = []

    def _p1(self, setting):
        if setting not in self._cache:
            self._cache[setting] = self.model(self.grid, setting)
        return self._cache[setting]

    @property
    def posterior(self):
        p = np.exp(self.log_post - self.log_post.max())
        return p / p.sum()

    def update(self, setting, counts, shots):
        mu = np.maximum(self.photons.mean(self._p1(setting), shots), 1e-12)
        self.log_post = self.log_post + counts * np.log(mu) - mu
        self.log_post -= self.log_post.max()
        self.history.append((setting, float(counts), float(shots)))
        return self

    def mean(self):
        return float(np.dot(self.posterior, self.grid))

    def std(self):
        p = self.posterior
        m = np.dot(p, self.grid)
        return float(np.sqrt(max(np.dot(p, (self.grid - m) ** 2), 0.0)))

    def map(self):
        return float(self.grid[int(np.argmax(self.log_post))])

    def reduced_chi2(self):
        """Goodness of fit at the MAP point. >> 1 means the model cannot explain the data (lost lock,
        field outside the grid, fault transient)."""
        i = int(np.argmax(self.log_post))
        chi = [(c - self.photons.mean(self._p1(s)[i], n)) ** 2 / self.photons.mean(self._p1(s)[i], n)
               for s, c, n in self.history]
        return float(np.sum(chi) / max(len(chi) - 1, 1))

    def choose_setting(self, candidates, shots):
        """Candidate with the largest expected information gain, I ~ log(1 + Var_post[mu] / E_post[mu]) / 2.
        This stays valid for a multi-modal posterior (short times first, long times once unambiguous)."""
        p = self.posterior
        best, best_gain = None, -1.0
        for s in candidates:
            mu = self.photons.mean(self._p1(s), shots)
            m = np.dot(p, mu)
            gain = 0.5 * np.log1p(np.dot(p, (mu - m) ** 2) / m)
            if gain > best_gain:
                best, best_gain = s, gain
        return best


# ------------------------------------------------------------------------------------- Fisher / bounds
def fisher_information(model, x, settings, shots, photons, step=1.0):
    """Classical Fisher information of Poisson photon counts about x, summed over `settings`."""
    total = 0.0
    shots = np.broadcast_to(np.asarray(shots, float), (len(settings),))
    for s, n in zip(settings, shots):
        mu = photons.mean(model(np.asarray(x, float), s), n)
        dmu = (photons.mean(model(np.asarray(x + step, float), s), n)
               - photons.mean(model(np.asarray(x - step, float), s), n)) / (2 * step)
        total += float(dmu ** 2 / mu)
    return total


def cramer_rao_std(fisher):
    """Smallest standard deviation any unbiased estimator can reach."""
    return np.inf if fisher <= 0 else float(1.0 / np.sqrt(fisher))


def sensitivity(std, measurement_time):
    """eta = sigma * sqrt(T)  [unit / sqrt(Hz)]."""
    return float(std * np.sqrt(measurement_time))


def quantum_fisher_information(rho, drho, tol=1e-12):
    """F_Q = sum 2 |<i|drho|j>|^2 / (l_i + l_j): the bound over ALL possible measurements."""
    lam, V = np.linalg.eigh(rho)
    M = V.conj().T @ drho @ V
    den = lam[:, None] + lam[None, :]
    mask = den > tol
    return float(np.sum(2 * np.abs(M[mask]) ** 2 / den[mask]).real)


def spin_projection_limit(tau, overhead=0.0, t2_star=np.inf, n_spins=1, gamma=GAMMA_E):
    """Fundamental Ramsey sensitivity [T/sqrt(Hz)] with perfect readout:
    eta = sqrt(tau + overhead) / (2 pi gamma tau sqrt(N) exp(-(tau/T2*)^2))."""
    return float(np.sqrt(tau + overhead) / (2 * np.pi * gamma * tau * np.sqrt(n_spins)
                                            * np.exp(-(tau / t2_star) ** 2)))


# ------------------------------------------------------------------------------------------- tracking
class HarmonicKalman:
    """Kalman filter for x(t) = dc + sum_h [a_h cos(2 pi f_h t) + b_h sin(2 pi f_h t)] with random-walk
    coefficients. Used to predict where the resonance will be and to smooth the decoded waveform."""

    def __init__(self, freqs_hz, prior_std, process_std):
        self.freqs = np.asarray(freqs_hz, float)
        n = 1 + 2 * self.freqs.size
        self.x = np.zeros(n)
        self.prior = np.broadcast_to(np.asarray(prior_std, float), (n,)) ** 2
        self.q = np.broadcast_to(np.asarray(process_std, float), (n,)) ** 2
        self.P = np.diag(self.prior)

    def _h(self, t):
        w = 2 * np.pi * self.freqs * t
        return np.concatenate([[1.0], np.stack([np.cos(w), np.sin(w)], axis=1).ravel()])

    def predict(self, t):
        h = self._h(t)
        return float(h @ self.x), float(h @ self.P @ h)

    def update(self, t, z, var):
        """Fold in one measurement; returns the normalised innovation squared (large = model violation)."""
        self.P[np.diag_indices_from(self.P)] += self.q
        h = self._h(t)
        s = float(h @ self.P @ h) + var
        nu = z - float(h @ self.x)
        K = self.P @ h / s
        self.x = self.x + K * nu
        I = np.eye(self.x.size) - np.outer(K, h)
        self.P = I @ self.P @ I.T + var * np.outer(K, K)          # Joseph form: stays positive
        return nu * nu / s

    def reset(self):
        self.x[:] = 0
        self.P = np.diag(self.prior)

    def amplitudes(self):
        """{0: dc, frequency: (amplitude, phase)}"""
        out = {0.0: float(self.x[0])}
        for i, f in enumerate(self.freqs):
            a, b = self.x[1 + 2 * i], self.x[2 + 2 * i]
            out[float(f)] = (float(np.hypot(a, b)), float(np.arctan2(-b, a)))
        return out


class ScalarKalman:
    """Random-walk tracker for a slowly drifting quantity (zero-field splitting / temperature)."""

    def __init__(self, x0, p0, q):
        self.x, self.P, self.q = float(x0), float(p0), float(q)

    def update(self, z, var):
        self.P += self.q
        k = self.P / (self.P + var)
        self.x += k * (z - self.x)
        self.P *= 1 - k
        return self.x


def temperature_from_zfs(d_hz):
    return 300.0 + (d_hz - D_ZFS_300K) / DD_DT


# ---------------------------------------------------------------------------------- readout mitigation
def confusion_matrix(calibration_counts):
    """calibration_counts[i][j] = times state i was prepared and j was read. Returns M[j, i] = P(read j | i)."""
    C = np.asarray(calibration_counts, float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or np.any(C < 0) or np.any(C.sum(axis=1) <= 0):
        raise ValueError("need a square table of non-negative counts with every state prepared")
    return (C / C.sum(axis=1, keepdims=True)).T


def unfold_counts(observed, matrix, method="ibu", iterations=500):
    """Estimate true outcome probabilities from observed counts.
    'ibu': iterative Bayesian unfolding (always a valid distribution). 'lsq': least squares constrained to the
    probability simplex."""
    y = np.asarray(observed, float)
    y = y / y.sum()
    M = np.asarray(matrix, float)
    p = np.full(M.shape[1], 1.0 / M.shape[1])
    if method == "ibu":
        for _ in range(iterations):
            pred = np.maximum(M @ p, 1e-300)
            p = p * (M.T @ (y / pred))
        return p / p.sum()
    if method != "lsq":
        raise ValueError("method must be 'ibu' or 'lsq'")
    step = 1.0 / np.linalg.norm(M, 2) ** 2
    for _ in range(iterations * 4):
        v = p - step * (M.T @ (M @ p - y))
        u = np.sort(v)[::-1]                                    # Euclidean projection onto the simplex
        css = np.cumsum(u) - 1
        rho = np.nonzero(u - css / np.arange(1, u.size + 1) > 0)[0][-1]
        p = np.maximum(v - css[rho] / (rho + 1), 0)
    return p


# ------------------------------------------------------------------------------------- measured data
def load_shot_counts(path):
    """CSV with header  tau_s,phase_rad,counts,shots  (one row per setting)."""
    rows = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(line for line in fh if not line.startswith("#"))
        missing = {"tau_s", "phase_rad", "counts", "shots"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing column(s): {sorted(missing)}")
        for i, r in enumerate(reader, start=2):
            tau, ph, c, n = (float(r[k]) for k in ("tau_s", "phase_rad", "counts", "shots"))
            if not (np.isfinite([tau, ph, c, n]).all() and tau >= 0 and c >= 0 and n > 0):
                raise ValueError(f"invalid values in data row {i}")
            rows.append((tau, ph, c, n))
    if not rows:
        raise ValueError("no data rows")
    return rows


def estimate_from_shot_counts(rows, photons, rabi_hz, span_hz=15e6, points=6001, t2_star=np.inf,
                              offsets_hz=(0.0,)):
    """Detuning and field from measured Ramsey counts. bright / dark, Rabi frequency and T2* must come from
    a calibration of the SAME setup."""
    est = BayesianFieldEstimator(
        np.linspace(-span_hz, span_hz, points),
        lambda d, s: protocols.ramsey_probability(d, s[0], rabi_hz, s[1], t2_star=t2_star, offsets_hz=offsets_hz),
        photons)
    for tau, phase, counts, shots in rows:
        est.update((tau, phase), counts, shots)
    return {"detuning_hz": est.mean(), "detuning_std_hz": est.std(), "field_offset_t": est.mean() / GAMMA_E,
            "field_std_t": est.std() / GAMMA_E, "reduced_chi2": est.reduced_chi2(),
            "at_grid_edge": bool(abs(est.map()) > 0.98 * span_hz)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Decode Ramsey photon counts into a field offset")
    ap.add_argument("csv")
    ap.add_argument("--rabi", type=float, required=True, help="Rabi frequency, Hz")
    ap.add_argument("--bright", type=float, required=True, help="photons/shot for ms=0")
    ap.add_argument("--dark", type=float, required=True, help="photons/shot for ms=+-1")
    ap.add_argument("--span", type=float, default=15e6, help="search range, Hz")
    ap.add_argument("--t2star", type=float, default=np.inf)
    ap.add_argument("--n14", action="store_true", help="include the 14N hyperfine triplet")
    a = ap.parse_args(argv)
    off = (-2.16e6, 0.0, 2.16e6) if a.n14 else (0.0,)
    print(json.dumps(estimate_from_shot_counts(load_shot_counts(a.csv), PhotonModel(a.bright, a.dark), a.rabi,
                                               a.span, t2_star=a.t2star, offsets_hz=off), indent=2))


if __name__ == "__main__":
    main()
