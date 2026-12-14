"""
measurement_channel.py
------------------------
Converts ideal statevector probabilities into real-hardware-style
"shot counts" (e.g. {'00': 512, '11': 512} instead of exact probabilities).

Upgrade: uses a LOCAL random generator, so a `seed` gives reproducible
counts without silently re-seeding NumPy's global RNG (the old version's
np.random.seed(seed) changed random behaviour everywhere else in the
program). Counting is vectorised, and you can measure a subset of qubits.
"""

import numpy as np


def measure_shots(state, n_qubits, shots=1024, seed=None, qubits=None, rng=None):
    """Sample `shots` measurement outcomes.

    qubits : optional list of qubit indices; the returned bitstrings then
             contain only those qubits (in the order given) = marginal counts.
    rng    : optional numpy Generator; otherwise one is built from `seed`.
    """
    if shots < 1:
        raise ValueError("shots must be >= 1")
    rng = rng if rng is not None else np.random.default_rng(seed)
    probs = np.abs(np.asarray(state)) ** 2
    probs = probs / probs.sum()
    outcomes = rng.choice(len(probs), size=shots, p=probs)
    if qubits is None:
        values, freq = np.unique(outcomes, return_counts=True)
        return {format(int(v), f"0{n_qubits}b"): int(c) for v, c in zip(values, freq)}
    for q in qubits:
        if not 0 <= q < n_qubits:
            raise ValueError(f"qubit {q} out of range")
    sub = np.zeros(len(outcomes), dtype=np.int64)
    for q in qubits:
        sub = (sub << 1) | ((outcomes >> (n_qubits - 1 - q)) & 1)
    values, freq = np.unique(sub, return_counts=True)
    return {format(int(v), f"0{len(qubits)}b"): int(c) for v, c in zip(values, freq)}


# =====================================================================================================================
# v3.3  READOUT ERROR MITIGATION  (confusion-matrix calibration, matrix inversion, Iterative Bayesian Unfolding)
# NumPy only.  Works on counts dictionaries from any source (this simulator, or a real QPU in a lab).
#
# Convention: A[i, j] = P(read i | true j)  (columns sum to 1).  Per qubit  A_q = [[1-p01, p10], [p01, 1-p10]]  with
# p01 = P(read 1 | prepared 0), p10 = P(read 0 | prepared 1).  Bitstring character k <-> qubit `qubits[k]`; the
# engine's own counts are qubit-0-first (reversed=False); pass reversed=True for Qiskit-style (highest bit first) keys.
# =====================================================================================================================

def apply_readout_error(counts, p01, p10, seed=None):
    """Corrupt ideal `counts` with independent per-qubit assignment errors (p01 / p10 scalars or per-qubit lists).
    Returns new counts with the same number of shots. Keys are bitstrings, character k = qubit k."""
    rng = np.random.default_rng(seed)
    if not counts:
        return {}
    n = len(next(iter(counts)))
    p01 = np.broadcast_to(np.asarray(p01, dtype=float), (n,))
    p10 = np.broadcast_to(np.asarray(p10, dtype=float), (n,))
    if ((p01 < 0) | (p01 > 1) | (p10 < 0) | (p10 > 1)).any():
        raise ValueError("error probabilities must lie in [0, 1]")
    out = {}
    for key, c in counts.items():
        if len(key) != n:
            raise ValueError("inconsistent bitstring lengths")
        bits = np.array([int(ch) for ch in key], dtype=np.uint8)
        flip_p = np.where(bits == 0, p01, p10)
        flips = rng.random((int(c), n)) < flip_p
        noisy = bits ^ flips.astype(np.uint8)
        words = noisy @ (1 << np.arange(n - 1, -1, -1))
        vals, freq = np.unique(words, return_counts=True)
        for v, f in zip(vals, freq):
            k = format(int(v), f"0{n}b")
            out[k] = out.get(k, 0) + int(f)
    return out


def _counts_to_vector(counts, n, reverse=False):
    v = np.zeros(1 << n)
    for key, c in counts.items():
        if len(key) != n:
            raise ValueError(f"bitstring '{key}' does not have {n} bits")
        k = key[::-1] if reverse else key
        v[int(k, 2)] += c
    return v


def _vector_to_dict(v, n, reverse=False, cutoff=0.0):
    out = {}
    for i in np.nonzero(v > cutoff)[0]:
        k = format(int(i), f"0{n}b")
        out[k[::-1] if reverse else k] = float(v[i])
    return out


def _apply_axis(v, M, axis, n):
    """v (length 2^n) viewed as an n-axis tensor; multiply M (2x2) along `axis` (axis 0 = leftmost bit)."""
    t = v.reshape((2,) * n)
    t = np.moveaxis(np.tensordot(M, t, axes=([1], [axis])), 0, axis)
    return t.reshape(-1)


def project_to_simplex(v):
    """Euclidean projection onto the probability simplex (Held et al. / Duchi 2008): the closest valid distribution
    to a possibly negative quasi-probability vector."""
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return v
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    rho = np.nonzero(u - css / (np.arange(len(u)) + 1) > 0)[0][-1]
    theta = css[rho] / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


class ReadoutCalibration:
    """Readout-assignment model + mitigation.

        cal = ReadoutCalibration.from_tensor_counts(zeros_counts, ones_counts)      # 2 calibration circuits
        cal = ReadoutCalibration.from_full_counts({'000': counts, ..., '111': counts})  # 2^n circuits (captures correlations)
        cal = ReadoutCalibration.from_rates(p01=[...], p10=[...])
        mitigated = cal.mitigate(raw_counts, method='ibu')       # 'ibu' | 'inverse' | 'lstsq'
    """

    def __init__(self, n, single=None, full=None, reverse=False):
        if (single is None) == (full is None):
            raise ValueError("give exactly one of single (per-qubit 2x2 list) or full (2^n x 2^n matrix)")
        self.n, self.reverse = int(n), bool(reverse)
        self.single, self.full = single, full
        if single is not None:
            if len(single) != n:
                raise ValueError("need one 2x2 matrix per qubit")
            for A in single:
                A = np.asarray(A, dtype=float)
                if A.shape != (2, 2) or not np.allclose(A.sum(axis=0), 1.0, atol=1e-9) or (A < -1e-12).any():
                    raise ValueError("each per-qubit assignment matrix must be column-stochastic")
            self.single = [np.asarray(A, dtype=float) for A in single]
        else:
            full = np.asarray(full, dtype=float)
            if full.shape != (1 << n, 1 << n) or not np.allclose(full.sum(axis=0), 1.0, atol=1e-9):
                raise ValueError("full assignment matrix must be (2^n, 2^n) and column-stochastic")
            self.full = full

    # ---- constructors ----------------------------------------------------------------------------------------
    @classmethod
    def from_rates(cls, p01, p10, n=None, reverse=False):
        p01 = np.atleast_1d(np.asarray(p01, dtype=float)); p10 = np.atleast_1d(np.asarray(p10, dtype=float))
        n = n or max(len(p01), len(p10))
        p01 = np.broadcast_to(p01, (n,)); p10 = np.broadcast_to(p10, (n,))
        return cls(n, single=[np.array([[1 - a, b], [a, 1 - b]]) for a, b in zip(p01, p10)], reverse=reverse)

    @classmethod
    def from_tensor_counts(cls, counts_prepared_0, counts_prepared_1, reverse=False):
        """Two calibration circuits (all |0> and all |1>) -> independent per-qubit assignment matrices."""
        n = len(next(iter(counts_prepared_0)))
        s0, s1 = sum(counts_prepared_0.values()), sum(counts_prepared_1.values())
        p01 = np.zeros(n); p10 = np.zeros(n)
        for key, c in counts_prepared_0.items():
            k = key[::-1] if reverse else key
            p01 += c * np.array([int(ch) for ch in k])
        for key, c in counts_prepared_1.items():
            k = key[::-1] if reverse else key
            p10 += c * (1 - np.array([int(ch) for ch in k]))
        return cls.from_rates(p01 / s0, p10 / s1, n=n, reverse=reverse)

    @classmethod
    def from_full_counts(cls, counts_by_prepared, reverse=False):
        """counts_by_prepared: {prepared bitstring: counts} for all 2^n basis states -> full confusion matrix."""
        n = len(next(iter(counts_by_prepared)))
        if len(counts_by_prepared) != 1 << n:
            raise ValueError("need calibration counts for all 2^n basis states")
        A = np.zeros((1 << n, 1 << n))
        for prep, counts in counts_by_prepared.items():
            j = int(prep[::-1] if reverse else prep, 2)
            A[:, j] = _counts_to_vector(counts, n, reverse) / sum(counts.values())
        return cls(n, full=A, reverse=reverse)

    @classmethod
    def calibrate(cls, runner, n, mode="tensor", reverse=False):
        """runner(prepared_bitstring) -> counts dict (a QPU job, or simulated_readout_runner). mode 'tensor'|'full'."""
        if mode == "tensor":
            return cls.from_tensor_counts(runner("0" * n), runner("1" * n), reverse=reverse)
        if mode == "full":
            return cls.from_full_counts({format(i, f"0{n}b"): runner(format(i, f"0{n}b")) for i in range(1 << n)},
                                        reverse=reverse)
        raise ValueError("mode must be 'tensor' or 'full'")

    # ---- matrices ----------------------------------------------------------------------------------------------
    def assignment_matrix(self):
        if self.full is not None:
            return self.full.copy()
        A = np.array([[1.0]])
        for Aq in self.single:
            A = np.kron(A, Aq)
        return A

    def _fwd(self, v):
        if self.full is not None:
            return self.full @ v
        for q, Aq in enumerate(self.single):
            v = _apply_axis(v, Aq, q, self.n)
        return v

    def _adj(self, v):
        if self.full is not None:
            return self.full.T @ v
        for q, Aq in enumerate(self.single):
            v = _apply_axis(v, Aq.T, q, self.n)
        return v

    def _inv(self, v):
        if self.full is not None:
            return np.linalg.solve(self.full, v)
        for q, Aq in enumerate(self.single):
            v = _apply_axis(v, np.linalg.inv(Aq), q, self.n)
        return v

    # ---- mitigation ----------------------------------------------------------------------------------------------
    def mitigate(self, counts, method="ibu", iterations=200, tol=1e-12, return_vector=False, project=True):
        """Mitigated quasi-counts (floats, same total as the input).
        method 'ibu'    : Iterative Bayesian Unfolding (Richardson-Lucy / EM): stays non-negative, never needs A^-1.
               'inverse': exact A^-1 (tensor-product inverse); may be negative -> projected onto the simplex if project.
               'lstsq'  : least-squares on the simplex (inverse followed by Euclidean projection).
        """
        shots = float(sum(counts.values()))
        if shots <= 0:
            raise ValueError("empty counts")
        d = _counts_to_vector(counts, self.n, self.reverse) / shots
        info = {"method": method}
        if method == "ibu":
            if iterations < 1:
                raise ValueError("iterations must be >= 1")
            t = np.full_like(d, 1.0 / len(d))
            for it in range(1, iterations + 1):
                pred = self._fwd(t)
                ratio = np.divide(d, pred, out=np.zeros_like(d), where=pred > 0)
                new = t * self._adj(ratio)
                delta = float(np.abs(new - t).sum())
                t = new
                if delta < tol:
                    break
            info.update(iterations=it, final_step=delta)
            p = t
        elif method in ("inverse", "lstsq"):
            p = self._inv(d)
            info["min_quasi_probability"] = float(p.min())
            if project or method == "lstsq":
                p = project_to_simplex(p)
        else:
            raise ValueError("method must be 'ibu', 'inverse' or 'lstsq'")
        p = p / p.sum() if p.sum() > 0 else p
        if return_vector:
            return p, info
        out = _vector_to_dict(p * shots, self.n, self.reverse, cutoff=1e-12)
        return out

    def mitigate_expectation(self, counts, observable, method="ibu", **kw):
        """<product of Z on the qubits in `observable`> after mitigation. observable: iterable of qubit indices.
        (For the tensor model without projection this is exact and needs no unfolding: see `expectation_inverse`.)"""
        p, _ = self.mitigate(counts, method=method, return_vector=True, **kw)
        z = np.ones(1 << self.n)
        for i in range(1 << self.n):
            bits = format(i, f"0{self.n}b")
            bits = bits[::-1] if self.reverse else bits
            z[i] = (-1) ** sum(int(bits[q]) for q in observable)
        return float(z @ p)

    def expectation_inverse(self, counts, observable):
        """Unbiased <Z...Z> estimator: divide the raw expectation by prod (1 - p01_q - p10_q) (tensor model only)."""
        if self.single is None:
            raise ValueError("closed form needs the tensor (per-qubit) model")
        shots = float(sum(counts.values()))
        raw = 0.0
        for key, c in counts.items():
            k = key[::-1] if self.reverse else key
            raw += c * (-1) ** sum(int(k[q]) for q in observable)
        raw /= shots
        scale = 1.0
        for q in observable:
            Aq = self.single[q]
            scale *= (Aq[0, 0] + Aq[1, 1] - 1.0)           # = 1 - p01 - p10
        return raw / scale


def simulated_readout_runner(p01, p10, shots=20000, seed=0):
    """Stand-in for hardware: runner(prepared_bitstring) -> counts with independent assignment errors."""
    state = {"i": 0}

    def run(prep):
        state["i"] += 1
        return apply_readout_error({prep: shots}, p01, p10, seed=seed + state["i"])
    return run
