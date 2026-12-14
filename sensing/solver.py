"""
solver.py -- Lindblad master equation with time-dependent Hamiltonians.

    d rho/dt = -i [H(t), rho] + sum_k g_k(t) ( L_k rho L_k+ - {L_k+ L_k, rho}/2 )
    H(t)     = H0 + sum_j f_j(t) H_j

hbar = 1: Hamiltonians are in rad/s (use `TWO_PI * frequency_hz`), times in seconds.
The C++ core (core_engine/native_cpp/qcore_lindblad.hpp) is used when built; otherwise the same equations are
integrated in NumPy (same results, much slower).
"""
from dataclasses import dataclass
import numpy as np
from core_engine import cpp_backend

TWO_PI = 2.0 * np.pi
H_PLANCK = 6.62607015e-34
K_BOLTZMANN = 1.380649e-23


# ---------------------------------------------------------------------------------------------- waveforms
@dataclass(frozen=True)
class Waveform:
    kind: int
    params: tuple

    def __call__(self, t):
        k, p = self.kind, self.params
        t = np.asarray(t, dtype=float)
        if k == 0:
            return np.full(t.shape, p[0])
        if k == 1:
            return p[3] + p[0] * np.cos(TWO_PI * p[1] * t + p[2])
        if k == 2:
            return p[0] * np.exp(-0.5 * ((t - p[1]) / p[2]) ** 2)
        if k == 3:
            return np.where((t >= p[1]) & (t < p[2]), p[0], 0.0)
        t0, dt, v = p[0], p[1], np.asarray(p[2:])
        return np.interp(t, t0 + dt * np.arange(v.size), v)


def constant(value=1.0):
    return Waveform(0, (float(value),))


def cosine(amplitude, freq_hz, phase=0.0, offset=0.0):
    return Waveform(1, (float(amplitude), float(freq_hz), float(phase), float(offset)))


def gaussian(amplitude, t0, sigma):
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    return Waveform(2, (float(amplitude), float(t0), float(sigma)))


def square(amplitude, t_on, t_off):
    if t_off < t_on:
        raise ValueError("t_off must be >= t_on")
    return Waveform(3, (float(amplitude), float(t_on), float(t_off)))


def sampled(values, dt, t0=0.0):
    """Linear interpolation of measured data, e.g. a recorded current or temperature trace."""
    values = np.asarray(values, dtype=float).ravel()
    if values.size < 2 or dt <= 0:
        raise ValueError("need at least two samples and dt > 0")
    return Waveform(4, (float(t0), float(dt)) + tuple(values.tolist()))


# ---------------------------------------------------------------------------------- decoherence channels
def thermal_occupation(freq_hz, temperature_k):
    if temperature_k <= 0:
        return 0.0
    x = H_PLANCK * freq_hz / (K_BOLTZMANN * temperature_k)
    return 0.0 if x > 700 else 1.0 / np.expm1(x)


def pure_dephasing_time(t1, t2):
    """1/T2 = 1/(2 T1) + 1/T_phi."""
    rate = 1.0 / t2 - 0.5 / t1
    if rate < -1e-12 / t2:
        raise ValueError("unphysical: T2 cannot exceed 2*T1")
    return np.inf if rate <= 0 else 1.0 / rate


def qubit_collapse_ops(t1=None, t2=None, temperature_k=0.0, freq_hz=0.0):
    """Markovian T1 / T2 / thermal-bath channels for a two-level system (|0> = ground).

    T2 here is the Markovian (exponential) coherence time. An inhomogeneous T2* is NOT a Lindblad channel
    (an echo refocuses it): model it with `quasi_static_ensemble` instead."""
    sm = np.array([[0, 1], [0, 0]], dtype=complex)      # |0><1|
    out = []
    n = thermal_occupation(freq_hz, temperature_k) if freq_hz else 0.0
    if t1:
        g0 = 1.0 / (t1 * (2 * n + 1))                   # so that populations relax with exactly T1
        out.append(np.sqrt(g0 * (n + 1)) * sm)
        if n > 0:
            out.append(np.sqrt(g0 * n) * sm.conj().T)
    if t2:
        tphi = pure_dephasing_time(t1 if t1 else np.inf, t2)
        if np.isfinite(tphi):
            out.append(np.sqrt(0.5 / tphi) * np.diag([1.0, -1.0]).astype(complex))
    return out


def quasi_static_ensemble(t2_star, n_nodes=41):
    """Gauss-Hermite nodes (frequency offsets in Hz) and weights for Gaussian inhomogeneous broadening with
    Ramsey envelope exp(-(t/T2*)^2)."""
    if t2_star <= 0:
        raise ValueError("t2_star must be > 0")
    x, w = np.polynomial.hermite_e.hermegauss(int(n_nodes))
    return x / (np.sqrt(2) * np.pi * t2_star), w / w.sum()


# ------------------------------------------------------------------------------------------------ solver
@dataclass
class Result:
    times: np.ndarray
    expect: np.ndarray          # (n_times, n_e_ops), or (n_sweep, n_times, n_e_ops) for a sweep
    final_state: np.ndarray     # (d, d) or (n_sweep, d, d)
    states: np.ndarray = None
    backend: str = "cpp"
    steps: int = 0
    dt: float = 0.0


def _normalise(c_ops):
    out = []
    for c in c_ops:
        if isinstance(c, tuple):
            out.append((np.ascontiguousarray(c[0], dtype=complex), c[1]))
        else:
            out.append((np.ascontiguousarray(c, dtype=complex), constant(1.0)))
    return out


def cpp_available():
    return cpp_backend.has("lindblad")


def solve(H0, rho0, tlist, H_terms=(), c_ops=(), e_ops=(), method="rk4", dt=None, tol=1e-10,
          sweep_op=None, sweep_values=None, store_states=False, backend="auto"):
    """Integrate the master equation and return a Result.

    H_terms : [(H_j, Waveform), ...]
    c_ops   : [L_k, ...] or [(L_k, Waveform rate multiplier), ...]
    sweep_op, sweep_values : solve once per value v with H0 + v*sweep_op (parallel in C++). Used for spectra
                             and for quasi-static noise averaging."""
    H0 = np.ascontiguousarray(H0, dtype=complex)
    rho0 = np.asarray(rho0, dtype=complex)
    if rho0.ndim == 1:
        rho0 = np.outer(rho0, rho0.conj())
    rho0 = np.ascontiguousarray(rho0)
    tlist = np.ascontiguousarray(tlist, dtype=float)
    terms = [(np.ascontiguousarray(h, dtype=complex), w) for h, w in H_terms]
    cops = _normalise(c_ops)
    eops = [np.ascontiguousarray(e, dtype=complex) for e in e_ops]
    if (sweep_op is None) != (sweep_values is None):
        raise ValueError("sweep_op and sweep_values must be given together")
    if backend not in ("auto", "cpp", "numpy"):
        raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
    if backend == "cpp" and not cpp_available():
        raise RuntimeError("C++ Lindblad solver not available: " + cpp_backend.info()["status"])
    use_cpp = backend != "numpy" and cpp_available()
    sv = None if sweep_values is None else np.ascontiguousarray(sweep_values, dtype=float)
    if use_cpp:
        r = cpp_backend._mod.lindblad_solve(
            H0, [(h, w.kind, list(w.params)) for h, w in terms], [(L, w.kind, list(w.params)) for L, w in cops],
            rho0, tlist, eops, 0.0 if dt is None else float(dt), method, float(tol),
            None if sweep_op is None else np.ascontiguousarray(sweep_op, dtype=complex), sv, store_states)
        squeeze = sv is None
        return Result(tlist, r["expect"][0] if squeeze else r["expect"],
                      r["final_states"][0] if squeeze else r["final_states"],
                      (r["states"][0] if squeeze else r["states"]) if store_states else None,
                      "cpp", r["steps"], r["dt"])
    values = [0.0] if sv is None else sv
    runs = [_solve_numpy(H0 if sv is None else H0 + v * np.asarray(sweep_op), rho0, tlist, terms, cops, method, dt)
            for v in values]
    states = np.array([r[0] for r in runs])
    expect = np.array([[[np.trace(e @ s) for e in eops] for s in run] for run in states], dtype=complex)
    expect = expect.reshape(len(values), tlist.size, len(eops))
    squeeze = sv is None
    return Result(tlist, expect[0] if squeeze else expect, states[0, -1] if squeeze else states[:, -1],
                  (states[0] if squeeze else states) if store_states else None, "numpy", runs[0][1], runs[0][2])


def steady_state(H, c_ops):
    """Stationary rho of a time-independent Liouvillian."""
    H = np.ascontiguousarray(H, dtype=complex)
    cops = _normalise(c_ops)
    if cpp_available():
        return cpp_backend._mod.lindblad_steady_state(H, [(L, w.kind, list(w.params)) for L, w in cops])
    d = H.shape[0]
    A = liouvillian(H, [np.sqrt(float(w(0.0))) * L for L, w in cops])
    A = A / max(np.abs(A).max(), 1e-300)
    A[0] = 0
    A[0, ::d + 1] = 1
    b = np.zeros(d * d, dtype=complex)
    b[0] = 1
    x = np.linalg.solve(A, b).reshape(d, d, order="F")
    return 0.5 * (x + x.conj().T)


def liouvillian(H, c_ops):
    """Superoperator acting on column-stacked vec(rho)."""
    d = H.shape[0]
    eye = np.eye(d)
    S = -1j * (np.kron(eye, H) - np.kron(H.T, eye))
    for L in c_ops:
        LdL = L.conj().T @ L
        S += np.kron(L.conj(), L) - 0.5 * np.kron(eye, LdL) - 0.5 * np.kron(LdL.T, eye)
    return S


def _expm(A):
    n = np.abs(A).sum(axis=0).max()
    s = max(0, int(np.ceil(np.log2(n / 0.5)))) if n > 0.5 else 0
    X = A / 2.0 ** s
    term = out = np.eye(A.shape[0], dtype=complex)
    for k in range(1, 19):
        term = term @ X / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


def _spread(H):
    d = H.shape[0]
    return np.abs(H - np.trace(H) / d * np.eye(d)).sum(axis=1).max()


def _solve_numpy(H0, rho, tlist, terms, cops, method, dt):
    d = H0.shape[0]

    def maxabs(w):
        if w.kind == 1:
            return abs(w.params[0]) + abs(w.params[3])
        if w.kind == 4:
            return max(map(abs, w.params[2:]))
        return abs(w.params[0])

    rate = _spread(H0) + sum(maxabs(w) * _spread(h) for h, w in terms) + sum(
        maxabs(w) * np.sum(np.abs(L) ** 2) for L, w in cops)
    wave_step, edges = np.inf, []
    for _, w in list(terms) + list(cops):
        if w.kind == 1 and w.params[1]:
            wave_step = min(wave_step, 1 / (40 * abs(w.params[1])))
        elif w.kind == 2:
            wave_step = min(wave_step, w.params[2] / 8)
        elif w.kind == 4:
            wave_step = min(wave_step, w.params[1])
        elif w.kind == 3:
            edges += [w.params[1], w.params[2]]
    span = tlist[-1] - tlist[0]
    if dt is None:
        dt = min(0.1 / max(rate, 1e-30), wave_step, span if span > 0 else 1.0)

    def build(t):
        H = H0.copy()
        for h, w in terms:
            H = H + float(w(t)) * h
        return H, [np.sqrt(max(float(w(t)), 0.0)) * L for L, w in cops]

    def rhs(t, r):
        H, Ls = build(t)
        Heff = H - 0.5j * sum((L.conj().T @ L for L in Ls), np.zeros((d, d), complex))
        A = -1j * Heff @ r
        out = A + A.conj().T
        for L in Ls:
            out = out + L @ r @ L.conj().T
        return out

    states, now, steps, edges = [rho.copy()], tlist[0], 0, sorted(edges)
    r = rho.copy()
    for target in tlist[1:]:
        while now < target:
            stop = min([e for e in edges if e > now + 1e-18 and e < target], default=target)
            n = max(1, int(np.ceil((stop - now) / dt - 1e-9)))
            h = (stop - now) / n
            for s in range(n):
                t0 = now + s * h
                if method == "krylov":
                    H, Ls = build(t0 + h / 2)
                    r = (_expm(h * liouvillian(H, Ls)) @ r.reshape(-1, order="F")).reshape(d, d, order="F")
                else:
                    k1 = rhs(t0 + h * 1e-9, r)
                    k2 = rhs(t0 + h / 2, r + h / 2 * k1)
                    k3 = rhs(t0 + h / 2, r + h / 2 * k2)
                    k4 = rhs(t0 + h * (1 - 1e-9), r + h * k3)
                    r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                steps += 1
            now = stop
        states.append(r.copy())
    return states, steps, dt
