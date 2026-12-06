"""
trajectories.py
-----------------
Noisy simulation by QUANTUM TRAJECTORIES (Monte-Carlo wavefunction method)
instead of a density matrix.

A density matrix needs O(4^n) memory (dead at ~10 qubits on 8 GB). Here each
trajectory is a single pure state: O(2^n) with the dense simulator, or
O(n chi^2) with the MPS simulator. Noise becomes random events:
  * amplitude damping (T1) and pure dephasing (T2): a random Kraus operator
    is applied with probability tr(K rho K^dag), then the state is
    renormalised,
  * coherent drive error, detuning, crosstalk, ZZ: deterministic unitaries
    (exactly the same ones as the density-matrix backend, from
    noise_channel/pulse_noise.py),
  * readout error: classical bit flips at sampling time.
Averaging over trajectories reproduces the density-matrix result exactly (in
expectation); tests/test_trajectories.py checks this against the exact
backend. Statistical error shrinks like 1/sqrt(trajectories) and is reported.

Decoherence is applied lazily: each qubit accumulates idle time and its
T1/T2 channel is applied (for the total time; channels compose exactly)
just before the qubit is next touched, and at the end. This is equivalent to
the density backend's "decohere everyone after every gate" but does far
fewer jump operations.

Cost: (#trajectories) x (cost of one noisy circuit run). Choose fewer
trajectories with more shots each for a rough estimate.
"""
import numpy as np

from quantum_core._impl.core_engine import pulse_control as pc
from quantum_core._impl.core_engine import kernels
from quantum_core._impl.core_engine.statevector import QuantumState
from quantum_core._impl.core_engine.mps_engine import MPSState
from quantum_core._impl.noise_channel.pulse_noise import (
    _GATE_1Q, _GATE_2Q, _VIRTUAL, _pulse_ratio,
)

MAX_TRAJECTORIES = 5000


class _SV:
    """Dense engine adaptor."""
    def __init__(self, n, **_):
        self.qs = QuantumState(n)
        self.n = n

    def gate(self, U, qubits):
        self.qs.apply_gate(U, list(qubits))

    def jump(self, kraus, q, rng):
        self.qs.apply_kraus_jump(kraus, q, rng)

    def overlap_prob(self, ideal):
        return float(abs(np.vdot(ideal.qs.state, self.qs.state)) ** 2)

    def sample(self, k, rng):
        probs = np.abs(self.qs.state) ** 2
        cum = np.cumsum(probs)
        idx = np.minimum(np.searchsorted(cum, rng.random(k) * cum[-1]), len(cum) - 1)
        return [format(int(i), f"0{self.n}b") for i in idx]


class _MPS:
    """MPS engine adaptor (large n)."""
    def __init__(self, n, max_bond_dim=None, **_):
        self.m = MPSState(n, max_bond_dim=max_bond_dim)
        self.n = n

    def gate(self, U, qubits):
        if len(qubits) == 1:
            self.m.apply_1q(U, qubits[0])
        else:
            self.m.apply_2q(U, qubits[0], qubits[1])

    def jump(self, kraus, q, rng):
        self.m.apply_kraus_jump(kraus, q, rng)

    def overlap_prob(self, ideal):
        return float(abs(self.m.overlap(ideal.m)) ** 2)

    def sample(self, k, rng):
        counts = self.m.sample(k, seed=int(rng.integers(2 ** 31)))
        return [b for b, c in counts.items() for _ in range(c)]


def _kraus_ops(gamma, lam):
    ad = [np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
          np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]
    pd = [np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex),
          np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)]
    return ad, pd


class _Plan:
    """Circuit -> flat list of ('U', matrix, qubits) / ('T', duration, qubits)
    events, built once and replayed by every trajectory."""
    def __init__(self, circuit, model):
        n = circuit.n_qubits
        self.n = n
        self.events = []          # ('gate', U, qubits) | ('flush', qubits) | ('tick', duration)
        cache = {}

        def power(key, E, r):
            k = (key, round(r, 9))
            if k not in cache:
                cache[k] = pc.unitary_power(E, r)
            return cache[k]

        for name, q, p in circuit.ops:
            if name in _GATE_1Q:
                U = _GATE_1Q[name](p)
                if name in _VIRTUAL:
                    self.events.append(("gate", U, (q[0],)))
                    continue
                r = _pulse_ratio(name, p)
                touched = [q[0]] + [nb for nb in (q[0] - 1, q[0] + 1) if 0 <= nb < n]
                self.events.append(("flush", tuple(touched)))
                self.events.append(("gate", U, (q[0],)))
                self.events.append(("gate", power("drive", model.E_drive_pi, r), (q[0],)))
                Ex = power("xtalk", model.E_xtalk_pi, r)
                for nb in touched[1:]:
                    self.events.append(("gate", Ex, (q[0], nb)))
                self.events.append(("tick", model.t_1q_ns))
            else:
                U = _GATE_2Q[name](p)
                reps = 3 if name == "swap" else 1
                dur = model.t_2q_ns * reps
                self.events.append(("flush", tuple(q)))
                self.events.append(("gate", U, tuple(q)))
                Eh = power("drive", model.E_drive_pi, 0.5)
                for qq in q:
                    self.events.append(("gate", Eh, (qq,)))
                ang = model.zz * dur
                ZZ = np.diag(np.exp(-1j * ang / 2 * np.array([1, -1, -1, 1]))).astype(complex)
                self.events.append(("gate", ZZ, tuple(q)))
                self.events.append(("tick", dur))


def run_noisy_trajectories(circuit, model, shots=1024, trajectories=None, seed=None,
                           engine="auto", max_bond_dim=None):
    """Noisy execution with O(2^n) (or MPS) memory. Returns counts plus
    fidelity_vs_ideal (mean, with standard error over trajectories)."""
    n = circuit.n_qubits
    if engine == "auto":
        engine = "statevector" if n <= kernels.max_dense_qubits() else "mps"
    if engine not in ("statevector", "mps"):
        raise ValueError("engine must be 'auto', 'statevector' or 'mps'")
    if engine == "statevector" and n > kernels.max_dense_qubits():
        raise MemoryError(
            f"{n} qubits does not fit the dense trajectory engine on this machine "
            f"(limit {kernels.max_dense_qubits()}); use backend='mps'.")
    if trajectories is None:
        trajectories = min(shots, 100)
    trajectories = int(max(1, min(trajectories, shots, MAX_TRAJECTORIES)))
    per_traj = -(-shots // trajectories)                 # ceil

    rng = np.random.default_rng(seed)
    Eng = _SV if engine == "statevector" else _MPS
    plan = _Plan(circuit, model)

    # ideal reference state (for fidelity)
    ideal = Eng(n, max_bond_dim=max_bond_dim)
    for name, q, p in circuit.ops:
        U = (_GATE_1Q[name] if name in _GATE_1Q else _GATE_2Q[name])(p)
        ideal.gate(U, q)

    dur_cache = {}

    def kraus_for(dur):
        if dur not in dur_cache:
            g, l = model.damping_params(dur)
            dur_cache[dur] = (g, l, *_kraus_ops(g, l))
        return dur_cache[dur]

    counts, fids = {}, []
    total_drawn = 0
    for _ in range(trajectories):
        eng = Eng(n, max_bond_dim=max_bond_dim)
        pending = [0.0] * n

        def flush(qs):
            for qq in qs:
                d = pending[qq]
                if d > 0:
                    g, l, ad, pd = kraus_for(round(d, 9))
                    if g > 0:
                        eng.jump(ad, qq, rng)
                    if l > 0:
                        eng.jump(pd, qq, rng)
                    pending[qq] = 0.0

        for ev in plan.events:
            if ev[0] == "gate":
                eng.gate(ev[1], ev[2])
            elif ev[0] == "flush":
                flush(ev[1])
            else:                                        # tick: everyone idles/decoheres for dur
                for qq in range(n):
                    pending[qq] += ev[1]
        flush(range(n))

        fids.append(eng.overlap_prob(ideal))
        k = min(per_traj, shots - total_drawn)
        if k <= 0:
            continue
        for bits in eng.sample(k, rng):
            if model.readout_error > 0:
                flips = rng.random(n) < model.readout_error
                bits = "".join(str(int(b) ^ int(f)) for b, f in zip(bits, flips))
            counts[bits] = counts.get(bits, 0) + 1
        total_drawn += k

    fids = np.array(fids)
    out = {
        "backend": f"trajectories/{engine}", "shots": total_drawn, "counts": counts,
        "trajectories": trajectories,
        "fidelity_vs_ideal": float(fids.mean()),
        "fidelity_stderr": float(fids.std(ddof=1) / np.sqrt(len(fids))) if len(fids) > 1 else None,
        "noise_summary": model.summary(),
    }
    if engine == "mps":
        out["max_bond_dim_used"] = ideal.m.max_bond()
    return out
