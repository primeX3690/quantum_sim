"""
kraus.py
---------
Hardware-style noise for the from-scratch engine: Kraus channels, T1/T2
thermal relaxation, depolarizing noise, readout error, a gate-level NoiseModel
and two exact/scalable simulators.

Channels (all return a list of Kraus matrices, trace preserving):
    depolarizing(lam, nq)              rho -> (1-lam) rho + lam I/d
    depolarizing_from_gate_error(r,nq) lam chosen so the AVERAGE gate infidelity is r
    bit_flip, phase_flip, bit_phase_flip, pauli_channel
    amplitude_damping(gamma), phase_damping(lam), generalized_amplitude_damping
    thermal_relaxation(t1, t2, t, p_excited)   T1/T2 over a duration t
    compose(a, b), is_cptp(ops), average_gate_fidelity(ops, U)

Readout:  ReadoutError(p01, p10)  (p01 = P(read 1|true 0), p10 = P(read 0|true 1))
          apply to counts / probabilities, and `mitigate` via the inverse confusion matrix.

NoiseModel: gate errors + per-qubit T1/T2 with an ASAP schedule (idle qubits
          relax while they wait) + readout error. Presets and a loader for the
          calibration JSON used elsewhere in this project.

Simulation:  run_noisy_kraus(circuit, model, shots, method="auto")
    "density"     exact density matrix, n <= 11 qubits (4^n memory)
    "trajectory"  statevector Monte-Carlo, same physics, 2^n memory

Presets: ibm_fez, ibm_marrakesh, ionq_forte_enterprise, qpiai_indus_25q come from
noise_channel/hardware_presets.json (verified figures, used exactly as written).
"Noise presets calibrated from official public hardware datasheets and IBM Quantum
backend telemetry."  ``ideal`` and ``noisy_nisq`` are NOT hardware: ``ideal`` is
noiseless and ``noisy_nisq`` is a synthetic stress-test. ``ibm_like`` / ``ionq_like``
are kept as aliases of ibm_fez / ionq_forte_enterprise.

Honest scope: the verified figures are one MEDIAN/datasheet number per device, not
per-qubit data -- load real calibration dumps with NoiseModel.from_calibration() for
qubit-resolved work. Gate errors (depolarizing, = RB average infidelity) AND T1/T2
relaxation over the gate duration are both applied, as requested; since a published
RB error already contains some decoherence, this slightly over-counts it.
Two backends compute the same physics: NumPy (reference) and C++/Eigen/OpenMP
(core_engine/native_cpp), selected with engine="auto"|"numpy"|"cpp".
"""
import itertools
import os
import numpy as np
from core_engine import guards

from noise_channel.hardware_presets import load_presets, CALIBRATION_STATEMENT

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULIS = {"I": I2, "X": X, "Y": Y, "Z": Z}
MAX_DENSITY_QUBITS = 11


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------
def _pauli_ops(nq):
    labels = ["".join(p) for p in itertools.product("IXYZ", repeat=nq)]
    mats = []
    for lab in labels:
        m = np.array([[1]], dtype=complex)
        for c in lab:
            m = np.kron(m, _PAULIS[c])
        mats.append(m)
    return labels, mats


def pauli_channel(probs, nq=1):
    """probs: dict label->probability (e.g. {'X':0.01,'Z':0.02}); identity gets the rest."""
    labels, mats = _pauli_ops(nq)
    unknown = set(probs) - set(labels)
    if unknown:                       # silently dropping a label produced a non-CPTP channel
        raise ValueError(f"unknown Pauli label(s) {sorted(unknown)} for {nq} qubit(s)")
    if not all(np.isfinite(p) for p in probs.values()):
        raise ValueError("Pauli probabilities must be finite")
    total = sum(probs.values())
    if total > 1 + 1e-12 or any(p < 0 for p in probs.values()):
        raise ValueError("Pauli probabilities must be >= 0 and sum to <= 1")
    ident = "I" * nq
    ops = []
    for lab, m in zip(labels, mats):
        p = probs.get(lab, 0.0) + (1 - total if lab == ident else 0.0)
        if p > 0:
            ops.append(np.sqrt(p) * m)
    return ops


def depolarizing(lam, nq=1):
    """rho -> (1-lam) rho + lam I/2^nq,  0 <= lam <= 4^nq/(4^nq-1)."""
    d2 = 4 ** nq
    if not 0 <= lam <= d2 / (d2 - 1) + 1e-12:
        raise ValueError(f"depolarizing parameter must be in [0, {d2 / (d2 - 1):.4f}]")
    ident = "I" * nq
    probs = {lab: lam / d2 for lab in _pauli_ops(nq)[0] if lab != ident}
    return pauli_channel(probs, nq)


def depolarizing_from_gate_error(error, nq=1, engine="auto"):
    """Depolarizing channel whose average gate infidelity equals `error`
    (the number randomized benchmarking / calibration data reports)."""
    d = 2 ** nq
    cb = _resolve_engine(engine) if nq <= 3 else None
    if cb is not None:
        lam = error * d / (d - 1)
        d2 = 4 ** nq
        if not 0 <= lam <= d2 / (d2 - 1) + 1e-12:
            raise ValueError(f"depolarizing parameter must be in [0, {d2 / (d2 - 1):.4f}]")
        return cb.depolarizing_kraus(float(lam), int(nq))
    return depolarizing(error * d / (d - 1), nq)


def bit_flip(p):
    return pauli_channel({"X": p})


def phase_flip(p):
    return pauli_channel({"Z": p})


def bit_phase_flip(p):
    return pauli_channel({"Y": p})


def amplitude_damping(gamma):
    return generalized_amplitude_damping(gamma, 0.0)


def phase_damping(lam):
    if not 0 <= lam <= 1:
        raise ValueError("lambda must be in [0, 1]")
    return [np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex),
            np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)]


def generalized_amplitude_damping(gamma, p_excited=0.0):
    """Relaxation toward a thermal state with excited-state population p_excited."""
    if not (0 <= gamma <= 1 and 0 <= p_excited <= 1):
        raise ValueError("gamma and p_excited must be in [0, 1]")
    g, pe = gamma, p_excited
    ops = [np.sqrt(1 - pe) * np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex),
           np.sqrt(1 - pe) * np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex),
           np.sqrt(pe) * np.array([[np.sqrt(1 - g), 0], [0, 1]], dtype=complex),
           np.sqrt(pe) * np.array([[0, 0], [np.sqrt(g), 0]], dtype=complex)]
    return [K for K in ops if np.abs(K).max() > 0]


def compose(first, second):
    """Channel 'first' followed by channel 'second' (Kraus lists)."""
    return [B @ A for A in first for B in second]


def _cpp():
    """The C++ core module (or None). Imported lazily so kraus.py works without it."""
    if os.environ.get("QCORE_CPP", "1") == "0":
        return None
    try:
        from core_engine import cpp_backend
    except Exception:
        return None
    return cpp_backend if cpp_backend.available() and cpp_backend.has("noise") else None


def _resolve_engine(engine):
    """'auto' -> C++ when available else NumPy; 'cpp' -> C++ or error; 'numpy' -> NumPy."""
    if engine not in ("auto", "numpy", "cpp"):
        raise ValueError("engine must be 'auto', 'numpy' or 'cpp'")
    if engine == "numpy":
        return None
    cb = _cpp()
    if cb is None and engine == "cpp":
        raise RuntimeError("C++ noise backend requested but not available")
    return cb


def thermal_relaxation(t1, t2, t, p_excited=0.0, engine="auto"):
    """T1/T2 relaxation over duration t (same time unit for all three).
    Populations relax toward p_excited as exp(-t/T1), coherences decay as exp(-t/T2).
    Requires T2 <= 2*T1 (physical). Returns a 1-qubit Kraus list.
    Evaluated with expm1 so the tiny gamma / dephasing values of long-lived qubits
    (e.g. trapped ions, t/T1 ~ 1e-8) keep full double precision."""
    if not t >= 0:
        raise ValueError("duration must be >= 0")
    if not (t1 > 0 and t2 > 0):
        raise ValueError("T1 and T2 must be positive")
    if not 0 <= p_excited <= 1:
        raise ValueError("p_excited must be in [0, 1]")
    if t == 0 or (np.isinf(t1) and np.isinf(t2)):
        return [I2.copy()]
    if t2 > 2 * t1 * (1 + 1e-9):
        raise ValueError(f"unphysical: T2={t2} > 2*T1={2 * t1}")
    cb = _resolve_engine(engine)
    if cb is not None:
        return cb.thermal_relaxation_kraus(t1, t2, t, p_excited)
    gamma = 0.0 if np.isinf(t1) else -np.expm1(-t / t1)           # 1 - exp(-t/T1)
    # coherence factor exp(-t/T2) divided by the part amplitude damping already provides,
    # sqrt(1-gamma) = exp(-t/(2 T1)):   f = exp(-t/T2 + t/(2 T1)),  1-f via expm1
    if np.isinf(t2):
        one_minus_f = 1.0
    else:
        expo = -t / t2 + (0.0 if np.isinf(t1) else t / (2.0 * t1))
        one_minus_f = -np.expm1(min(expo, 0.0))
    chan = generalized_amplitude_damping(gamma, p_excited) if gamma > 0 or p_excited > 0 else [I2.copy()]
    p_z = one_minus_f / 2
    if p_z > 0:
        chan = compose(chan, phase_flip(p_z))
    return chan


def is_cptp(ops, atol=None):
    try:
        guards.cptp(ops, atol)
    except ValueError:
        return False
    return True


def average_gate_fidelity(ops, U=None):
    """Average fidelity of channel `ops` to the unitary U (identity by default)."""
    d = ops[0].shape[0]
    U = np.eye(d) if U is None else U
    ent = sum(abs(np.trace(U.conj().T @ K)) ** 2 for K in ops)
    return float((ent + d) / (d * (d + 1)))


# ---------------------------------------------------------------------------
# Readout error
# ---------------------------------------------------------------------------
class ReadoutError:
    """Classical readout confusion for one qubit.
    p01 = P(read 1 | state 0),  p10 = P(read 0 | state 1)."""

    def __init__(self, p01, p10=None):
        p10 = p01 if p10 is None else p10
        if not (0 <= p01 <= 1 and 0 <= p10 <= 1):
            raise ValueError("readout probabilities must be in [0, 1]")
        self.p01, self.p10 = float(p01), float(p10)

    @property
    def matrix(self):
        """A[read, true]."""
        return np.array([[1 - self.p01, self.p10], [self.p01, 1 - self.p10]])


def _per_qubit_matrices(readout, n):
    out = []
    for q in range(n):
        r = readout.get(q) if isinstance(readout, dict) else readout
        out.append(r.matrix if r is not None else np.eye(2))
    return out


def apply_readout_to_probs(probs, readout, n, engine="auto"):
    """probs: length-2^n vector (qubit 0 = MSB). readout: ReadoutError or {qubit: ReadoutError}."""
    cb = _resolve_engine(engine)
    if cb is not None:
        mats = _per_qubit_matrices(readout, n)
        p01 = [m[1, 0] for m in mats]                 # A[read=1, true=0]
        p10 = [m[0, 1] for m in mats]                 # A[read=0, true=1]
        out = np.array(probs, dtype=float)
        cb.readout_probs(out, p01, p10, n)
        return out
    t = np.asarray(probs, dtype=float).reshape([2] * n)
    for q, A in enumerate(_per_qubit_matrices(readout, n)):
        t = np.moveaxis(np.tensordot(A, t, axes=(1, q)), 0, q)
    return t.reshape(-1)


def mitigate_readout(probs, readout, n):
    """Invert the (tensor-product) confusion matrix, clip negatives, renormalise."""
    t = np.asarray(probs, dtype=float).reshape([2] * n)
    for q, A in enumerate(_per_qubit_matrices(readout, n)):
        if abs(np.linalg.det(A)) < 1e-12:
            raise ValueError(f"readout matrix of qubit {q} is singular (p01 + p10 = 1): cannot be mitigated")
        t = np.moveaxis(np.tensordot(np.linalg.inv(A), t, axes=(1, q)), 0, q)
    t = np.clip(t.reshape(-1), 0, None)
    return t / t.sum()


def _flip_samples(bits, readout, n, rng, cb=None):
    """bits: (shots, n) 0/1 array -> readout-corrupted copy. With `cb` (C++ backend) the flips are applied
    in place on a uint8 copy; the uniforms are drawn in the same order, so results are identical."""
    if cb is not None:
        out = np.ascontiguousarray(bits, dtype=np.uint8).copy()
        for q in range(n):
            r = readout.get(q) if isinstance(readout, dict) else readout
            if r is None:
                continue
            cb.flip_bits(out, q, rng.random(bits.shape[0]), r.p01, r.p10)
        return out.astype(bits.dtype)
    out = bits.copy()
    for q in range(n):
        r = readout.get(q) if isinstance(readout, dict) else readout
        if r is None:
            continue
        u = rng.random(bits.shape[0])
        flip = np.where(bits[:, q] == 0, u < r.p01, u < r.p10)
        out[:, q] = np.where(flip, 1 - bits[:, q], bits[:, q])
    return out


# ---------------------------------------------------------------------------
# Noise model
# ---------------------------------------------------------------------------
_VIRTUAL = {"z", "s", "sdg", "t", "tdg", "rz", "p"}

def _hw_preset(p):
    """verified hardware record -> internal preset (keys used by NoiseModel.from_profile)."""
    return dict(t1_us=p["t1_us"], t2_us=p["t2_us"], err_1q=p["error_1q"], err_2q=p["error_2q"],
                readout=p["readout_error"], t_1q_ns=p["gate_time_1q_ns"], t_2q_ns=p["gate_time_2q_ns"],
                connectivity=p["connectivity"], source=p["source"], vendor=p.get("vendor"),
                processor=p.get("processor"), qubits=p.get("qubits"), verified=True)


PRESETS = {
    "ideal": dict(t1_us=np.inf, t2_us=np.inf, err_1q=0.0, err_2q=0.0, readout=0.0,
                  t_1q_ns=35.0, t_2q_ns=300.0, verified=False,
                  source="noiseless reference (not a hardware spec)"),
}
for _name, _p in load_presets().items():                     # verified hardware, exact values
    PRESETS[_name] = _hw_preset(_p)
PRESETS["noisy_nisq"] = dict(                                 # synthetic stress test, NOT hardware
    t1_us=30.0, t2_us=20.0, err_1q=5e-3, err_2q=3e-2, readout=5e-2,
    t_1q_ns=50.0, t_2q_ns=400.0, verified=False,
    source="synthetic stress-test profile (not a hardware specification)")
# deprecated names from earlier versions -> the verified device they stood for
PRESET_ALIASES = {"ibm_like": "ibm_fez", "ionq_like": "ionq_forte_enterprise"}


def resolve_profile(name):
    name = PRESET_ALIASES.get(name, name)
    if name not in PRESETS:
        raise ValueError(f"unknown profile '{name}'. Options: {sorted(PRESETS)}")
    return name


class NoiseModel:
    is_kraus_model = True

    def __init__(self, name="custom"):
        self.name = name
        self._gate_errors = []         # (gate-name set or None, nq, kraus)
        self.t1_us = {}                # qubit -> T1 (us)    '*' default
        self.t2_us = {}
        self.p_excited = 0.0
        self.durations_ns = {"1q": 35.0, "2q": 300.0}
        self.readout = {}              # qubit -> ReadoutError, '*' default
        self.engine = "auto"           # noise-channel builder / simulator engine
        self.preset_info = {}

    # -- construction -------------------------------------------------------
    def add_gate_error(self, kraus, gates=None):
        """Attach a channel after every gate in `gates` (names; None = every gate of that
        arity). A 1-qubit channel on a 2-qubit gate hits each of its qubits."""
        kraus = guards.cptp(kraus)
        nq = kraus[0].shape[0].bit_length() - 1
        self._gate_errors.append((None if gates is None else set(g.lower() for g in gates), nq, kraus))
        return self

    def set_relaxation(self, t1_us, t2_us, qubit="*", p_excited=None):
        if not (t1_us > 0 and t2_us > 0):
            raise ValueError("T1 and T2 must be positive")
        if p_excited is not None and not 0 <= p_excited <= 1:
            raise ValueError("p_excited must be in [0, 1]")
        if t2_us > 2 * t1_us * (1 + 1e-9):
            raise ValueError("T2 must be <= 2*T1")
        self.t1_us[qubit], self.t2_us[qubit] = float(t1_us), float(t2_us)
        if p_excited is not None:
            self.p_excited = p_excited
        return self

    def set_durations(self, t_1q_ns=None, t_2q_ns=None, **per_gate_ns):
        if any(v is not None and not (v >= 0 and np.isfinite(v)) for v in (t_1q_ns, t_2q_ns, *per_gate_ns.values())):
            raise ValueError("gate durations must be finite and >= 0")
        if t_1q_ns is not None:
            self.durations_ns["1q"] = t_1q_ns
        if t_2q_ns is not None:
            self.durations_ns["2q"] = t_2q_ns
        self.durations_ns.update({k.lower(): v for k, v in per_gate_ns.items()})
        return self

    def set_readout_error(self, p01, p10=None, qubit="*"):
        self.readout[qubit] = ReadoutError(p01, p10)
        return self

    @classmethod
    def from_profile(cls, name, engine="auto"):
        """Build a NoiseModel from a preset (see PRESETS / noise_channel/hardware_presets.json).
        T1/T2, gate durations, depolarizing gate errors and readout come straight from the
        preset numbers -- no re-estimation."""
        name = resolve_profile(name)
        p = PRESETS[name]
        m = cls(name)
        m.engine = engine
        if p["err_1q"] > 0:
            m.add_gate_error(depolarizing_from_gate_error(p["err_1q"], 1, engine=engine),
                             gates=["h", "x", "y", "sx", "rx", "ry", "u3"])
        if p["err_2q"] > 0:
            m.add_gate_error(depolarizing_from_gate_error(p["err_2q"], 2, engine=engine),
                             gates=["cnot", "cz", "swap", "cphase", "iswap"])
        if np.isfinite(p["t1_us"]):
            m.set_relaxation(p["t1_us"], p["t2_us"])          # raises if T2 > 2*T1 (no silent clamp)
        m.set_durations(p["t_1q_ns"], p["t_2q_ns"])
        if p["readout"] > 0:
            m.set_readout_error(p["readout"])
        m.preset_info = {k: v for k, v in p.items() if k in ("connectivity", "source", "vendor", "processor", "qubits", "verified")}
        return m

    @classmethod
    def from_calibration(cls, cal, err_2q=None, t_1q_ns=50.0, t_2q_ns=400.0):
        """Per-qubit model from a calibration dict like noise_channel/cached_ibm_calibration.json
        ({'qubits': [{'index','T1_us','T2_us','single_qubit_gate_error','readout_error'}...]})."""
        m = cls(str(cal.get("backend_name", "calibration")))
        if err_2q is None:
            err_2q = cal.get("two_qubit_gate_error_ecr_typical", 7e-3)
            if isinstance(err_2q, dict):
                err_2q = next((v for v in err_2q.values() if isinstance(v, (int, float))), 7e-3)
        errs_1q = []
        for q in cal["qubits"]:
            i = int(q["index"])
            m.set_relaxation(q["T1_us"], min(q["T2_us"], 2 * q["T1_us"]), qubit=i)
            m.set_readout_error(q["readout_error"], qubit=i)
            errs_1q.append(q["single_qubit_gate_error"])
        m.add_gate_error(depolarizing_from_gate_error(float(np.mean(errs_1q)), 1),
                         gates=["h", "x", "y", "sx", "rx", "ry", "u3"])
        m.add_gate_error(depolarizing_from_gate_error(float(err_2q), 2),
                         gates=["cnot", "cz", "swap", "cphase", "iswap"])
        m.set_durations(t_1q_ns, t_2q_ns)
        return m

    # -- lookups ------------------------------------------------------------
    def _t1t2(self, q):
        return (self.t1_us.get(q, self.t1_us.get("*", np.inf)),
                self.t2_us.get(q, self.t2_us.get("*", np.inf)))

    def _duration(self, name, nq):
        if name in _VIRTUAL:
            return 0.0
        return self.durations_ns.get(name, self.durations_ns["2q" if nq == 2 else "1q"])

    def readout_for(self, n):
        return {q: self.readout.get(q, self.readout.get("*")) for q in range(n)}

    def has_readout(self):
        return any(v is not None and (v.p01 > 0 or v.p10 > 0) for v in self.readout.values())

    def _relax_ops(self, q, dur_ns):
        t1, t2 = self._t1t2(q)
        if dur_ns <= 0 or (np.isinf(t1) and np.isinf(t2)):
            return None
        if np.isinf(t1):                          # pure dephasing only
            return phase_flip((1 - np.exp(-dur_ns / 1000.0 / t2)) / 2)
        return thermal_relaxation(t1, t2, dur_ns / 1000.0, self.p_excited, engine=self.engine)

    # -- compile a circuit into noisy steps --------------------------------
    def compile_circuit(self, circuit):
        """-> list of ('unitary', U, qubits) / ('kraus', ops, qubits) in execution order,
        with ASAP per-qubit scheduling so idle qubits relax while waiting."""
        from noise_channel.pulse_noise import _GATE_1Q, _GATE_2Q
        steps, clock = [], [0.0] * circuit.n_qubits

        def relax(qs, dur):
            for q in qs:
                ops = self._relax_ops(q, dur)
                if ops is not None and not (len(ops) == 1 and np.allclose(ops[0], I2)):
                    steps.append(("kraus", ops, (q,)))

        for name, qs, ps in circuit.ops:
            nq = len(qs)
            U = (_GATE_1Q if nq == 1 else _GATE_2Q)[name](ps)
            dur = self._duration(name, nq)
            start = max(clock[q] for q in qs)
            for q in qs:                                   # wait for the slowest partner
                relax([q], start - clock[q])
            steps.append(("unitary", U, tuple(qs)))
            relax(qs, dur)
            for q in qs:
                clock[q] = start + dur
            if name in _VIRTUAL:
                continue
            for gset, cnq, ops in self._gate_errors:
                if (gset is None and cnq == nq) or (gset is not None and name in gset):
                    if cnq == nq:
                        steps.append(("kraus", ops, tuple(qs)))
                    elif cnq == 1:
                        for q in qs:
                            steps.append(("kraus", ops, (q,)))
        return steps


# ---------------------------------------------------------------------------
# Simulators
# ---------------------------------------------------------------------------
def _apply_to_axes(t, K, axes):
    k = len(axes)
    K = K.reshape([2] * (2 * k))
    t = np.tensordot(K, t, axes=(list(range(k, 2 * k)), list(axes)))
    return np.moveaxis(t, list(range(k)), list(axes))


class DensityMatrix:
    """Exact density matrix, tensor form (2,)*2n. rho[i...,j...]; qubit 0 = first axis.
    engine="auto" uses the C++ in-place superoperator kernels when built (1x 4^n memory, no per-Kraus
    copies); engine="numpy" is the reference tensordot implementation."""

    def __init__(self, n, engine="auto"):
        n = guards.qubit_count(n)
        if n > MAX_DENSITY_QUBITS:
            raise MemoryError(f"density matrix limited to {MAX_DENSITY_QUBITS} qubits (4^n memory); "
                              f"use method='trajectory'")
        self.n = n
        self.cb = _resolve_engine(engine)
        self.t = np.zeros([2] * (2 * n), dtype=complex)
        self.t[(0,) * (2 * n)] = 1.0

    def unitary(self, U, qs):
        n = self.n
        if self.cb is not None:
            self.cb.dm_unitary(self.t, U, qs, n)
            return
        self.t = _apply_to_axes(self.t, U, qs)
        self.t = _apply_to_axes(self.t, U.conj(), [n + q for q in qs])

    def kraus(self, ops, qs):
        n = self.n
        if self.cb is not None and len(qs) <= 4:
            self.cb.dm_channel(self.t, ops, qs, n)
            return
        out = np.zeros_like(self.t)
        for K in ops:
            a = _apply_to_axes(self.t, K, qs)
            out += _apply_to_axes(a, K.conj(), [n + q for q in qs])
        self.t = out

    def matrix(self):
        return self.t.reshape(2 ** self.n, 2 ** self.n)

    def probabilities(self):
        return np.clip(np.real(np.diag(self.matrix())), 0, None)

    def purity(self):
        if self.cb is not None:
            return self.cb.dm_purity(self.t, self.n)
        m = self.matrix()
        return float(np.real(np.trace(m @ m)))


def _bits_from_ints(ints, n):
    return ((ints[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.int8)


def _counts_from_bits(bits):
    keys, freq = np.unique(bits, axis=0, return_counts=True)
    return {"".join(map(str, k)): int(c) for k, c in zip(keys, freq)}


def _unitary_mixture(ops):
    """If every K_i is proportional to a unitary, return the fixed probabilities, else None."""
    d = ops[0].shape[0]
    probs = []
    for K in ops:
        KK = K.conj().T @ K
        c = np.real(np.trace(KK)) / d
        if not np.allclose(KK, c * np.eye(d), atol=1e-10):
            return None
        probs.append(c)
    return np.array(probs)


def run_noisy_kraus(circuit, model, shots=1024, method="auto", seed=None, trajectories=None, ideal_fidelity=True, engine=None):
    """Execute `circuit` under `model`. Returns counts + diagnostics. `engine` ("auto"/"numpy"/"cpp")
    defaults to the model's engine; the C++ and NumPy engines compute the same channels."""
    if guards.as_index(shots, "shots") < 1:
        raise ValueError("shots must be >= 1")
    if trajectories is not None and guards.as_index(trajectories, "trajectories") < 1:
        raise ValueError("trajectories must be >= 1")
    engine = engine or getattr(model, "engine", "auto")
    cb = _resolve_engine(engine)
    n = circuit.n_qubits
    rng = np.random.default_rng(seed)
    steps = model.compile_circuit(circuit)
    if method == "auto":
        method = "density" if n <= 8 else "trajectory"
    if method not in ("density", "trajectory"):
        raise ValueError("method must be 'auto', 'density' or 'trajectory'")
    res = {"backend": f"kraus-{method}", "shots": shots, "noise_model": model.name, "n_noise_steps": len(steps),
           "engine": "cpp" if cb is not None else "numpy"}
    if method == "density":
        dm = DensityMatrix(n, engine=engine)
        for kind, obj, qs in steps:
            (dm.unitary if kind == "unitary" else dm.kraus)(obj, list(qs))
        probs = dm.probabilities()
        probs /= probs.sum()
        res["purity"] = dm.purity()
        if ideal_fidelity:
            psi = circuit.statevector()
            res["fidelity_to_ideal"] = float(np.real(psi.conj() @ dm.matrix() @ psi))
        res["probabilities_before_readout"] = probs
        ints = rng.choice(2 ** n, size=shots, p=probs)
        bits = _bits_from_ints(ints, n)
    else:
        from core_engine.statevector import QuantumState
        T = trajectories or min(shots, 100)
        per, extra = divmod(shots, T)
        mixtures = {}
        all_bits, fid = [], []
        psi_ideal = circuit.statevector() if (ideal_fidelity and n <= 22) else None
        for t in range(T):
            qs_ = QuantumState(n)
            for si, (kind, obj, qs) in enumerate(steps):
                if kind == "unitary":
                    qs_.apply_gate(obj, list(qs))
                    continue
                mix = mixtures.get(si)
                if mix is None:
                    mix = mixtures[si] = (_unitary_mixture(obj), )
                probs_k = mix[0]
                if probs_k is not None:
                    k = int(rng.choice(len(obj), p=probs_k / probs_k.sum()))
                    qs_.apply_gate(obj[k] / np.sqrt(probs_k[k]), list(qs), check_unitary=False)
                elif cb is not None and len(qs) <= 4:
                    w = cb.kraus_weights(qs_.state, obj, list(qs), n)           # no per-Kraus state copies
                    k = int(rng.choice(len(obj), p=w / w.sum()))
                    qs_.state = np.ascontiguousarray(qs_.state)
                    cb.apply_kq(qs_.state, obj[k] / np.sqrt(w[k]), list(qs), n)
                else:
                    cand = []
                    for K in obj:
                        c = QuantumState(n)
                        c.state = qs_.state.copy()
                        c.apply_gate(K, list(qs), check_unitary=False)
                        cand.append(c.state)
                    w = np.array([float(np.vdot(c, c).real) for c in cand])
                    k = int(rng.choice(len(obj), p=w / w.sum()))
                    qs_.state = cand[k] / np.sqrt(w[k])
            if psi_ideal is not None:
                fid.append(abs(np.vdot(psi_ideal, qs_.state)) ** 2)
            p = qs_.probabilities()
            m_shots = per + (1 if t < extra else 0)
            if m_shots:
                ints = rng.choice(2 ** n, size=m_shots, p=p / p.sum())
                all_bits.append(_bits_from_ints(ints, n))
        bits = np.vstack(all_bits)
        res["trajectories"] = T
        if fid:
            res["fidelity_to_ideal"] = float(np.mean(fid))
    if model.has_readout():
        bits = _flip_samples(bits, model.readout_for(n), n, rng, cb)
    res["counts"] = _counts_from_bits(bits)
    return res
