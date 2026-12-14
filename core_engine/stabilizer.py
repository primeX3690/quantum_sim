"""
stabilizer.py -- Clifford tableau (stabilizer) simulator front-end.

Backend: the C++17 tableau in native_cpp/qcore_stabilizer.hpp (bit-packed Aaronson-Gottesman CHP).
Fallback: a pure-NumPy tableau implementing the SAME algorithm and the SAME SplitMix64 random stream,
so for a given seed both backends return identical measurement records (tests/test_stabilizer.py).

    from core_engine.stabilizer import StabilizerCircuit, StabilizerState

    st = StabilizerState(100)                  # 100 qubits, |0...0>
    st.h(0)
    for q in range(99): st.cx(q, q + 1)        # GHZ-100
    bits = st.measure_all(seed=1)              # all 0 or all 1

    c = StabilizerCircuit(5)
    c.h(0).cx(0, 1).x_error(1, 0.01).measure(0).measure(1)
    c.sample(shots=100_000, seed=7)            # (shots, n_meas) uint8

Only Clifford gates are accepted (H S Sdg X Y Z CX CZ SWAP + SX/SXdg/CY via composition). Non-Clifford gates
(T, arbitrary rotations) raise ValueError instead of being approximated.
"""
import numpy as np
from core_engine import guards

from core_engine import cpp_backend as _cpp

_MASK = (1 << 64) - 1

OP = dict(H=0, S=1, SDG=2, X=3, Y=4, Z=5, CX=6, CZ=7, SWAP=8, RESET=9, MEASURE=10, MEASURE_RESET=11,
          PAULI1=12, DEPOL2=13, X_ERROR=14, Z_ERROR=15, TICK=16, DEPOL1=17)
_TWO_Q = {OP["CX"], OP["CZ"], OP["SWAP"], OP["DEPOL2"]}


def cpp_available():
    return _cpp.available() and _cpp.has("stabilizer")


class _SplitMix64:
    """Bit-exact twin of qcore::stab::SplitMix64."""
    __slots__ = ("s",)

    def __init__(self, seed):
        self.s = int(seed) & _MASK

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & _MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    def uniform(self):
        return (self.next() >> 11) * (1.0 / 9007199254740992.0)

    def bit(self):
        return self.next() >> 63


class _NumpyTableau:
    """Reference tableau: boolean arrays, one row per generator (slow, dependency-free)."""

    def __init__(self, n):
        self.n = n
        self.reset()

    def reset(self):
        n = self.n
        self.x = np.zeros((2 * n + 1, n), dtype=bool)
        self.z = np.zeros((2 * n + 1, n), dtype=bool)
        self.r = np.zeros(2 * n + 1, dtype=bool)
        for i in range(n):
            self.x[i, i] = True
            self.z[n + i, i] = True

    def _chk(self, *qs):
        for q in qs:
            if not 0 <= q < self.n:
                raise ValueError("stabilizer: qubit index out of range")

    def h(self, a):
        self._chk(a)
        n2 = 2 * self.n
        self.r[:n2] ^= self.x[:n2, a] & self.z[:n2, a]
        t = self.x[:n2, a].copy(); self.x[:n2, a] = self.z[:n2, a]; self.z[:n2, a] = t

    def s(self, a):
        self._chk(a)
        n2 = 2 * self.n
        self.r[:n2] ^= self.x[:n2, a] & self.z[:n2, a]
        self.z[:n2, a] ^= self.x[:n2, a]

    def z_(self, a):
        self._chk(a); self.r[:2 * self.n] ^= self.x[:2 * self.n, a]

    def x_(self, a):
        self._chk(a); self.r[:2 * self.n] ^= self.z[:2 * self.n, a]

    def y_(self, a):
        self._chk(a); self.r[:2 * self.n] ^= self.x[:2 * self.n, a] ^ self.z[:2 * self.n, a]

    def sdg(self, a):
        self.s(a); self.z_(a)

    def cx(self, a, b):
        self._chk(a, b)
        if a == b:
            raise ValueError("stabilizer: CX needs two distinct qubits")
        n2 = 2 * self.n
        xa, za, xb, zb = self.x[:n2, a].copy(), self.z[:n2, a].copy(), self.x[:n2, b].copy(), self.z[:n2, b].copy()
        self.r[:n2] ^= xa & zb & (xb ^ za ^ True)
        self.x[:n2, b] = xb ^ xa
        self.z[:n2, a] = za ^ zb

    def cz(self, a, b):
        self.h(b); self.cx(a, b); self.h(b)

    def swap(self, a, b):
        self.cx(a, b); self.cx(b, a); self.cx(a, b)

    def _rowsum(self, h, i):
        x1, z1, x2, z2 = self.x[i], self.z[i], self.x[h], self.z[h]
        Y1, X1, Z1 = x1 & z1, x1 & ~z1, ~x1 & z1
        plus = (Y1 & z2 & ~x2) | (X1 & z2 & x2) | (Z1 & x2 & ~z2)
        minus = (Y1 & x2 & ~z2) | (X1 & z2 & ~x2) | (Z1 & x2 & z2)
        total = 2 * int(self.r[h]) + 2 * int(self.r[i]) + int(plus.sum()) - int(minus.sum())
        m = total % 4
        if h >= self.n and m in (1, 3):     # destabilizer rows may anticommute; their phase is never read
            raise RuntimeError("stabilizer: internal error (non-commuting rowsum)")
        self.x[h] = x1 ^ x2
        self.z[h] = z1 ^ z2
        self.r[h] = (m >= 2)

    def measure(self, a, rng):
        self._chk(a)
        n = self.n
        hits = np.nonzero(self.x[n:2 * n, a])[0]
        if len(hits):
            p = n + int(hits[0])
            for i in range(2 * n):
                if i != p and self.x[i, a]:
                    self._rowsum(i, p)
            self.x[p - n] = self.x[p]; self.z[p - n] = self.z[p]; self.r[p - n] = self.r[p]
            self.x[p] = False; self.z[p] = False
            out = rng.bit()
            self.r[p] = bool(out)
            self.z[p, a] = True
            return out, False
        sc = 2 * n
        self.x[sc] = False; self.z[sc] = False; self.r[sc] = False
        for i in np.nonzero(self.x[:n, a])[0]:
            self._rowsum(sc, int(i) + n)
        return int(self.r[sc]), True

    def peek_z(self, a):
        self._chk(a)
        n = self.n
        if self.x[n:2 * n, a].any():
            return 0
        sc = 2 * n
        self.x[sc] = False; self.z[sc] = False; self.r[sc] = False
        for i in np.nonzero(self.x[:n, a])[0]:
            self._rowsum(sc, int(i) + n)
        return -1 if self.r[sc] else 1

    def row_string(self, row):
        s = "-" if self.r[row] else "+"
        for q in range(self.n):
            xx, zz = self.x[row, q], self.z[row, q]
            s += ("Y" if zz else "X") if xx else ("Z" if zz else "I")
        return s

    def stabilizers(self):
        return [self.row_string(i) for i in range(self.n, 2 * self.n)]

    def destabilizers(self):
        return [self.row_string(i) for i in range(self.n)]


def _np_apply_gate(t, op, a, b):
    if op == OP["H"]: t.h(a)
    elif op == OP["S"]: t.s(a)
    elif op == OP["SDG"]: t.sdg(a)
    elif op == OP["X"]: t.x_(a)
    elif op == OP["Y"]: t.y_(a)
    elif op == OP["Z"]: t.z_(a)
    elif op == OP["CX"]: t.cx(a, b)
    elif op == OP["CZ"]: t.cz(a, b)
    elif op == OP["SWAP"]: t.swap(a, b)
    else: raise ValueError("stabilizer: not a Clifford gate opcode")


def _np_pauli(t, q, p):
    if p == 1: t.x_(q)
    elif p == 2: t.y_(q)
    elif p == 3: t.z_(q)


def _np_run(n, ops, probs, shots, seed):
    nm = int(sum(1 for o in ops[:, 0] if o in (OP["MEASURE"], OP["MEASURE_RESET"])))
    out = np.zeros((shots, nm), dtype=np.uint8)
    t = _NumpyTableau(n)
    for s in range(shots):
        rng = _SplitMix64((int(seed) + 0x632BE59BD9B4E019 * (s + 1)) & _MASK)
        t.reset()
        k = 0
        for (op, a, b), p in zip(ops.tolist(), probs.tolist()):
            if op == OP["RESET"]:
                o, _ = t.measure(a, rng)
                if o: t.x_(a)
            elif op in (OP["MEASURE"], OP["MEASURE_RESET"]):
                o, _ = t.measure(a, rng)
                if op == OP["MEASURE_RESET"] and o: t.x_(a)
                if p[0] > 0 and rng.uniform() < p[0]: o ^= 1
                out[s, k] = o; k += 1
            elif op == OP["PAULI1"]:
                u = rng.uniform()
                if u < p[0]: t.x_(a)
                elif u < p[0] + p[1]: t.y_(a)
                elif u < p[0] + p[1] + p[2]: t.z_(a)
            elif op == OP["X_ERROR"]:
                if rng.uniform() < p[0]: t.x_(a)
            elif op == OP["Z_ERROR"]:
                if rng.uniform() < p[0]: t.z_(a)
            elif op == OP["DEPOL1"]:
                if rng.uniform() < p[0]: _np_pauli(t, a, 1 + rng.next() % 3)
            elif op == OP["DEPOL2"]:
                if rng.uniform() < p[0]:
                    e = 1 + rng.next() % 15
                    _np_pauli(t, a, e // 4); _np_pauli(t, b, e % 4)
            elif op == OP["TICK"]:
                pass
            else:
                _np_apply_gate(t, op, a, b)
    return out


def _validate(n, ops, probs):
    if ops.ndim != 2 or ops.shape[1] != 3 or probs.shape != ops.shape:
        raise ValueError("stab: ops/probs must have shape (m, 3)")
    if ops.size and (ops[:, 0].min() < 0 or ops[:, 0].max() > OP["DEPOL1"]):
        raise ValueError("stab: unknown opcode")
    if probs.size and (probs.min() < 0 or probs.max() > 1):
        raise ValueError("stab: probability outside [0, 1]")
    for op, a, b in ops.tolist():
        if op == OP["TICK"]:
            continue
        if not 0 <= a < n:
            raise ValueError("stab: qubit out of range")
        if op in _TWO_Q and (not 0 <= b < n or a == b):
            raise ValueError("stab: bad second qubit")


# ------------------------------------------------------------------------------------------------------------
class StabilizerState:
    """Interactive Clifford state (|0...0> initially)."""

    def __init__(self, n_qubits, backend="auto", seed=0):
        if backend not in ("auto", "cpp", "numpy"):
            raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
        if backend == "cpp" and not cpp_available():
            raise RuntimeError("C++ stabilizer core not available: " + _cpp.info()["status"])
        self.n = guards.qubit_count(n_qubits)
        # two (2n+1) x ceil(n/64) bit tables
        guards.require_memory(2 * (2 * self.n + 1) * ((self.n + 63) // 64) * 8, f"a {self.n}-qubit tableau",
                              hint="use fewer qubits")
        self._rng = _SplitMix64(seed)
        use_cpp = cpp_available() if backend == "auto" else backend == "cpp"
        self.backend = "cpp" if use_cpp else "numpy"
        self._t = _cpp._mod.Tableau(self.n) if use_cpp else _NumpyTableau(self.n)

    # gates
    def h(self, q): self._t.h(q); return self
    def s(self, q): self._t.s(q); return self
    def sdg(self, q): self._t.sdg(q); return self
    def x(self, q): (self._t.x if self.backend == "cpp" else self._t.x_)(q); return self
    def y(self, q): (self._t.y if self.backend == "cpp" else self._t.y_)(q); return self
    def z(self, q): (self._t.z if self.backend == "cpp" else self._t.z_)(q); return self
    def cx(self, a, b): self._t.cx(a, b); return self
    cnot = cx
    def cz(self, a, b): self._t.cz(a, b); return self
    def swap(self, a, b): self._t.swap(a, b); return self
    def sx(self, q): self.h(q); self.s(q); self.h(q); return self        # sqrt(X) up to global phase
    def sxdg(self, q): self.h(q); self.sdg(q); self.h(q); return self
    def cy(self, a, b): self.sdg(b); self.cx(a, b); self.s(b); return self

    def measure(self, q):
        """Z measurement; returns the outcome bit and collapses the state."""
        if self.backend == "cpp":
            return int(self._t.measure(q, self._rng.next())[0])
        return int(self._t.measure(q, self._rng)[0])

    def measure_all(self, seed=None):
        if seed is not None:
            self._rng = _SplitMix64(seed)
        return np.array([self.measure(q) for q in range(self.n)], dtype=np.uint8)

    def reset_qubit(self, q):
        if self.measure(q):
            self.x(q)

    def peek_z(self, q):
        """+1/-1 if <Z_q> is deterministic, 0 if random (state untouched)."""
        return int(self._t.peek_z(q))

    def stabilizers(self):
        return list(self._t.stabilizers())

    def destabilizers(self):
        return list(self._t.destabilizers())

    def apply_circuit(self, circuit):
        """Apply a core_engine QuantumCircuit made of Clifford gates only."""
        for name, qs, params in circuit.ops:
            self.apply(name, qs, params)
        return self

    def apply(self, name, qs, params=()):
        simple = {"h": self.h, "s": self.s, "sdg": self.sdg, "x": self.x, "y": self.y, "z": self.z, "sx": self.sx}
        two = {"cnot": self.cx, "cz": self.cz, "swap": self.swap}
        if name in simple:
            simple[name](*qs)
        elif name in two:
            two[name](*qs)
        elif name in ("rz", "p", "rx", "ry") and params and _is_clifford_angle(params[0]):
            _clifford_rotation(self, name, qs[0], params[0])
        else:
            raise ValueError(f"gate '{name}' is not a Clifford gate supported by the stabilizer simulator")


def _is_clifford_angle(theta):
    k = theta / (np.pi / 2)
    return abs(k - round(k)) < 1e-12


def _clifford_rotation(st, name, q, theta):
    k = int(round(theta / (np.pi / 2))) % 4
    if name in ("rz", "p"):
        for _ in range(k): st.s(q)
    elif name == "rx":
        st.h(q)
        for _ in range(k): st.s(q)
        st.h(q)
    elif name == "ry":
        st.sdg(q); st.h(q)
        for _ in range(k): st.s(q)
        st.h(q); st.s(q)


class StabilizerCircuit:
    """Instruction table (Clifford gates, resets, Z measurements, Pauli noise) executed for many shots."""

    def __init__(self, n_qubits):
        self.n = int(n_qubits)
        self.ops = []          # (opcode, a, b)
        self.probs = []        # (p0, p1, p2)

    def _add(self, op, a=0, b=0, p=(0.0, 0.0, 0.0)):
        self.ops.append((OP[op], int(a), int(b)))
        self.probs.append(tuple(float(v) for v in p))
        return self

    def h(self, q): return self._add("H", q)
    def s(self, q): return self._add("S", q)
    def sdg(self, q): return self._add("SDG", q)
    def x(self, q): return self._add("X", q)
    def y(self, q): return self._add("Y", q)
    def z(self, q): return self._add("Z", q)
    def cx(self, a, b): return self._add("CX", a, b)
    def cz(self, a, b): return self._add("CZ", a, b)
    def swap(self, a, b): return self._add("SWAP", a, b)
    def reset(self, q): return self._add("RESET", q)
    def measure(self, q, flip=0.0): return self._add("MEASURE", q, p=(flip, 0, 0))
    def measure_reset(self, q, flip=0.0): return self._add("MEASURE_RESET", q, p=(flip, 0, 0))
    def x_error(self, q, p): return self._add("X_ERROR", q, p=(p, 0, 0))
    def z_error(self, q, p): return self._add("Z_ERROR", q, p=(p, 0, 0))
    def pauli_channel(self, q, px, py, pz): return self._add("PAULI1", q, p=(px, py, pz))
    def depolarize1(self, q, p): return self._add("DEPOL1", q, p=(p, 0, 0))
    def depolarize2(self, a, b, p): return self._add("DEPOL2", a, b, p=(p, 0, 0))
    def tick(self): return self._add("TICK")

    def num_measurements(self):
        return sum(1 for o, _, _ in self.ops if o in (OP["MEASURE"], OP["MEASURE_RESET"]))

    def arrays(self):
        return (np.array(self.ops, dtype=np.int64).reshape(-1, 3), np.array(self.probs, dtype=float).reshape(-1, 3))

    def sample(self, shots=1, seed=0, backend="auto"):
        """(shots, n_measurements) uint8 measurement records."""
        ops, pr = self.arrays()
        _validate(self.n, ops, pr)
        if shots < 1:
            raise ValueError("shots must be >= 1")
        use_cpp = cpp_available() if backend == "auto" else backend == "cpp"
        if backend == "cpp" and not cpp_available():
            raise RuntimeError("C++ stabilizer core not available")
        if use_cpp:
            return np.asarray(_cpp._mod.stab_run(self.n, ops, pr, int(shots), int(seed) & _MASK))
        return _np_run(self.n, ops, pr, int(shots), int(seed) & _MASK)

    def __len__(self):
        return len(self.ops)
