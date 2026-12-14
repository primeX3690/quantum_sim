"""
circuit.py
-----------
General-purpose circuit builder for the from-scratch engine.

    qc = QuantumCircuit(3)
    qc.h(0).cnot(0, 1).cnot(1, 2)
    qc.run(shots=1000)                  # -> {'counts': {...}, ...}

* Fluent API, JSON (de)serialisation, and a tiny text format
  ("h 0", "cnot 0 1", "rx 2 1.5708").
* Three backends, same circuit:
    - "statevector"  dense 2^n vector (fast, exact, n <= ~22 on 8 GB)
    - "mps"          matrix-product state (50-100+ qubits if entanglement
                     stays low; see core_engine/mps_engine.py)
    - "density"      density matrix with a pulse-derived noise model
                     (n <= ~9; see noise_channel/pulse_noise.py)
  backend="auto" picks statevector for small n, MPS for large n.
* Input is validated (gate names, qubit ranges, parameter counts) so it is
  safe to expose through the HTTP API.

NumPy only, no quantum SDK.
"""
import json
import numpy as np
from core_engine import guards

# name -> (number of qubit args, number of angle params)
GATE_SPEC = {
    "h": (1, 0), "x": (1, 0), "y": (1, 0), "z": (1, 0),
    "s": (1, 0), "sdg": (1, 0), "t": (1, 0),
    "rx": (1, 1), "ry": (1, 1), "rz": (1, 1),
    "cnot": (2, 0), "cz": (2, 0), "swap": (2, 0), "cphase": (2, 1),
    "tdg": (1, 0), "sx": (1, 0), "p": (1, 1), "u3": (1, 3),
    "iswap": (2, 0),
    "ccx": (3, 0),      # Toffoli -- expanded into 1q/2q gates on add()
}
ALIASES = {"cx": "cnot", "sdag": "sdg", "cp": "cphase", "tdag": "tdg",
           "toffoli": "ccx", "ccnot": "ccx", "phase": "p"}

MPS_LIMIT = 500
DENSE_FIRST_LIMIT = 12       # <= this many qubits: dense is instant, skip MPS
AUTO_DEFAULT_BOND_CAP = 256  # auto backend, n too big for dense: cap chi here


def dense_limit(dtype=None):
    """Largest dense statevector that fits the RAM available right now
    (see kernels.max_dense_qubits)."""
    import numpy as _np
    from core_engine import kernels
    return kernels.max_dense_qubits(_np.complex128 if dtype is None else dtype)


def apply_unitary_op(qs, name, q, p):
    """Apply one primitive gate (name, qubits, params) to a QuantumState."""
    if name == "h": qs.apply_h(q[0])
    elif name == "x": qs.apply_x(q[0])
    elif name == "y": qs.apply_y(q[0])
    elif name == "z": qs.apply_z(q[0])
    elif name == "s": qs.apply_s(q[0])
    elif name == "sdg": qs.apply_s_dag(q[0])
    elif name == "t": qs.apply_t(q[0])
    elif name == "tdg": qs.apply_tdg(q[0])
    elif name == "sx": qs.apply_sx(q[0])
    elif name == "p": qs.apply_p(q[0], p[0])
    elif name == "u3": qs.apply_u3(q[0], *p)
    elif name == "iswap": qs.apply_iswap_general(q[0], q[1])
    elif name == "rx": qs.apply_rx(q[0], p[0])
    elif name == "ry": qs.apply_ry(q[0], p[0])
    elif name == "rz": qs.apply_rz(q[0], p[0])
    elif name == "cnot": qs.apply_cnot_general(q[0], q[1])
    elif name == "cz": qs.apply_cz_general(q[0], q[1])
    elif name == "swap": qs.apply_swap_general(q[0], q[1])
    elif name == "cphase": qs.apply_cphase_general(q[0], q[1], p[0])
    else:
        raise ValueError(f"cannot apply op '{name}' as a unitary gate (dynamic op in a unitary-only path?)")


def cond_eq(bits, value):
    """Condition tree: classical bits `bits` (LSB first) read as an integer == value."""
    return ["bin", "==", ["reg", [int(b) for b in bits]], ["num", int(value)]]


class QuantumCircuit:
    def __init__(self, n_qubits):
        self.n_qubits = guards.qubit_count(n_qubits)
        self.ops = []          # list of (name, qubits tuple, params tuple); dynamic ops: see core_engine/dynamic.py
        self.n_clbits = 0      # classical bits used by measure()/if blocks
        self.cregs = {}        # name -> (offset, size) classical registers (optional naming, used by QASM export)
        self.measurements = []  # terminal (qubit, clbit) pairs recorded by the OpenQASM parser

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def add(self, name, qubits, params=()):
        name = ALIASES.get(name.lower(), name.lower())
        if name not in GATE_SPEC:
            raise ValueError(f"unknown gate '{name}'. Available: {sorted(GATE_SPEC)}")
        nq, npar = GATE_SPEC[name]
        qubits = tuple(guards.as_index(q, "qubit index") for q in (qubits if hasattr(qubits, '__iter__') else [qubits]))
        params = tuple(float(p) for p in params)
        if not all(np.isfinite(p) for p in params):
            raise ValueError(f"gate '{name}' parameters must be finite")
        if len(qubits) != nq:
            raise ValueError(f"gate '{name}' needs {nq} qubit(s), got {len(qubits)}")
        if len(params) != npar:
            raise ValueError(f"gate '{name}' needs {npar} parameter(s), got {len(params)}")
        for q in qubits:
            if not 0 <= q < self.n_qubits:
                raise ValueError(f"qubit {q} out of range [0, {self.n_qubits - 1}]")
        if len(set(qubits)) != nq:
            raise ValueError(f"gate '{name}' needs {nq} distinct qubits")
        if name == "ccx":                      # standard 6-CNOT Toffoli decomposition
            a, b, c = qubits
            for g, qs in [("h", (c,)), ("cnot", (b, c)), ("tdg", (c,)), ("cnot", (a, c)),
                          ("t", (c,)), ("cnot", (b, c)), ("tdg", (c,)), ("cnot", (a, c)),
                          ("t", (b,)), ("t", (c,)), ("h", (c,)), ("cnot", (a, b)),
                          ("t", (a,)), ("tdg", (b,)), ("cnot", (a, b))]:
                self.ops.append((g, qs, ()))
            return self
        self.ops.append((name, qubits, params))
        return self

    def h(self, q): return self.add("h", [q])
    def x(self, q): return self.add("x", [q])
    def y(self, q): return self.add("y", [q])
    def z(self, q): return self.add("z", [q])
    def s(self, q): return self.add("s", [q])
    def sdg(self, q): return self.add("sdg", [q])
    def t(self, q): return self.add("t", [q])
    def tdg(self, q): return self.add("tdg", [q])
    def sx(self, q): return self.add("sx", [q])
    def p(self, q, th): return self.add("p", [q], [th])
    def u3(self, q, th, ph, lam): return self.add("u3", [q], [th, ph, lam])
    def iswap(self, a, b): return self.add("iswap", [a, b])
    def ccx(self, a, b, c): return self.add("ccx", [a, b, c])
    def toffoli(self, a, b, c): return self.add("ccx", [a, b, c])
    def rx(self, q, th): return self.add("rx", [q], [th])
    def ry(self, q, th): return self.add("ry", [q], [th])
    def rz(self, q, th): return self.add("rz", [q], [th])
    def cnot(self, c, t): return self.add("cnot", [c, t])
    def cx(self, c, t): return self.add("cnot", [c, t])
    def cz(self, a, b): return self.add("cz", [a, b])
    def swap(self, a, b): return self.add("swap", [a, b])
    def cphase(self, a, b, th): return self.add("cphase", [a, b], [th])


    # ------------------------------------------------------------------
    # Dynamic circuits (v3.3): mid-circuit measurement, reset, classical feed-forward
    # ------------------------------------------------------------------
    @property
    def has_dynamic(self):
        return any(o[0] in ("measure", "reset", "if") for o in self.ops)

    def add_creg(self, name, size):
        """Declare a named classical register of `size` bits; returns its first clbit index."""
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("register name must be an identifier")
        if name in self.cregs:
            raise ValueError(f"classical register '{name}' already exists")
        if not isinstance(size, int) or size < 1:
            raise ValueError("register size must be a positive integer")
        off = self.n_clbits
        self.cregs[name] = (off, size)
        self.n_clbits += size
        return off

    def _clbit(self, c):
        if isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], str):      # (register name, index)
            off, size = self.cregs[c[0]]
            if not 0 <= c[1] < size:
                raise ValueError("classical bit index out of range")
            return off + c[1]
        c = guards.as_index(c, "classical bit index")
        if c >= guards.MAX_CLBITS:
            raise ValueError("classical bit index too large")
        if c < 0:
            raise ValueError("classical bit index must be >= 0")
        return c

    def measure(self, q, c=None):
        """Projective Z measurement of qubit q into classical bit c (new bit if omitted). Mid-circuit capable."""
        q, = guards.qubits([q], self.n_qubits)
        c = self.n_clbits if c is None else self._clbit(c)
        self.n_clbits = max(self.n_clbits, c + 1)
        self.ops.append(("measure", (q,), (c,)))
        return self

    def measure_all(self):
        for q in range(self.n_qubits):
            self.measure(q)
        return self

    def reset(self, q):
        q, = guards.qubits([q], self.n_qubits)
        self.ops.append(("reset", (q,), ()))
        return self

    def _sub_ops(self, ops):
        sub = QuantumCircuit(self.n_qubits)
        sub.n_clbits = self.n_clbits
        sub.cregs = dict(self.cregs)
        for op in ops:
            name, qs, ps = op
            if name == "measure":              # nested ops go through the same validation as top-level ones
                sub.measure(qs[0], ps[0])
            elif name == "reset":
                sub.reset(qs[0])
            elif name == "if":
                sub.if_block(ps[0], ps[1], ps[2])
            else:
                sub.add(name, qs, ps)
        self.n_clbits = max(self.n_clbits, sub.n_clbits)
        return sub.ops

    def if_block(self, cond, then, otherwise=None):
        """Classical feed-forward. cond: tree from cond_eq()/qasm; then / otherwise: lists of (name, qubits, params)."""
        from core_engine.dynamic import ops_qubits, cond_bits
        then_ops = self._sub_ops(then)
        else_ops = self._sub_ops(otherwise or [])
        hi = max(cond_bits(cond), default=-1)
        self.n_clbits = max(self.n_clbits, hi + 1)
        qs = tuple(sorted(ops_qubits(then_ops) | ops_qubits(else_ops)))
        self.ops.append(("if", qs, (cond, then_ops, else_ops)))
        return self

    def c_if(self, name, qubits, params=(), bits=None, value=1, creg=None):
        """Apply one gate only if the classical bits (or whole register `creg`) equal `value`.
        Example:  qc.measure(0, 0).c_if('x', [1], bits=[0], value=1)   # == OpenQASM3  if (c[0] == 1) x q[1];"""
        if creg is not None:
            off, size = self.cregs[creg]
            bits = list(range(off, off + size))
        if bits is None:
            raise ValueError("c_if needs bits=[...] or creg='name'")
        qubits = qubits if hasattr(qubits, "__iter__") else [qubits]
        return self.if_block(cond_eq(bits, value), [(name, tuple(qubits), tuple(params))])

    def copy(self):
        qc = QuantumCircuit(self.n_qubits)
        qc.ops = list(self.ops)
        qc.n_clbits, qc.cregs, qc.measurements = self.n_clbits, dict(self.cregs), list(self.measurements)
        return qc

    # QASM export (see qasm/openqasm.py): pure strings, ready for a hardware lab's submission tooling
    def to_qasm3(self, measure=True):
        from qasm.openqasm import dumps
        return dumps(self, measure=measure)

    def to_qasm2(self, measure=True, strict=False):
        from qasm.openqasm import dumps_qasm2
        return dumps_qasm2(self, measure=measure, strict=strict)

    def _creg_layout(self):
        """[(name, offset, size)] covering every classical bit (named registers first, gaps auto-named)."""
        spans = sorted((off, size, name) for name, (off, size) in self.cregs.items())
        out, cur = [], 0
        used = set(self.cregs)

        def fill(a, b):
            if b > a:
                nm = "c" if "c" not in used else f"c_{a}"
                used.add(nm)
                out.append((nm, a, b - a))
        for off, size, name in spans:
            fill(cur, off)
            out.append((name, off, size))
            cur = off + size
        fill(cur, self.n_clbits)
        return out


    def optimized(self):
        """Peephole-optimized copy (gate cancellation + rotation fusion).
        Returns (new_circuit, stats). See core_engine/optimizer.py."""
        if self.has_dynamic:           # gate cancellation across a measurement / classical branch would be unsound
            return self.copy(), {"skipped": "dynamic circuit (measure/reset/if): optimizer not applied"}
        from core_engine.optimizer import optimize_circuit
        return optimize_circuit(self)

    def depth(self):
        level = [0] * self.n_qubits
        for _, qs, _ in self.ops:
            d = max(level[q] for q in qs) + 1
            for q in qs:
                level[q] = d
        return max(level) if self.ops else 0

    def __len__(self):
        return len(self.ops)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    @staticmethod
    def _op_to_dict(op):
        n, q, p = op
        if n == "if":
            cond, th, el = p
            return {"gate": "if", "qubits": list(q), "cond": cond,
                    "then": [QuantumCircuit._op_to_dict(o) for o in th],
                    "else": [QuantumCircuit._op_to_dict(o) for o in el]}
        return {"gate": n, "qubits": list(q), "params": list(p)}

    def to_dict(self):
        d = {"n_qubits": self.n_qubits, "gates": [self._op_to_dict(o) for o in self.ops]}
        if self.n_clbits:
            d["n_clbits"] = self.n_clbits
        if self.cregs:
            d["cregs"] = {k: list(v) for k, v in self.cregs.items()}
        return d

    @classmethod
    def from_dict(cls, d):
        qc = cls(d["n_qubits"])
        qc.n_clbits = guards.as_index(d.get("n_clbits", 0), "n_clbits")
        if not 0 <= qc.n_clbits <= guards.MAX_CLBITS:
            raise ValueError("n_clbits out of range")
        qc.cregs = {k: (guards.as_index(v[0]), guards.as_index(v[1])) for k, v in d.get("cregs", {}).items()}
        if any(off < 0 or size < 1 or off + size > qc.n_clbits for off, size in qc.cregs.values()):
            raise ValueError("classical register does not fit inside n_clbits")
        for g in d.get("gates", []):
            qc._add_dict_op(g)
        return qc

    def _add_dict_op(self, g):
        name = g["gate"]
        if name == "measure":
            self.measure(g["qubits"][0], int(g["params"][0]))
        elif name == "reset":
            self.reset(g["qubits"][0])
        elif name == "if":
            self.if_block(g["cond"], [self._dict_op_tuple(x) for x in g["then"]],
                          [self._dict_op_tuple(x) for x in g.get("else", [])])
        else:
            self.add(name, g["qubits"], g.get("params", []))

    @staticmethod
    def _dict_op_tuple(g):
        if g["gate"] == "if":
            return ("if", tuple(g["qubits"]), (g["cond"], [QuantumCircuit._dict_op_tuple(x) for x in g["then"]],
                                                [QuantumCircuit._dict_op_tuple(x) for x in g.get("else", [])]))
        return (g["gate"], tuple(g["qubits"]), tuple(g.get("params", ())))

    def to_json(self, **kw):
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_json(cls, text):
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_text(cls, text, n_qubits=None):
        """Lines: 'qubits N' (optional), then '<gate> <q...> <angle...>'.
        '#' starts a comment. Example:  cphase 0 2 1.5708"""
        rows = []
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            tok = line.split()
            if tok[0].lower() == "qubits":
                n_qubits = int(tok[1])
                continue
            rows.append(tok)
        if n_qubits is None:
            hi = 0
            for tok in rows:
                name = ALIASES.get(tok[0].lower(), tok[0].lower())
                if name not in GATE_SPEC:
                    raise ValueError(f"unknown gate '{tok[0]}'")
                nq, npar = GATE_SPEC[name]
                if len(tok) != 1 + nq + npar:
                    raise ValueError(f"bad arguments for '{tok[0]}': {' '.join(tok)}")
                try:
                    hi = max([hi] + [int(t) for t in tok[1:1 + nq]])
                except ValueError:
                    raise ValueError(f"qubit indices must be integers: {' '.join(tok)}")
            n_qubits = hi + 1
        qc = cls(n_qubits)
        for tok in rows:
            name = ALIASES.get(tok[0].lower(), tok[0].lower())
            if name not in GATE_SPEC:
                raise ValueError(f"unknown gate '{tok[0]}'")
            nq, npar = GATE_SPEC[name]
            if len(tok) != 1 + nq + npar:
                raise ValueError(f"bad arguments for '{tok[0]}': {' '.join(tok)}")
            qc.add(name, [int(t) for t in tok[1:1 + nq]], [float(t) for t in tok[1 + nq:]])
        return qc

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def draw(self):
        rows = [f"q{i}: " for i in range(self.n_qubits)]
        pad = max(len(r) for r in rows)
        rows = [r.ljust(pad) for r in rows]
        for name, qs, ps in self.ops:
            if name in ("measure", "reset", "if"):
                label = {"measure": f"M>c{int(ps[0])}" if name == "measure" else "", "reset": "|0>", "if": "IF"}[name]
                w = max(len(label) + 2, 5)
                cells = ["─" * w] * self.n_qubits
                for qq in qs:
                    cells[qq] = f"[{label}]".center(w, "─")
                rows = [r + c for r, c in zip(rows, cells)]
                continue
            label = name.upper()
            if ps:
                label += "(" + ",".join(f"{p:.2f}" for p in ps) + ")"
            w = max(len(label) + 2, 5)
            cells = ["─" * w] * self.n_qubits
            if len(qs) == 1:
                cells[qs[0]] = f"[{label}]".center(w, "─")
            else:
                a, b = qs
                lo, hi = min(a, b), max(a, b)
                for k in range(lo + 1, hi):
                    cells[k] = "┼".center(w, "─")
                if name == "cnot":
                    cells[a], cells[b] = "●".center(w, "─"), "⊕".center(w, "─")
                elif name == "cz":
                    cells[a] = cells[b] = "●".center(w, "─")
                elif name in ("swap", "iswap"):
                    cells[a] = cells[b] = ("x" if name == "swap" else "iSW").center(w, "─")
                else:  # cphase
                    cells[a] = "●".center(w, "─")
                    cells[b] = f"[{label}]".center(w, "─")
            rows = [r + c for r, c in zip(rows, cells)]
        return "\n".join(rows)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def _pick_backend(self, backend):
        if backend not in ("auto", "statevector", "mps", "density"):
            raise ValueError("backend must be 'auto', 'statevector', 'mps' or 'density'")
        return backend

    def _run_statevector(self, dtype=None):
        from core_engine.statevector import QuantumState
        dtype = np.complex128 if dtype is None else dtype
        limit = dense_limit(dtype)
        if self.n_qubits > limit:
            raise MemoryError(
                f"{self.n_qubits} qubits does not fit the dense statevector backend "
                f"on this machine right now (limit {limit}). Use backend='mps'.")
        if self.has_dynamic:
            raise ValueError("circuit has mid-circuit measure/reset/if ops: use run() (counts) or "
                             "core_engine.dynamic.run_trajectory() (one collapsed state)")
        qs = QuantumState(self.n_qubits, dtype)
        from core_engine import fusion
        if fusion.enabled() and self.n_qubits >= fusion.MIN_QUBITS and qs.state.dtype == np.complex128:
            qs.state = fusion.zero_state(self.n_qubits)          # 64-byte aligned
            fusion.run_gates(qs.state, fusion.circuit_gates(self), self.n_qubits)
            return qs
        for name, q, p in self.ops:
            apply_unitary_op(qs, name, q, p)
        return qs

    def _run_mps(self, max_bond_dim=None, bond_guard=None):
        from core_engine.mps_engine import MPSState
        if self.n_qubits > MPS_LIMIT:
            raise ValueError(f"MPS backend limited to {MPS_LIMIT} qubits")
        if self.has_dynamic:
            raise ValueError("circuit has dynamic ops: use run(backend='mps') which routes to core_engine.dynamic")
        m = MPSState(self.n_qubits, max_bond_dim=max_bond_dim, bond_guard=bond_guard)
        from core_engine import fusion
        if m.engine == "cpp" and fusion.enabled():
            m.apply_program(fusion.circuit_gates(self))          # fused: one SVD per run of gates on a pair
            return m
        for name, q, p in self.ops:
            getattr(m, name)(*q, *p)
        return m

    def statevector(self):
        """Dense final state (small n only)."""
        return self._run_statevector().get_statevector()

    def _sample_dense(self, qs, shots, rng):
        probs = qs.probabilities()
        np.cumsum(probs, out=probs)                    # in place: no extra big array
        draws = np.minimum(np.searchsorted(probs, rng.random(shots) * probs[-1]), qs.size - 1)
        values, freq = np.unique(draws, return_counts=True)
        return {format(int(v), f"0{self.n_qubits}b"): int(c) for v, c in zip(values, freq)}

    def _run_auto(self, shots, seed, max_bond_dim, rng, dtype=None):
        """Adaptive: dense for small n; otherwise MPS with a guard that hands
        the circuit to the dense simulator if the entanglement makes MPS
        more expensive than a statevector (and the state still fits in RAM)."""
        from core_engine.mps_engine import BondGuardExceeded
        n = self.n_qubits
        limit = dense_limit(dtype)
        if n <= DENSE_FIRST_LIMIT:
            qs = self._run_statevector(dtype)
            return {"backend": "statevector", "shots": shots,
                    "counts": self._sample_dense(qs, shots, rng),
                    "auto_reason": f"{n} qubits: dense is instant"}
        guard = max(8, int(2 ** (n / 3) / 1.5)) if n <= limit else None
        try:
            m = self._run_mps(max_bond_dim, bond_guard=guard)
        except BondGuardExceeded:
            qs = self._run_statevector(dtype)
            return {"backend": "statevector", "shots": shots,
                    "counts": self._sample_dense(qs, shots, rng),
                    "auto_reason": f"entanglement grew past bond {guard}: dense is cheaper"}
        res = {"backend": "mps", "shots": shots, "counts": m.sample(shots, seed=seed),
               "max_bond_dim_used": m.max_bond(), "truncation_error": m.truncation_error,
               "estimated_fidelity": m.estimated_fidelity(), "mps_memory_bytes": m.memory_bytes(),
               "auto_reason": "low entanglement: MPS is cheaper" if n <= limit
               else f"{n} qubits does not fit a dense state here: MPS"}
        return res

    def run(self, shots=1024, backend="auto", seed=None, max_bond_dim=None,
            noise=None, noise_method="auto", trajectories=None, precision="double",
            optimize=False):
        """Execute and return {'counts', 'backend', 'shots', ...extras}.

        backend      : 'auto' (adaptive), 'statevector', 'mps'
        noise        : a PulseNoiseModel -> noisy run
        noise_method : 'auto' (exact density matrix up to 8 qubits, quantum
                       trajectories above), 'density', or 'trajectory'
        precision    : 'double' (complex128, default) or 'single' (complex64:
                       half the memory, one more qubit, ~1e-6 accuracy) for
                       the dense statevector
        optimize     : run the peephole optimizer (core_engine/optimizer.py)
                       before execution (gate cancellation + rotation fusion)
        """
        if precision not in ("double", "single"):
            raise ValueError("precision must be 'double' or 'single'")
        dtype = np.complex64 if precision == "single" else np.complex128
        if optimize:
            self, _ = self.optimized()
        if guards.as_index(shots, "shots") < 1:
            raise ValueError("shots must be >= 1")
        backend = self._pick_backend(backend)
        if self.has_dynamic:
            if backend == "density":
                raise ValueError("backend='density' is for unitary circuits; dynamic circuits use trajectories")
            from core_engine.dynamic import execute
            return execute(self, shots=shots, backend=backend, seed=seed, max_bond_dim=max_bond_dim, dtype=dtype,
                           noise=noise)
        rng = np.random.default_rng(seed)
        if noise is not None and getattr(noise, "is_kraus_model", False):
            # Kraus-channel NoiseModel (noise_channel/kraus.py): T1/T2, depolarizing, readout
            from noise_channel.kraus import run_noisy_kraus
            method = {"auto": "auto", "density": "density", "trajectory": "trajectory"}.get(noise_method)
            if method is None:
                raise ValueError("noise_method must be 'auto', 'density' or 'trajectory'")
            return run_noisy_kraus(self, noise, shots=shots, method=method, seed=seed,
                                   trajectories=trajectories)
        if noise is not None:
            if noise_method not in ("auto", "density", "trajectory"):
                raise ValueError("noise_method must be 'auto', 'density' or 'trajectory'")
            use_density = (noise_method == "density" or
                           (noise_method == "auto" and self.n_qubits <= 8 and backend != "mps"))
            if use_density:
                from noise_channel.pulse_noise import run_noisy_circuit
                return run_noisy_circuit(self, noise, shots=shots, seed=seed)
            from noise_channel.trajectories import run_noisy_trajectories
            engine = {"auto": "auto", "statevector": "statevector", "mps": "mps",
                      "density": "auto"}[backend]
            return run_noisy_trajectories(self, noise, shots=shots, trajectories=trajectories,
                                          seed=seed, engine=engine, max_bond_dim=max_bond_dim)
        if backend == "auto":
            return self._run_auto(shots, seed, max_bond_dim, rng, dtype)
        if backend == "statevector":
            qs = self._run_statevector(dtype)
            return {"backend": "statevector", "shots": shots, "precision": precision,
                    "counts": self._sample_dense(qs, shots, rng)}
        if backend == "mps":
            m = self._run_mps(max_bond_dim)
            return {"backend": "mps", "shots": shots,
                    "counts": m.sample(shots, seed=seed),
                    "max_bond_dim_used": m.max_bond(),
                    "truncation_error": m.truncation_error,
                    "estimated_fidelity": m.estimated_fidelity(),
                    "mps_memory_bytes": m.memory_bytes()}
        from noise_channel.pulse_noise import run_noisy_circuit   # backend='density' w/o noise
        raise ValueError("backend='density' needs a noise model; pass noise=PulseNoiseModel(...)")

    def __repr__(self):
        return f"QuantumCircuit({self.n_qubits} qubits, {len(self.ops)} gates, depth {self.depth()})"
