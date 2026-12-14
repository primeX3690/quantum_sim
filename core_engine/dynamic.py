"""
dynamic.py -- execution of dynamic circuits: mid-circuit measurement, reset and classical feed-forward.

A QuantumCircuit becomes "dynamic" when its op list contains any of

    ("measure", (q,), (cbit,))                    projective Z measurement of qubit q into classical bit cbit
    ("reset",   (q,), ())                         measure, then flip back to |0> if the outcome was 1
    ("if",      qubits, (cond, then_ops, else_ops))   classical feed-forward; ops are ordinary / dynamic ops

`cond` is a small JSON-friendly expression tree over the classical register:
    ["num", v]   ["bit", i]   ["reg", [bit indices, LSB first]]   ["bin", op, a, b]   ["un", op, a]
with  op in  == != < <= > >= && || & | ^ + - * / % **   and unary  ! ~ -.

Noise (v3.3): execute(..., noise=NoiseModel) runs quantum trajectories through the compiled steps of
noise_channel/dynamic_noise.py -- gate errors, T1/T2 idle relaxation (also across the classical feed-forward latency if
model.measure_ns is set), optional ZZ crosstalk, readout error on the recorded bits (feed-forward sees the NOISY bit).

Execution strategies (statevector backend, noiseless)
  * exact branching  : every measurement splits the (state, classical bits) pair into its two outcomes with their
                       Born probabilities, feed-forward is evaluated per branch, the final classical distribution is
                       exact and `shots` samples are drawn from it.  Used while the number of live branches stays
                       <= max_branches.
  * Monte Carlo      : one collapsed trajectory per shot (the unitary prefix before the first dynamic op is computed
                       once and copied).  Used automatically when branching explodes.
MPS backend: Monte Carlo trajectories on a copied MPS (collapse = projector on the orthogonality centre).

Result counts use Qiskit bit order (highest classical bit first).  A circuit with no classical bits at all is read
out on all qubits at the end, qubit 0 first (same convention as the rest of the engine).
"""
import numpy as np

DYNAMIC_OPS = ("measure", "reset", "if")


class TooManyBranches(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------
# classical expressions
# ---------------------------------------------------------------------------------------------------------------
def eval_cond(tree, cbits):
    """Evaluate a condition tree for classical register value `cbits` (int bitmask, bit i = clbit i)."""
    k = tree[0]
    if k == "num":
        return tree[1]
    if k == "bit":
        return (cbits >> int(tree[1])) & 1
    if k == "reg":
        v = 0
        for j, b in enumerate(tree[1]):
            v |= ((cbits >> int(b)) & 1) << j
        return v
    if k == "un":
        a = eval_cond(tree[2], cbits)
        if tree[1] == "!":
            return 0 if a else 1
        if tree[1] == "~":
            return ~int(a)
        if tree[1] == "-":
            return -a
        if tree[1] == "+":
            return a
        raise ValueError(f"unknown unary operator {tree[1]!r}")
    if k == "bin":
        op = tree[1]
        if op == "&&":
            return 1 if (eval_cond(tree[2], cbits) and eval_cond(tree[3], cbits)) else 0
        if op == "||":
            return 1 if (eval_cond(tree[2], cbits) or eval_cond(tree[3], cbits)) else 0
        a, b = eval_cond(tree[2], cbits), eval_cond(tree[3], cbits)
        if op == "==": return int(a == b)
        if op == "!=": return int(a != b)
        if op == "<": return int(a < b)
        if op == "<=": return int(a <= b)
        if op == ">": return int(a > b)
        if op == ">=": return int(a >= b)
        if op == "&": return int(a) & int(b)
        if op == "|": return int(a) | int(b)
        if op == "^": return int(a) ^ int(b)
        if op == "+": return a + b
        if op == "-": return a - b
        if op == "*": return a * b
        if op == "/": return a // b if b else 0
        if op == "%": return a % b if b else 0
        if op == "**":
            if abs(b) > 64 or abs(a) > 1 << 64:
                raise ValueError("exponent too large in classical condition")
            return a ** b
        raise ValueError(f"unknown binary operator {op!r}")
    raise ValueError(f"bad condition node {tree!r}")


def cond_truth(tree, cbits):
    return bool(eval_cond(tree, cbits))


def cond_bits(tree):
    """Classical bit indices a condition reads."""
    k = tree[0]
    if k == "bit":
        return {int(tree[1])}
    if k == "reg":
        return {int(b) for b in tree[1]}
    if k == "un":
        return cond_bits(tree[2])
    if k == "bin":
        return cond_bits(tree[2]) | cond_bits(tree[3])
    return set()


def ops_qubits(ops):
    s = set()
    for name, q, p in ops:
        s.update(int(x) for x in q)
        if name == "if":
            s |= ops_qubits(p[1]) | ops_qubits(p[2])
    return s


def split_prefix(ops):
    """(unitary prefix, remainder) split at the first dynamic op."""
    for i, (name, _q, _p) in enumerate(ops):
        if name in DYNAMIC_OPS:
            return ops[:i], ops[i:]
    return ops, []


# ---------------------------------------------------------------------------------------------------------------
# gate application helpers shared with circuit.py
# ---------------------------------------------------------------------------------------------------------------
def _apply_sv(qs, name, q, p):
    from core_engine.circuit import apply_unitary_op
    apply_unitary_op(qs, name, q, p)


def _apply_mps(m, name, q, p):
    getattr(m, {"sdg": "sdg", "cnot": "cnot"}.get(name, name))(*q, *p)


# ---------------------------------------------------------------------------------------------------------------
# exact branching (statevector)
# ---------------------------------------------------------------------------------------------------------------
class _Branch:
    __slots__ = ("p", "qs", "c")

    def __init__(self, p, qs, c):
        self.p, self.qs, self.c = p, qs, c


def _clone(qs):
    from core_engine.statevector import QuantumState
    new = QuantumState.__new__(QuantumState)
    new.n_qubits, new.size, new.state = qs.n_qubits, qs.size, qs.state.copy()
    return new


def _project(qs, q, outcome, prob):
    t = qs.state.reshape(1 << q, 2, 1 << (qs.n_qubits - 1 - q))
    t[:, 1 - outcome, :] = 0.0
    qs.state /= np.sqrt(prob)


def _branch_cap(n_qubits, dtype, requested):
    """Every live branch holds a full statevector: cap by RAM, not just by count.
    (A measurement briefly holds old + new branches, hence the factor 4.)"""
    from core_engine import kernels
    per = np.dtype(dtype).itemsize << n_qubits
    return max(1, min(requested, int(kernels.available_memory_bytes() // (4 * per))))


def _run_branches(ops, branches, max_branches, cut=1e-15):
    for name, q, p in ops:
        if name == "measure" or name == "reset":
            nxt = []
            for b in branches:
                p1 = b.qs.probability_of_one(q[0])
                for outcome, pr in ((0, 1.0 - p1), (1, p1)):
                    if pr <= cut:
                        continue
                    qs = _clone(b.qs)
                    _project(qs, q[0], outcome, pr)
                    c = b.c
                    if name == "measure":
                        cb = int(p[0])
                        c = (c & ~(1 << cb)) | (outcome << cb)
                    elif outcome:
                        qs.apply_x(q[0])
                    nxt.append(_Branch(b.p * pr, qs, c))
            branches = nxt
            if len(branches) > max_branches:
                raise TooManyBranches(len(branches))
        elif name == "if":
            cond, then_ops, else_ops = p
            yes = [b for b in branches if cond_truth(cond, b.c)]
            no = [b for b in branches if not cond_truth(cond, b.c)]
            out = []
            if yes:
                out += _run_branches(then_ops, yes, max_branches, cut)
            if no:
                out += _run_branches(else_ops, no, max_branches, cut) if else_ops else no
            branches = out
            if len(branches) > max_branches:
                raise TooManyBranches(len(branches))
        else:
            for b in branches:
                _apply_sv(b.qs, name, q, p)
    return branches


def _format(value, width):
    return format(int(value), f"0{width}b")


def _counts_from_distribution(keys, probs, shots, rng, width):
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    draws = rng.multinomial(shots, probs)
    return {_format(keys[i], width): int(c) for i, c in enumerate(draws) if c}


def _exact_statevector(circuit, shots, rng, max_branches, dtype):
    from core_engine.statevector import QuantumState
    prefix, rest = split_prefix(circuit.ops)
    qs = QuantumState(circuit.n_qubits, dtype)
    for name, q, p in prefix:
        _apply_sv(qs, name, q, p)
    branches = _run_branches(rest, [_Branch(1.0, qs, 0)], _branch_cap(circuit.n_qubits, dtype, max_branches))
    total = sum(b.p for b in branches)
    ncl = circuit.n_clbits
    if ncl:
        dist = {}
        for b in branches:
            dist[b.c] = dist.get(b.c, 0.0) + b.p / total
        keys = sorted(dist)
        counts = _counts_from_distribution(keys, [dist[k] for k in keys], shots, rng, ncl)
    else:
        n = circuit.n_qubits
        prob = np.zeros(1 << n)
        for b in branches:
            prob += (b.p / total) * (np.abs(b.qs.state) ** 2)
        keys = np.nonzero(prob > 0)[0]
        counts = _counts_from_distribution(keys, prob[keys], shots, rng, n)
    return {"backend": "statevector", "shots": shots, "counts": counts, "method": "exact-branching",
            "branches": len(branches), "n_clbits": ncl}


# ---------------------------------------------------------------------------------------------------------------
# Monte-Carlo trajectories (statevector and MPS)
# ---------------------------------------------------------------------------------------------------------------
class _SVOps:
    name = "statevector"

    @staticmethod
    def new(circuit, dtype):
        from core_engine.statevector import QuantumState
        return QuantumState(circuit.n_qubits, dtype)

    apply = staticmethod(_apply_sv)
    clone = staticmethod(_clone)

    @staticmethod
    def measure(st, q, rng):
        return st.measure_qubit(q, rng)

    @staticmethod
    def flip(st, q):
        st.apply_x(q)

    @staticmethod
    def final_bits(st, rng):
        probs = np.abs(st.state) ** 2
        probs = probs / probs.sum()
        return int(rng.choice(len(probs), p=probs))


class _MPSOps:
    name = "mps"

    def __init__(self, max_bond_dim):
        self.max_bond_dim = max_bond_dim

    def new(self, circuit, dtype):
        from core_engine.mps_engine import MPSState
        return MPSState(circuit.n_qubits, max_bond_dim=self.max_bond_dim)

    apply = staticmethod(_apply_mps)

    @staticmethod
    def clone(st):
        return st.copy()

    @staticmethod
    def measure(st, q, rng):
        return st.measure_qubit(q, rng)

    @staticmethod
    def flip(st, q):
        st.x(q)

    @staticmethod
    def final_bits(st, rng):
        key = st.sample(1, seed=int(rng.integers(1 << 62)))
        s = next(iter(key))
        return int(s, 2)


def _run_shot(ops, st, c, rng, B):
    for name, q, p in ops:
        if name == "measure":
            out = B.measure(st, q[0], rng)
            cb = int(p[0])
            c = (c & ~(1 << cb)) | (out << cb)
        elif name == "reset":
            if B.measure(st, q[0], rng):
                B.flip(st, q[0])
        elif name == "if":
            cond, then_ops, else_ops = p
            c = _run_shot(then_ops if cond_truth(cond, c) else else_ops, st, c, rng, B)
        else:
            B.apply(st, name, q, p)
    return c


def _monte_carlo(circuit, shots, rng, B, dtype):
    prefix, rest = split_prefix(circuit.ops)
    base = B.new(circuit, dtype)
    for name, q, p in prefix:
        B.apply(base, name, q, p)
    ncl = circuit.n_clbits
    width = ncl if ncl else circuit.n_qubits
    counts = {}
    max_bond = 0
    for _ in range(shots):
        st = B.clone(base)
        c = _run_shot(rest, st, 0, rng, B)
        key = c if ncl else B.final_bits(st, rng)
        s = _format(key, width)
        counts[s] = counts.get(s, 0) + 1
        if B.name == "mps":
            max_bond = max(max_bond, st.max_bond())
    out = {"backend": B.name, "shots": shots, "counts": counts, "method": "monte-carlo", "n_clbits": ncl}
    if B.name == "mps":
        out["max_bond_dim_used"] = max_bond
    return out


# ---------------------------------------------------------------------------------------------------------------
def _run_noisy_steps(steps, st, c, rng, B, model):
    from noise_channel import dynamic_noise as dn
    for step in steps:
        kind = step[0]
        if kind == "unitary":
            B.apply_matrix(st, step[1], step[2])
        elif kind == "kraus":
            B.kraus(st, step[1], step[2], rng)
        elif kind == "measure":
            out = B.measure(st, step[1], rng)
            rec = dn.readout_flip(model, step[1], out, rng)          # state collapses to the TRUE outcome
            c = (c & ~(1 << step[2])) | (rec << step[2])
        elif kind == "reset":
            if B.measure(st, step[1], rng):
                B.flip(st, step[1])
        elif kind == "if":
            c = _run_noisy_steps(step[2] if cond_truth(step[1], c) else step[3], st, c, rng, B, model)
        else:
            raise ValueError(f"unknown step {kind!r}")
    return c


class _NoisySV(_SVOps):
    @staticmethod
    def apply_matrix(st, U, qs):
        st.apply_gate(U, list(qs))

    @staticmethod
    def kraus(st, ops, qs, rng):
        from noise_channel import dynamic_noise as dn
        dn.sv_kraus(st, ops, qs, rng)


class _NoisyMPS(_MPSOps):
    @staticmethod
    def apply_matrix(st, U, qs):
        if len(qs) == 1:
            st.apply_1q(U, qs[0])
        else:
            st.apply_2q(U, qs[0], qs[1])

    @staticmethod
    def kraus(st, ops, qs, rng):
        from noise_channel import dynamic_noise as dn
        dn.mps_kraus(st, ops, qs, rng)


def _execute_noisy(circuit, model, shots, backend, seed, max_bond_dim, dtype):
    from noise_channel.dynamic_noise import compile_dynamic, readout_flip
    from noise_channel import dynamic_noise as _dn
    _dn.clear_cache()
    steps = compile_dynamic(model, circuit)
    rng = np.random.default_rng(seed)
    B = _NoisySV if backend == "statevector" else _NoisyMPS(max_bond_dim)
    ncl, n = circuit.n_clbits, circuit.n_qubits
    width = ncl if ncl else n
    counts, max_bond = {}, 0
    for _ in range(shots):
        st = B.new(circuit, dtype)
        c = _run_noisy_steps(steps, st, 0, rng, B, model)
        if ncl:
            key = c
        else:                                   # no classical bits: read out every qubit at the end, with readout error
            key = B.final_bits(st, rng)
            bits = [(key >> (n - 1 - q)) & 1 for q in range(n)]
            bits = [readout_flip(model, q, b, rng) for q, b in enumerate(bits)]
            key = int("".join(map(str, bits)), 2)
        k = _format(key, width)
        counts[k] = counts.get(k, 0) + 1
        if backend == "mps":
            max_bond = max(max_bond, st.max_bond())
    out = {"backend": backend, "shots": shots, "counts": counts, "method": "noisy-trajectories",
           "n_clbits": ncl, "noise_model": model.name}
    if backend == "mps":
        out["max_bond_dim_used"] = max_bond
    return out


def execute(circuit, shots=1024, backend="auto", seed=None, max_bond_dim=None, dtype=None,
            max_branches=512, method="auto", noise=None):
    """Run a dynamic circuit. backend: 'auto'|'statevector'|'mps'. method: 'auto'|'exact'|'monte-carlo'.
    noise: a noise_channel NoiseModel (or CrosstalkNoiseModel) -> quantum-trajectory simulation."""
    if backend not in ("auto", "statevector", "mps"):
        raise ValueError("dynamic circuits support backend 'auto', 'statevector' or 'mps'")
    if method not in ("auto", "exact", "monte-carlo"):
        raise ValueError("method must be 'auto', 'exact' or 'monte-carlo'")
    if shots < 1:
        raise ValueError("shots must be >= 1")
    from core_engine.circuit import dense_limit
    dtype = np.complex128 if dtype is None else dtype
    rng = np.random.default_rng(seed)
    n = circuit.n_qubits
    if backend == "auto":
        backend = "statevector" if n <= min(20, dense_limit(dtype)) else "mps"
    if noise is not None:
        if method == "exact":
            raise ValueError("exact branching is not available with a noise model (trajectories are sampled)")
        if backend == "statevector" and n > dense_limit(dtype):
            raise MemoryError(f"{n} qubits does not fit the dense statevector here; use backend='mps'")
        return _execute_noisy(circuit, noise, shots, backend, seed, max_bond_dim, dtype)
    if backend == "statevector":
        if n > dense_limit(dtype):
            raise MemoryError(f"{n} qubits does not fit the dense statevector here; use backend='mps'")
        if method in ("auto", "exact"):
            try:
                return _exact_statevector(circuit, shots, rng, max_branches if method == "auto" else 1 << 16, dtype)
            except TooManyBranches:
                if method == "exact":
                    raise
        return _monte_carlo(circuit, shots, rng, _SVOps, dtype)
    if method == "exact":
        raise ValueError("exact branching is implemented for the statevector backend only")
    return _monte_carlo(circuit, shots, rng, _MPSOps(max_bond_dim), dtype)


def run_trajectory(circuit, seed=None, backend="statevector", max_bond_dim=None):
    """One collapsed trajectory -> (final state object, classical register int). For tests and debugging."""
    rng = np.random.default_rng(seed)
    B = _SVOps if backend == "statevector" else _MPSOps(max_bond_dim)
    prefix, rest = split_prefix(circuit.ops)
    st = B.new(circuit, np.complex128)
    for name, q, p in prefix:
        B.apply(st, name, q, p)
    c = _run_shot(rest, st, 0, rng, B)
    return st, c
