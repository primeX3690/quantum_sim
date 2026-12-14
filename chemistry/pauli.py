"""
pauli.py
---------
Pauli-sum Hamiltonians: parse, combine, measure, exponentiate.

A Hamiltonian is a PauliSum = {Pauli string: coefficient}. Strings are written
qubit-0-first ("XIZ" = X on qubit 0, Z on qubit 2), matching the engine's convention.

Parsing accepts the formats chemistry/materials tools print:
    PauliSum.from_string("-0.81 I + 0.17 Z0 - 0.22 Z1 + 0.12 Z0 Z1 + 0.045 X0 X1")
    PauliSum.from_string("0.5 * X0 X1 + 0.5*Y0 Y1", n_qubits=2)
    PauliSum.from_string("0.25 XXI - 0.1 IZZ")                       # dense labels
    PauliSum.from_dict({"ZZ": 1.0, "XI": 0.5})

Evaluate:
    H.expectation(statevector)       dense state (C++ kernel when built, grouped NumPy otherwise)
    H.expectation(mps_state)         MPSState, O(terms * n * chi^3), no 2^n vector
    H.apply(psi)                     H|psi>
    H.to_matrix() / H.exact_ground_energy(...)   small-n reference
Compile:
    exp_pauli_circuit(circuit, "XYZ", theta)   gates for exp(-i theta P)
    trotter_circuit(H, t, steps, order)         first/second-order Trotter evolution circuit
NumPy only (scipy optional for large exact diagonalisation).
"""
import re
import numpy as np

_PH = {0: 1, 1: 1j, 2: -1, 3: -1j}
_MATS = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], dtype=complex),
         "Y": np.array([[0, -1j], [1j, 0]], dtype=complex), "Z": np.array([[1, 0], [0, -1]], dtype=complex)}
_COMPILE_BYTES_LIMIT = 600 * 2 ** 20


def label_masks(label):
    """'XIZY' -> (xmask, zmask, nY) with qubit 0 as the MOST significant index bit."""
    n = len(label)
    x = z = ny = 0
    for q, c in enumerate(label):
        bit = 1 << (n - 1 - q)
        if c == "X":
            x |= bit
        elif c == "Z":
            z |= bit
        elif c == "Y":
            x |= bit; z |= bit; ny += 1
        elif c != "I":
            raise ValueError(f"bad Pauli letter {c!r} in {label!r}")
    return x, z, ny


def multiply_labels(a, b):
    """Product of two Pauli strings -> (phase, label), a*b = phase * label."""
    if len(a) != len(b):
        raise ValueError("Pauli strings must have equal length")
    phase, out = 1, []
    table = {("X", "Y"): (1j, "Z"), ("Y", "Z"): (1j, "X"), ("Z", "X"): (1j, "Y"),
             ("Y", "X"): (-1j, "Z"), ("Z", "Y"): (-1j, "X"), ("X", "Z"): (-1j, "Y")}
    for p, q in zip(a, b):
        if p == "I":
            out.append(q)
        elif q == "I":
            out.append(p)
        elif p == q:
            out.append("I")
        else:
            ph, r = table[(p, q)]
            phase *= ph
            out.append(r)
    return phase, "".join(out)


class PauliSum:
    MAX_QUBITS = 4096

    def __init__(self, n_qubits, terms=None):
        if isinstance(n_qubits, bool) or int(n_qubits) != n_qubits or not 1 <= int(n_qubits) <= self.MAX_QUBITS:
            raise ValueError(f"n_qubits must be an integer between 1 and {self.MAX_QUBITS}")
        self.n = int(n_qubits)
        self.terms = {}
        self._compiled = None
        for lab, c in (terms or {}).items():
            self.add(lab, c)

    # -- construction -------------------------------------------------------
    def add(self, label, coeff):
        if len(label) != self.n:
            raise ValueError(f"Pauli string {label!r} has length {len(label)}, expected {self.n}")
        for ch in label:
            if ch not in "IXYZ":
                raise ValueError(f"bad Pauli letter {ch!r}")
        self.terms[label] = self.terms.get(label, 0) + coeff
        self._compiled = None
        return self

    @classmethod
    def from_dict(cls, d, n_qubits=None):
        n = n_qubits or len(next(iter(d)))
        return cls(n, d)

    @classmethod
    def from_string(cls, text, n_qubits=None):
        text = text.replace("\n", " ").replace("−", "-").strip()
        if not text:
            raise ValueError("empty Hamiltonian string")
        # split into signed terms
        parts = [t for t in re.split(r"(?<![eE])(?=[+-])", text) if t.strip()]
        raw = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            sign = -1.0 if p.startswith("-") else 1.0
            p = p.lstrip("+-").strip()
            m = re.match(r"^((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\*?\s*(.*)$", p)
            coeff, rest = (float(m.group(1)), m.group(2).strip()) if m else (1.0, p)
            if not np.isfinite(coeff):
                raise ValueError(f"coefficient in {p!r} is not finite")
            rest = rest.replace("*", " ").strip()
            raw.append((sign * coeff, rest))
        facs, maxq = [], -1
        for coeff, rest in raw:
            toks = rest.split() if rest else []
            if len(toks) == 1 and re.fullmatch(r"[IXYZ]{2,}", toks[0]):
                facs.append((coeff, ("label", toks[0])))
                maxq = max(maxq, len(toks[0]) - 1)
                continue
            ops = []
            for t in toks:
                m = re.fullmatch(r"([IXYZ])_?(\d+)?", t)
                if not m:
                    raise ValueError(f"cannot parse Pauli factor {t!r}")
                if m.group(1) == "I" and m.group(2) is None:
                    continue
                if m.group(2) is None:
                    raise ValueError(f"Pauli factor {t!r} needs a qubit index, e.g. {t}0")
                ops.append((m.group(1), int(m.group(2))))
                maxq = max(maxq, int(m.group(2)))
            facs.append((coeff, ("ops", ops)))
        n = n_qubits or (maxq + 1)
        if n < 1:
            raise ValueError("cannot infer the number of qubits; pass n_qubits")
        if n > cls.MAX_QUBITS:                     # "Z999999999" used to allocate a billion-entry label list
            raise ValueError(f"Hamiltonian would need {n} qubits (limit {cls.MAX_QUBITS})")
        H = cls(n)
        for coeff, (kind, v) in facs:
            if kind == "label":
                if len(v) != n:
                    raise ValueError(f"label {v!r} length != n_qubits {n}")
                H.add(v, coeff)
            else:
                lab = ["I"] * n
                for c, q in v:
                    if q >= n:
                        raise ValueError(f"qubit index {q} >= n_qubits {n}")
                    if lab[q] != "I":
                        raise ValueError("two Pauli factors on the same qubit in one term; multiply them first")
                    lab[q] = c
                H.add("".join(lab), coeff)
        return H

    # -- algebra ------------------------------------------------------------
    def copy(self):
        return PauliSum(self.n, dict(self.terms))

    def __add__(self, o):
        if isinstance(o, (int, float, complex)):
            o = PauliSum(self.n, {"I" * self.n: o})
        r = self.copy()
        for l, c in o.terms.items():
            r.add(l, c)
        return r

    __radd__ = __add__

    def __mul__(self, o):
        if isinstance(o, (int, float, complex)):
            return PauliSum(self.n, {l: c * o for l, c in self.terms.items()})
        r = PauliSum(self.n)
        for l1, c1 in self.terms.items():
            for l2, c2 in o.terms.items():
                ph, l = multiply_labels(l1, l2)
                r.add(l, c1 * c2 * ph)
        return r

    __rmul__ = lambda self, o: self.__mul__(o)

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        return self + (-o if isinstance(o, PauliSum) else -o)

    def dagger(self):
        return PauliSum(self.n, {l: np.conj(c) for l, c in self.terms.items()})

    def simplify(self, tol=1e-12):
        self.terms = {l: c for l, c in self.terms.items() if abs(c) > tol}
        self._compiled = None
        return self

    def is_hermitian(self, tol=1e-9):
        return all(abs(np.imag(c)) < tol for c in self.terms.values())

    def real_coeffs(self):
        if not self.is_hermitian():
            raise ValueError("Hamiltonian has complex coefficients (not Hermitian)")
        return {l: float(np.real(c)) for l, c in self.terms.items()}

    def __len__(self):
        return len(self.terms)

    def __repr__(self):
        return f"PauliSum({self.n} qubits, {len(self.terms)} terms)"

    def to_string(self, max_terms=8):
        items = sorted(self.terms.items(), key=lambda kv: -abs(kv[1]))[:max_terms]
        s = " ".join(f"{c.real if abs(c.imag) < 1e-12 else c:+.6g}*{l}" for l, c in items)
        return s + (" ..." if len(self.terms) > max_terms else "")

    def to_dict(self):
        return {"n_qubits": self.n, "terms": [[l, float(np.real(c)), float(np.imag(c))] for l, c in self.terms.items()]}

    @classmethod
    def from_json_dict(cls, d):
        return cls(d["n_qubits"], {l: complex(re, im) for l, re, im in d["terms"]})

    # -- dense / compiled evaluation ---------------------------------------
    def _compile(self):
        """Group terms by X-mask: H psi [x ^ xm] = d_xm[x] psi[x] with d_xm a coefficient vector."""
        if self._compiled is not None:
            return self._compiled
        dim = 1 << self.n
        est = len({label_masks(l)[0] for l in self.terms}) * dim * 16
        if est > _COMPILE_BYTES_LIMIT:
            self._compiled = False
            return False
        idx = np.arange(dim, dtype=np.uint64)
        par = np.zeros(dim, dtype=np.int8)           # popcount parity table
        for b in range(self.n):
            par ^= ((idx >> np.uint64(b)) & np.uint64(1)).astype(np.int8)
        groups = {}
        for lab, c in self.terms.items():
            xm, zm, ny = label_masks(lab)
            sign = 1 - 2 * par[(idx & np.uint64(zm))].astype(np.int8)
            d = groups.setdefault(xm, np.zeros(dim, dtype=complex))
            d += c * _PH[ny % 4] * sign
        self._compiled = [(xm, d) for xm, d in groups.items()]
        return self._compiled

    def apply(self, psi):
        """H|psi> for a dense vector."""
        comp = self._compile()
        if comp is False:
            return self._apply_terms(psi)
        dim = 1 << self.n
        idx = np.arange(dim, dtype=np.int64)
        out = np.zeros(dim, dtype=complex)
        for xm, d in comp:
            out[idx ^ xm] += d * psi          # (H psi)[y] with y = x ^ xm
        return out

    def _apply_terms(self, psi):
        out = np.zeros_like(psi, dtype=complex)
        idx = np.arange(len(psi), dtype=np.int64)
        for lab, c in self.terms.items():
            xm, zm, ny = label_masks(lab)
            x = idx ^ xm
            sign = 1 - 2 * (np.array([bin(int(v)).count("1") & 1 for v in (x & zm)]) if len(psi) < 4096 else _parity(x & zm))
            out += c * _PH[ny % 4] * sign * psi[x]
        return out

    def expectation(self, state):
        """<state|H|state>. `state` is a dense vector or an MPSState. Returns a float (real part)."""
        if hasattr(state, "tensors"):
            return self.expectation_mps(state)
        psi = np.asarray(state, dtype=complex)
        if len(psi) != 1 << self.n:
            raise ValueError("state length does not match the number of qubits")
        try:
            from core_engine import cpp_backend as cpp
        except ImportError:
            cpp = None
        if cpp is not None and cpp.available() and self.n >= 16 and psi.flags.c_contiguous:
            labs = list(self.terms)
            ev = cpp.pauli_expectation_labels(psi, labs, self.n)
            return float(sum(np.real(self.terms[l]) * e for l, e in zip(labs, ev)))
        comp = self._compile()
        if comp is False:
            return float(np.real(np.vdot(psi, self._apply_terms(psi))))
        return float(np.real(np.vdot(psi, self.apply(psi))))

    def expectation_mps(self, mps):
        """Term-by-term MPS contraction; never builds 2^n amplitudes."""
        if mps.n_qubits != self.n:
            raise ValueError("MPS size does not match the Hamiltonian")
        total = 0.0
        for lab, c in self.terms.items():
            env = np.ones((1, 1), dtype=complex)
            for i, A in enumerate(mps.tensors):
                B = A if lab[i] == "I" else np.einsum("ps,lsr->lpr", _MATS[lab[i]], A)
                env = np.einsum("ab,asc,bsd->cd", env, B, A.conj())
            total += np.real(c * env[0, 0])
        return float(total)

    def to_matrix(self):
        if self.n > 13:
            raise MemoryError("to_matrix limited to 13 qubits")
        dim = 1 << self.n
        M = np.zeros((dim, dim), dtype=complex)
        idx = np.arange(dim)
        for lab, c in self.terms.items():
            xm, zm, ny = label_masks(lab)
            sign = 1 - 2 * (_parity(idx & zm))
            M[idx ^ xm, idx] += c * _PH[ny % 4] * sign
        return M

    def exact_ground_energy(self, n_alpha=None, n_beta=None, return_state=False):
        """Exact lowest eigenvalue. With n_alpha/n_beta the search is restricted to that
        particle-number sector (blocked spin orbitals: alpha = qubits [0, n/2), beta = [n/2, n))."""
        if n_alpha is None:
            if self.n > 10:                                  # avoid a 2^n x 2^n dense matrix
                try:
                    from scipy.sparse.linalg import LinearOperator, eigsh
                    dim = 1 << self.n
                    op = LinearOperator((dim, dim), matvec=lambda v: self.apply(np.asarray(v).reshape(-1).astype(complex)),
                                        dtype=complex)
                    w, v = eigsh(op, k=1, which="SA", tol=1e-10)
                    return (float(w[0]), v[:, 0]) if return_state else float(w[0])
                except ImportError:
                    pass
            M = self.to_matrix()
            w, v = np.linalg.eigh((M + M.conj().T) / 2)
            return (float(w[0]), v[:, 0]) if return_state else float(w[0])
        half = self.n // 2
        basis = []
        for i in range(1 << self.n):
            a = bin(i >> (self.n - half)).count("1")      # qubit 0 is the MSB: alpha = first `half` qubits
            b = bin(i & ((1 << half) - 1)).count("1")
            if a == n_alpha and b == n_beta:
                basis.append(i)
        basis = np.array(basis)
        Hs = np.zeros((len(basis), len(basis)), dtype=complex)
        for j, bj in enumerate(basis):
            e = np.zeros(1 << self.n, dtype=complex)
            e[bj] = 1
            Hs[:, j] = self.apply(e)[basis]
        w, v = np.linalg.eigh((Hs + Hs.conj().T) / 2)
        if return_state:
            full = np.zeros(1 << self.n, dtype=complex)
            full[basis] = v[:, 0]
            return float(w[0]), full
        return float(w[0])


def _parity(a):
    a = np.asarray(a, dtype=np.uint64)
    p = np.zeros(a.shape, dtype=np.int64)
    while np.any(a):
        p ^= (a & np.uint64(1)).astype(np.int64)
        a = a >> np.uint64(1)
    return p


# ---------------------------------------------------------------------------
# Pauli rotations on a dense vector (fast NumPy path; C++ used when available)
# ---------------------------------------------------------------------------
class PauliOp:
    """Precomputed action of one Pauli string on dense vectors of length 2^n."""

    def __init__(self, label):
        self.label = label
        self.n = len(label)
        self.xm, self.zm, self.ny = label_masks(label)
        dim = 1 << self.n
        idx = np.arange(dim, dtype=np.int64)
        self._src = idx ^ self.xm
        self._phase = _PH[self.ny % 4] * (1 - 2 * _parity(self._src & self.zm)).astype(float)

    def apply(self, psi):
        return self._phase * psi[self._src]

    def rotate(self, psi, theta):
        """exp(-i theta P) psi (out of place)."""
        return np.cos(theta) * psi - 1j * np.sin(theta) * self.apply(psi)


def exp_pauli_circuit(qc, label, theta):
    """Append exp(-i theta P) to a QuantumCircuit (basis change + CNOT ladder + RZ)."""
    qs = [q for q, c in enumerate(label) if c != "I"]
    if not qs:
        return qc
    for q in qs:                                   # into the Z basis
        if label[q] == "X":
            qc.h(q)
        elif label[q] == "Y":
            qc.sdg(q); qc.h(q)
    for a, b in zip(qs[:-1], qs[1:]):
        qc.cnot(a, b)
    qc.rz(qs[-1], 2.0 * theta)
    for a, b in reversed(list(zip(qs[:-1], qs[1:]))):
        qc.cnot(a, b)
    for q in qs:                                   # back
        if label[q] == "X":
            qc.h(q)
        elif label[q] == "Y":
            qc.h(q); qc.s(q)
    return qc


def trotter_circuit(H, t, steps=1, order=1, qc=None):
    """exp(-i H t) ~ (product of exp(-i c_k P_k dt))^steps  (order 1 or 2 Suzuki)."""
    from core_engine.circuit import QuantumCircuit
    if not H.is_hermitian():
        raise ValueError("Hamiltonian must be Hermitian for time evolution")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    qc = qc or QuantumCircuit(H.n)
    terms = [(l, float(np.real(c))) for l, c in H.terms.items() if l != "I" * H.n]
    dt = t / steps
    for _ in range(steps):
        if order == 1:
            for l, c in terms:
                exp_pauli_circuit(qc, l, c * dt)
        else:
            for l, c in terms:
                exp_pauli_circuit(qc, l, c * dt / 2)
            for l, c in reversed(terms):
                exp_pauli_circuit(qc, l, c * dt / 2)
    return qc
