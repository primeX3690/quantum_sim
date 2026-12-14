"""
mps_engine.py
----------------
Matrix Product State (MPS) simulator that applies gates DIRECTLY on the
MPS tensors. The full 2^n statevector is never built, so memory grows as
O(n * chi^2) (chi = bond dimension) instead of O(2^n).

This closes the gap noted in tensor_network.py: that module only
compresses an already-built statevector. Here the state is *born* in MPS
form, so a 50-100 qubit low-entanglement circuit (GHZ, cluster/graph
states, shallow nearest-neighbour circuits) runs comfortably on an
8 GB laptop.

Tensor layout: tensors[i] has shape (chi_left, 2, chi_right); qubit 0 is
site 0 and is the most significant bit, exactly matching QuantumState
(statevector.py), so results are directly comparable.

Built with NumPy only. No quantum SDK. When the C++17/Eigen/OpenMP core is built
(core_engine/native_cpp) the hot paths -- fused two-site contract/SVD/truncate, QR gauge sweeps,
overlaps, sampling, Kraus-jump weights -- run there on the SAME tensor lists (zero-copy through
Eigen::Map); `MPSState(..., engine="numpy")` or QCORE_CPP=0 forces the reference NumPy path.

Honest scope: cost is governed by entanglement. A random deep circuit
drives chi toward 2^(n/2) and MPS loses its advantage (use max_bond_dim
to trade accuracy for memory; `truncation_error` reports what was lost).
"""

import os

import numpy as np
from core_engine import cpp_backend as _cpp
from core_engine import guards
from core_engine.custom_gates import (
    gate_H, gate_X, gate_Y, gate_Z, gate_S, gate_S_dag, gate_T,
    gate_RX, gate_RY, gate_RZ, gate_CNOT, gate_CZ, gate_SWAP, gate_CPHASE,
    gate_T_dag, gate_SX, gate_P, gate_U3, gate_ISWAP,
)

DEFAULT_CUTOFF = 1e-12


class BondGuardExceeded(RuntimeError):
    """Raised when the bond dimension needed exceeds `bond_guard`. Used by the
    adaptive 'auto' backend to hand the circuit to the dense simulator when
    MPS stops being cheaper than a statevector."""


class MPSState:
    def __init__(self, n_qubits, max_bond_dim=None, svd_cutoff=DEFAULT_CUTOFF, bond_guard=None, engine="auto"):
        n_qubits = guards.qubit_count(n_qubits)
        if max_bond_dim is not None:
            max_bond_dim = guards.as_index(max_bond_dim, "max_bond_dim")
            if max_bond_dim < 1:       # 0 meant "unlimited" in C++ and "empty tensor" in NumPy
                raise ValueError("max_bond_dim must be >= 1 or None")
        if not 0 <= svd_cutoff < 1:
            raise ValueError("svd_cutoff must be in [0, 1)")
        if engine not in ("auto", "numpy", "cpp"):
            raise ValueError("engine must be 'auto', 'numpy' or 'cpp'")
        usable = _cpp.available() and _cpp.has("mps")
        if engine == "cpp" and not usable:
            raise RuntimeError("C++ MPS backend requested but not available: " + _cpp.info()["status"])
        self.engine = "cpp" if (engine != "numpy" and usable and os.environ.get("QCORE_CPP", "1") != "0") else "numpy"
        self.n_qubits = n_qubits
        self.max_bond_dim = max_bond_dim
        self.svd_cutoff = svd_cutoff
        self.bond_guard = bond_guard
        self.truncation_error = 0.0   # accumulated discarded weight (sum of s^2)
        self._fidelity_estimate = 1.0  # product of per-gate kept weights
        # Orthogonality centre: sites < center are left-orthonormal, sites >
        # center are right-orthonormal. Keeping this gauge makes every local
        # SVD a true Schmidt decomposition, so truncation is optimal and
        # `truncation_error` / the norm are exact, not approximate.
        self.center = 0
        self.tensors = []
        for _ in range(n_qubits):
            t = np.zeros((1, 2, 1), dtype=complex)
            t[0, 0, 0] = 1.0
            self.tensors.append(t)

    # ------------------------------------------------------------------
    # Gate application
    # ------------------------------------------------------------------
    def apply_1q(self, gate, q):
        q = self._check(q)
        guards.unitary(gate, 1)
        if self.engine == "cpp":
            _cpp._mod.mps_apply_1q(self.tensors, q, np.ascontiguousarray(gate, dtype=complex))
            return
        self.tensors[q] = np.einsum('ps,lsr->lpr', gate, self.tensors[q])

    def _move_center(self, target):
        """Shift the orthogonality centre with QR sweeps (exact, O(chi^3))."""
        if self.engine == "cpp":
            self.center = _cpp._mod.mps_move_center(self.tensors, self.center, target)
            return
        while self.center < target:
            c = self.center
            l, _, r = self.tensors[c].shape
            Q, R = np.linalg.qr(self.tensors[c].reshape(l * 2, r))
            self.tensors[c] = Q.reshape(l, 2, Q.shape[1])
            self.tensors[c + 1] = np.tensordot(R, self.tensors[c + 1], axes=(1, 0))
            self.center = c + 1
        while self.center > target:
            c = self.center
            l, _, r = self.tensors[c].shape
            Q, R = np.linalg.qr(self.tensors[c].reshape(l, 2 * r).T)
            self.tensors[c] = Q.T.reshape(Q.shape[1], 2, r)
            self.tensors[c - 1] = np.tensordot(self.tensors[c - 1], R.T, axes=(2, 0))
            self.center = c - 1

    def _apply_adjacent(self, gate4, q):
        """gate4: 4x4 acting on (q, q+1) with q as the more significant bit."""
        self._move_center(q)
        A, B = self.tensors[q], self.tensors[q + 1]
        l, r = A.shape[0], B.shape[2]
        theta = np.tensordot(A, B, axes=(2, 0))               # (l,s,t,r)
        G = gate4.reshape(2, 2, 2, 2)                         # (s',t',s,t)
        theta = np.einsum('abst,lstr->labr', G, theta)
        U, S, Vh = np.linalg.svd(theta.reshape(l * 2, 2 * r), full_matrices=False)

        keep = int(np.sum(S > self.svd_cutoff * max(S[0], 1e-300)))
        keep = max(keep, 1)
        if self.bond_guard is not None and keep > self.bond_guard:
            raise BondGuardExceeded(f"bond dimension {keep} exceeds guard {self.bond_guard}")
        if self.max_bond_dim is not None:
            keep = min(keep, self.max_bond_dim)
        total = float(np.sum(S ** 2))
        kept = float(np.sum(S[:keep] ** 2))
        if total > 0:
            self.truncation_error += (total - kept) / total
            self._fidelity_estimate *= kept / total
        S = S[:keep]
        if kept > 0:
            S = S / np.sqrt(kept)           # pin the norm to 1: removes truncation loss AND round-off drift
        self.tensors[q] = U[:, :keep].reshape(l, 2, keep)
        self.tensors[q + 1] = (np.diag(S) @ Vh[:keep, :]).reshape(keep, 2, r)
        self.center = q + 1

    def _swap_adjacent(self, q):
        self._apply_adjacent(gate_SWAP(), q)

    def apply_2q(self, gate4, q0, q1):
        """Any 4x4 gate on ANY pair. Non-adjacent pairs are routed with a
        SWAP network (exact), applied, and routed back."""
        q0, q1 = self._check(q0), self._check(q1)
        if q0 == q1:
            raise ValueError("two-qubit gate needs two distinct qubits")
        guards.unitary(gate4, 2)
        if self.engine == "cpp":
            c, te, fid, hit = _cpp._mod.mps_apply_2q(
                self.tensors, self.center, np.ascontiguousarray(gate4, dtype=complex), q0, q1,
                int(self.max_bond_dim or 0), float(self.svd_cutoff), int(self.bond_guard or 0),
                self.truncation_error, self._fidelity_estimate)
            self.center = c
            self.truncation_error, self._fidelity_estimate = te, fid
            if hit:
                raise BondGuardExceeded(f"bond dimension {hit} exceeds guard {self.bond_guard}")
            return
        swap = gate_SWAP()
        if q0 > q1:                                   # re-orient gate so lower index is first
            gate4 = swap @ gate4 @ swap
            q0, q1 = q1, q0
        # move q1 down next to q0
        for k in range(q1 - 1, q0, -1):
            self._swap_adjacent(k)
        self._apply_adjacent(gate4, q0)
        for k in range(q0 + 1, q1):
            self._swap_adjacent(k)

    def apply_program(self, gates):
        """Apply [(matrix, qubits), ...] of 1- and 2-qubit unitaries in one call.

        With the C++ core the list is first fused (runs of gates on the same pair become one 4x4 block) and then
        executed without returning to Python, so there is one SVD per block instead of one per gate. With the
        NumPy engine it is a plain loop. Raises BondGuardExceeded exactly like apply_2q."""
        checked = []
        for gate, qubits in gates:
            qs = [self._check(q) for q in qubits]
            if len(qs) not in (1, 2) or len(set(qs)) != len(qs):
                raise ValueError("apply_program supports 1- and 2-qubit gates on distinct qubits")
            guards.unitary(gate, len(qs))
            checked.append((np.ascontiguousarray(gate, dtype=complex), qs))
        if self.engine == "cpp" and _cpp.has("fusion"):
            program = _cpp._mod.fuse_program(checked, self.n_qubits, 2, 2)
            c, te, fid, hit, _ = _cpp._mod.mps_run_program(
                self.tensors, self.center, program, int(self.max_bond_dim or 0), float(self.svd_cutoff),
                int(self.bond_guard or 0), self.truncation_error, self._fidelity_estimate)
            self.center, self.truncation_error, self._fidelity_estimate = c, te, fid
            if hit:
                raise BondGuardExceeded(f"bond dimension {hit} exceeds guard {self.bond_guard}")
            return self
        for gate, qs in checked:
            if len(qs) == 1:
                self.apply_1q(gate, qs[0])
            else:
                self.apply_2q(gate, *qs)
        return self

    # Convenience API (mirrors QuantumState)
    def h(self, q): self.apply_1q(gate_H(), q)
    def x(self, q): self.apply_1q(gate_X(), q)
    def y(self, q): self.apply_1q(gate_Y(), q)
    def z(self, q): self.apply_1q(gate_Z(), q)
    def s(self, q): self.apply_1q(gate_S(), q)
    def sdg(self, q): self.apply_1q(gate_S_dag(), q)
    def t(self, q): self.apply_1q(gate_T(), q)
    def tdg(self, q): self.apply_1q(gate_T_dag(), q)
    def sx(self, q): self.apply_1q(gate_SX(), q)
    def p(self, q, th): self.apply_1q(gate_P(th), q)
    def u3(self, q, th, ph, lam): self.apply_1q(gate_U3(th, ph, lam), q)
    def iswap(self, a, b): self.apply_2q(gate_ISWAP(), a, b)
    def rx(self, q, th): self.apply_1q(gate_RX(th), q)
    def ry(self, q, th): self.apply_1q(gate_RY(th), q)
    def rz(self, q, th): self.apply_1q(gate_RZ(th), q)
    def cnot(self, c, t): self.apply_2q(gate_CNOT(), c, t)
    def cz(self, a, b): self.apply_2q(gate_CZ(), a, b)
    def swap(self, a, b): self.apply_2q(gate_SWAP(), a, b)
    def cphase(self, a, b, th): self.apply_2q(gate_CPHASE(th), a, b)

    # ------------------------------------------------------------------
    # Queries (none of these build the 2^n vector, except to_statevector)
    # ------------------------------------------------------------------
    def bond_dims(self):
        return [t.shape[2] for t in self.tensors[:-1]]

    def max_bond(self):
        return max(self.bond_dims()) if self.n_qubits > 1 else 1

    def estimated_fidelity(self):
        """Standard MPS accuracy estimate: product over all truncating gates
        of (kept weight / total weight). ~1.0 means (almost) exact; values
        near 0 mean the bond cap is destroying the state. (Also see
        `truncation_error`, the raw summed discarded weight.)"""
        return self._fidelity_estimate

    @property
    def discarded_weight(self):
        """Summed relative weight (s^2) removed by SVD truncation over all two-site updates."""
        return self.truncation_error

    def memory_bytes(self):
        return sum(t.nbytes for t in self.tensors)

    def norm(self):
        if self.engine == "cpp":
            return float(np.sqrt(abs(_cpp._mod.mps_overlap(self.tensors, self.tensors))))
        env = np.ones((1, 1), dtype=complex)
        for A in self.tensors:
            env = np.einsum('ab,asc,bsd->cd', env, A, A.conj())
        return float(np.sqrt(abs(env[0, 0])))

    def amplitude(self, bitstring):
        """<bitstring|psi> without building the full vector."""
        if len(bitstring) != self.n_qubits:
            raise ValueError("bitstring length must equal n_qubits")
        if set(map(str, bitstring)) - {"0", "1"}:
            raise ValueError("bitstring must contain only 0 and 1")
        if self.engine == "cpp":
            return complex(_cpp._mod.mps_amplitude(self.tensors, str(bitstring)))
        v = np.ones((1,), dtype=complex)
        for A, b in zip(self.tensors, bitstring):
            v = v @ A[:, int(b), :]
        return complex(v[0])

    def expectation_1q(self, op, q):
        """<psi| op_q |psi> for a 2x2 operator on qubit q. O(n * chi^3)."""
        self._check(q)
        if self.engine == "cpp":
            return complex(_cpp._mod.mps_expectation_1q(self.tensors, np.ascontiguousarray(op, dtype=complex), q))
        env = np.ones((1, 1), dtype=complex)
        for i, A in enumerate(self.tensors):
            B = np.einsum('ps,lsr->lpr', op, A) if i == q else A
            env = np.einsum('ab,asc,bsd->cd', env, B, A.conj())
        return complex(env[0, 0])

    def overlap(self, other):
        """<other|self> (complex), O(n chi^3), no dense vector."""
        if other.n_qubits != self.n_qubits:       # zip() used to truncate silently
            raise ValueError("overlap: states have different qubit counts")
        if self.engine == "cpp":
            return complex(_cpp._mod.mps_overlap(self.tensors, other.tensors))
        env = np.ones((1, 1), dtype=complex)
        for A, B in zip(self.tensors, other.tensors):
            env = np.einsum('ab,asc,bsd->cd', env, A, B.conj())
        return complex(env[0, 0])


    # ------------------------------------------------------------------
    # v3.3: projective measurement / reset (mid-circuit, dynamic circuits)
    # ------------------------------------------------------------------
    def copy(self):
        """Deep copy (tensors, gauge centre and truncation bookkeeping)."""
        m = MPSState.__new__(MPSState)
        m.__dict__.update(self.__dict__)
        m.tensors = [np.ascontiguousarray(t.copy()) for t in self.tensors]
        return m

    def _slice_weights(self, q):
        self._move_center(q)                       # centre at q: the site tensor carries the whole norm
        T = self.tensors[q]
        return float(np.vdot(T[:, 0, :], T[:, 0, :]).real), float(np.vdot(T[:, 1, :], T[:, 1, :]).real)

    def probability_of_one(self, q):
        """P(qubit q measures 1), state untouched (gauge moves only)."""
        self._check(q)
        w0, w1 = self._slice_weights(q)
        return w1 / (w0 + w1)

    def measure_qubit(self, q, rng=None):
        """Projective Z measurement of ONE qubit: collapse in place, return the outcome bit.
        The state keeps its pre-measurement norm, so repeated measurements never drift."""
        self._check(q)
        rng = rng if rng is not None else np.random
        w0, w1 = self._slice_weights(q)
        tot = w0 + w1
        outcome = 1 if rng.random() < w1 / tot else 0
        T = self.tensors[q].copy()
        T[:, 1 - outcome, :] = 0.0
        T *= np.sqrt(tot / (w1 if outcome else w0))
        self.tensors[q] = np.ascontiguousarray(T)
        return outcome

    def reset_qubit(self, q, rng=None):
        """Measure, then flip back to |0> if the outcome was 1."""
        out = self.measure_qubit(q, rng)
        if out:
            self.x(q)
        return out

    def apply_kraus_jump(self, kraus, q, rng):
        """Quantum-trajectory step on one site: pick Kraus operator k with
        probability ||K_k psi||^2, apply it, renormalise. Cheap because the
        orthogonality centre is moved to q first (norm = ||site tensor||)."""
        q = self._check(q)
        guards.cptp(kraus)
        self._move_center(q)
        if self.engine == "cpp":
            ops = np.ascontiguousarray(np.stack([np.asarray(K, dtype=complex) for K in kraus]))
            w = np.asarray(_cpp._mod.mps_kraus_weights(self.tensors, q, ops))
            probs = w / w.sum()
            k = int(rng.choice(len(kraus), p=probs))
            n2 = _cpp._mod.mps_site_norm2(self.tensors, q)
            _cpp._mod.mps_apply_1q_scaled(self.tensors, q, ops[k], 1.0 / float(np.sqrt(probs[k] * n2)))
            return k
        T = self.tensors[q]
        cand = [np.einsum('ps,lsr->lpr', K, T) for K in kraus]
        probs = np.array([float(np.vdot(c, c).real) for c in cand])
        probs = probs / probs.sum()
        k = int(rng.choice(len(kraus), p=probs))
        self.tensors[q] = cand[k] / np.sqrt(probs[k] * np.vdot(T, T).real)
        return k

    def _canonical_copy(self):
        """Right-canonical copy: sites 1..n-1 have orthonormal rows, so
        sequential sampling probabilities are exact."""
        if self.engine == "cpp":
            return _cpp._mod.mps_canonical_copy(self.tensors)
        T = [t.copy() for t in self.tensors]
        for i in range(self.n_qubits - 1, 0, -1):
            l, _, r = T[i].shape
            M = T[i].reshape(l, 2 * r)
            Q, R = np.linalg.qr(M.T)                # M.T = Q R  ->  M = R.T Q.T
            k = Q.shape[1]
            T[i] = Q.T.reshape(k, 2, r)
            T[i - 1] = np.tensordot(T[i - 1], R.T, axes=(2, 0))
        return T

    def sample(self, shots=1024, seed=None):
        """Draw measurement bitstrings directly from the MPS
        (O(shots * n * chi^2)); never materialises 2^n amplitudes."""
        if guards.as_index(shots, "shots") < 0:
            raise ValueError("shots must be >= 0")
        rng = np.random.default_rng(seed)
        T = self._canonical_copy()
        if self.engine == "cpp":
            # one uniform per (shot, site), drawn in the order the NumPy loop consumes them
            return dict(_cpp._mod.mps_sample(T, rng.random((shots, self.n_qubits))))
        counts = {}
        for _ in range(shots):
            v = np.ones((1,), dtype=complex)
            bits = []
            for A in T:
                w0, w1 = v @ A[:, 0, :], v @ A[:, 1, :]
                p0, p1 = float(np.vdot(w0, w0).real), float(np.vdot(w1, w1).real)
                tot = p0 + p1
                b = 0 if rng.random() < p0 / tot else 1
                v = (w0 if b == 0 else w1)
                v = v / np.linalg.norm(v)
                bits.append(str(b))
            key = ''.join(bits)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def entanglement_entropy(self, bond):
        """Von Neumann entropy (bits) across the cut between qubit `bond`
        and `bond+1`."""
        if not 0 <= bond < self.n_qubits - 1:
            raise ValueError("bond must be in [0, n_qubits-2]")
        if self.engine == "cpp":
            s = np.asarray(_cpp._mod.mps_bond_singular_values(self.tensors, bond))
            p = s ** 2
            p = p / p.sum()
            p = p[p > 1e-15]
            return float(-np.sum(p * np.log2(p)))
        T = [t.copy() for t in self.tensors]
        for i in range(bond + 1):                    # left-canonicalise 0..bond
            l, _, r = T[i].shape
            Q, R = np.linalg.qr(T[i].reshape(l * 2, r))
            T[i] = Q.reshape(l, 2, Q.shape[1])
            T[i + 1] = np.tensordot(R, T[i + 1], axes=(1, 0))
        for i in range(self.n_qubits - 1, bond + 1, -1):   # right-canonicalise
            l, _, r = T[i].shape
            Q, R = np.linalg.qr(T[i].reshape(l, 2 * r).T)
            T[i] = Q.T.reshape(Q.shape[1], 2, r)
            T[i - 1] = np.tensordot(T[i - 1], R.T, axes=(2, 0))
        C = T[bond + 1]
        s = np.linalg.svd(C.reshape(C.shape[0], -1), compute_uv=False)
        p = s ** 2
        p = p / p.sum()
        p = p[p > 1e-15]
        return float(-np.sum(p * np.log2(p)))

    def to_statevector(self, max_qubits=24):
        """Contract to a dense vector. Only for verification on small n."""
        if self.n_qubits > max_qubits:
            raise MemoryError(
                f"Refusing to build a 2^{self.n_qubits} vector; "
                f"use sample()/amplitude()/expectation_1q() instead.")
        if self.engine == "cpp":
            return np.asarray(_cpp._mod.mps_to_statevector(self.tensors))
        psi = self.tensors[0]
        for A in self.tensors[1:]:
            psi = np.tensordot(psi, A, axes=(psi.ndim - 1, 0))
        return psi.reshape(-1)

    def _check(self, q):
        q = guards.as_index(q, "qubit index")
        if not 0 <= q < self.n_qubits:
            raise IndexError(f"qubit {q} out of range for {self.n_qubits} qubits")
        return q

    def __repr__(self):
        return (f"MPSState({self.n_qubits} qubits, max_bond={self.max_bond()}, "
                f"memory={self.memory_bytes()/1024:.1f} KiB, "
                f"est_fidelity={self._fidelity_estimate:.4f})")


if __name__ == "__main__":
    import time
    for n in [20, 50, 100]:
        t0 = time.time()
        m = MPSState(n)
        m.h(0)
        for i in range(n - 1):
            m.cnot(i, i + 1)
        dt = time.time() - t0
        counts = m.sample(shots=200, seed=1)
        dense_gb = (2 ** n) * 16 / 1e9
        print(f"GHZ n={n:3d}: {dt:.2f}s  MPS mem={m.memory_bytes()/1024:.1f} KiB "
              f"(dense would need {dense_gb:.3g} GB)  samples={dict(list(counts.items())[:2])}")
