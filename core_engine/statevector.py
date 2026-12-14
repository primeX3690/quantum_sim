"""
statevector.py
----------------
Dense n-qubit simulator: a complex vector of 2^n amplitudes. Gates are
applied IN PLACE by core_engine/kernels.py (native C + OpenMP when a
compiler is available, otherwise pure NumPy), never by building a
2^n x 2^n matrix. Memory is 16 B * 2^n (complex128) or 8 B * 2^n
(dtype=np.complex64), plus roughly one extra copy only on the NumPy path.
"""

import numpy as np
from core_engine.custom_gates import (
    gate_H, gate_X, gate_Z, gate_CNOT,
    gate_Y, gate_S, gate_S_dag, gate_T,
    gate_RX, gate_RY, gate_RZ, gate_CZ, gate_SWAP, gate_CPHASE,
    gate_T_dag, gate_SX, gate_P, gate_U3, gate_ISWAP,
)
from core_engine import kernels, guards


class QuantumState:
    def __init__(self, n_qubits, dtype=complex):
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype(np.complex128), np.dtype(np.complex64)):
            raise ValueError("dtype must be complex128 (default) or complex64")
        n_qubits = guards.qubit_count(n_qubits)
        guards.require_memory(dtype.itemsize << n_qubits, f"a {n_qubits}-qubit dense statevector")
        self.n_qubits = n_qubits
        self.size = 1 << n_qubits
        self.state = np.zeros(self.size, dtype=dtype)
        self.state[0] = 1.0

    def apply_gate(self, gate, target_qubits, check_unitary=True):
        """Apply a 1-, 2- or k-qubit gate to ANY qubits, in place, in O(2^n)
        memory (the old O(4^n) full-matrix fallback is gone).
        Non-unitary matrices are rejected; pass check_unitary=False only for a
        deliberately non-unitary operator (e.g. a renormalised Kraus branch)."""
        targets = guards.qubits(target_qubits, self.n_qubits)
        if check_unitary:
            guards.unitary(gate, len(targets))
        self.state = kernels.apply_kq(self.state, gate, targets, self.n_qubits)

    def _g2(self, gate, q0, q1):
        self.state = kernels.apply_2q(self.state, gate, q0, q1, self.n_qubits)

    def apply_h(self, qubit):
        self.apply_gate(gate_H(), [qubit])

    def apply_x(self, qubit):
        self.apply_gate(gate_X(), [qubit])

    def apply_z(self, qubit):
        self.apply_gate(gate_Z(), [qubit])

    def apply_cnot(self, control, target):
        if target != control + 1:
            raise NotImplementedError(
                "This version supports CNOT only on adjacent qubits (control, control+1)."
            )
        self.apply_gate(gate_CNOT(), [control, target])

    # -- Added for Deutsch-Jozsa / QFT / VQE -------------------------------
    def apply_y(self, qubit):
        self.apply_gate(gate_Y(), [qubit])

    def apply_s(self, qubit):
        self.apply_gate(gate_S(), [qubit])

    def apply_s_dag(self, qubit):
        self.apply_gate(gate_S_dag(), [qubit])

    def apply_t(self, qubit):
        self.apply_gate(gate_T(), [qubit])

    def apply_tdg(self, qubit):
        self.apply_gate(gate_T_dag(), [qubit])

    def apply_sx(self, qubit):
        self.apply_gate(gate_SX(), [qubit])

    def apply_p(self, qubit, theta):
        self.apply_gate(gate_P(theta), [qubit])

    def apply_u3(self, qubit, theta, phi, lam):
        self.apply_gate(gate_U3(theta, phi, lam), [qubit])

    def apply_iswap_general(self, q0, q1):
        self._g2(gate_ISWAP(), q0, q1)

    def apply_rx(self, qubit, theta):
        self.apply_gate(gate_RX(theta), [qubit])

    def apply_ry(self, qubit, theta):
        self.apply_gate(gate_RY(theta), [qubit])

    def apply_rz(self, qubit, theta):
        self.apply_gate(gate_RZ(theta), [qubit])

    def apply_cz_general(self, q0, q1):
        """CZ between ANY two qubits (adjacent or not)."""
        self._g2(gate_CZ(), q0, q1)

    def apply_swap_general(self, q0, q1):
        """SWAP between ANY two qubits (adjacent or not)."""
        self._g2(gate_SWAP(), q0, q1)

    def apply_cphase_general(self, q0, q1, theta):
        """Controlled-phase between ANY two qubits -- the gate the QFT needs."""
        self._g2(gate_CPHASE(theta), q0, q1)

    def apply_cnot_general(self, control, target):
        """CNOT between ANY two qubits (adjacent or not), unlike apply_cnot()."""
        self._g2(gate_CNOT(), control, target)

    # -- Projective (partial) measurement ------------------------------
    def probability_of_one(self, qubit):
        """P(qubit measures 1), without disturbing the state."""
        p0, p1, _ = kernels.reduced_1q(self.state, qubit, self.n_qubits)
        return float(p1 / (p0 + p1))

    def measure_qubit(self, qubit, rng=None):
        """Projectively measure ONE qubit in the computational basis.
        Collapses and renormalises the state in place, returns 0/1.
        This is what makes ancilla-based syndrome extraction possible:
        measure the ancillas, leave the data qubits' superposition intact."""
        rng = rng if rng is not None else np.random
        p0, p1, _ = kernels.reduced_1q(self.state, qubit, self.n_qubits)
        outcome = 1 if rng.random() < p1 / (p0 + p1) else 0
        t = self.state.reshape(1 << qubit, 2, 1 << (self.n_qubits - 1 - qubit))
        t[:, 1 - outcome, :] = 0.0
        self.state /= np.sqrt(p1 if outcome else p0)
        return outcome

    def reset_qubit(self, qubit, rng=None):
        """Measure then flip back to |0> if needed (ancilla reuse)."""
        if self.measure_qubit(qubit, rng):
            self.apply_x(qubit)

    def apply_kraus_jump(self, kraus, qubit, rng):
        """Quantum-trajectory step: apply ONE randomly chosen Kraus operator
        of a single-qubit channel (probability tr(K rho K^dag)), then
        renormalise. Averaging trajectories reproduces the channel exactly
        while only ever storing a 2^n vector (no density matrix)."""
        guards.cptp(kraus)
        p0, p1, c = kernels.reduced_1q(self.state, qubit, self.n_qubits)
        rho = np.array([[p0, c], [np.conj(c), p1]])          # rho[i][j] = sum a_i conj(a_j)
        probs = np.array([np.real(np.trace(K @ rho @ K.conj().T)) for K in kraus])
        probs = np.clip(probs, 0, None)
        probs /= probs.sum()
        k = int(rng.choice(len(kraus), p=probs))
        self.apply_gate(kraus[k] / np.sqrt(probs[k]), [qubit], check_unitary=False)
        return k

    def get_statevector(self):
        return self.state.copy()

    def probabilities(self):
        return np.abs(self.state) ** 2

    def measure_probabilities_dict(self, threshold=1e-10):
        probs = self.probabilities()
        idx = np.nonzero(probs > threshold)[0]
        return {format(int(i), f"0{self.n_qubits}b"): round(float(probs[i]), 6) for i in idx}

    def sample(self, shots=1000, seed=None):
        rng = np.random.default_rng(seed)
        probs = self.probabilities()
        cum = np.cumsum(probs)
        draws = np.searchsorted(cum, rng.random(shots) * cum[-1])
        draws = np.minimum(draws, self.size - 1)
        values, freq = np.unique(draws, return_counts=True)
        return {format(int(v), f"0{self.n_qubits}b"): int(c) for v, c in zip(values, freq)}

    def __repr__(self):
        if self.n_qubits > 5:
            return f"QuantumState({self.n_qubits} qubits, {self.state.nbytes / 2**20:.1f} MiB)"
        return f"QuantumState({self.n_qubits} qubits, state={np.round(self.state, 3)})"
