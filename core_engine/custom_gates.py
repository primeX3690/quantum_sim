"""
custom_gates.py
----------------
Quantum gate matrices, implemented from first principles using only
NumPy. No external quantum SDK (Qiskit/Cirq) used or referenced.
"""

import numpy as np
from core_engine import guards


def gate_I():
    return np.array([[1, 0], [0, 1]], dtype=complex)


def gate_X():
    return np.array([[0, 1], [1, 0]], dtype=complex)


def gate_H():
    factor = 1 / np.sqrt(2)
    return factor * np.array([[1, 1], [1, -1]], dtype=complex)


def gate_Z():
    return np.array([[1, 0], [0, -1]], dtype=complex)


def gate_CNOT():
    return np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ], dtype=complex)


def _oracle_size(indices, n_qubits):
    n = guards.qubit_count(n_qubits)
    size = 1 << n
    for i in indices:                      # a negative index used to wrap around and mark the wrong state
        if not 0 <= guards.as_index(i, "basis index") < size:
            raise ValueError(f"basis index {i} out of range [0, {size - 1}]")
    guards.require_memory(16 << (2 * n), f"a dense {n}-qubit oracle matrix", hint="use a diagonal phase vector instead")
    return size


def oracle_mark_state(target_index, n_qubits):
    """Generic phase-flip oracle used by Grover's algorithm."""
    size = _oracle_size([target_index], n_qubits)
    oracle = np.eye(size, dtype=complex)
    oracle[target_index, target_index] = -1
    return oracle


# ---------------------------------------------------------------------------
# Extra single/two-qubit gates -- added to support Deutsch-Jozsa, QFT and the
# toy VQE ansatz. Still first-principles NumPy matrices, no SDK involved.
# ---------------------------------------------------------------------------

def gate_Y():
    return np.array([[0, -1j], [1j, 0]], dtype=complex)


def gate_S():
    return np.array([[1, 0], [0, 1j]], dtype=complex)


def gate_S_dag():
    return np.array([[1, 0], [0, -1j]], dtype=complex)


def gate_T():
    return np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def gate_RX(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def gate_RY(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def gate_RZ(theta):
    return np.array([[np.exp(-1j * theta / 2), 0],
                      [0, np.exp(1j * theta / 2)]], dtype=complex)


def gate_CZ():
    return np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, -1],
    ], dtype=complex)


def gate_SWAP():
    return np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=complex)


def gate_CPHASE(theta):
    """Controlled phase rotation -- the workhorse gate of the QFT."""
    return np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, np.exp(1j * theta)],
    ], dtype=complex)


def multi_controlled_z_oracle(marked_indices, n_qubits):
    """Phase-flip oracle that marks an arbitrary set of computational-basis
    indices with a -1 phase. Used for the Deutsch-Jozsa balanced oracle."""
    marked_indices = list(marked_indices)
    size = _oracle_size(marked_indices, n_qubits)
    oracle = np.eye(size, dtype=complex)
    for idx in marked_indices:
        oracle[idx, idx] = -1
    return oracle


# ---------------------------------------------------------------------------
# More gates: T-dagger, sqrt(X), phase, general U3, iSWAP, Toffoli.
# ---------------------------------------------------------------------------

def gate_T_dag():
    return np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=complex)


def gate_SX():
    """Square root of X (native gate on many superconducting chips)."""
    return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)


def gate_P(theta):
    """Phase gate diag(1, e^{i theta})."""
    return np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=complex)


def gate_U3(theta, phi, lam):
    """General single-qubit unitary (any 1-qubit gate up to global phase)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -np.exp(1j * lam) * s],
                     [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]], dtype=complex)


def gate_ISWAP():
    return np.array([
        [1, 0, 0, 0],
        [0, 0, 1j, 0],
        [0, 1j, 0, 0],
        [0, 0, 0, 1],
    ], dtype=complex)


def gate_CCX():
    """Toffoli (CCNOT) 8x8 matrix, for reference/tests. Inside circuits it is
    expanded into 1- and 2-qubit gates so every backend supports it."""
    U = np.eye(8, dtype=complex)
    U[6, 6] = U[7, 7] = 0
    U[6, 7] = U[7, 6] = 1
    return U

