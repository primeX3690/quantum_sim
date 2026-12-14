"""
guards.py -- shared input / memory / unitarity checks (NumPy only).

Tolerances can be changed per call, or globally:
    QCORE_UNITARY_ATOL   default 1e-8   max |U^dagger U - I| element
    QCORE_CPTP_ATOL      default 1e-9   max |sum K^dagger K - I| element
    QCORE_MAX_MEM_GB     overrides the detected free RAM (kernels.available_memory_bytes)
"""
import operator
import os

import numpy as np

UNITARY_ATOL = float(os.environ.get("QCORE_UNITARY_ATOL", "1e-8"))
CPTP_ATOL = float(os.environ.get("QCORE_CPTP_ATOL", "1e-9"))
MAX_CIRCUIT_QUBITS = 100_000
MAX_CLBITS = 1_000_000


def as_index(v, what="index"):
    """int, NumPy integer or integral float -> int. Rejects bool and 0.7-style values
    (plain int() would silently truncate them to a different qubit)."""
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{what} must be an integer, got {v!r}")
    if isinstance(v, (float, np.floating)):
        if not float(v).is_integer():
            raise ValueError(f"{what} must be an integer, got {v!r}")
        return int(v)
    try:
        return operator.index(v)
    except TypeError:
        raise ValueError(f"{what} must be an integer, got {v!r}") from None


def qubit_count(n, maximum=MAX_CIRCUIT_QUBITS):
    n = as_index(n, "n_qubits")
    if n < 1:
        raise ValueError("n_qubits must be a positive integer")
    if n > maximum:
        raise ValueError(f"n_qubits={n} exceeds the limit of {maximum}")
    return n


def qubits(qs, n):
    """Validated list of distinct qubit indices in [0, n)."""
    out = [as_index(q, "qubit index") for q in qs]
    if not out:
        raise ValueError("at least one qubit is required")
    for q in out:
        if not 0 <= q < n:
            raise ValueError(f"qubit {q} out of range [0, {n - 1}]")
    if len(set(out)) != len(out):
        raise ValueError(f"qubits must be distinct, got {out}")
    return out


def gate_shape(U, k):
    U = np.asarray(U)
    d = 1 << k
    if U.shape != (d, d):
        raise ValueError(f"gate for {k} qubit(s) must be {d}x{d}, got shape {U.shape}")
    return U


def unitary(U, k=None, atol=None):
    """Raise ValueError unless U is a finite unitary (optionally of size 2^k)."""
    U = np.asarray(U, dtype=complex)
    if k is not None:
        gate_shape(U, k)
    elif U.ndim != 2 or U.shape[0] != U.shape[1] or U.shape[0] < 1:
        raise ValueError("gate must be a square matrix")
    atol = UNITARY_ATOL if atol is None else atol
    d = U.shape[0]
    if not np.isfinite(U).all():
        raise ValueError("gate contains NaN or infinity")
    diag = np.diagonal(U)
    if d > 4 and np.count_nonzero(U) == np.count_nonzero(diag):     # large oracles: O(d), not O(d^3)
        err = np.abs(np.abs(diag) ** 2 - 1).max()
    else:
        err = np.abs(U.conj().T @ U - np.eye(d)).max()
    if err > atol:
        raise ValueError(f"gate is not unitary: max |U^dagger U - I| = {err:.3g} > {atol:g}")
    return U


def cptp(ops, atol=None):
    """Raise ValueError unless the Kraus list is a finite, trace-preserving channel."""
    atol = CPTP_ATOL if atol is None else atol
    ops = [np.asarray(K, dtype=complex) for K in ops]
    if not ops:
        raise ValueError("empty Kraus list")
    d = ops[0].shape[0] if ops[0].ndim == 2 else 0
    if d < 2 or d & (d - 1) or any(K.shape != (d, d) for K in ops):
        raise ValueError("Kraus operators must all be square with the same power-of-two size")
    if not all(np.isfinite(K).all() for K in ops):
        raise ValueError("Kraus operators contain NaN or infinity")
    err = np.abs(sum(K.conj().T @ K for K in ops) - np.eye(d)).max()
    if err > atol:
        raise ValueError(f"channel is not trace preserving: max |sum K^dagger K - I| = {err:.3g} > {atol:g}")
    return ops


def require_memory(need_bytes, what, hint="use the MPS backend (core_engine.mps_engine)", available=None):
    """Raise MemoryError BEFORE allocating if `need_bytes` cannot fit."""
    if available is None:
        from core_engine import kernels
        available = kernels.available_memory_bytes()
    if need_bytes > 0.9 * available:
        raise MemoryError(f"{what} needs {need_bytes / 1e9:.3g} GB but only {available / 1e9:.3g} GB is free; {hint}")
