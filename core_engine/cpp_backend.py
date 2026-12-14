"""
cpp_backend.py
---------------
Python interface to the C++17 / OpenMP / Eigen core (core_engine/native_cpp).

The Python API of the engine does not change: this module is an optional
accelerator, loaded the same way as core_engine/kernels.py loads its C library
(prebuilt module -> try build_cpp.py once -> fall back silently).

    from core_engine import cpp_backend as cpp
    cpp.available()                 # True / False
    cpp.info()                      # {'available': ..., 'status': ..., 'threads': ...}
    cpp.apply_kq(state, U, [0, 3, 5], n)
    cpp.pauli_expectation(state, terms)     # terms: PauliSum or list[(coeff, "XIZY...")]
    cpp.pauli_rotate(state, "XYZ...", theta)

    # MPS (tensor lists exactly as in core_engine/mps_engine.py), noise and QKD kernels
    cpp.mps_apply_2q(tensors, center, gate4, q0, q1, max_bond, cutoff, guard, te, fid)
    cpp.mps_overlap(a, b) / mps_expectation_1q / mps_amplitude / mps_sample / ...
    cpp.thermal_relaxation_kraus(t1, t2, t, p_excited)   cpp.dm_channel(rho_flat, ops, qubits, n)
    cpp.bb84_bob_bits(...)

Control: QCORE_CPP=0 disables it.  Convention: qubit 0 = most significant bit.
`has(feature)` tells which kernel groups the loaded module provides: statevector, pauli, mps, noise, bb84.
"""
import importlib
import os
import sys

import numpy as np

_mod = None
_status = "not loaded"
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def _try_import():
    try:
        return importlib.import_module("core_engine.native_cpp._qcore_cpp")
    except ImportError:
        return None


def _load(auto_build=True):
    global _mod, _status
    if os.environ.get("QCORE_CPP", "1") == "0":
        _status = "disabled by QCORE_CPP=0"
        return
    if auto_build:                       # a module older than its sources is rebuilt before it is ever imported
        try:
            sys.path.insert(0, _ROOT)
            import build_cpp
            if os.path.exists(build_cpp.cpp_module_path()) and build_cpp.cpp_is_stale() and os.path.exists(
                    os.path.join(_HERE, "native_cpp", "qcore_cpp.cpp")):
                path, _msg = build_cpp.build()      # on failure the old module is kept and still loads
                if path:
                    importlib.invalidate_caches()
        except Exception:
            pass
        finally:
            if sys.path and sys.path[0] == _ROOT:
                sys.path.pop(0)
    m = _try_import()
    if m is None and auto_build:
        marker = os.path.join(_HERE, "native_cpp", ".build_failed")
        src = os.path.join(_HERE, "native_cpp", "qcore_cpp.cpp")
        newest = max([os.path.getmtime(os.path.join(_HERE, "native_cpp", f)) for f in os.listdir(os.path.join(_HERE, "native_cpp"))
                      if f.endswith((".cpp", ".hpp", ".inc"))] or [0])
        if os.path.exists(src) and not (os.path.exists(marker) and os.path.getmtime(marker) > newest):
            sys.path.insert(0, _ROOT)
            try:
                import build_cpp
                path, msg = build_cpp.build()
            except Exception as e:                       # build must never break import
                path, msg = None, repr(e)
            finally:
                sys.path.pop(0)
            if path is None:
                try:
                    open(marker, "w").write(msg)
                except OSError:
                    pass
                _status = f"unavailable ({msg})"
                return
            importlib.invalidate_caches()
            m = _try_import()
    if m is None:
        _status = _status if _status != "not loaded" else "unavailable (module not built; run build_cpp.py)"
        return
    # self-test against NumPy before trusting it
    try:
        rng = np.random.default_rng(1)
        n = 5
        psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        psi /= np.linalg.norm(psi)
        U = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))[0]
        a = psi.copy()
        m.apply_kq(a, U, [4, 0, 2], n)
        t = psi.reshape([2] * n)
        t = np.moveaxis(t, [4, 0, 2], [0, 1, 2]).reshape(8, -1)
        t = (U @ t).reshape([2] * 3 + [2, 2])
        t = np.moveaxis(t, [0, 1, 2], [4, 0, 2]).reshape(-1)
        if not np.allclose(a, t, atol=1e-12):
            _status = "unavailable (self-test mismatch; disabled)"
            return
        if hasattr(m, "mps_apply_2q"):                                   # MPS Bell state through the fused kernel
            from core_engine.custom_gates import gate_H, gate_CNOT
            T = [np.zeros((1, 2, 1), dtype=complex) for _ in range(3)]
            for x in T:
                x[0, 0, 0] = 1.0
            m.mps_apply_1q(T, 0, gate_H())
            m.mps_apply_2q(T, 0, gate_CNOT(), 0, 2, 0, 1e-12, 0, 0.0, 1.0)
            v = np.asarray(m.mps_to_statevector(T))
            ref = np.zeros(8, dtype=complex)
            ref[0] = ref[5] = 1 / np.sqrt(2)          # CNOT(0,2) on |+00> = (|000>+|101>)/sqrt2
            if not np.allclose(v, ref, atol=1e-12) or abs(abs(m.mps_overlap(T, T)) - 1) > 1e-12:
                _status = "unavailable (MPS self-test mismatch; disabled)"
                return
    except Exception as e:
        _status = f"unavailable (self-test error: {e})"
        return
    _mod = m
    _status = f"C++ core loaded ({'OpenMP' if m.has_openmp else 'single thread'}, {m.max_threads()} thread(s))"


def available():
    return _mod is not None


def has(feature):
    """True if the loaded C++ module provides a kernel group ('statevector','pauli','mps','noise','bb84')."""
    return _mod is not None and feature in getattr(_mod, "features", ())


def info():
    return {"available": available(), "status": _status,
            "threads": _mod.max_threads() if _mod else 0,
            "features": list(getattr(_mod, "features", ())) if _mod else [],
            "version": getattr(_mod, "__version__", None) if _mod else None}


def set_threads(n):
    if _mod:
        _mod.set_threads(int(n))


def _need():
    if _mod is None:
        raise RuntimeError(f"C++ backend not available: {_status}")
    return _mod


def _check_state(state):
    if state.dtype != np.complex128 or not state.flags.c_contiguous:
        raise TypeError("C++ backend needs a C-contiguous complex128 statevector")


def apply_1q(state, gate, q, n):
    _check_state(state)
    _need().apply_1q(state, np.ascontiguousarray(gate, dtype=complex), q, n)


def apply_2q(state, gate, q0, q1, n):
    _check_state(state)
    _need().apply_2q(state, np.ascontiguousarray(gate, dtype=complex), q0, q1, n)


def apply_kq(state, gate, qubits, n):
    _check_state(state)
    _need().apply_kq(state, np.ascontiguousarray(gate, dtype=complex), [int(q) for q in qubits], n)


def _encode_pauli(label, n):
    """'XIZY' (qubit 0 first) -> (xmask, zmask, nY). Qubit 0 is the MSB."""
    if len(label) != n:
        raise ValueError(f"Pauli string length {len(label)} != n_qubits {n}")
    x = z = ny = 0
    for q, c in enumerate(label):
        bit = 1 << (n - 1 - q)
        if c == "I":
            continue
        if c == "X":
            x |= bit
        elif c == "Z":
            z |= bit
        elif c == "Y":
            x |= bit; z |= bit; ny += 1
        else:
            raise ValueError(f"bad Pauli letter {c!r}")
    return x, z, ny


def encode_paulis(labels, n):
    enc = [_encode_pauli(l, n) for l in labels]
    return (np.array([e[0] for e in enc], dtype=np.uint64), np.array([e[1] for e in enc], dtype=np.uint64),
            np.array([e[2] for e in enc], dtype=np.int32))


def pauli_expectation_labels(state, labels, n):
    """Real <psi|P|psi> for each Pauli label (qubit 0 first)."""
    _check_state(state)
    xm, zm, ny = encode_paulis(labels, n)
    return np.asarray(_need().pauli_expectation(state, xm, zm, ny))


def pauli_rotate(state, label, theta, n):
    """In place: |psi> <- exp(-i theta P) |psi>."""
    _check_state(state)
    x, z, ny = _encode_pauli(label, n)
    _need().pauli_rotate(state, x, z, ny, float(theta), n)


def svd_truncated(a, max_rank=0, cutoff=1e-12):
    return _need().svd_truncated(np.ascontiguousarray(a, dtype=complex), int(max_rank), float(cutoff))


def contract_two_site(A, B):
    return _need().contract_two_site(np.ascontiguousarray(A, dtype=complex), np.ascontiguousarray(B, dtype=complex))


# ---------------------------------------------------------------------------------------------------------
# Kraus / noise kernels
# ---------------------------------------------------------------------------------------------------------
def thermal_relaxation_kraus(t1, t2, t, p_excited=0.0):
    """T1/T2 Kraus operators as a list of 2x2 arrays (same ordering as noise_channel.kraus)."""
    return list(_need().thermal_relaxation_kraus(float(t1), float(t2), float(t), float(p_excited)))


def depolarizing_kraus(lam, nq=1):
    return list(_need().depolarizing_kraus(float(lam), int(nq)))


def _flat_rho(rho):
    if rho.dtype != np.complex128 or not rho.flags.c_contiguous:
        raise TypeError("C++ density-matrix kernels need a C-contiguous complex128 array")
    return rho.reshape(-1)           # a VIEW: the C++ call mutates the caller's buffer in place


def dm_unitary(rho, U, qubits, n):
    _need().dm_unitary(_flat_rho(rho), np.ascontiguousarray(U, dtype=complex), [int(q) for q in qubits], int(n))


def dm_channel(rho, kraus, qubits, n):
    ops = np.ascontiguousarray(np.stack([np.asarray(K, dtype=complex) for K in kraus]))
    _need().dm_channel(_flat_rho(rho), ops, [int(q) for q in qubits], int(n))


def dm_probabilities(rho, n):
    return np.asarray(_need().dm_probabilities(_flat_rho(rho), int(n)))


def dm_purity(rho, n):
    return float(_need().dm_purity(_flat_rho(rho), int(n)))


def dm_fidelity_pure(rho, psi, n):
    return float(_need().dm_fidelity_pure(_flat_rho(rho), np.ascontiguousarray(psi, dtype=complex), int(n)))


def kraus_weights(state, kraus, qubits, n):
    """||K_k psi||^2 for each k-qubit Kraus operator, without copying the state."""
    _check_state(state)
    ops = np.ascontiguousarray(np.stack([np.asarray(K, dtype=complex) for K in kraus]))
    return np.asarray(_need().sv_kraus_weights(state, ops, [int(q) for q in qubits], int(n)))


def readout_probs(probs, p01, p10, n):
    """In place: apply per-qubit confusion matrices to a length-2^n probability vector."""
    if probs.dtype != np.float64 or not probs.flags.c_contiguous:
        raise TypeError("readout_probs needs a C-contiguous float64 vector")
    _need().readout_probs(probs, np.asarray(p01, dtype=float), np.asarray(p10, dtype=float), int(n))


def flip_bits(bits, q, u, p01, p10):
    if bits.dtype != np.uint8 or not bits.flags.c_contiguous:
        raise TypeError("flip_bits needs a C-contiguous uint8 (shots, n) array")
    _need().flip_bits(bits, int(q), np.asarray(u, dtype=float), float(p01), float(p10))


def bb84_bob_bits(alice_bits, alice_bases, bob_bases, eve_bases, uniforms, eavesdropper):
    eve = np.zeros(len(alice_bits), dtype=np.int64) if eve_bases is None else np.asarray(eve_bases, dtype=np.int64)
    return np.asarray(_need().bb84_bob_bits(np.asarray(alice_bits, dtype=np.int64), np.asarray(alice_bases, dtype=np.int64),
                                            np.asarray(bob_bases, dtype=np.int64), eve, np.asarray(uniforms, dtype=float),
                                            bool(eavesdropper)))


_load()

