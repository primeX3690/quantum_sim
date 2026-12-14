"""
fusion.py
---------
Python front-end of the C++ gate-fusion engine (core_engine/native_cpp/qcore_fusion.hpp).

    from core_engine import fusion
    state, stats = fusion.run_circuit(qc)          # fused + cache-blocked statevector
    stats -> {'input_gates': 400, 'fused_blocks': 120, 'memory_passes': 9, 'pass_reduction': 0.98, 'simd': 'avx2'}

QuantumCircuit.run()/statevector() use it automatically for n >= MIN_QUBITS when the C++ core is loaded.
QCORE_FUSION=0 switches it off; QCORE_SIMD=scalar|avx2|avx512 caps the instruction set.
"""
import os
import numpy as np
from core_engine import custom_gates as cg
from core_engine import cpp_backend

MIN_QUBITS = 10          # below this the per-gate path is already instant

_FIXED = {"h": cg.gate_H, "x": cg.gate_X, "y": cg.gate_Y, "z": cg.gate_Z, "s": cg.gate_S, "sdg": cg.gate_S_dag,
          "t": cg.gate_T, "tdg": cg.gate_T_dag, "sx": cg.gate_SX, "cnot": cg.gate_CNOT, "cz": cg.gate_CZ,
          "swap": cg.gate_SWAP, "iswap": cg.gate_ISWAP}
_PARAM = {"rx": cg.gate_RX, "ry": cg.gate_RY, "rz": cg.gate_RZ, "p": cg.gate_P, "u3": cg.gate_U3,
          "cphase": cg.gate_CPHASE}


def gate_matrix(name, params=()):
    """Unitary of a primitive circuit op; qubits[0] is the most significant bit of the gate index."""
    if name in _FIXED:
        return np.ascontiguousarray(_FIXED[name](), dtype=np.complex128)
    if name in _PARAM:
        return np.ascontiguousarray(_PARAM[name](*params), dtype=np.complex128)
    raise ValueError(f"no unitary matrix for op '{name}'")


def circuit_gates(qc):
    """QuantumCircuit -> [(matrix, [qubits]), ...] (unitary circuits only)."""
    if qc.has_dynamic:
        raise ValueError("fusion applies to unitary circuits only (no measure/reset/if)")
    cache, out = {}, []
    for name, qubits, params in qc.ops:
        key = (name, tuple(params))
        if key not in cache:
            cache[key] = gate_matrix(name, params)
        out.append((cache[key], list(qubits)))
    return out


def available():
    return cpp_backend.has("fusion")


def enabled():
    return available() and os.environ.get("QCORE_FUSION", "1") != "0"


def _mod():
    if not available():
        raise RuntimeError(f"fusion needs the C++ core: {cpp_backend.info()['status']}")
    level = os.environ.get("QCORE_SIMD", "auto")
    cpp_backend._mod.set_simd_level(level)
    return cpp_backend._mod


def zero_state(n):
    """|0...0> in 64-byte aligned memory."""
    state = _mod().aligned_zeros(1 << n)
    state[0] = 1.0
    return state


def run_gates(state, gates, n, max_fused=3, block_bits=14, high_bits=7):
    """Apply a gate list to `state` (C-contiguous complex128, modified in place). Returns statistics."""
    if state.dtype != np.complex128 or not state.flags.c_contiguous or not state.flags.writeable:
        raise TypeError("fusion needs a writable C-contiguous complex128 statevector")
    return _mod().run_fused(state, gates, int(n), int(max_fused), int(block_bits), int(high_bits))


def run_circuit(qc, max_fused=3, block_bits=14, high_bits=7):
    """Fused execution of a unitary circuit from |0...0>. Returns (statevector, statistics)."""
    state = zero_state(qc.n_qubits)
    stats = run_gates(state, circuit_gates(qc), qc.n_qubits, max_fused, block_bits, high_bits)
    return state, stats


def fuse(gates, n, max_fused=3, max_diag=8):
    """Fused gate list (matrix, qubits) without executing it."""
    return _mod().fuse_program(gates, int(n), int(max_fused), int(max_diag))
