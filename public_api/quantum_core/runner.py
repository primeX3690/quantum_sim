"""Run an OpenQASM program: backend selection, memory guard, noise, classical-bit counts.

Python API:
    from public_api.quantum_core.runner import run_qasm_text
    result = run_qasm_text(open("bell.qasm").read(), shots=2048, noise="ionq_aria")
"""
import os
import sys

AUTO_MPS_QUBITS = 25          # at or above this, --auto-mps routes to MPS
AUTO_MPS_RAM_FRACTION = 0.60  # ...or when the dense state needs more than this share of free RAM
AUTO_MPS_BOND_CAP = 256
BACKENDS = ("auto", "cpp", "numpy", "statevector", "mps")


def choose_backend(n_qubits, backend="auto", auto_mps=True, available=None):
    """-> (engine backend for QuantumCircuit.run, notice or None)."""
    from core_engine import kernels
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend '{backend}'. Options: {', '.join(BACKENDS)}")
    engine = "statevector" if backend in ("cpp", "numpy") else backend
    if engine == "mps" or not auto_mps:
        return engine, None
    free = kernels.available_memory_bytes() if available is None else available
    need = 16 * 2 ** n_qubits
    if n_qubits >= AUTO_MPS_QUBITS:
        why = f"{n_qubits} qubits >= {AUTO_MPS_QUBITS}"
    elif need > AUTO_MPS_RAM_FRACTION * free:
        why = (f"dense state needs {need / 1e9:.3g} GB, more than "
               f"{AUTO_MPS_RAM_FRACTION:.0%} of {free / 1e9:.3g} GB free RAM")
    else:
        return engine, None
    return "mps", (f"auto-mps: {why}; using the matrix-product-state engine. MPS is efficient only for "
                   f"low-entanglement circuits - check truncation_error. (--no-auto-mps disables)")


def run_qasm_text(text, shots=1024, noise="ideal", backend="auto", seed=None, auto_mps=True,
                  max_bond_dim=None, log=None):
    """Parse and execute OpenQASM 2.0/3.0. Counts are printed highest classical bit first."""
    from core_engine import cpp_backend
    from noise_channel.kraus import NoiseModel, resolve_profile
    from qasm import openqasm

    if shots < 1:
        raise ValueError("shots must be >= 1")
    notices = []

    def note(msg):
        notices.append(msg)
        if log:
            log(msg)

    prog = openqasm.parse(text)
    qc = prog.circuit
    n = qc.n_qubits
    name = resolve_profile(noise or "ideal")
    model = None if name == "ideal" else NoiseModel.from_profile(name)

    if backend == "cpp" and not cpp_backend.available():
        raise RuntimeError("--backend cpp requested but the C++ core is not available: "
                           + cpp_backend.info()["status"])
    engine, why = choose_backend(n, backend, auto_mps)
    if why:
        note(why)
    bond = max_bond_dim
    if engine == "mps" and bond is None:
        bond = AUTO_MPS_BOND_CAP

    if model is not None:
        device_qubits = model.preset_info.get("qubits")
        if device_qubits and n > device_qubits:
            note(f"circuit has {n} qubits but {name} has {device_qubits}; this noise run is hypothetical")
        note(f"noise model {name}: one median/published figure per device; gates are not routed to the "
             f"coupling map or compiled to native gates")

    if prog.dynamic:
        res = qc.run(shots=shots, backend=engine, seed=seed, max_bond_dim=bond, noise=model)
        counts = res["counts"]
    elif model is not None and engine == "mps":
        # run_noisy_kraus is dense-only, so noisy MPS goes through the per-shot trajectory executor
        from core_engine.dynamic import execute
        note(f"noisy MPS runs one trajectory per shot ({shots} shots); this can be slow")
        qc.n_clbits = 0
        res = execute(qc, shots=shots, backend="mps", seed=seed, max_bond_dim=bond, noise=model)
        counts = prog.counts_from_qubit_counts(res["counts"])
    else:
        res = qc.run(shots=shots, backend=engine, seed=seed, max_bond_dim=bond, noise=model)
        counts = prog.counts_from_qubit_counts(res["counts"])

    out = {"qubits": n, "shots": shots, "noise": name, "backend": res.get("backend", engine),
           "requested_backend": backend, "dynamic": bool(prog.dynamic), "seed": seed,
           "cpp_core": bool(cpp_backend.available()),
           "counts": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))), "notices": notices}
    for key in ("max_bond_dim_used", "truncation_error", "estimated_fidelity", "trajectories",
                "fidelity_to_ideal", "method"):
        if key in res:
            out[key] = res[key].item() if hasattr(res[key], "item") else res[key]
    if out.get("truncation_error", 0) > 1e-8 or (bond and out.get("max_bond_dim_used", 0) >= bond):
        note(f"MPS hit its limits (bond cap {bond}); results are APPROXIMATE - raise --max-bond-dim")
    return out
