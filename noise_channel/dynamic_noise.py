"""
dynamic_noise.py -- noise models for DYNAMIC circuits (mid-circuit measure / reset / classical feed-forward).

compile_dynamic(model, circuit) turns circuit.ops into a nested step list, using exactly the scheduling and channel rules of
NoiseModel.compile_circuit (ASAP clocks, lazy idle T1/T2 relaxation, gate depolarizing errors, optional always-on ZZ
crosstalk when `model.zz` exists), extended with

    ("measure", q, cbit)     projective Z measurement; the RECORDED bit is flipped with the qubit's readout error
                             (p01 / p10) while the state collapses to the TRUE outcome -> feed-forward acts on the noisy bit
    ("reset", q)             ideal projective reset (measure, flip if 1); duration model.reset_ns (default 0)
    ("if", cond, then_steps, else_steps)
                             both branches are compiled from the same clock snapshot; the shorter branch is padded with idle
                             relaxation so that every qubit leaves the block at the same time whichever branch ran

Timing knobs (attributes on the model, nanoseconds, default 0): model.measure_ns, model.reset_ns.  Idle decoherence during
a measurement / classical-processing latency is therefore only modelled if you set them -- set them from your hardware's
real numbers (typically 500-2000 ns for measurement + feed-forward latency on superconducting devices).

Execution: core_engine.dynamic.execute(circuit, noise=model) or QuantumCircuit.run(noise=model) -- quantum trajectories
(one Monte-Carlo run per shot) on the statevector, or on the MPS backend (1-qubit Kraus channels, and unitary-mixture
2-qubit channels such as depolarizing, are supported there).
"""
import numpy as np

from noise_channel import kraus as K
from noise_channel.pulse_noise import _GATE_1Q, _GATE_2Q


def compile_dynamic(model, circuit):
    n = circuit.n_qubits
    clock = [0.0] * n
    zz = getattr(model, "zz", None) or {}
    mt = float(getattr(model, "measure_ns", 0.0) or 0.0)
    rt = float(getattr(model, "reset_ns", 0.0) or 0.0)
    wall = {"prev": 0.0}
    ready = {}                                   # classical bit -> time (ns) at which its value is available

    def relax(steps, qs, dur):
        for q in qs:
            ops = model._relax_ops(q, dur)
            if ops is not None and not (len(ops) == 1 and np.allclose(ops[0], K.I2)):
                steps.append(("kraus", ops, (q,)))

    def zz_steps(steps):
        if not zz:
            return
        from noise_channel.calibration_noise import zz_unitary, zz_phase
        now = max(clock)
        dt = now - wall["prev"]
        wall["prev"] = now
        if dt > 0:
            for (a, b), khz in zz.items():
                if a < n and b < n and khz:
                    steps.append(("unitary", zz_unitary(zz_phase(khz, dt)), (a, b)))

    def gate(steps, name, qs, ps):
        nq = len(qs)
        U = (_GATE_1Q if nq == 1 else _GATE_2Q)[name](ps)
        dur = model._duration(name, nq)
        start = max(clock[q] for q in qs)
        for q in qs:
            relax(steps, [q], start - clock[q])
        steps.append(("unitary", U, tuple(qs)))
        relax(steps, qs, dur)
        for q in qs:
            clock[q] = start + dur
        if name not in K._VIRTUAL:
            for gset, cnq, ops in model._gate_errors:
                if (gset is None and cnq == nq) or (gset is not None and name in gset):
                    if cnq == nq:
                        steps.append(("kraus", ops, tuple(qs)))
                    elif cnq == 1:
                        for q in qs:
                            steps.append(("kraus", ops, (q,)))
        zz_steps(steps)

    def run(ops, steps):
        for name, qs, ps in ops:
            if name == "measure" or name == "reset":
                q = qs[0]
                dur = mt if name == "measure" else rt
                steps.append(("measure", q, int(ps[0])) if name == "measure" else ("reset", q))
                # the quantum operation happens at the qubit's current time; the latency afterwards is idle time
                if dur > 0:
                    relax(steps, [q], dur)
                clock[q] += dur
                if name == "measure":
                    ready[int(ps[0])] = clock[q]
                zz_steps(steps)
            elif name == "if":
                cond, th, el = ps
                from core_engine.dynamic import cond_bits, ops_qubits
                t_ready = max([ready.get(b, 0.0) for b in cond_bits(cond)] or [0.0])
                for q in sorted(ops_qubits(th) | ops_qubits(el)):          # feed-forward waits for the classical result
                    if clock[q] < t_ready:
                        relax(steps, [q], t_ready - clock[q])
                        clock[q] = t_ready
                snap = list(clock)
                wprev = wall["prev"]
                t_steps, e_steps = [], []
                run(th, t_steps)
                c_then = list(clock)
                clock[:] = snap
                wall["prev"] = wprev
                run(el, e_steps)
                c_else = list(clock)
                target = [max(a, b) for a, b in zip(c_then, c_else)]
                for q in range(n):
                    if target[q] - c_then[q] > 0:
                        relax(t_steps, [q], target[q] - c_then[q])
                    if target[q] - c_else[q] > 0:
                        relax(e_steps, [q], target[q] - c_else[q])
                clock[:] = target
                wall["prev"] = max(target)
                steps.append(("if", cond, t_steps, e_steps))
            else:
                gate(steps, name, qs, ps)

    out = []
    run(circuit.ops, out)
    return out


# ------------------------------------------------------------------------------------------------------------
# execution helpers (used by core_engine/dynamic.py)
# ------------------------------------------------------------------------------------------------------------
def unitary_mixture(ops, tol=1e-9):
    """(probs, unitaries) if every Kraus operator is sqrt(p_k) * unitary, else None."""
    d = ops[0].shape[0]
    probs, us = [], []
    for k in ops:
        kk = k.conj().T @ k
        p = float(np.real(np.trace(kk))) / d
        if p <= 0 or not np.allclose(kk, p * np.eye(d), atol=tol):
            return None
        probs.append(p)
        us.append(k / np.sqrt(p))
    return np.array(probs), us


_MIX_CACHE = {}


def clear_cache():
    _MIX_CACHE.clear()


def _cached(ops):
    hit = _MIX_CACHE.get(id(ops))
    if hit is None:
        arr = [np.asarray(k, dtype=complex) for k in ops]
        hit = _MIX_CACHE[id(ops)] = (ops, arr, unitary_mixture(arr))      # keep `ops` alive so the id stays valid
    return hit[1], hit[2]


def sv_kraus(qs, ops, qubits, rng):
    """Draw a Kraus branch of a statevector by its Born weight tr(K rho K^dag) and apply it."""
    n = qs.n_qubits
    ops, mix = _cached(ops)
    if mix is not None:
        probs, us = mix
        k = int(rng.choice(len(ops), p=probs / probs.sum()))
        if not np.allclose(us[k], np.eye(us[k].shape[0])):
            qs.apply_gate(us[k], list(qubits))
        return k
    t = np.moveaxis(qs.state.reshape([2] * n), list(qubits), list(range(len(qubits)))).reshape(1 << len(qubits), -1)
    rho = t @ t.conj().T
    w = np.array([float(np.real(np.trace(k @ rho @ k.conj().T))) for k in ops])
    k = int(rng.choice(len(ops), p=w / w.sum()))
    qs.apply_gate(ops[k] / np.sqrt(w[k]), list(qubits), check_unitary=False)
    return k


def mps_kraus(m, ops, qubits, rng):
    ops, mix = _cached(ops)
    if len(qubits) == 1:
        return m.apply_kraus_jump(ops, qubits[0], rng)
    if mix is None:
        raise NotImplementedError("the MPS backend supports 1-qubit Kraus channels and unitary-mixture 2-qubit channels "
                                  "(e.g. depolarizing); this channel is neither - use backend='statevector'")
    probs, us = mix
    k = int(rng.choice(len(ops), p=probs / probs.sum()))
    m.apply_2q(us[k], qubits[0], qubits[1])
    return k


def readout_flip(model, q, outcome, rng):
    ro = model.readout.get(q) or model.readout.get("*")
    if ro is None:
        return outcome
    p = ro.p01 if outcome == 0 else ro.p10
    return outcome ^ int(rng.random() < p)
