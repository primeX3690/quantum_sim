"""
optimizer.py
-------------
A small peephole circuit optimizer (the "transpiler" a real backend would
run before execution), built from scratch.

Two rewrite rules, applied repeatedly to a fixpoint:
  1. Self-inverse / inverse-pair cancellation: two gates on the exact same
     qubits with nothing else in between touching those qubits cancel if
     they are mutual inverses (H-H, X-X, Y-Y, Z-Z, CNOT-CNOT, CZ-CZ,
     SWAP-SWAP, S-Sdg, T-Tdg).
  2. Rotation fusion: two adjacent same-axis rotations (RX, RY, RZ, P,
     CPHASE) on the same qubits merge into one (angles add) -- and if the
     merged angle is 0 mod 2*pi, they vanish entirely. This also removes
     any standalone zero-angle rotation outright.

Why "same qubits with nothing in between" is enough, with no scheduling
or qubit reordering needed: each qubit keeps a stack of the (still-alive)
gate indices that touch it, in circuit order. A gate is eligible to
interact with gate L only when L is simultaneously the top of EVERY one of
the current gate's qubit stacks -- i.e. L is the most recent thing to touch
every one of those qubits, so nothing could have slipped in between on any
of them. Cancelling pops L off every one of those stacks, which correctly
exposes whatever was there before L (no re-scanning needed).

This is correctness-preserving by construction (checked against the
original circuit's statevector in tests/test_optimizer.py on random
circuits) but NOT a full transpiler: it only removes local 1- or 2-qubit
redundancy, not multi-gate template identities (e.g. it will not simplify
a full Toffoli decomposition), and it does not reorder or commute gates
across qubits to expose more cancellations. That is future work.
"""
import numpy as np

_SELF_INVERSE_PAIRS = {
    ("h", "h"), ("x", "x"), ("y", "y"), ("z", "z"),
    ("cnot", "cnot"), ("cz", "cz"), ("swap", "swap"),
    ("s", "sdg"), ("sdg", "s"), ("t", "tdg"), ("tdg", "t"),
}
_ROTATIONS = {"rx", "ry", "rz", "p", "cphase"}
_ORDER_SENSITIVE = {"cnot"}        # control/target matters; others are symmetric


def _key(name, qubits):
    if len(qubits) == 1:
        return (qubits[0],)
    return tuple(qubits) if name in _ORDER_SENSITIVE else frozenset(qubits)


def _is_zero_angle(theta, gate_name):
    period = 2 * np.pi if gate_name != "rz" else 4 * np.pi   # RZ(2pi) = -I, not I
    r = theta % period
    return min(r, period - r) < 1e-9


def _is_identity_gate(op):
    name, _, params = op
    if name in _ROTATIONS and params and _is_zero_angle(params[0], name):
        return True
    if name == "u3" and all(abs(p) < 1e-12 for p in params):
        return True
    return False


def _merge(lname, lparams, name, params):
    """Returns ('cancel',), ('replace', new_params), or None (no interaction)."""
    if lname == name and name in _ROTATIONS:
        total = lparams[0] + params[0]
        if _is_zero_angle(total, name):
            return ("cancel",)
        return ("replace", (total,))
    if (lname, name) in _SELF_INVERSE_PAIRS:
        return ("cancel",)
    return None


def _one_pass(ops, n_qubits):
    alive = [True] * len(ops)
    mutable = list(ops)
    stacks = {q: [] for q in range(n_qubits)}
    changed = False

    for i, (name, qubits, params) in enumerate(ops):
        if _is_identity_gate((name, qubits, params)):
            alive[i] = False
            changed = True
            continue
        tops = set()
        every_has_stack = True
        for q in qubits:
            if not stacks[q]:
                every_has_stack = False
                break
            tops.add(stacks[q][-1])
        if every_has_stack and len(tops) == 1:
            L = next(iter(tops))
            lname, lqubits, lparams = mutable[L]
            if _key(name, qubits) == _key(lname, lqubits):
                result = _merge(lname, lparams, name, params)
                if result is not None:
                    changed = True
                    alive[i] = False                           # current gate is absorbed either way
                    if result[0] == "cancel":
                        alive[L] = False
                        for q in qubits:
                            stacks[q].pop()
                    else:                                     # ('replace', new_params)
                        mutable[L] = (lname, lqubits, result[1])
                    continue
        for q in qubits:
            stacks[q].append(i)

    return [mutable[i] for i in range(len(ops)) if alive[i]], changed


def optimize_ops(ops, n_qubits, max_rounds=50):
    """Optimize a raw (name, qubits, params) list. Returns (new_ops, rounds)."""
    rounds = 0
    changed = True
    while changed and rounds < max_rounds:
        ops, changed = _one_pass(ops, n_qubits)
        rounds += 1
    return ops, rounds


def optimize_circuit(circuit):
    """Optimize a QuantumCircuit. Returns (new_circuit, stats_dict). The new
    circuit is a separate object; the input is left untouched."""
    from quantum_core._impl.core_engine.circuit import QuantumCircuit
    new_ops, rounds = optimize_ops(list(circuit.ops), circuit.n_qubits)
    out = QuantumCircuit(circuit.n_qubits)
    out.ops = new_ops
    stats = {
        "gates_before": len(circuit), "gates_after": len(out),
        "depth_before": circuit.depth(), "depth_after": out.depth(),
        "rounds": rounds,
        "gates_removed": len(circuit) - len(out),
    }
    return out, stats
