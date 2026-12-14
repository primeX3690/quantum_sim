"""
qkd_bb84.py
-------------
BB84 Quantum Key Distribution (Bennett & Brassard, 1984). Public, published
protocol -- what's original here is the from-scratch simulation on this
engine's own single-qubit statevector, with an actual intercept-resend
eavesdropper (not a hand-waved "Eve exists" flag: Eve really measures and
re-prepares every photon she intercepts, exactly like a real attacker would
have to).

Why this is the "defense" side of quantum cryptography, as opposed to
Shor's algorithm (algorithms/shor.py), which is the "attack" side: BB84
does not encrypt or factor anything. It lets two parties agree on a secret
key such that eavesdropping is PHYSICALLY DETECTABLE, because measuring a
qubit in the wrong basis disturbs it (no-cloning / measurement collapse).
That detectability is what this file demonstrates and measures.

Protocol, per qubit:
  1. Alice picks a random bit and a random basis (Z = computational,
     X = Hadamard) and prepares the qubit accordingly.
  2. [optional] Eve intercepts: measures in a random basis of her own,
     then re-prepares and forwards a fresh qubit encoding what SHE measured
     (this is the only thing a real attacker without magic can do -- the
     no-cloning theorem forbids copying the qubit without disturbing it).
  3. Bob measures in a random basis of his own.
  4. Sifting (public, classical): Alice and Bob announce their BASES (not
     bits) and keep only the positions where they happened to match.
  5. Parameter estimation (public): a random sample of the sifted bits is
     revealed and compared. The fraction that disagree is the Quantum Bit
     Error Rate (QBER). If QBER exceeds a threshold, eavesdropping is
     detected and the key is discarded.
  6. The remaining (unrevealed) sifted bits are the shared secret key.

Honest scope: no privacy amplification / error reconciliation (the real
protocol's final hashing step that removes Eve's residual partial
information even below the detection threshold) and no optical channel
loss in simulate_bb84() -- it demonstrates the detection principle.
simulate_bb84_link() below runs over a lossy physical link (see
qkd_channel.py); qkd_suite.py has reconciliation and privacy amplification.
"""
import os

import numpy as np
from core_engine.statevector import QuantumState
from core_engine import cpp_backend as _cpp

DEFAULT_QBER_THRESHOLD = 0.11   # standard BB84 security bound (~11%)


def _prepare_qubit(bit, basis):
    """basis: 0 = Z (computational), 1 = X (Hadamard)."""
    qs = QuantumState(1)
    if bit:
        qs.apply_x(0)
    if basis:
        qs.apply_h(0)
    return qs


def _measure_in_basis(qs, basis, rng):
    """Measure a single-qubit state in basis 0 (Z) or 1 (X). In place."""
    if basis:
        qs.apply_h(0)                   # rotate X basis -> Z basis, then measure
    return qs.measure_qubit(0, rng)


def simulate_bb84(num_qubits=400, eavesdropper=False, sample_fraction=0.5,
                  qber_threshold=DEFAULT_QBER_THRESHOLD, seed=None, backend="auto"):
    """Run BB84 over `num_qubits` single-qubit transmissions. Returns a dict
    with the sifted/estimation/key statistics. `eavesdropper=True` makes Eve
    perform a real intercept-resend attack on every qubit.

    backend: "numpy" runs the per-qubit Python loop (reference); "cpp" runs the same
    one-qubit statevector evolution for ALL transmissions in one C++ call; "auto" picks
    C++ when it is built. The random draws are consumed in the same order, so for a given
    seed both backends return identical results."""
    if backend not in ("auto", "numpy", "cpp"):
        raise ValueError("backend must be 'auto', 'numpy' or 'cpp'")
    use_cpp = backend != "numpy" and _cpp.available() and _cpp.has("bb84") and os.environ.get("QCORE_CPP", "1") != "0"
    if backend == "cpp" and not use_cpp:
        raise RuntimeError("C++ BB84 backend requested but not available: " + _cpp.info()["status"])
    rng = np.random.default_rng(seed)
    alice_bits = rng.integers(0, 2, num_qubits)
    alice_bases = rng.integers(0, 2, num_qubits)
    bob_bases = rng.integers(0, 2, num_qubits)
    bob_bits = np.empty(num_qubits, dtype=int)

    eve_bases = rng.integers(0, 2, num_qubits) if eavesdropper else None

    if use_cpp:
        # the loop below draws one uniform per measurement: (Eve,) Bob for qubit 0, then qubit 1, ...
        u = rng.random((num_qubits, 2 if eavesdropper else 1))
        bob_bits = _cpp.bb84_bob_bits(alice_bits, alice_bases, bob_bases, eve_bases, u, eavesdropper).astype(int)
    else:
        for i in range(num_qubits):
            qs = _prepare_qubit(int(alice_bits[i]), int(alice_bases[i]))
            if eavesdropper:
                eve_bit = _measure_in_basis(qs, int(eve_bases[i]), rng)   # Eve measures (collapses it)...
                qs = _prepare_qubit(eve_bit, int(eve_bases[i]))           # ...and resends a FRESH qubit
                # encoding what SHE saw, in HER basis (no-cloning: she cannot
                # forward the original undisturbed). If her basis != Alice's,
                # this resent qubit is now wrong in Alice's original basis.
            bob_bits[i] = _measure_in_basis(qs, int(bob_bases[i]), rng)

    matched = alice_bases == bob_bases
    sifted_idx = np.nonzero(matched)[0]
    sifted_alice = alice_bits[sifted_idx]
    sifted_bob = bob_bits[sifted_idx]

    n_sift = len(sifted_idx)
    n_sample = max(1, int(round(n_sift * sample_fraction))) if n_sift else 0
    sample_pos = rng.choice(n_sift, size=n_sample, replace=False) if n_sift else np.array([], dtype=int)
    sample_mask = np.zeros(n_sift, dtype=bool)
    sample_mask[sample_pos] = True

    disagreements = int(np.sum(sifted_alice[sample_mask] != sifted_bob[sample_mask]))
    qber = disagreements / n_sample if n_sample else 0.0
    detected = qber > qber_threshold

    key_alice = sifted_alice[~sample_mask]
    key_bob = sifted_bob[~sample_mask]

    return {
        "qubits_sent": num_qubits,
        "sifted_key_length": int(n_sift),
        "sample_size": int(n_sample),
        "qber": float(qber),
        "qber_threshold": qber_threshold,
        "eavesdropper_present": eavesdropper,
        "eavesdropper_detected": bool(detected),
        "final_key_length": int(len(key_alice)),
        "key_match_rate": float(np.mean(key_alice == key_bob)) if len(key_alice) else None,
        "final_key_alice": key_alice.tolist(),
        "final_key_bob": key_bob.tolist(),
        "key_aborted": bool(detected),   # callers must discard the key when this is True
    }


def simulate_bb84_link(channel, pulses=2_000_000, mu=0.5, eavesdropper="none", fraction=1.0,
                       sample_fraction=0.5, qber_threshold=DEFAULT_QBER_THRESHOLD, seed=None):
    """BB84 with a laser source over a lossy link (fiber / FSO Channel), with automatic key abort.

    eavesdropper: "none" | "intercept_resend" | "pns" | "beam_splitting".
    Returns no key bits at all when the sampled QBER exceeds the threshold. PNS and beam splitting
    leave QBER unchanged, so they do not trigger this check (use decoy states / privacy amplification)."""
    from algorithms import qkd_suite as suite
    if eavesdropper not in ("none", "intercept_resend", "pns", "beam_splitting"):
        raise ValueError("unknown eavesdropper model")
    if not 0 < sample_fraction < 1:
        raise ValueError("sample_fraction must be between 0 and 1")
    if eavesdropper == "beam_splitting":
        attack = suite.Attack.beam_splitting(fraction)
    else:
        attack = suite.Attack(eavesdropper, fraction)
    rng = np.random.default_rng(seed)
    sim = suite.simulate_pulses(pulses, [mu], [1.0], channel, attack, rng)
    sift = sim["click"] & (sim["alice_basis"] == sim["bob_basis"])
    a, b = sim["alice_bit"][sift], sim["bob_bit"][sift]
    sample = rng.random(len(a)) < sample_fraction
    if not sample.any():
        return {"sifted_key_length": int(len(a)), "qber": None, "key_aborted": True,
                "reason": "too few detections to estimate QBER", "final_key_length": 0,
                "total_loss_db": float(channel.loss_db)}
    qber = float(np.mean(a[sample] != b[sample]))
    aborted = qber > qber_threshold
    keep = ~sample
    return {"sifted_key_length": int(len(a)), "qber": qber, "key_aborted": bool(aborted),
            "reason": "QBER above threshold" if aborted else None,
            "final_key_length": 0 if aborted else int(keep.sum()),
            "final_key_alice": [] if aborted else a[keep].tolist(),
            "final_key_bob": [] if aborted else b[keep].tolist(),
            "total_loss_db": float(channel.loss_db), "eavesdropper": eavesdropper}
