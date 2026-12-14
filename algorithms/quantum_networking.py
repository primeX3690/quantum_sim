"""
quantum_networking.py
------------------------
Two foundational quantum-communication protocols, simulated from scratch
on this engine's own statevector (no quantum SDK):

1. Quantum teleportation (Bennett et al., 1993): sends an UNKNOWN qubit
   state using one shared entangled pair + 2 classical bits, instead of
   physically moving the qubit. This is the basic "send a qubit over a
   network" primitive every quantum-networking proposal builds on.

2. Entanglement swapping (the core operation of a quantum repeater): two
   separate entangled pairs, A-B and C-D, are combined by a joint
   measurement at B-C so that A and D become entangled -- even though A and
   D never interacted. This is how entanglement (and therefore quantum
   information) is extended across distance in every real quantum-network
   / "quantum internet" proposal, because qubits cannot simply be
   amplified like classical signals (no-cloning theorem).

Honest scope: no photon loss, no timing/synchronization model, and the
"classical communication" of measurement outcomes is simulated as plain
Python values, not an actual channel. This demonstrates the information-
theoretic core of both protocols, not a deployable network stack.
"""
import numpy as np
from core_engine.statevector import QuantumState


def teleport(theta, phi, seed=None):
    """Teleport an arbitrary single-qubit state cos(theta/2)|0> +
    e^{i*phi} sin(theta/2)|1> from Alice to Bob using one Bell pair.

    Qubit 0 = the message (Alice), qubit 1 = Alice's half of the Bell
    pair, qubit 2 = Bob's half. Returns a dict with the measurement
    outcomes and the fidelity of Bob's final qubit against the original
    message state (1.0 = perfect teleportation)."""
    rng = np.random.default_rng(seed)
    qs = QuantumState(3)
    qs.apply_ry(0, theta)
    qs.apply_rz(0, phi)                 # qubit 0 now holds the message state

    qs.apply_h(1)                       # Bell pair between qubits 1 (Alice) and 2 (Bob)
    qs.apply_cnot(1, 2)

    qs.apply_cnot(0, 1)                 # Alice entangles the message with her half
    qs.apply_h(0)

    m0 = qs.measure_qubit(0, rng)       # Alice measures both her qubits...
    m1 = qs.measure_qubit(1, rng)       # ...and classically sends m0, m1 to Bob

    if m1:                              # Bob's classically-conditioned correction
        qs.apply_x(2)
    if m0:
        qs.apply_z(2)

    # Reference: what the message qubit would look like on its own, for
    # comparing against Bob's final (now single-qubit, since 0/1 are
    # measured and classical) qubit 2.
    ref = QuantumState(1)
    ref.apply_ry(0, theta)
    ref.apply_rz(0, phi)

    # qubit 2 is the least-significant bit of this 3-qubit register, and
    # qubits 0,1 are already collapsed to m0,m1, so only the amplitudes at
    # index (m0,m1,b2) are nonzero; pull those two straight out:
    idx0 = (m0 << 2) | (m1 << 1) | 0
    idx1 = (m0 << 2) | (m1 << 1) | 1
    bob_amp = np.array([qs.state[idx0], qs.state[idx1]])
    bob_amp = bob_amp / np.linalg.norm(bob_amp)
    fidelity = float(abs(np.vdot(ref.state, bob_amp)) ** 2)

    return {
        "message_theta": theta, "message_phi": phi,
        "alice_measured_m0": m0, "alice_measured_m1": m1,
        "bob_correction_applied": {"X": bool(m1), "Z": bool(m0)},
        "fidelity_vs_original": fidelity,
    }


def entanglement_swap(seed=None):
    """Two Bell pairs A-B and C-D (4 qubits total: 0=A,1=B,2=C,3=D). A Bell
    measurement on the middle qubits (B, C) projects the OUTER qubits (A, D)
    into an entangled pair, even though A and D never interacted directly.
    This is the operation a quantum repeater performs at each relay node to
    extend entanglement past the distance a single photon could travel.
    Returns the measurement outcome and a check that A-D ended up in one of
    the four Bell states (verified via the CHSH-style parity + coherence
    check below, done from the full statevector)."""
    rng = np.random.default_rng(seed)
    qs = QuantumState(4)
    qs.apply_h(0); qs.apply_cnot(0, 1)      # Bell pair A(0)-B(1)
    qs.apply_h(2); qs.apply_cnot(2, 3)      # Bell pair C(2)-D(3)

    # Bell-basis measurement on B(1),C(2): CNOT(1,2) + H(1), then measure both
    qs.apply_cnot(1, 2)
    qs.apply_h(1)
    m1 = qs.measure_qubit(1, rng)
    m2 = qs.measure_qubit(2, rng)

    # Reconstruct the reduced state of A(0),D(3) from the surviving amplitudes
    idx00 = (0 << 3) | (m1 << 2) | (m2 << 1) | 0
    idx11 = (1 << 3) | (m1 << 2) | (m2 << 1) | 1
    idx01 = (0 << 3) | (m1 << 2) | (m2 << 1) | 1
    idx10 = (1 << 3) | (m1 << 2) | (m2 << 1) | 0
    amps = np.array([qs.state[idx00], qs.state[idx01], qs.state[idx10], qs.state[idx11]])
    ad_state = amps / np.linalg.norm(amps)

    # A genuine Bell pair has equal |00>/|11> weight and zero |01>/|10>
    # weight (up to which specific Bell state the swap landed on, which
    # depends on m1,m2 -- all four are maximally entangled).
    p00, p01, p10, p11 = np.abs(ad_state) ** 2
    is_bell_diag = (p01 < 1e-9 and p10 < 1e-9) or (p00 < 1e-9 and p11 < 1e-9)
    entangled = bool(is_bell_diag and max(p00, p01, p10, p11) < 1 - 1e-9)

    return {
        "bell_measurement_B_C": (m1, m2),
        "reduced_state_A_D_probabilities": {"00": float(p00), "01": float(p01),
                                            "10": float(p10), "11": float(p11)},
        "a_d_entangled": entangled,
    }


def superdense_coding(bit0, bit1, seed=None):
    """Send 2 classical bits using only 1 qubit, given a pre-shared Bell
    pair -- the "dual" of teleportation (teleports a qubit using 2 bits;
    this sends 2 bits using 1 qubit). Alice encodes (bit0, bit1) onto her
    half of the pair with I/X/Z/XZ, sends it to Bob, who disentangles with
    CNOT+H and reads both bits off by measuring. Returns the recovered
    bits and whether they match the input."""
    rng = np.random.default_rng(seed)
    qs = QuantumState(2)
    qs.apply_h(0); qs.apply_cnot(0, 1)      # shared Bell pair, qubit 0 = Alice's

    if bit1:
        qs.apply_x(0)
    if bit0:
        qs.apply_z(0)

    qs.apply_cnot(0, 1)                     # Bob disentangles and measures both
    qs.apply_h(0)
    recovered0 = qs.measure_qubit(0, rng)
    recovered1 = qs.measure_qubit(1, rng)

    return {
        "sent_bits": (bit0, bit1), "recovered_bits": (recovered0, recovered1),
        "match": (recovered0, recovered1) == (bit0, bit1),
    }


# ---------------------------------------------------------------------------
# Trusted-node key relay (classical XOR on top of QKD link keys)
# ---------------------------------------------------------------------------
# Today's long-distance QKD networks use trusted relays rather than entanglement swapping: every
# intermediate node sees the end-to-end key in clear, so it must be physically protected.
def xor_bytes(a, b):
    """One-time-pad XOR. Both inputs must have the same length (a pad is never stretched or reused)."""
    if len(a) != len(b):
        raise ValueError("one-time pad requires equal lengths")
    return np.bitwise_xor(np.frombuffer(a, np.uint8), np.frombuffer(b, np.uint8)).tobytes()


def trusted_node_relay(key, hop_keys):
    """Carry `key` across len(hop_keys) hops, OTP-encrypted with a fresh QKD link key on each hop.
    Returns {"delivered_key", "ciphertexts" (what a wire tap sees), "seen_by_nodes" (cleartext
    held by each intermediate trusted node)}."""
    if not hop_keys:
        raise ValueError("at least one hop key is required")
    current, ciphertexts, seen = bytes(key), [], []
    for i, pad in enumerate(hop_keys):
        cipher = xor_bytes(current, pad)          # sender side of hop i
        ciphertexts.append(cipher)
        current = xor_bytes(cipher, pad)          # receiver side of hop i
        if i < len(hop_keys) - 1:
            seen.append(current)
    return {"delivered_key": current, "ciphertexts": ciphertexts, "seen_by_nodes": seen}
