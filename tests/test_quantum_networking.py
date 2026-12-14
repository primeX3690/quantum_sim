"""Quantum teleportation, entanglement swapping, superdense coding."""
import numpy as np
from algorithms.quantum_networking import teleport, entanglement_swap, superdense_coding


def test_teleportation_perfect_fidelity_random_states():
    rng = np.random.default_rng(0)
    worst = 1.0
    for _ in range(40):
        theta, phi = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)
        r = teleport(theta, phi, seed=int(rng.integers(1_000_000)))
        worst = min(worst, r["fidelity_vs_original"])
    assert worst > 1 - 1e-9


def test_teleportation_corrections_depend_on_measurement():
    outcomes = {teleport(1.3, 0.4, seed=s)["alice_measured_m0"] for s in range(30)}
    assert outcomes == {0, 1}                    # both outcomes occur across seeds


def test_entanglement_swap_produces_genuine_bell_pair():
    for seed in range(10):
        r = entanglement_swap(seed=seed)
        assert r["a_d_entangled"] is True
        probs = r["reduced_state_A_D_probabilities"]
        diag = probs["00"] + probs["11"]
        offdiag = probs["01"] + probs["10"]
        assert (diag > 0.99 and offdiag < 1e-6) or (offdiag > 0.99 and diag < 1e-6)


def test_superdense_coding_all_combinations():
    for b0 in (0, 1):
        for b1 in (0, 1):
            for seed in range(5):
                r = superdense_coding(b0, b1, seed=seed)
                assert r["match"] is True
                assert r["recovered_bits"] == (b0, b1)
