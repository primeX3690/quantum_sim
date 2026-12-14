"""BB84 quantum key distribution, with a real intercept-resend eavesdropper."""
import numpy as np
from algorithms.qkd_bb84 import simulate_bb84


def test_no_eavesdropper_keys_match_perfectly():
    for seed in range(5):
        r = simulate_bb84(num_qubits=600, eavesdropper=False, seed=seed)
        assert r["qber"] == 0.0
        assert r["eavesdropper_detected"] is False
        assert r["key_match_rate"] == 1.0
        assert r["final_key_length"] > 0


def test_eavesdropper_introduces_theoretical_25_percent_qber():
    qbers = [simulate_bb84(num_qubits=1500, eavesdropper=True, seed=s)["qber"] for s in range(10)]
    mean_qber = float(np.mean(qbers))
    assert abs(mean_qber - 0.25) < 0.04          # intercept-resend theory: 25%


def test_eavesdropper_always_detected_at_default_threshold():
    for seed in range(10):
        r = simulate_bb84(num_qubits=1000, eavesdropper=True, seed=seed)
        assert r["eavesdropper_detected"] is True


def test_sifting_keeps_only_matching_bases_fraction_near_half():
    r = simulate_bb84(num_qubits=4000, eavesdropper=False, seed=0)
    assert abs(r["sifted_key_length"] / r["qubits_sent"] - 0.5) < 0.03


def test_higher_threshold_can_miss_a_weak_attack():
    """A much higher (unrealistic) threshold should NOT flag the normal,
    eavesdropper-free channel as compromised."""
    r = simulate_bb84(num_qubits=600, eavesdropper=False, qber_threshold=0.5, seed=1)
    assert r["eavesdropper_detected"] is False
