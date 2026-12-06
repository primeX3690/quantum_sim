"""QKD suite: protocol physics checked against known results (error rates, CHSH, decoy bounds, reach)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from algorithms import qkd_suite as Q


def test_fiber_and_satellite_loss_budgets():
    assert abs(Q.FiberChannel(50).loss_db - 10.0) < 1e-12
    loss, info = Q.satellite_loss_db(altitude_km=500, zenith_deg=0)
    assert abs(info["slant_range_km"] - 500) < 1e-6
    l60, i60 = Q.satellite_loss_db(altitude_km=500, zenith_deg=60)
    assert i60["slant_range_km"] > 900 and l60 > loss                         # longer slant path costs dB
    assert Q.SatelliteChannel(daytime=True).dark_count > 10 * Q.SatelliteChannel(daytime=False).dark_count


def test_bb84_produces_identical_secret_keys_and_low_qber():
    r = Q.bb84_session(1_000_000, None, Q.FiberChannel(15), seed=1)
    assert not r["aborted"] and r["final_keys_identical"] and r["final_key_length"] > 500
    assert 0.005 < r["qber_estimate"] < 0.03 and r["ec_efficiency"] < 1.6


def test_intercept_resend_raises_qber_to_25_percent_and_aborts():
    r = Q.bb84_session(1_000_000, 0.1, Q.FiberChannel(10), Q.Attack.intercept_resend(1.0), seed=2)
    assert abs(r["qber_estimate"] - 0.25) < 0.04 and r["aborted"]
    partial = Q.bb84_session(1_000_000, 0.1, Q.FiberChannel(10), Q.Attack.intercept_resend(0.2), seed=2)
    assert 0.04 < partial["qber_estimate"] < 0.09                              # ~ 0.25 * 0.2 + intrinsic


def test_pns_attack_is_invisible_to_qber_but_decoy_states_expose_it():
    ch = Q.FiberChannel(100)
    clean = Q.bb84_session(20_000_000, 0.5, ch, seed=1)
    pns = Q.bb84_session(20_000_000, 0.5, ch, Q.Attack.pns(), seed=1)
    assert abs(pns["gain"] - clean["gain"]) / clean["gain"] < 0.1               # Eve hides behind channel loss
    assert pns["eve_knows_fraction_multiphoton"] > 0.95                         # ...yet she knows (almost) every sifted bit
    ok = Q.decoy_session(10_000_000, 0.5, 0.1, channel=Q.FiberChannel(50), seed=3)
    att = Q.decoy_session(10_000_000, 0.5, 0.1, channel=Q.FiberChannel(50), attack=Q.Attack.pns(), seed=3)
    assert not ok["aborted"] and att["aborted"] and att["Y1_lower_bound"] < 0.2 * ok["Y1_lower_bound"]


def test_decoy_bounds_bracket_the_true_single_photon_yield():
    for km in (20, 50, 100):
        ch = Q.FiberChannel(km)
        r = Q.decoy_session(20_000_000, 0.5, 0.1, channel=ch, seed=km)
        assert r["Y1_lower_bound"] <= r["Y1_true_expected"] * 1.02              # a lower bound never exceeds the truth (stat. margin)
        assert r["Y1_lower_bound"] > 0.9 * r["Y1_true_expected"]                # and is tight
        assert r["e1_upper_bound"] >= ch.misalignment * 0.7


def test_decoy_extends_reach_and_rate_vs_plain_bb84():
    d_decoy = Q.max_distance("decoy")
    d_plain = Q.max_distance("bb84")
    assert d_decoy > d_plain + 50 and 60 < d_plain < 130
    ch = Q.FiberChannel(50)
    assert Q.rate_decoy(0.5, 0.1, ch)[0] > 10 * Q.rate_gllp_no_decoy(Q.optimal_mu(ch), ch)[0]
    assert Q.max_distance("ideal_single_photon") > d_decoy


def test_e91_violates_chsh_and_eve_removes_the_violation():
    r = Q.e91_session(400_000, visibility=0.97, seed=1)
    assert abs(r["chsh_S"] - 0.97 * 2 * np.sqrt(2)) < 0.12 and r["chsh_violated"] and r["final_keys_identical"]
    e = Q.e91_session(400_000, visibility=0.97, eve=True, seed=1)
    assert e["chsh_S"] < 2.0 and e["aborted"] and e["qber_key_bases"] > 0.15


def test_b92_sifting_efficiency_and_secret_key():
    r = Q.b92_session(1_500_000, Q.FiberChannel(2, detector_eff=1.0, dark_count=0), seed=1)
    assert abs(r["sifting_efficiency"] - 0.25 * Q.FiberChannel(2, detector_eff=1.0).eta) < 0.02   # ideal 25% x loss
    assert r["final_keys_identical"] and r["qber_true"] < 0.05


def test_man_in_the_middle_needs_authentication_to_be_caught():
    a = Q.mitm_demo(False, 300_000, seed=3)
    assert a["eve_knows_alice_key"] and a["eve_knows_bob_key"] and not a["alice_bob_keys_equal"] and not a["attack_detected"]
    b = Q.mitm_demo(True, 300_000, seed=3)
    assert b["attack_detected"] and b["honest_tag_verifies"] and not b["forged_tag_verifies"]


def test_cascade_and_privacy_amplification_primitives():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 20000).astype(np.int8)
    b = a.copy(); flip = rng.random(20000) < 0.03; b[flip] ^= 1
    fixed, leak = Q.cascade(a, b, 0.03, rng)
    assert np.array_equal(fixed, a) and leak < 1.5 * 20000 * float(Q.h2(0.03))
    k1, k2 = Q.toeplitz_hash(a, 500, 7), Q.toeplitz_hash(a, 500, 7)
    assert np.array_equal(k1, k2) and 0.4 < k1.mean() < 0.6
    assert not np.array_equal(Q.toeplitz_hash(a, 500, 8), k1)
    x = a[:64].copy(); y = x.copy(); y[3] ^= 1                                  # linearity over GF(2): T(x^y) = Tx ^ Ty
    assert np.array_equal(Q.toeplitz_hash(x ^ y, 30, 5), Q.toeplitz_hash(x, 30, 5) ^ Q.toeplitz_hash(y, 30, 5))
