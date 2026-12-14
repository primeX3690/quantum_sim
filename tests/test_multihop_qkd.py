"""Channel models, attacks, chandipur preset, trusted-node network and CLI. Simulation checks only."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from algorithms import qkd_channel as QC
from algorithms import qkd_network_sim as NS
from algorithms import qkd_suite as Q
from algorithms.qkd_bb84 import simulate_bb84, simulate_bb84_link
from algorithms.quantum_networking import trusted_node_relay, xor_bytes


# -- channels ----------------------------------------------------------------
def test_fiber_loss_budget_adds_attenuation_splices_and_connectors():
    ch = QC.fiber_channel(100, splices=10)
    assert ch.loss_db == pytest.approx(20 + 0.5 + 1.0)


def test_key_rate_falls_with_loss_and_reaches_zero():
    rates = [QC.link_budget(QC.channel_from_loss(x))["skr_finite_bps"] for x in (10, 20, 30, 45)]
    assert rates[0] > rates[1] > rates[2] > 0 and rates[3] == 0


def test_finite_key_is_never_above_asymptotic():
    for loss in (5, 20, 30):
        r = QC.link_budget(QC.channel_from_loss(loss), block_pulses=1e9)
        assert r["skr_finite_bps"] <= r["skr_asymptotic_bps"]


def test_high_misalignment_aborts():
    r = QC.link_budget(QC.channel_from_loss(10, misalignment=0.13))
    assert r["aborted"] and r["skr_finite_bps"] == 0


def test_fso_weather_day_and_turbulence():
    loss = [QC.fso_channel(2, w).loss_db for w in ("clear", "haze", "rain", "fog")]
    assert loss == sorted(loss)
    assert QC.fso_channel(2, daytime=True).dark_count > QC.fso_channel(2).dark_count
    assert QC.rytov_variance(2, 1e-14) > QC.rytov_variance(2, 1e-15)
    assert QC.fso_channel(2, altitude_km=1).info["distance_km"] == pytest.approx(np.sqrt(5))
    with pytest.raises(ValueError):
        QC.fso_channel(1, "snowstorm")


@pytest.mark.parametrize("bad", [-1, float("nan")])
def test_invalid_loss_rejected(bad):
    with pytest.raises(ValueError):
        QC.channel_from_loss(bad)


# -- attacks -----------------------------------------------------------------
def test_intercept_resend_spikes_qber_and_aborts():
    ch = Q.chandipur_channel()
    r = QC.evaluate_attack(ch, "intercept_resend")
    assert r["qber_alarm"] and r["qber_percent"] > 25
    assert not QC.evaluate_attack(ch, "intercept_resend", 0.1)["qber_alarm"]


def test_pns_keeps_qber_but_decoy_states_catch_it():
    r = QC.evaluate_attack(QC.fiber_channel(100), "pns")
    assert not r["qber_alarm"] and r["decoy_alarm"] and r["key_aborted"]


def test_beam_splitting_hidden_within_line_loss_only():
    hidden = QC.evaluate_attack(Q.chandipur_channel(), "beam_splitting", 0.5)
    assert not hidden["key_aborted"] and hidden["eve_information_fraction"] > 0
    greedy = QC.evaluate_attack(QC.channel_from_loss(1), "beam_splitting", 0.8)
    assert not greedy["hidden_in_line_loss"] and greedy["decoy_alarm"]


def test_monte_carlo_beam_splitting_matches_analytic_behaviour():
    ch = Q.FiberChannel(50)
    clean = Q.bb84_session(1_000_000, 0.5, ch, seed=4)
    tapped = Q.bb84_session(1_000_000, 0.5, ch, Q.Attack.beam_splitting(0.5), seed=4)
    assert abs(tapped["gain"] - clean["gain"]) / clean["gain"] < 0.1
    assert tapped["eve_knows_fraction_multiphoton"] == pytest.approx(1 - np.exp(-0.25), abs=0.05)


def test_qber_timeline_spikes_when_eve_starts():
    rows = QC.qber_timeline(Q.chandipur_channel(), blocks=10, attack_start=5, seed=1)
    assert not any(r["aborted"] for r in rows[:5]) and all(r["aborted"] for r in rows[5:])
    assert min(r["qber_percent"] for r in rows[5:]) > max(r["qber_percent"] for r in rows[:5])


def test_bb84_link_releases_no_key_on_abort():
    ch = Q.FiberChannel(20)
    ok = simulate_bb84_link(ch, 500_000, seed=2)
    assert not ok["key_aborted"] and ok["final_key_length"] > 0
    bad = simulate_bb84_link(ch, 500_000, eavesdropper="intercept_resend", seed=2)
    assert bad["key_aborted"] and bad["final_key_length"] == 0 and bad["final_key_alice"] == []


def test_original_bb84_reports_abort_flag():
    assert simulate_bb84(800, eavesdropper=True, seed=1)["key_aborted"]


def test_decoy_statistical_margin_is_conservative():
    ch = Q.FiberChannel(50)
    loose = Q.decoy_session(2_000_000, channel=ch, seed=3)
    tight = Q.decoy_session(2_000_000, channel=ch, seed=3, sigma=5)
    assert tight["Y1_lower_bound"] <= loose["Y1_lower_bound"]
    assert tight["secret_key_rate_per_pulse"] <= loose["secret_key_rate_per_pulse"]


# -- chandipur preset ----------------------------------------------------------
@pytest.mark.parametrize("method", ["cascade", "ldpc"])
def test_chandipur_preset_26db_6pct_positive_key(method):
    r = Q.chandipur_trial(reconciliation=method)
    assert r["total_loss_db"] == pytest.approx(26.0)
    assert r["qber_percent"] == pytest.approx(6.0, abs=0.3)
    assert r["skr_finite_bps"] > 0 and not r["aborted"]
    assert r["final_key_length"] > 0 and r["final_keys_identical"]


def test_unknown_preset_and_reconciliation_rejected():
    with pytest.raises(ValueError):
        Q.run_preset("nope")
    with pytest.raises(ValueError):
        Q.chandipur_trial(reconciliation="turbo")


# -- relay and network -------------------------------------------------------
def test_otp_relay_delivers_key_and_hides_it_on_the_wire():
    rng = np.random.default_rng(0)
    key, pads = rng.bytes(32), [rng.bytes(32) for _ in range(4)]
    out = trusted_node_relay(key, pads)
    assert out["delivered_key"] == key and key not in out["ciphertexts"]
    assert out["seen_by_nodes"] == [key] * 3
    with pytest.raises(ValueError):
        xor_bytes(b"ab", b"a")


@pytest.mark.parametrize("topology", ["mesh", "border"])
@pytest.mark.parametrize("nodes", [10, 25, 50])
def test_topologies_scale_and_have_no_single_homed_node(topology, nodes):
    net = NS.build_network(topology, nodes, loss_db=26)
    assert len(net.nodes) == nodes and min(len(v) for v in net.adj.values()) >= 2
    r = net.relay_key(net.nodes[0], net.nodes[-1])
    assert r["ok"] and r["keys_match"] and r["e2e_key_rate_kbps"] > 0 and r["latency_ms"] > 0


def _diamond():
    return NS.load_network({"links": [
        {"a": "S", "b": "A", "distance_km": 20}, {"a": "A", "b": "D", "distance_km": 20},
        {"a": "S", "b": "B", "distance_km": 80}, {"a": "B", "b": "D", "distance_km": 80}]})


def test_widest_path_prefers_the_higher_bottleneck_rate():
    assert _diamond().find_path("S", "D") == ["S", "A", "D"]


def test_shortest_path_prefers_fewer_hops():
    net = _diamond()
    net.add_link("S", "D", QC.fiber_channel(120))
    net.run(net.now + 2)
    assert net.find_path("S", "D", "shortest") == ["S", "D"]
    assert net.find_path("S", "D", "widest") == ["S", "A", "D"]


def test_failover_on_fiber_cut_and_eavesdropping():
    for kind, kw in (("fiber_cut", {}), ("eavesdrop", {"attack": "intercept_resend"}),
                     ("eavesdrop", {"attack": "pns"})):
        net = _diamond()
        net.schedule(net.now + 0.5, kind, "S", "A", **kw)
        net.run(net.now + 2)
        assert net.link("S", "A").status in ("cut", "aborted")
        assert net.relay_key("S", "D")["paths"][0]["path"] == ["S", "B", "D"]


def test_weak_attack_below_threshold_reduces_link_key_rate():
    net = _diamond()
    before = net.link("S", "A").rate_bps
    net.schedule(net.now + 0.5, "eavesdrop", "S", "A", attack="intercept_resend", fraction=0.1)
    net.run(net.now + 2)
    assert net.link("S", "A").up and net.link("S", "A").rate_bps < before


def test_compromised_node_is_avoided_and_exposure_logged():
    net = _diamond()
    assert net.relay_key("S", "D")["trusted_relays"] == [["A"]]
    net.compromise_node("A")
    assert "1 earlier session" in net.log[-1]["event"]
    assert net.relay_key("S", "D")["paths"][0]["path"] == ["S", "B", "D"]
    net.compromise_node("B")
    assert net.relay_key("S", "D")["reason"] == "no usable route"


def test_multipath_uses_node_disjoint_routes():
    r = _diamond().relay_key("S", "D", multipath=2)
    assert r["ok"] and r["keys_match"] and r["trusted_relays"] == [["A"], ["B"]]


def test_buffers_deplete_and_refill():
    net = _diamond()
    level = net.link("S", "A").buffer_bits
    net.relay_key("S", "D", bits=1024)
    assert net.link("S", "A").buffer_bits == level - 1024
    r = net.relay_key("S", "D", bits=8_000_000)
    assert not r["ok"] and r["reason"] == "insufficient key in KMS buffers"
    net.run(net.now + 1)
    assert net.link("S", "A").buffer_bits > level - 1024


@pytest.mark.parametrize("call", [
    lambda: NS.build_network("mesh", 1), lambda: NS.build_network("star", 10),
    lambda: NS.load_network({"links": []}), lambda: _diamond().relay_key("S", "S"),
    lambda: _diamond().relay_key("S", "D", bits=7), lambda: _diamond().link("S", "D")])
def test_bad_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


# -- CLI ----------------------------------------------------------------------
def _cli(*args):
    return subprocess.run([sys.executable, "-m", "public_api.quantum_core", *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=120)


def test_cli_qkd_net_requested_command():
    p = _cli("qkd-net", "--nodes", "25", "--topology", "mesh", "--loss-db", "26", "--eavesdropper", "none", "--json")
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    assert r["nodes"] == 25 and r["baseline"]["keys_match"] and not r["links_not_ok"]


def test_cli_eavesdropper_triggers_reroute():
    p = _cli("qkd-net", "--nodes", "16", "--loss-db", "26", "--eavesdropper", "intercept_resend", "--json")
    r = json.loads(p.stdout)
    assert p.returncode == 0 and r["links_not_ok"][0]["status"] == "aborted" and r["after_fault"]["ok"]


def test_cli_preset_and_error_exit():
    assert _cli("qkd-link", "--preset", "chandipur_trial").returncode == 0
    bad = _cli("qkd-net", "--nodes", "1")
    assert bad.returncode == 2 and "error" in bad.stderr
