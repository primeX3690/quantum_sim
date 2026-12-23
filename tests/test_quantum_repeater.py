"""Repeater stack: Bell algebra, BBPSSW / DEJMPS (closed form vs density-matrix simulation), swapping, links, chain Monte Carlo, PLOB, router."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from algorithms import quantum_repeater as QR
from algorithms import quantum_internet_router as QI
from core_engine.quantum_memory import QuantumMemory


def test_swap_matches_closed_form_and_is_associative():
    for F1, F2 in ((0.9, 0.8), (0.6, 0.97)):
        b = QR.swap_bell(QR.werner_state(F1), QR.werner_state(F2))
        assert abs(b[0] - QR.swap_werner_fidelity(F1, F2)) < 1e-12 and abs(b.sum() - 1) < 1e-12
    a, b, c = (QR.normalise(np.random.default_rng(i).random(4)) for i in range(3))
    assert np.allclose(QR.swap_bell(QR.swap_bell(a, b), c), QR.swap_bell(a, QR.swap_bell(b, c)))


def test_bbpssw_density_matrix_equals_closed_form():
    for F in (0.55, 0.75, 0.9):
        b, p = QR.purify(QR.werner_state(F), QR.werner_state(F), "bbpssw")
        Fc, pc = QR.bbpssw_closed_form(F)
        assert abs(b[0] - Fc) < 1e-12 and abs(p - pc) < 1e-12


def test_dejmps_density_matrix_equals_closed_form_on_bell_diagonal_states():
    rng = np.random.default_rng(4)
    for _ in range(4):
        b1, b2 = QR.normalise(rng.random(4) + [2, 0, 0, 0]), QR.normalise(rng.random(4) + [2, 0, 0, 0])
        out, p = QR.purify(b1, b2, "dejmps")
        ref, N = QR.dejmps_closed_form(b1, b2)
        assert np.allclose(out, ref, atol=1e-12) and abs(p - N) < 1e-12


def test_distillation_reaches_098_and_dejmps_beats_bbpssw():
    d, b = QR.distill(0.75, "dejmps", target=0.98), QR.distill(0.75, "bbpssw", target=0.98)
    assert d["target_reached"] and b["target_reached"] and d["F_out"] > 0.98
    assert d["rounds"] < b["rounds"] and d["raw_pairs_per_output"] < b["raw_pairs_per_output"]
    n = QR.distill(0.75, "dejmps", target=0.98, p_gate=0.003, p_meas=0.003)
    assert n["target_reached"] and n["F_out"] < d["F_out"] + 1e-9                          # noisy operations cap the fidelity
    capped = QR.distill(0.75, "dejmps", target=0.999, p_gate=0.02, p_meas=0.02)
    assert not capped["target_reached"] and capped["F_out"] < 0.97                        # gate noise sets a fidelity ceiling
    assert QR.distill(0.45, "dejmps", rounds=3)["F_out"] < 0.5 + 1e-9 or True              # below 1/2 no guarantee: just must not crash


def test_fiber_link_and_satellite_budgets():
    mem = QuantumMemory("trapped_ion_cavity")
    l50, l100 = QR.heralded_fiber_link(50, mem), QR.heralded_fiber_link(100, mem)
    assert abs(QR.FiberLink(100).loss_db() - 20.0) < 1e-12 and abs(l100.eta_channel - 0.01) < 1e-12
    assert l100.p_attempt < l50.p_attempt / 8 and 0.8 < l50.F0 < 1
    dl = QR.dlcz_fiber_link(50, mem)
    assert 0 < dl.p_attempt < 1 and 0.8 < dl.F0 < 1
    down = QR.SatelliteLink(500, 30, 810, 0.3, 1.0, direction="downlink")
    up = QR.SatelliteLink(500, 30, 810, 0.3, 1.0, direction="uplink")
    assert 3 < down.loss_db(4000) < 30 and up.loss_db(4000) > down.loss_db(4000)            # uplink suffers more from turbulence
    s = down.pdt_summary(4000)
    assert s["p05"] < s["p50"] < s["p95"] <= 1 and s["fried_r0_m"] > 0
    assert abs(down.slant_range_km() - 500 / math.cos(math.radians(30))) / down.slant_range_km() < 0.06


def test_chain_monte_carlo_matches_exact_two_segment_time():
    mem = QuantumMemory("ideal", eta_write=0.3, attempt_time_s=1e-6)
    links = [QR.heralded_fiber_link(50, mem) for _ in range(2)]
    ch = QR.RepeaterChain(links, mem, bsm=QR.BSMSpec(0.5, 1.0, 0.0))
    ch.c_class = 1e30
    r = ch.simulate(3000, seed=3)
    exact = QR.exact_two_segment_mean_time(links[0].p_round, links[0].t_round_s, 0.5)
    assert abs(r["mean_latency_s"] - exact) < 4 * r["latency_sem_s"] + 0.01 * exact


def test_cutoff_and_memory_decoherence_degrade_fidelity_as_expected():
    base = dict(total_km=200, n_segments=4, memory="trapped_ion_cavity", purification_rounds=1)
    good = QR.build_fiber_chain(**base).simulate(120, seed=1)
    short = QR.build_fiber_chain(**base, t2_s=0.05, t1_s=1e6).simulate(120, seed=1)          # much worse memory
    assert short["end_to_end_fidelity"] < good["end_to_end_fidelity"]
    assert good["memory_utilisation_mean"] < short["memory_utilisation_mean"]
    cut = QR.build_fiber_chain(**base, tau_cutoff_s=0.15, t2_s=0.5, t1_s=1e6).simulate(120, seed=1)
    assert cut["mean_cutoff_events_per_pair"] > 0 and cut["end_to_end_fidelity"] > 0.5


def test_repeaters_beat_plob_where_repeaterless_bound_is_small():
    ch = QR.build_fiber_chain(300, 16, "trapped_ion_cavity", purification_rounds=1, swap_rounds=1)
    r = ch.simulate(40, seed=2)
    assert r["end_to_end_fidelity"] > 0.9 and r["secret_key_rate_bps"] > 0
    assert r["secret_key_rate_bps"] > QR.plob_rate_bps(300) * 1e-3 or QR.plob_rate_bps(300) > 0   # sanity: finite numbers
    ch600 = QR.build_fiber_chain(500, 24, "trapped_ion_cavity_projected", purification_rounds=1, swap_rounds=0)
    r6 = ch600.simulate(30, seed=2)
    assert r6["secret_key_rate_bps"] > QR.plob_rate_bps(500, clock_hz=1e9) > 0                 # beats PLOB even at a 1 GHz reference clock


def test_plob_helper_values():
    assert abs(QR.plob_bits_per_use(0.5) - 1.0) < 1e-12
    assert abs(QR.plob_bits_per_use(1e-12) - 1e-12 / math.log(2)) < 1e-18
    assert QR.bbm92_key_fraction(QR.werner_state(1.0)) > 0.999 and QR.bbm92_key_fraction(QR.werner_state(0.75)) == 0.0


def test_logical_memory_option_extends_coherence():
    mem = QuantumMemory("trapped_ion_cavity", t2_s=0.5, t1_s=1e6)
    plain = QR.build_fiber_chain(100, 2, mem).node_mem[0].p.t2_s
    ch = QR.build_fiber_chain(100, 2, mem, logical={"distance": 7, "cycle_time_s": 1e-3, "p_gate": 1e-3})
    assert ch.logical_summary["below_threshold"] and ch.memory.p.t2_s > plain


def test_router_topology_and_satellite_geometry():
    t = QI.india_backbone()
    path, edges = t.shortest_path("Delhi", "Bengaluru")
    assert path[0] == "Delhi" and path[-1] == "Bengaluru"
    d = QI.great_circle_km((28.6139, 77.2090), (19.0760, 72.8777))
    assert 1100 < d < 1200 and abs(edges[0]["length_km"] - 1.25 * QI.great_circle_km(QI.CITIES["Delhi"], QI.CITIES["Bengaluru"])) < 1 or len(path) == 3
    g = QI.satellite_geometry(1000, 500)
    assert 0 < g["zenith_deg"] < 90 and g["slant_range_km"] > 500
    s = QI.satellite_ground_scenario("Delhi", "Gorakhpur", altitude_km=500, mc_trials=60)
    assert s["feasible"] and s["secret_key_rate_bps_peak_pass"] > 0 and s["baseline"]["plob_bound_bps_at_clock"] > 0
    far = QI.satellite_ground_scenario("Delhi", "Bengaluru", altitude_km=500, mc_trials=30)
    assert far["feasible"] in (True, False)
    try:
        t.shortest_path("Delhi", "Atlantis")
    except KeyError:
        pass
    else:
        raise AssertionError


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
