"""Rotated surface code d=3,5: algebra, noiseless syndrome extraction on the stabilizer simulator, distance via
exhaustive error enumeration, MWPM vs brute force, lookup decoder, and below-threshold scaling."""
import itertools, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from algorithms.surface_code import (SurfaceCode, LookupDecoder, mwpm_decode, run_memory_experiment,
                                     code_capacity_logical_error_rate, _greedy_two_opt)


def test_code_algebra_and_counts():
    for d in (3, 5, 7):
        c = SurfaceCode(d)
        assert c.check_algebra()
        assert c.n_stab == d * d - 1 and len(c.x_idx) == len(c.z_idx) == (d * d - 1) // 2
        assert all(len(s["data"]) in (2, 4) for s in c.stabs)
        c.schedule()                                           # asserts no qubit collision per CNOT step


def test_noiseless_memory_has_no_detections_and_no_logical_flip():
    for d in (3, 5):
        c = SurfaceCode(d)
        rec = c.memory_circuit(rounds=3).sample(300, seed=1)
        det, obs = c.detectors(rec, 3)
        assert det.sum() == 0 and obs.sum() == 0


def test_stabilizer_measurement_is_nondeterministic_for_x_and_deterministic_for_z():
    c = SurfaceCode(3)
    rec = c.memory_circuit(rounds=1).sample(400, seed=2)[:, :c.n_stab]
    for k in c.z_idx:
        assert rec[:, k].max() == 0                            # Z stabs: always +1 on |0..0>
    for k in c.x_idx:
        assert 0.35 < rec[:, k].mean() < 0.65                  # X stabs: random first round


def test_single_data_error_syndromes_and_distance_by_enumeration():
    for d in (3, 5):
        c = SurfaceCode(d)
        g = c.matching_graph(0)
        t = (d - 1) // 2
        # every X error of weight <= t is corrected, with MWPM
        for w in range(0, t + 1):
            for qs in itertools.combinations(range(c.n_data), w):
                err = np.zeros(c.n_data, dtype=int); err[list(qs)] = 1
                syn = (c.Hz @ err) % 2
                assert mwpm_decode(g, np.nonzero(syn)[0]) == int(err @ c.obs_mask) % 2, (d, qs)
        # a minimum-weight undetectable logical operator has weight exactly d: row/column strings exist,
        # and no weight < d X error is simultaneously syndrome-free and logical
        for w in range(1, d):
            for qs in itertools.combinations(range(c.n_data), w):
                err = np.zeros(c.n_data, dtype=int); err[list(qs)] = 1
                if not ((c.Hz @ err) % 2).any():
                    assert int(err @ c.obs_mask) % 2 == 0, (d, qs)


def test_mwpm_dp_matches_brute_force_matching():
    rng = np.random.default_rng(1)
    c = SurfaceCode(5)
    g = c.matching_graph(3)

    def brute(defs):
        best = [10 ** 9, 0]
        def rec(rem, cost, par):
            if cost >= best[0]:
                return
            if not rem:
                best[0], best[1] = cost, par
                return
            i, rest = rem[0], rem[1:]
            rec(rest, cost + int(g.bdist[i]), par ^ int(g.bpar[i]))
            for a, j in enumerate(rest):
                rec(rest[:a] + rest[a + 1:], cost + int(g.dist[i, j]), par ^ int(g.par[i, j]))
        rec(list(defs), 0, 0)
        return best
    for _ in range(60):
        k = int(rng.integers(1, 9))
        defs = [int(v) for v in rng.choice(g.n, k, replace=False)]
        # total weight must equal brute force minimum; compare weights via the DP's own cost
        assert mwpm_decode(g, defs, return_cost=True)[1] == brute(defs)[0]


def test_cluster_split_matches_unsplit_and_never_inexact_for_small_sets():
    rng = np.random.default_rng(3)
    c = SurfaceCode(5)
    g = c.matching_graph(4)
    for _ in range(80):
        k = int(rng.integers(1, 11))
        defs = [int(v) for v in rng.choice(g.n, k, replace=False)]
        st = {}
        a = mwpm_decode(g, defs, max_exact=18, stats=st)
        b = mwpm_decode(g, defs, max_exact=30)
        assert a == b and st.get("inexact_clusters", 0) == 0


def test_lookup_decoder_d3_covers_all_syndromes_and_matches_mwpm_capacity():
    c = SurfaceCode(3)
    lk = LookupDecoder(c)
    assert lk.coverage() == 1.0
    # (degenerate equal-weight corrections may differ per syndrome, so compare logical error RATES)
    a = code_capacity_logical_error_rate(3, 0.05, 20000, seed=5, decoder="lookup")
    b = code_capacity_logical_error_rate(3, 0.05, 20000, seed=5, decoder="mwpm")
    assert abs(a - b) < 0.005


def test_code_capacity_scaling_below_threshold():
    p = 0.04
    r3 = code_capacity_logical_error_rate(3, p, 40000, seed=1)
    r5 = code_capacity_logical_error_rate(5, p, 40000, seed=1)
    r7 = code_capacity_logical_error_rate(7, p, 40000, seed=1)
    assert r7 < r5 < r3
    hi = 0.2                                                    # far above threshold (~10%): larger code is not better
    assert code_capacity_logical_error_rate(5, hi, 8000, seed=2) > code_capacity_logical_error_rate(3, hi, 8000, seed=2) * 0.8


def test_circuit_level_memory_d5_beats_d3_below_threshold():
    p = 0.002
    a = run_memory_experiment(3, 3, p, 6000, seed=11)
    b = run_memory_experiment(5, 3, p, 6000, seed=11)
    assert a["logical_error_rate"] > 0
    assert b["logical_error_rate"] < a["logical_error_rate"]
    assert a["inexact_clusters"] == 0 and b["inexact_clusters"] == 0


def test_circuit_level_lookup_d3_noiseless_measurement():
    r = run_memory_experiment(3, 1, 0.002, 4000, seed=3, decoder="lookup", p_meas=0.0)
    assert r["logical_error_rate"] < 0.01


def test_greedy_fallback_returns_a_valid_parity():
    c = SurfaceCode(3); g = c.matching_graph(2)
    defs = [0, 3, 5, 7]
    par, cost = _greedy_two_opt(defs, g.dist, g.bdist, g.par, g.bpar)
    assert par in (0, 1) and cost >= mwpm_decode(g, defs, return_cost=True)[1]


# ------------------------------------------------------------------------------------------------------------
# v3.3: non-uniform, hook-error-aware MWPM weights
# ------------------------------------------------------------------------------------------------------------
NOISE = dict(p=0.002)


def test_fault_model_has_hook_edges_nonuniform_weights_and_no_undetectable_logical_fault():
    for d in (3, 5):
        c = SurfaceCode(d)
        g = c.matching_graph(3, noise=NOISE)
        st = g.stats
        assert st["undetectable_logical_probability"] == 0.0            # no single fault is an undetected logical error
        assert st["edges_beyond_uniform_graph"] > 0                      # diagonal space-time edges (hook / mid-round faults)
        assert st["undecomposed_mechanisms"] == 0
        finite = g.dist[np.isfinite(g.dist) & (g.dist > 0)]
        assert len(np.unique(np.round(finite, 6))) > 5                   # genuinely non-uniform weights


def test_every_single_circuit_fault_is_decoded_correctly():
    for d in (3, 5):
        c = SurfaceCode(d)
        mech, _ = c.fault_mechanisms(3, p=0.002)
        g = c.matching_graph(3, noise=NOISE)
        bad = [k for k in mech if mwpm_decode(g, list(k[0])) != k[1]]
        assert not bad, (d, bad[:3])


def test_d5_corrects_every_pair_of_circuit_faults_sampled():
    c = SurfaceCode(5)
    mech, _ = c.fault_mechanisms(3, p=0.002)
    g = c.matching_graph(3, noise=NOISE)
    keys = list(mech)
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(4000):
        i, j = rng.choice(len(keys), 2, replace=False)
        (d1, o1), (d2, o2) = keys[i], keys[j]
        dets = sorted(set(d1) ^ set(d2))
        bad += int(mwpm_decode(g, dets) != (o1 ^ o2))
    assert bad == 0                                                       # circuit-level distance 5 -> any 2 faults corrected


def test_weighted_decoder_beats_uniform_on_identical_shots():
    for d, p, factor in ((3, 0.002, 0.6), (5, 0.004, 0.6)):
        u = run_memory_experiment(d, d, p, 12000, seed=7, weighting="uniform")["logical_error_rate"]
        w = run_memory_experiment(d, d, p, 12000, seed=7, weighting="circuit")["logical_error_rate"]
        assert w < factor * u, (d, p, u, w)


def test_nonuniform_code_capacity_weights_help_on_biased_noise():
    rng = np.random.default_rng(1)
    pq = np.where(rng.random(25) < 0.3, 0.12, 0.01)
    u = code_capacity_logical_error_rate(5, 0, 30000, seed=2, qubit_probs=pq)
    w = code_capacity_logical_error_rate(5, 0, 30000, seed=2, qubit_probs=pq, weighted=True)
    assert w < 0.85 * u


def test_weighting_argument_validated_and_uniform_graph_unchanged():
    try:
        run_memory_experiment(3, 1, 0.001, 10, weighting="bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("bad weighting accepted")
    g = SurfaceCode(3).matching_graph(2)
    assert set(np.unique(g.dist[np.isfinite(g.dist)])) <= set(float(i) for i in range(0, 12))   # unit weights -> integer distances
