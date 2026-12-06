"""QAOA: exact adjoint gradients, encoders vs brute force, solver sanity (not 'quantum advantage')."""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from algorithms.qaoa import QUBO, QAOA, maxcut, tsp, portfolio, unit_commitment, greedy_local_search


def test_adjoint_gradient_matches_finite_difference():
    q = QAOA(maxcut([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)]), p=3)
    x = np.random.default_rng(0).normal(size=6)
    E, g = q.energy_grad(x)
    assert abs(E - q.energy(x)) < 1e-12
    num = np.array([(q.energy(x + 1e-6 * np.eye(6)[i]) - q.energy(x - 1e-6 * np.eye(6)[i])) / 2e-6 for i in range(6)])
    assert np.allclose(g, num, atol=1e-6)


def test_cost_vector_ising_form_and_maxcut_optimum():
    pr = maxcut([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)])
    c = pr.cost_vector()
    assert abs(-c.min() - 5.0) < 1e-12                       # best cut of this graph has 5 edges
    h, J, const = pr.to_ising()
    for s in ("01101", "00000", "10101"):
        z = np.array([1 - 2 * int(b) for b in s])
        assert abs(const + h @ z + sum(w * z[i] * z[j] for (i, j), w in J.items()) - pr.cost(s)) < 1e-12
        assert abs(pr.cost(s) - c[int(s, 2)]) < 1e-12


def test_equality_penalty_and_encoders_agree_with_brute_force():
    D = np.array([[0, 2, 9, 10], [2, 0, 6, 4], [9, 6, 0, 8], [10, 4, 8, 0]], float)
    pr = tsp(D)
    c = pr.cost_vector()
    best_tour = min(sum(D[a, b] for a, b in zip((0,) + p, p + (0,))) for p in itertools.permutations(range(1, 4)))
    s = format(int(np.argmin(c)), f"0{pr.n}b")
    dec = pr.decode(s)
    assert dec["valid_route"] and abs(dec["length"] - best_tour) < 1e-9 and abs(c.min() - best_tour) < 1e-9
    mu, S = np.array([.1, .05, .12, .08, .07, .09]), np.eye(6) * .02
    pf = portfolio(mu, S, 0.5, 3); pc = pf.cost_vector()
    assert pf.decode(format(int(np.argmin(pc)), "06b"))["budget_met"]
    uc = unit_commitment([10, 14, 8, 20, 12], [50, 80, 40, 120, 60], 200)
    d = uc.decode(format(int(np.argmin(uc.cost_vector())), "05b"))
    assert d["demand_met"] and d["capacity"] == 200


def test_qaoa_beats_random_guessing_and_finds_maxcut_optimum_on_a_ring():
    ring = maxcut([(i, (i + 1) % 8) for i in range(8)])
    r = QAOA(ring, p=3).run()
    assert r["found_optimum"] and r["best_cost"] == -8
    assert r["approximation_ratio"] > 0.8
    assert r["optimum_probability"] > 100 / 2 ** 8            # far above the 2/256 random-guess probability
    assert r["expected_cost"] < r["random_guess_expected_cost"]
    assert r["greedy_baseline_cost"] <= 0                       # baseline is reported next to QAOA, not hidden


def test_variable_limit_is_enforced():
    q = QUBO(30)
    try:
        q.cost_vector(); assert False
    except MemoryError:
        pass
