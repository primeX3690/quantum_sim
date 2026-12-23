"""
portfolio_qaoa.py -- multi-asset portfolio optimisation and credit-default amplitude estimation.

(1) Cardinality-constrained risk-return optimisation
      Asset SELECTION is a QUBO (algorithms.qaoa.portfolio: min q x'Sx - mu'x with an exact-budget penalty) solved by
        * QAOA on the repo's statevector kernels (algorithms.qaoa.QAOA, exact adjoint gradients, INTERP warm start),
        * a quantum-inspired solver: ballistic simulated bifurcation (Goto et al.) on the Ising form of the same QUBO
          -- classical hardware, scales to hundreds of assets,
        * classical baselines: top-K by stand-alone Sharpe, greedy 1-flip descent, exact enumeration of the QUBO (n <= 20),
          equal weight on the whole universe and a cardinality-free max-Sharpe reference.
      WEIGHTS on the selected subset are then set by a long-only max-Sharpe optimisation. Sharpe ratios are reported
      in-sample (model moments) and OUT-OF-SAMPLE on held-out simulated returns, with the improvement of every method over each baseline.

(2) Credit-default risk by quantum amplitude estimation
      One-factor Gaussian copula (Vasylyev-free Vasicek model); the exact loss distribution is encoded in a register of m qubits and
      the objective (expected loss or tail probability P(L >= K)) in one extra qubit. The Grover operator Q = (2|psi><psi| - I)(I - 2 P_good)
      is applied on the full statevector, so the amplitudes are exact; maximum-likelihood AE (Suzuki et al. 2020) then samples measurement
      outcomes at depths k = 0, 1, 2, 4, ... and is compared with classical Monte Carlo at EQUAL oracle-query budget.

Honest scope: noiseless simulation on synthetic or user-supplied moments. QAOA is limited to ~20 assets and does not beat exact classical
search on instances that small; the quadratic AE speed-up is in ORACLE QUERIES and needs fault-tolerant hardware to be realised in wall-clock time.
"""
import math
import time

import numpy as np

from algorithms import qaoa as A
from verticals.common import DISCLAIMER, md_table, fmt, now_iso

# =============================================================================================== market data
def generate_market(n_assets=12, seed=7, n_sectors=3, rf=0.03):
    """Seeded factor-model market: annual expected returns and covariance, sector structure, named assets."""
    rng = np.random.default_rng(seed)
    sector = rng.integers(0, n_sectors, n_assets)
    beta = rng.uniform(0.6, 1.4, n_assets)
    sec_load = np.zeros((n_assets, n_sectors))
    sec_load[np.arange(n_assets), sector] = rng.uniform(0.15, 0.35, n_assets)
    vol_mkt, vol_sec = 0.16, np.full(n_sectors, 0.10)
    idio = rng.uniform(0.08, 0.22, n_assets)
    cov = (np.outer(beta, beta) * vol_mkt ** 2 + sec_load @ np.diag(vol_sec ** 2) @ sec_load.T * 4.0 + np.diag(idio ** 2))
    mu = rf + beta * 0.05 + rng.normal(0.02, 0.025, n_assets)
    names = [f"AST{i + 1:02d}" for i in range(n_assets)]
    return {"names": names, "mu": mu, "sigma": cov, "rf": rf, "sector": sector.tolist(), "seed": seed, "periods": 252}


def market_from_returns(returns, names=None, rf=0.0, periods=252):
    """Estimate annualised moments from a (T x n) matrix of periodic returns."""
    R = np.asarray(returns, float)
    if R.ndim != 2 or R.shape[0] < 20:
        raise ValueError("returns must be a (T >= 20) x n matrix")
    return {"names": names or [f"AST{i + 1:02d}" for i in range(R.shape[1])], "mu": R.mean(0) * periods,
            "sigma": np.cov(R, rowvar=False) * periods, "rf": rf, "periods": periods, "sector": None}


def simulate_returns(market, T, seed=0):
    rng = np.random.default_rng(seed)
    P = market["periods"]
    L = np.linalg.cholesky(market["sigma"] / P + 1e-12 * np.eye(len(market["mu"])))
    return market["mu"] / P + rng.standard_normal((T, len(market["mu"]))) @ L.T


def sharpe(w, mu, sigma, rf):
    w = np.asarray(w, float)
    vol = float(np.sqrt(max(w @ sigma @ w, 1e-18)))
    return float((w @ mu - rf) / vol)


def max_sharpe_weights(mu, sigma, rf, idx=None, w_max=1.0):
    """Long-only max-Sharpe weights on the subset idx (SLSQP; falls back to equal weight)."""
    from scipy.optimize import minimize
    idx = list(range(len(mu))) if idx is None else list(idx)
    m, S = np.asarray(mu)[idx], np.asarray(sigma)[np.ix_(idx, idx)]
    k = len(idx)
    w0 = np.full(k, 1.0 / k)
    if k == 1:
        return {idx[0]: 1.0}
    res = minimize(lambda w: -sharpe(w, m, S, rf), w0, method="SLSQP", bounds=[(0.0, w_max)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}], options={"maxiter": 300, "ftol": 1e-12})
    w = res.x if res.success and np.all(np.isfinite(res.x)) else w0
    w = np.clip(w, 0, None)
    w = w / w.sum()
    return {i: float(x) for i, x in zip(idx, w)}


# =============================================================================================== selection solvers
def _bits_to_idx(bits):
    return [i for i, b in enumerate(bits) if int(b) == 1]


def qubo_energy(prob, x):
    x = np.asarray(x, float)
    return float(x @ np.triu(prob.Q) @ x + prob.offset)


def greedy_select(prob, restarts=30, seed=0):
    """Classical 1-flip descent with random restarts on the QUBO (returns the bit vector, unlike qaoa.greedy_local_search)."""
    rng = np.random.default_rng(seed)
    U = np.triu(prob.Q)
    best_x, best = None, np.inf
    for _ in range(restarts):
        x = rng.integers(0, 2, prob.n).astype(float)
        f = float(x @ U @ x + prob.offset)
        improved = True
        while improved:
            improved = False
            for i in range(prob.n):
                x[i] = 1 - x[i]
                g = float(x @ U @ x + prob.offset)
                if g < f - 1e-12:
                    f, improved = g, True
                else:
                    x[i] = 1 - x[i]
        if f < best:
            best, best_x = f, x.copy()
    return best_x.astype(int), best


def exact_select(prob):
    c = prob.cost_vector()
    i = int(np.argmin(c))
    return np.array([int(b) for b in format(i, f"0{prob.n}b")]), float(c[i])


def top_k_sharpe(mu, sigma, rf, k):
    s = (np.asarray(mu) - rf) / np.sqrt(np.diag(sigma))
    idx = np.argsort(-s)[:k]
    x = np.zeros(len(mu), int)
    x[idx] = 1
    return x


def simulated_bifurcation(prob, replicas=128, steps=1500, dt=0.5, seed=0, refine=True):
    """Ballistic simulated bifurcation on the Ising form of the QUBO (quantum-inspired, classical hardware).
    x_i in [-1, 1] are 'positions' of Kerr-nonlinear oscillators; the sign of x gives the spin. The best replica is polished by 1-flip descent."""
    h, J, const = prob.to_ising()
    n = prob.n
    Jm = np.zeros((n, n))
    for (i, j), w in J.items():
        Jm[i, j] += w
        Jm[j, i] += w
    rng = np.random.default_rng(seed)
    norm = np.sqrt((Jm ** 2).sum() / max(n * (n - 1), 1)) if np.any(Jm) else 1.0
    c0 = 0.5 / (norm * math.sqrt(n) + 1e-12)
    a0 = 1.0
    X = 0.02 * rng.standard_normal((replicas, n))
    Y = 0.02 * rng.standard_normal((replicas, n))
    for t in range(steps):
        a = a0 * t / steps
        grad = X @ Jm + h
        Y += dt * (-(a0 - a) * X - c0 * grad * a0 * 4.0)
        X += dt * a0 * Y
        over = np.abs(X) > 1.0
        X[over] = np.sign(X[over])
        Y[over] = 0.0
    S = np.where(X >= 0, 1.0, -1.0)                              # Z = +1 -> bit 0, Z = -1 -> bit 1 (x = (1 - Z)/2)
    bits = ((1 - S) / 2).astype(int)
    U = np.triu(prob.Q)
    e = np.einsum("ri,ij,rj->r", bits.astype(float), U, bits.astype(float)) + prob.offset
    best = bits[int(np.argmin(e))].astype(float)
    f = float(e.min())
    if refine:
        improved = True
        while improved:
            improved = False
            for i in range(n):
                best[i] = 1 - best[i]
                g = float(best @ U @ best + prob.offset)
                if g < f - 1e-12:
                    f, improved = g, True
                else:
                    best[i] = 1 - best[i]
    return best.astype(int), f


# =============================================================================================== evaluation
def _evaluate(name, bits, market, train, test, rf, kind):
    idx = _bits_to_idx(bits)
    if not idx:
        return {"method": name, "kind": kind, "selected": [], "n_selected": 0, "sharpe_in_sample": None, "sharpe_out_of_sample": None}
    mu, S = market["mu"], market["sigma"]
    w = max_sharpe_weights(mu, S, rf, idx)
    wv = np.zeros(len(mu))
    for i, x in w.items():
        wv[i] = x
    ew = np.zeros(len(mu))
    ew[idx] = 1.0 / len(idx)
    # out-of-sample: weights fitted on the TRAIN estimate, evaluated on held-out TEST returns
    mu_tr, S_tr = train.mean(0) * market["periods"], np.cov(train, rowvar=False) * market["periods"]
    w_tr = max_sharpe_weights(mu_tr, S_tr, rf, idx)
    wt = np.zeros(len(mu))
    for i, x in w_tr.items():
        wt[i] = x
    pr = test @ wt
    oos = float((pr.mean() * market["periods"] - rf) / (pr.std(ddof=1) * math.sqrt(market["periods"]) + 1e-12))
    return {"method": name, "kind": kind, "selected": [market["names"][i] for i in idx], "n_selected": len(idx),
            "sharpe_in_sample": sharpe(wv, mu, S, rf), "sharpe_equal_weight_in_sample": sharpe(ew, mu, S, rf),
            "expected_return": float(wv @ mu), "volatility": float(np.sqrt(wv @ S @ wv)), "sharpe_out_of_sample": oos,
            "weights": {market["names"][i]: round(x, 4) for i, x in w.items() if x > 1e-4}}


def solve_portfolio(market=None, budget=None, risk_aversion=2.0, qaoa_layers=2, run_qaoa=True, max_qaoa_assets=14, seed=0, oos_periods=504,
                    sb_replicas=96, sb_steps=1200, qaoa_restarts=3, qaoa_maxiter=80):
    """Run classical, quantum (QAOA) and quantum-inspired (bSB) selectors and compare Sharpe ratios."""
    t0 = time.time()
    market = market or generate_market(12, seed=7)
    mu, S, rf = np.asarray(market["mu"]), np.asarray(market["sigma"]), market["rf"]
    n = len(mu)
    k = budget or max(2, n // 3)
    R = simulate_returns(market, oos_periods, seed=seed + 100)
    train, test = R[: oos_periods // 2], R[oos_periods // 2:]
    prob = A.portfolio(mu, S, risk_aversion, k)
    results, timings = [], {}

    def add(name, bits, kind, secs):
        r = _evaluate(name, bits, market, train, test, rf, kind)
        r["seconds"] = secs
        r["qubo_energy"] = qubo_energy(prob, bits) if len(_bits_to_idx(bits)) else None
        results.append(r)

    t = time.time()
    add("equal_weight_all_assets", np.ones(n, int), "classical_baseline", 0.0)
    add("top_k_standalone_sharpe", top_k_sharpe(mu, S, rf, k), "classical_baseline", 0.0)
    t = time.time(); xg, _ = greedy_select(prob, seed=seed); add("greedy_local_search", xg, "classical_baseline", time.time() - t)
    exact = None
    if n <= 20:
        t = time.time(); xe, _ = exact_select(prob); add("exact_qubo_enumeration", xe, "classical_exact", time.time() - t); exact = xe
    t = time.time(); xs, _ = simulated_bifurcation(prob, sb_replicas, sb_steps, seed=seed); add("simulated_bifurcation", xs, "quantum_inspired", time.time() - t)
    qres = None
    if run_qaoa and n <= max_qaoa_assets:
        t = time.time()
        qres = A.QAOA(prob, p=qaoa_layers).run(restarts=qaoa_restarts, maxiter=qaoa_maxiter, seed=seed)
        add(f"qaoa_p{qaoa_layers}", np.array([int(b) for b in qres["best_bitstring"]]), "quantum_simulated", time.time() - t)
    # cardinality-free reference (not a feasible competitor: it ignores the budget constraint)
    w_all = max_sharpe_weights(mu, S, rf)
    wv = np.array([w_all[i] for i in range(n)])
    results.append({"method": "max_sharpe_full_universe (reference, no cardinality limit)", "kind": "reference", "n_selected": int((wv > 1e-3).sum()),
                    "sharpe_in_sample": sharpe(wv, mu, S, rf), "sharpe_out_of_sample": None, "selected": [], "seconds": 0.0})
    byname = {r["method"]: r for r in results}
    improvements = []
    for tgt in [r["method"] for r in results if r["kind"] in ("quantum_simulated", "quantum_inspired")]:
        for base in ("top_k_standalone_sharpe", "greedy_local_search", "equal_weight_all_assets"):
            a, b = byname[tgt], byname[base]
            if a["sharpe_in_sample"] is not None and b["sharpe_in_sample"]:
                improvements.append({"method": tgt, "baseline": base, "sharpe_improvement_in_sample_pct": 100 * (a["sharpe_in_sample"] / b["sharpe_in_sample"] - 1),
                                     "sharpe_improvement_out_of_sample_pct": (100 * (a["sharpe_out_of_sample"] / b["sharpe_out_of_sample"] - 1)
                                                                              if a["sharpe_out_of_sample"] is not None and b["sharpe_out_of_sample"] not in (None, 0) and b["sharpe_out_of_sample"] > 0 else None)})
    out = {"module": "portfolio_selection", "n_assets": n, "budget": k, "risk_aversion": risk_aversion, "risk_free": rf, "results": results,
           "improvements": improvements, "seconds": time.time() - t0,
           "qaoa": ({k_: qres[k_] for k_ in ("p", "approximation_ratio", "optimum_probability", "found_optimum", "expected_cost", "classical_optimum", "most_likely_bitstring", "best_bitstring")}
                    if qres else None),
           "notes": ["QAOA and bSB solve the SAME QUBO; weights are then re-optimised (long-only max Sharpe) on the chosen subset.",
                     "Out-of-sample Sharpe: weights fitted on the first half of the simulated history, scored on the second half."]}
    if exact is not None:
        out["matches_exact_optimum"] = {r["method"]: bool(set(r["selected"]) == set(byname["exact_qubo_enumeration"]["selected"]))
                                        for r in results if r["kind"] in ("quantum_simulated", "quantum_inspired", "classical_baseline") and r["selected"]}
    return out


def scale_test_quantum_inspired(n_assets=100, budget=20, seed=3, sb_steps=1500, replicas=128):
    """Beyond the QAOA simulator limit: bSB vs greedy vs top-K on a 100-asset universe."""
    market = generate_market(n_assets, seed=seed, n_sectors=6)
    mu, S, rf = market["mu"], market["sigma"], market["rf"]
    prob = A.portfolio(mu, S, 2.0, budget)
    R = simulate_returns(market, 504, seed=seed + 1)
    tr, te = R[:252], R[252:]
    rows = []
    for name, fn in (("top_k_standalone_sharpe", lambda: (top_k_sharpe(mu, S, rf, budget), 0)),
                     ("greedy_local_search", lambda: greedy_select(prob, restarts=10, seed=seed)),
                     ("simulated_bifurcation", lambda: simulated_bifurcation(prob, replicas, sb_steps, seed=seed))):
        t = time.time()
        x, _ = fn()
        r = _evaluate(name, x, market, tr, te, rf, "scale")
        r["seconds"] = time.time() - t
        r["qubo_energy"] = qubo_energy(prob, x)
        r["budget_met"] = int(x.sum()) == budget
        rows.append(r)
    return {"n_assets": n_assets, "budget": budget, "results": rows}


# =============================================================================================== credit risk / amplitude estimation
def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2.0)))


def _phi_inv(p):
    from scipy.special import ndtri
    return ndtri(p)


class CreditPortfolio:
    """Homogeneous-factor Vasicek portfolio: obligor i defaults if sqrt(rho) Z + sqrt(1 - rho) e_i < Phi^-1(PD_i)."""

    def __init__(self, pd, exposure, lgd=0.6, rho=0.2):
        self.pd = np.asarray(pd, float)
        self.ead = np.asarray(exposure, float)
        self.lgd = np.broadcast_to(np.asarray(lgd, float), self.pd.shape).copy()
        if not (self.pd.shape == self.ead.shape and np.all((self.pd > 0) & (self.pd < 1)) and np.all(self.ead > 0)):
            raise ValueError("pd must be in (0, 1), exposures positive, same length")
        if not 0 <= rho < 1:
            raise ValueError("rho must be in [0, 1)")
        self.rho = float(rho)
        self.loss_i = self.ead * self.lgd

    @staticmethod
    def sample(n=10, seed=5):
        rng = np.random.default_rng(seed)
        return CreditPortfolio(rng.uniform(0.01, 0.08, n), rng.uniform(0.5, 3.0, n), 0.6, 0.2)

    def loss_distribution(self, n_qubits=8, n_quad=48):
        """Exact distribution of the total loss on 2^m levels (unit = max loss / (2^m - 1)); returns (probs, unit)."""
        m = 2 ** n_qubits
        total = self.loss_i.sum()
        unit = total / (m - 1)
        li = np.maximum(np.rint(self.loss_i / unit).astype(int), 0)
        z, w = np.polynomial.hermite_e.hermegauss(n_quad)
        w = w / w.sum()
        thr = _phi_inv(self.pd)
        p = np.zeros(m)
        for zk, wk in zip(z, w):
            pc = _phi((thr - math.sqrt(self.rho) * zk) / math.sqrt(1 - self.rho))
            dist = np.zeros(m)
            dist[0] = 1.0
            for pi, l in zip(pc, li):
                new = dist * (1 - pi)
                if l == 0:
                    new = new + dist * pi
                else:
                    new[l:] += dist[: m - l] * pi
                    new[m - 1] += dist[m - l:].sum() * pi            # clip overflow into the top bin
                dist = new
            p += wk * dist
        return p / p.sum(), unit

    def monte_carlo(self, n=200000, seed=0):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(n)
        thr = _phi_inv(self.pd)
        e = rng.standard_normal((n, len(self.pd)))
        d = (math.sqrt(self.rho) * z[:, None] + math.sqrt(1 - self.rho) * e) < thr
        return d @ self.loss_i


def distribution_metrics(p, unit, alpha=0.99):
    levels = np.arange(len(p)) * unit
    el = float(p @ levels)
    cdf = np.cumsum(p)
    k_var = int(np.searchsorted(cdf, alpha))
    tail = p[k_var:]
    cvar = float((p[k_var:] @ levels[k_var:]) / max(tail.sum(), 1e-300))
    return {"expected_loss": el, "var": float(levels[k_var]), "var_level_index": k_var, "cvar": cvar, "alpha": alpha}


class AmplitudeEstimator:
    """Exact-statevector amplitude estimation of a = <objective> over a loss register (m qubits) + objective qubit."""

    def __init__(self, probs, objective):
        self.p = np.asarray(probs, float)
        self.f = np.clip(np.asarray(objective, float), 0, 1)
        self.m = int(round(math.log2(len(self.p))))
        if 2 ** self.m != len(self.p):
            raise ValueError("number of loss levels must be a power of two")
        dim = 2 * len(self.p)
        psi = np.zeros(dim)
        psi[0::2] = np.sqrt(self.p * (1 - self.f))                      # |j>|0>
        psi[1::2] = np.sqrt(self.p * self.f)                            # |j>|1>  (good)
        self.psi = psi.astype(complex)
        self.good = np.zeros(dim, bool)
        self.good[1::2] = True
        self.a_true = float(np.sum(self.p * self.f))
        self.theta = math.asin(math.sqrt(min(max(self.a_true, 0.0), 1.0)))
        self.n_qubits = self.m + 1

    def grover(self, v):
        v = v.copy()
        v[self.good] *= -1.0                                             # S_chi
        return 2.0 * self.psi * np.vdot(self.psi, v) - v                 # (2|psi><psi| - I)

    def prob_good(self, k):
        v = self.psi.copy()
        for _ in range(k):
            v = self.grover(v)
        return float(np.sum(np.abs(v[self.good]) ** 2))

    def verify_rotation(self, ks=(0, 1, 2, 3, 5, 8)):
        err = max(abs(self.prob_good(k) - math.sin((2 * k + 1) * self.theta) ** 2) for k in ks)
        return float(err)

    def mlae(self, schedule=(0, 1, 2, 4, 8, 16, 32), shots=100, rng=None):
        rng = rng or np.random.default_rng(0)
        ks = np.array(schedule)
        Pk = np.array([math.sin((2 * k + 1) * self.theta) ** 2 for k in ks])      # == prob_good(k), verified separately
        h = rng.binomial(shots, np.clip(Pk, 0, 1))
        grid = np.linspace(1e-6, math.pi / 2 - 1e-6, 20001)
        ll = np.zeros_like(grid)
        for k, hk in zip(ks, h):
            s2 = np.clip(np.sin((2 * k + 1) * grid) ** 2, 1e-300, 1 - 1e-16)
            ll += hk * np.log(s2) + (shots - hk) * np.log1p(-s2)
        th = grid[int(np.argmax(ll))]
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(lambda t: -sum(hk * math.log(max(math.sin((2 * k + 1) * t) ** 2, 1e-300)) +
                                           (shots - hk) * math.log(max(1 - math.sin((2 * k + 1) * t) ** 2, 1e-300)) for k, hk in zip(ks, h)),
                            bounds=(max(th - 2e-3, 1e-9), min(th + 2e-3, math.pi / 2 - 1e-9)), method="bounded", options={"xatol": 1e-12})
        th = float(r.x)
        fisher = 4.0 * shots * float(np.sum((2 * ks + 1) ** 2))
        sig_th = 1.0 / math.sqrt(fisher)
        a = math.sin(th) ** 2
        queries = int(shots * np.sum(2 * ks + 1))
        return {"estimate": a, "std_error": math.sin(2 * th) * sig_th, "oracle_queries": queries, "schedule": list(map(int, ks)), "shots_per_depth": shots}

    def compare_with_monte_carlo(self, schedule=(0, 1, 2, 4, 8, 16, 32), shots=100, trials=60, seed=1):
        rng = np.random.default_rng(seed)
        qs, cs, queries = [], [], None
        for _ in range(trials):
            r = self.mlae(schedule, shots, rng)
            queries = r["oracle_queries"]
            qs.append(r["estimate"])
            cs.append(rng.binomial(queries, self.a_true) / queries)        # classical MC with the SAME number of A-applications
        qs, cs = np.array(qs), np.array(cs)
        rq, rc = float(np.sqrt(np.mean((qs - self.a_true) ** 2))), float(np.sqrt(np.mean((cs - self.a_true) ** 2)))
        return {"trials": trials, "oracle_queries_per_estimate": queries, "a_true": self.a_true, "rmse_amplitude_estimation": rq,
                "rmse_classical_monte_carlo_equal_queries": rc, "rmse_ratio_classical_over_quantum": rc / rq if rq > 0 else float("inf"),
                "queries_for_classical_to_match": (self.a_true * (1 - self.a_true) / rq ** 2 if rq > 0 else float("inf"))}


def credit_risk_amplitude_estimation(portfolio=None, n_qubits=8, alpha=0.99, shots=100, schedule=(0, 1, 2, 4, 8, 16, 32), trials=60, seed=1):
    """Expected loss and tail probability by simulated QAE vs exact distribution and classical Monte Carlo."""
    t0 = time.time()
    cp = portfolio or CreditPortfolio.sample()
    p, unit = cp.loss_distribution(n_qubits)
    met = distribution_metrics(p, unit, alpha)
    m = len(p)
    L = np.arange(m) / (m - 1)
    mc_losses = cp.monte_carlo(300000, seed)
    out = {"module": "credit_default_amplitude_estimation", "n_obligors": len(cp.pd), "rho": cp.rho, "qubits": n_qubits + 1, "loss_unit": unit,
           "total_exposure_at_default": float(cp.loss_i.sum()), "exact_distribution_metrics": met,
           "monte_carlo_reference": {"samples": len(mc_losses), "expected_loss": float(mc_losses.mean()),
                                     "var": float(np.quantile(mc_losses, alpha)), "cvar": float(mc_losses[mc_losses >= np.quantile(mc_losses, alpha)].mean())}}
    # expected loss  (objective f_j = j / (m-1))
    ae_el = AmplitudeEstimator(p, L)
    est = ae_el.mlae(schedule, shots, np.random.default_rng(seed))
    el_hat = est["estimate"] * (m - 1) * unit
    out["expected_loss_qae"] = {"estimate": el_hat, "exact": met["expected_loss"], "abs_error": abs(el_hat - met["expected_loss"]),
                                "rel_error_pct": 100 * abs(el_hat - met["expected_loss"]) / met["expected_loss"],
                                "std_error": est["std_error"] * (m - 1) * unit, "oracle_queries": est["oracle_queries"],
                                "grover_rotation_check_max_error": ae_el.verify_rotation(), "comparison": ae_el.compare_with_monte_carlo(schedule, shots, trials, seed)}
    # tail probability P(L >= K) at the exact VaR level
    k = met["var_level_index"]
    f_tail = (np.arange(m) >= k).astype(float)
    ae_t = AmplitudeEstimator(p, f_tail)
    estt = ae_t.mlae(schedule, shots, np.random.default_rng(seed + 1))
    out["tail_probability_qae"] = {"threshold_level": k, "threshold_loss": k * unit, "estimate": estt["estimate"], "exact": ae_t.a_true,
                                   "abs_error": abs(estt["estimate"] - ae_t.a_true), "oracle_queries": estt["oracle_queries"],
                                   "grover_rotation_check_max_error": ae_t.verify_rotation(), "comparison": ae_t.compare_with_monte_carlo(schedule, shots, trials, seed + 1)}
    # VaR by bisection on the QAE tail-probability estimate (each step is one MLAE run)
    lo, hi, steps = 0, m - 1, 0
    rng = np.random.default_rng(seed + 2)
    while lo < hi and steps < 12:
        mid = (lo + hi) // 2
        pt = AmplitudeEstimator(p, (np.arange(m) >= mid + 1).astype(float)).mlae(schedule, shots, rng)["estimate"]   # P(L > mid)
        steps += 1
        if pt > 1 - alpha:
            lo = mid + 1
        else:
            hi = mid
    out["var_via_qae_bisection"] = {"alpha": alpha, "var_level_estimate": lo, "var_loss_estimate": lo * unit, "exact_var_level": met["var_level_index"],
                                    "exact_var": met["var"], "bisection_steps": steps, "level_error": lo - met["var_level_index"]}
    out["seconds"] = time.time() - t0
    out["notes"] = ["Grover rotation sin^2((2k+1) theta) is verified against the explicit statevector operator (max error above).",
                    "Query advantage is in applications of the state-preparation oracle A; wall-clock advantage requires fault-tolerant hardware.",
                    "The loss register discretises losses to 2^m levels; the exact distribution metrics use the same discretisation."]
    return out


# =============================================================================================== markdown
def portfolio_markdown(sel, scale, credit):
    L = ["# Portfolio Optimisation & Credit-Risk Amplitude Estimation -- proof report", "", f"> {DISCLAIMER}", ""]
    L += [f"## 1. Cardinality-constrained selection ({sel['n_assets']} assets, pick {sel['budget']})", "",
          md_table(sel["results"], ["method", "kind", "n_selected", "sharpe_in_sample", "sharpe_out_of_sample", "expected_return", "volatility", "seconds"],
                   ["Method", "Kind", "# assets", "Sharpe (in-sample)", "Sharpe (out-of-sample)", "Exp. return", "Vol", "Time (s)"]), "",
          "### Sharpe-ratio improvement of quantum / quantum-inspired selection over classical baselines", "",
          md_table(sel["improvements"], ["method", "baseline", "sharpe_improvement_in_sample_pct", "sharpe_improvement_out_of_sample_pct"],
                   ["Method", "Baseline", "In-sample (%)", "Out-of-sample (%)"]), ""]
    if sel.get("qaoa"):
        q = sel["qaoa"]
        L += [f"QAOA (p={q['p']}): approximation ratio {fmt(q['approximation_ratio'])}, probability of the exact optimum {fmt(q['optimum_probability'])}, found exact optimum: {fmt(q['found_optimum'])}.", ""]
    if "matches_exact_optimum" in sel:
        L += ["Agreement with exact QUBO optimum: " + ", ".join(f"{k}={v}" for k, v in sel["matches_exact_optimum"].items()), ""]
    L += ["Reading the table honestly: on universes this small the exact classical optimum is available instantly, so the quantum methods can at best tie it. "
          "The value of the pipeline is the validated workflow (encoding, constraint handling, weight optimisation, out-of-sample scoring) that transfers to larger universes and real hardware.", ""]
    if scale:
        L += [f"### Quantum-inspired scale test ({scale['n_assets']} assets, pick {scale['budget']}; beyond the QAOA simulator limit)", "",
              md_table(scale["results"], ["method", "n_selected", "budget_met", "qubo_energy", "sharpe_in_sample", "sharpe_out_of_sample", "seconds"],
                       ["Method", "# assets", "Budget met", "QUBO energy", "Sharpe (in)", "Sharpe (out)", "Time (s)"]), ""]
    c = credit
    L += ["## 2. Credit-default risk by quantum amplitude estimation", "",
          f"{c['n_obligors']} obligors, one-factor Gaussian copula (rho={c['rho']}), {c['qubits']} qubits ({c['qubits'] - 1}-qubit loss register + objective qubit).", "",
          f"| Quantity | QAE estimate | Exact | Error | Oracle queries |", "|---|---|---|---|---|",
          f"| Expected loss | {fmt(c['expected_loss_qae']['estimate'])} | {fmt(c['expected_loss_qae']['exact'])} | {fmt(c['expected_loss_qae']['rel_error_pct'])} % | {fmt(c['expected_loss_qae']['oracle_queries'])} |",
          f"| P(L >= VaR level) | {fmt(c['tail_probability_qae']['estimate'])} | {fmt(c['tail_probability_qae']['exact'])} | {fmt(c['tail_probability_qae']['abs_error'])} | {fmt(c['tail_probability_qae']['oracle_queries'])} |",
          f"| VaR (bisection) | {fmt(c['var_via_qae_bisection']['var_loss_estimate'])} | {fmt(c['var_via_qae_bisection']['exact_var'])} | {c['var_via_qae_bisection']['level_error']} levels | {c['var_via_qae_bisection']['bisection_steps']} MLAE runs |", "",
          f"Classical Monte Carlo reference ({fmt(c['monte_carlo_reference']['samples'])} samples): EL {fmt(c['monte_carlo_reference']['expected_loss'])}, VaR {fmt(c['monte_carlo_reference']['var'])}, CVaR {fmt(c['monte_carlo_reference']['cvar'])}.", ""]
    for key, label in (("expected_loss_qae", "Expected loss"), ("tail_probability_qae", "Tail probability")):
        cm = c[key]["comparison"]
        L += [f"**{label} -- equal-budget comparison** ({cm['trials']} repeated estimates, {fmt(cm['oracle_queries_per_estimate'])} oracle queries each): RMSE amplitude estimation "
              f"{fmt(cm['rmse_amplitude_estimation'])} vs classical Monte Carlo {fmt(cm['rmse_classical_monte_carlo_equal_queries'])} "
              f"=> **{fmt(cm['rmse_ratio_classical_over_quantum'])}x lower error**; classical MC would need ~{fmt(cm['queries_for_classical_to_match'])} samples to match.", ""]
    L += ["Notes:", ""] + [f"* {n}" for n in c["notes"]] + [""]
    return "\n".join(L)
