"""
qaoa.py
--------
Quantum Approximate Optimization Algorithm (QAOA) with problem encoders for logistics,
finance and power systems, run on the engine's statevector kernels.

    from algorithms.qaoa import QUBO, maxcut, tsp, portfolio, unit_commitment, QAOA
    prob = tsp(dist)                       # -> QUBO (one-hot encoded route problem)
    res = QAOA(prob, p=3).run()            # res['best_bitstring'], res['approximation_ratio'], ...
    prob.decode(res['best_bitstring'])     # route / selected assets / committed units

Everything is a QUBO  min  x^T Q x + offset,  x in {0,1}^n  (qubit 0 = first variable).
The cost operator is diagonal, so a QAOA layer is one elementwise phase multiply plus RX
mixers (engine kernels). Gradients are exact (adjoint method), initial angles use the
INTERP warm start from p-1 to p, so deeper circuits start near a good basin.

Honest scope: this is a noiseless simulator, so n <= ~22 variables; "quantum advantage" is not
claimed -- the module reports the classical optimum (brute force), the random-guess average
and a greedy local-search baseline next to the QAOA result so the comparison is visible.
Unit commitment is a simplified single-period model, not a grid-operations tool.
"""
import itertools
import time
import numpy as np

from core_engine import kernels
from core_engine.custom_gates import gate_RX

MAX_VARS = 24


class QUBO:
    MAX_STORED = 2048                       # Q is n x n float64: 2048 -> 32 MB

    def __init__(self, n, name="qubo"):
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or not 1 <= n <= self.MAX_STORED:
            raise ValueError(f"a QUBO needs 1 <= n <= {self.MAX_STORED} variables, got {n!r}")
        self.n, self.name = int(n), name
        self.Q = np.zeros((n, n))
        self.offset = 0.0
        self.meta = {}
        self._decoder = None

    # -- building -------------------------------------------------------
    def add_linear(self, i, w):
        self.Q[i, i] += w

    def add_quadratic(self, i, j, w):
        if i == j:
            self.Q[i, i] += w
        else:
            a, b = min(i, j), max(i, j)
            self.Q[a, b] += w

    def add_equality_penalty(self, idx, target, weight):
        """weight * (sum_{i in idx} x_i - target)^2."""
        idx = list(idx)
        for i in idx:
            self.Q[i, i] += weight * (1 - 2 * target)
        for a, b in itertools.combinations(idx, 2):
            self.add_quadratic(a, b, 2 * weight)
        self.offset += weight * target ** 2

    # -- evaluation -------------------------------------------------------
    def cost_vector(self):
        """f(x) for all 2^n bitstrings; index bit (n-1-q) is variable q."""
        if self.n > MAX_VARS:
            raise MemoryError(f"{self.n} variables is beyond the {MAX_VARS}-variable simulator limit")
        dim = 1 << self.n
        idx = np.arange(dim, dtype=np.int64)
        bits = [((idx >> (self.n - 1 - q)) & 1).astype(np.float64) for q in range(self.n)]
        c = np.full(dim, self.offset)
        for i in range(self.n):
            if self.Q[i, i]:
                c += self.Q[i, i] * bits[i]
            for j in range(i + 1, self.n):
                if self.Q[i, j]:
                    c += self.Q[i, j] * bits[i] * bits[j]
        return c

    def cost(self, bitstring):
        x = np.array([int(b) for b in bitstring], dtype=float)
        U = np.triu(self.Q)
        return float(x @ U @ x + self.offset)

    def decode(self, bitstring):
        return self._decoder(bitstring) if self._decoder else {"bitstring": bitstring}

    def to_ising(self):
        """x = (1 - Z)/2  ->  (h, J, const) with  f = const + sum h_i Z_i + sum J_ij Z_i Z_j."""
        n, h, J, const = self.n, np.zeros(self.n), {}, self.offset
        for i in range(n):
            q = self.Q[i, i]
            const += q / 2; h[i] -= q / 2
            for j in range(i + 1, n):
                w = self.Q[i, j]
                if w:
                    const += w / 4; h[i] -= w / 4; h[j] -= w / 4; J[(i, j)] = J.get((i, j), 0) + w / 4
        return h, J, const


# ---------------------------------------------------------------------------
# Problem encoders
# ---------------------------------------------------------------------------
def maxcut(edges, n=None):
    """edges: list of (i, j) or (i, j, weight). Minimises -cut, so cost = -(cut weight)."""
    edges = [(e[0], e[1], e[2] if len(e) > 2 else 1.0) for e in edges]
    if not edges:
        raise ValueError("maxcut needs at least one edge")
    n = n or 1 + max(max(a, b) for a, b, _ in edges)
    for a, b, w in edges:
        if not (float(a).is_integer() and float(b).is_integer() and 0 <= a < n and 0 <= b < n):
            raise ValueError(f"edge ({a}, {b}) has a vertex outside [0, {n - 1}]")
        if a == b:
            raise ValueError(f"self-loop at vertex {a}")
        if not np.isfinite(w):
            raise ValueError("edge weights must be finite")
    edges = [(int(a), int(b), w) for a, b, w in edges]
    q = QUBO(n, "maxcut")
    for i, j, w in edges:
        q.add_linear(i, -w); q.add_linear(j, -w); q.add_quadratic(i, j, 2 * w)
    q._decoder = lambda s: {"partition_A": [i for i, b in enumerate(s) if b == "0"],
                            "partition_B": [i for i, b in enumerate(s) if b == "1"],
                            "cut_weight": -q.cost(s)}
    return q


def tsp(dist, penalty=None):
    """Travelling salesman / single-vehicle routing. City 0 is the depot; the other m-1 cities
    take positions 1..m-1 (one-hot, (m-1)^2 variables). dist: (m, m) matrix."""
    D = np.asarray(dist, float)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or not np.isfinite(D).all() or (D < 0).any():
        raise ValueError("distances must be a square, finite, non-negative matrix")
    m = len(D)
    c = m - 1
    if c < 2:
        raise ValueError("need at least 3 cities")
    A = penalty or max(2.0 * D.max(), 1.0)       # an all-zero matrix used to give penalty 0, i.e. no constraints
    q = QUBO(c * c, "tsp")
    v = lambda city, t: (city - 1) * c + (t - 1)            # city in 1..c, position in 1..c
    for city in range(1, m):
        q.add_linear(v(city, 1), D[0, city])
        q.add_linear(v(city, c), D[city, 0])
    for t in range(1, c):
        for a in range(1, m):
            for b in range(1, m):
                if a != b:
                    q.add_quadratic(v(a, t), v(b, t + 1), D[a, b])
    for city in range(1, m):
        q.add_equality_penalty([v(city, t) for t in range(1, c + 1)], 1, A)
    for t in range(1, c + 1):
        q.add_equality_penalty([v(city, t) for city in range(1, m)], 1, A)
    q.meta = {"dist": D.tolist(), "penalty": A}

    def decode(s):
        x = np.array([int(b) for b in s]).reshape(c, c)       # [city-1, t-1]
        valid = bool((x.sum(0) == 1).all() and (x.sum(1) == 1).all())
        route = [0] + [int(np.argmax(x[:, t])) + 1 for t in range(c)] + [0] if valid else None
        length = float(sum(D[a, b] for a, b in zip(route[:-1], route[1:]))) if valid else None
        return {"valid_route": valid, "route": route, "length": length}
    q._decoder = decode
    return q


def portfolio(mu, sigma, risk_aversion=0.5, budget=None, penalty=None):
    """Select `budget` assets minimising  q * x^T Sigma x - mu^T x  (equal-weight binary Markowitz)."""
    mu, S = np.asarray(mu, float), np.asarray(sigma, float)
    n = len(mu)
    if mu.ndim != 1 or S.shape != (n, n) or not (np.isfinite(mu).all() and np.isfinite(S).all()):
        raise ValueError("mu must be a vector and sigma an n x n matrix, all finite")
    budget = budget if budget is not None else n // 2
    A = penalty or 2.0 * (np.abs(mu).max() + risk_aversion * np.abs(S).max() * n)
    q = QUBO(n, "portfolio")
    for i in range(n):
        q.add_linear(i, risk_aversion * S[i, i] - mu[i])
        for j in range(i + 1, n):
            q.add_quadratic(i, j, 2 * risk_aversion * S[i, j])
    q.add_equality_penalty(range(n), budget, A)

    def decode(s):
        x = np.array([int(b) for b in s], float)
        sel = [i for i, b in enumerate(s) if b == "1"]
        return {"selected_assets": sel, "n_selected": len(sel), "budget_met": len(sel) == budget,
                "expected_return": float(mu @ x) / max(1, len(sel)), "risk": float(x @ S @ x) / max(1, len(sel)) ** 2}
    q._decoder = decode
    return q


def unit_commitment(costs, capacities, demand, penalty=None):
    """Single-period generator commitment: pick units to meet `demand` at minimum fixed cost
    (soft equality on capacity, so the optimum covers demand as tightly as possible)."""
    c, cap = np.asarray(costs, float), np.asarray(capacities, float)
    n = len(c)
    if c.ndim != 1 or cap.shape != c.shape or not (np.isfinite(c).all() and np.isfinite(cap).all()):
        raise ValueError("costs and capacities must be finite vectors of equal length")
    if (cap <= 0).any() or not demand > 0:
        raise ValueError("capacities and demand must be positive")
    A = penalty or (c.max() / max(cap.min(), 1e-9) ** 2) * 4 + 1.0
    q = QUBO(n, "unit_commitment")
    for i in range(n):
        q.add_linear(i, c[i] + A * (cap[i] ** 2 - 2 * demand * cap[i]))
        for j in range(i + 1, n):
            q.add_quadratic(i, j, 2 * A * cap[i] * cap[j])
    q.offset += A * demand ** 2

    def decode(s):
        on = [i for i, b in enumerate(s) if b == "1"]
        cp = float(sum(cap[i] for i in on))
        return {"units_on": on, "capacity": cp, "demand": float(demand), "demand_met": cp >= demand - 1e-9,
                "fixed_cost": float(sum(c[i] for i in on))}
    q._decoder = decode
    return q


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
def _apply_mixer(psi, beta, n, rx_cache):
    g = rx_cache.setdefault(round(beta, 12), gate_RX(2 * beta))
    psi = np.array(psi, dtype=complex, copy=True)     # kernels work in place: never alias a stored stage
    for q in range(n):
        psi = kernels.apply_1q(psi, g, q, n)
    return psi


def _bsum_x(psi, n):
    """(sum_q X_q) psi."""
    out = np.zeros_like(psi)
    for q in range(n):
        out += psi.reshape([2] * n).take([1, 0], axis=q).reshape(-1) if False else \
            np.flip(psi.reshape((1 << q, 2, 1 << (n - 1 - q))), axis=1).reshape(-1)
    return out


class QAOA:
    def __init__(self, problem, p=2):
        self.prob, self.p, self.n = problem, p, problem.n
        self.cost = problem.cost_vector()
        self._rx = {}

    # state after all layers
    def state(self, params):
        gam, bet = params[:self.p], params[self.p:]
        psi = np.full(1 << self.n, 1 / np.sqrt(1 << self.n), dtype=complex)
        for g, b in zip(gam, bet):
            psi = psi * np.exp(-1j * g * self.cost)
            psi = _apply_mixer(psi, b, self.n, self._rx)
        return psi

    def energy(self, params):
        psi = self.state(params)
        return float(np.dot(np.abs(psi) ** 2, self.cost))

    def energy_grad(self, params):
        p, n = self.p, self.n
        gam, bet = params[:p], params[p:]
        stages = [np.full(1 << n, 1 / np.sqrt(1 << n), dtype=complex)]
        for g, b in zip(gam, bet):
            s = stages[-1] * np.exp(-1j * g * self.cost)
            stages.append(s)
            stages.append(_apply_mixer(s, b, n, self._rx))
        psi = stages[-1]
        E = float(np.dot(np.abs(psi) ** 2, self.cost))
        lam = self.cost * psi                                   # C |psi>
        grad = np.zeros(2 * p)
        for k in range(p - 1, -1, -1):
            mixed, cost_applied = stages[2 * k + 2], stages[2 * k + 1]
            # mixer exp(-i beta B), B = sum X: d/dbeta -> -i B
            grad[p + k] = 2 * np.real(np.vdot(lam, -1j * _bsum_x(mixed, n)))
            lam = _apply_mixer(lam, -bet[k], n, self._rx)
            # cost layer exp(-i gamma C): d/dgamma -> -i C
            grad[k] = 2 * np.real(np.vdot(lam, -1j * self.cost * cost_applied))
            lam = lam * np.exp(1j * gam[k] * self.cost)
        return E, grad

    def run(self, restarts=4, maxiter=150, seed=0, shots=0, init=None):
        from chemistry.vqe import minimize
        t0 = time.time()
        rng = np.random.default_rng(seed)
        cmin, cmax = float(self.cost.min()), float(self.cost.max())
        best = None
        if init is not None:
            starts = [np.asarray(init, float)]
        else:
            starts = None
        # layer-by-layer INTERP warm start
        prev = None
        for layer in range(1, self.p + 1):
            sub = QAOA.__new__(QAOA)
            sub.__dict__.update(self.__dict__)
            sub.p = layer
            cands = []
            if starts is not None and layer == self.p:
                cands = starts
            elif prev is None:
                for _ in range(restarts):
                    cands.append(np.array([rng.uniform(0, 1.0 / max(1e-9, np.abs(self.cost).max() * 0.2 + 1e-9) * 0.5)
                                           for _ in range(1)] + [rng.uniform(0, np.pi / 2)]))
            else:
                gp, bp = prev[:layer - 1], prev[layer - 1:]
                def interp(a):
                    ext = np.concatenate([[a[0]], a, [a[-1]]]) if len(a) > 0 else a
                    return np.array([((i) / layer) * (a[i - 1] if i > 0 else a[0]) + ((layer - i) / layer) * (a[i] if i < len(a) else a[-1]) for i in range(layer)]) if len(a) > 1 else np.repeat(a, layer)
                g2 = interp(gp) if len(gp) > 1 else np.array([gp[0]] * layer)
                b2 = interp(bp) if len(bp) > 1 else np.array([bp[0]] * layer)
                cands = [np.concatenate([g2, b2])]
                cands += [cands[0] + rng.normal(scale=0.05, size=2 * layer) for _ in range(2)]
            lbest = None
            for x0 in cands:
                x, f, _, _ = minimize(sub.energy_grad, x0, maxiter=maxiter, gtol=1e-7)
                if lbest is None or f < lbest[1]:
                    lbest = (x, f)
            prev = lbest[0]
            best = lbest
        x, f = best
        psi = self.state(x)
        probs = np.abs(psi) ** 2
        top = int(np.argmax(probs))
        # best sampled bitstring (lowest cost among the 2000 most probable or shots)
        order = np.argsort(-probs)[:2000] if shots == 0 else rng.choice(len(probs), size=shots, p=probs / probs.sum())
        bidx = int(order[np.argmin(self.cost[order])])
        bits = lambda i: format(i, f"0{self.n}b")
        opt_idx = np.flatnonzero(self.cost <= cmin + 1e-9)
        res = {
            "problem": self.prob.name, "n_qubits": self.n, "p": self.p, "params": [float(v) for v in x],
            "expected_cost": float(f), "classical_optimum": cmin, "classical_worst": cmax,
            "random_guess_expected_cost": float(self.cost.mean()),
            "approximation_ratio": float((cmax - f) / (cmax - cmin)) if cmax > cmin else 1.0,
            "improvement_over_random": float((self.cost.mean() - f) / (self.cost.mean() - cmin)) if self.cost.mean() > cmin else 1.0,
            "optimum_probability": float(probs[opt_idx].sum()),
            "most_likely_bitstring": bits(top), "best_bitstring": bits(bidx), "best_cost": float(self.cost[bidx]),
            "found_optimum": bool(self.cost[bidx] <= cmin + 1e-9), "decoded": self.prob.decode(bits(bidx)),
            "seconds": time.time() - t0,
        }
        res["greedy_baseline_cost"] = greedy_local_search(self.prob, seed=seed)
        return res


def greedy_local_search(problem, restarts=20, seed=0):
    """Classical 1-flip descent with random restarts: the baseline QAOA must be compared against."""
    rng = np.random.default_rng(seed)
    cost = lambda x: float(x @ np.triu(problem.Q) @ x + problem.offset)
    best = np.inf
    for _ in range(restarts):
        x = rng.integers(0, 2, problem.n).astype(float)
        f = cost(x)
        improved = True
        while improved:
            improved = False
            for i in range(problem.n):
                x[i] = 1 - x[i]
                g = cost(x)
                if g < f - 1e-12:
                    f, improved = g, True
                else:
                    x[i] = 1 - x[i]
        best = min(best, f)
    return float(best)
