"""
surface_code.py -- rotated surface code, syndrome-extraction circuits, decoders (all from scratch).

Geometry (distance d odd, d*d data qubits, d*d-1 stabilizers)
    data qubit (r, c)  -> index r*d + c
    face (i, j), 0 <= i, j <= d, touches data (i-1,j-1) (i-1,j) (i,j-1) (i,j) that exist
    type X if (i+j) even else Z; every bulk face is a stabilizer; the weight-2 boundary faces kept are
    X-type on the top/bottom edges and Z-type on the left/right edges.
    Logical Z = Z on row 0, logical X = X on column 0 (verified to commute with all stabilizers,
    anticommute with each other, and to have minimum weight d -- see tests/test_surface_code.py).

Circuit-level memory experiment (Z basis): data in |0..0>, `rounds` rounds of syndrome extraction with the
standard 4-step CNOT schedule (X faces: TL,TR,BL,BR ; Z faces: TL,BL,TR,BR), final transversal data readout.
Noise (all Pauli, simulated exactly by the Clifford tableau in native_cpp/qcore_stabilizer.hpp):
    depolarizing after every gate and data idle step, reset error, measurement flip.

Decoders
    * MWPM  : minimum-weight perfect matching on the space-time defect graph, implemented from scratch.
              v3.3: edge weights are NON-UNIFORM, w = ln((1-p)/p), where p is the probability of the fault mechanism that
              the edge represents.  The mechanisms are extracted automatically from the noisy circuit by propagating every
              single Pauli fault through the Clifford circuit (`fault_mechanisms`) -- this includes the diagonal space-time
              edges created by HOOK errors (an ancilla error halfway through the CNOT schedule spreading to two data qubits)
              and measurement/reset errors.  Mechanisms that flip 3-4 detectors are decomposed into existing edges;
              anything undecomposable is counted in graph.stats, never dropped silently.  weighting="uniform" gives the old
              unit-weight decoder.
              Exact via memoised bitmask DP on each connected cluster of defects (an edge between two defects is
              kept only if pairing them can beat sending both to the boundary, which splits the problem into
              independent clusters).  A cluster larger than `max_exact` defects falls back to greedy + 2-opt and
              is counted in stats["inexact_clusters"] -- the result is never silently approximate.
    * Lookup: minimum-weight table for the final syndrome (valid when measurements are noiseless / code capacity).
"""
import heapq
import itertools
import math
from collections import deque

import numpy as np

from core_engine.stabilizer import StabilizerCircuit

MAX_GRAPH_NODES = 6000
_CORNER_ORDER = {"X": ("TL", "TR", "BL", "BR"), "Z": ("TL", "BL", "TR", "BR")}


class SurfaceCode:
    def __init__(self, d):
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 3 or d % 2 == 0 or d > 31:
            raise ValueError("distance must be an odd integer between 3 and 31")
        d = int(d)
        self.d = d
        self.n_data = d * d
        self.stabs = []                                   # dicts: type, face, corners{TL,TR,BL,BR -> data idx or None}
        for i in range(d + 1):
            for j in range(d + 1):
                typ = "X" if (i + j) % 2 == 0 else "Z"
                corners = {"TL": self._q(i - 1, j - 1), "TR": self._q(i - 1, j),
                           "BL": self._q(i, j - 1), "BR": self._q(i, j)}
                w = sum(v is not None for v in corners.values())
                bulk = 1 <= i <= d - 1 and 1 <= j <= d - 1
                top_bottom = i in (0, d) and 1 <= j <= d - 1 and typ == "X"
                left_right = j in (0, d) and 1 <= i <= d - 1 and typ == "Z"
                if w == 4 and bulk or (w == 2 and (top_bottom or left_right)):
                    self.stabs.append({"type": typ, "face": (i, j), "corners": corners,
                                       "data": [v for v in corners.values() if v is not None]})
        assert len(self.stabs) == d * d - 1
        self.n_stab = len(self.stabs)
        self.z_idx = [k for k, s in enumerate(self.stabs) if s["type"] == "Z"]
        self.x_idx = [k for k, s in enumerate(self.stabs) if s["type"] == "X"]
        self.logical_z = [self._q(0, c) for c in range(d)]
        self.logical_x = [self._q(r, 0) for r in range(d)]
        self.Hz = np.zeros((len(self.z_idx), self.n_data), dtype=np.uint8)   # Z-stabilizer parity-check matrix
        for a, k in enumerate(self.z_idx):
            self.Hz[a, self.stabs[k]["data"]] = 1
        self.Hx = np.zeros((len(self.x_idx), self.n_data), dtype=np.uint8)
        for a, k in enumerate(self.x_idx):
            self.Hx[a, self.stabs[k]["data"]] = 1
        self.obs_mask = np.zeros(self.n_data, dtype=np.uint8)
        self.obs_mask[self.logical_z] = 1
        self._graph_cache = {}

    def _q(self, r, c):
        return r * self.d + c if 0 <= r < self.d and 0 <= c < self.d else None

    # --------------------------------------------------------------------------------------------------------
    def check_algebra(self):
        """Raises AssertionError unless stabilizers commute and logicals behave."""
        assert not ((self.Hx.astype(int) @ self.Hz.T.astype(int)) % 2).any(), "X and Z stabilizers anticommute"
        lz = np.zeros(self.n_data, dtype=int); lz[self.logical_z] = 1
        lx = np.zeros(self.n_data, dtype=int); lx[self.logical_x] = 1
        assert not ((self.Hx @ lz) % 2).any(), "logical Z anticommutes with an X stabilizer"
        assert not ((self.Hz @ lx) % 2).any(), "logical X anticommutes with a Z stabilizer"
        assert int(lz @ lx) % 2 == 1, "logical X and Z must anticommute"
        return True

    def schedule(self):
        """4 CNOT steps; each step = list of (ancilla_stab_index, data_index). Asserts no qubit is reused in a step."""
        steps = []
        for t in range(4):
            step = []
            used = set()
            for k, s in enumerate(self.stabs):
                corner = _CORNER_ORDER[s["type"]][t]
                q = s["corners"][corner]
                if q is None:
                    continue
                assert q not in used, "schedule collision"
                used.add(q)
                step.append((k, q))
            steps.append(step)
        return steps

    # --------------------------------------------------------------------------------------------------------
    def memory_circuit(self, rounds, p=0.0, p_meas=None, p_reset=None, p_idle=None):
        """StabilizerCircuit of a Z-basis memory experiment.
        Measurement record layout: rounds * n_stab ancilla bits (stab order), then n_data final data bits."""
        p_meas = p if p_meas is None else p_meas
        p_reset = p if p_reset is None else p_reset
        p_idle = p if p_idle is None else p_idle
        nd, ns = self.n_data, self.n_stab
        circ = StabilizerCircuit(nd + ns)
        anc = lambda k: nd + k
        steps = self.schedule()
        for _ in range(rounds):
            if p_idle:
                for q in range(nd):
                    circ.depolarize1(q, p_idle)
            for k in self.x_idx:
                circ.h(anc(k))
                if p:
                    circ.depolarize1(anc(k), p)
            for step in steps:
                for k, q in step:
                    if self.stabs[k]["type"] == "X":
                        circ.cx(anc(k), q)
                    else:
                        circ.cx(q, anc(k))
                    if p:
                        circ.depolarize2(anc(k), q, p)
            for k in self.x_idx:
                circ.h(anc(k))
                if p:
                    circ.depolarize1(anc(k), p)
            for k in range(ns):
                circ.measure_reset(anc(k), flip=p_meas)
                if p_reset:
                    circ.x_error(anc(k), p_reset)
            circ.tick()
        for q in range(nd):
            circ.measure(q, flip=p_meas)
        return circ

    # --------------------------------------------------------------------------------------------------------
    def detectors(self, records, rounds):
        """records (shots, rounds*n_stab + n_data) -> (det[shots, rounds+1, n_z], observable[shots]).
        det[:, t] = change of each Z-stabilizer value between round t-1 and t; layer `rounds` is built from the
        final data readout. All-zero in a noiseless run."""
        ns, nz = self.n_stab, len(self.z_idx)
        recs = np.asarray(records, dtype=np.uint8)
        anc = recs[:, :rounds * ns].reshape(len(recs), rounds, ns)[:, :, self.z_idx]
        data = recs[:, rounds * ns:]
        final = (data.astype(np.int64) @ self.Hz.T.astype(np.int64) % 2).astype(np.uint8)
        layers = np.concatenate([anc, final[:, None, :]], axis=1)
        det = layers.copy()
        det[:, 1:] ^= layers[:, :-1]
        obs = (data.astype(np.int64) @ self.obs_mask.astype(np.int64) % 2).astype(np.uint8)
        return det, obs

    # --------------------------------------------------------------------------------------------------------
    def matching_graph(self, rounds, noise=None, qubit_probs=None):
        """Space-time graph for decoding X errors (Z-stabilizer defects). Cached.
        noise=None            -> unit weights (original decoder)
        noise=dict(p=, ...)   -> circuit-level weights from `fault_mechanisms` (hook-error aware, non-uniform)
        qubit_probs=[p_q]     -> single-round code-capacity graph with per-qubit error probabilities (rounds must be 0)"""
        key = (rounds, tuple(sorted(noise.items())) if noise else None,
               tuple(np.round(qubit_probs, 12)) if qubit_probs is not None else None)
        if key in self._graph_cache:
            return self._graph_cache[key]
        nz = len(self.z_idx)
        if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 0:
            raise ValueError("rounds must be a non-negative integer")
        if nz * (rounds + 1) > MAX_GRAPH_NODES:     # the decoder stores dense all-pairs tables: nodes^2 memory
            raise ValueError(f"matching graph would have {nz * (rounds + 1)} nodes (limit {MAX_GRAPH_NODES}); use fewer rounds")
        layers = rounds + 1
        node = lambda a, t: t * nz + a
        if noise:
            g = self._weighted_circuit_graph(rounds, noise)
            self._graph_cache[key] = g
            return g
        edges = []                       # (u, v, obs_flag, qubit, weight);  v == -1 -> boundary
        for t in range(layers):
            for q in range(self.n_data):
                zs = [a for a in range(nz) if self.Hz[a, q]]
                flag = int(self.obs_mask[q])
                w = 1.0
                if qubit_probs is not None:
                    pq = min(max(float(qubit_probs[q]), 1e-12), 0.5 - 1e-12)
                    w = math.log((1 - pq) / pq)
                if len(zs) == 2:
                    edges.append((node(zs[0], t), node(zs[1], t), flag, q, w))
                elif len(zs) == 1:
                    edges.append((node(zs[0], t), -1, flag, q, w))
        for t in range(layers - 1):
            for a in range(nz):
                edges.append((node(a, t), node(a, t + 1), 0, -1, 1.0))
        g = _Graph(nz * layers, edges)
        self._graph_cache[key] = g
        return g

    # ---------------- fault enumeration (detector error model) ----------------------------------------------
    def fault_mechanisms(self, rounds, p, p_meas=None, p_reset=None, p_idle=None):
        """Every single fault of the noisy memory circuit -> (detector set, observable flip, probability).
        Faults are propagated exactly through the Clifford circuit as Pauli frames (no sampling).  Returns
        (mechanisms: {(detector tuple, obs): probability}, info)."""
        from core_engine.stabilizer import OP
        circ = self.memory_circuit(rounds, p=p, p_meas=p_meas, p_reset=p_reset, p_idle=p_idle)
        ops, probs = circ.arrays()
        ops, probs = ops.tolist(), probs.tolist()
        rec_of, k = [], 0
        for op, _a, _b in ops:
            rec_of.append(k)
            if op in (OP["MEASURE"], OP["MEASURE_RESET"]):
                k += 1
        n_rec = k

        def propagate(X, Z, start):
            flips = set()
            for j in range(start, len(ops)):
                if not X and not Z:
                    break
                op, a, b = ops[j]
                if op == OP["H"]:
                    ia, iz = a in X, a in Z
                    X.discard(a); Z.discard(a)
                    if iz: X.add(a)
                    if ia: Z.add(a)
                elif op in (OP["S"], OP["SDG"]):
                    if a in X: Z ^= {a}
                elif op == OP["CX"]:
                    if a in X: X ^= {b}
                    if b in Z: Z ^= {a}
                elif op == OP["CZ"]:
                    if b in X: Z ^= {a}
                    if a in X: Z ^= {b}
                elif op == OP["SWAP"]:
                    xa, xb, za, zb = a in X, b in X, a in Z, b in Z
                    X.discard(a); X.discard(b); Z.discard(a); Z.discard(b)
                    if xa: X.add(b)
                    if xb: X.add(a)
                    if za: Z.add(b)
                    if zb: Z.add(a)
                elif op == OP["RESET"]:
                    X.discard(a); Z.discard(a)
                elif op == OP["MEASURE"]:
                    if a in X: flips ^= {rec_of[j]}
                elif op == OP["MEASURE_RESET"]:
                    if a in X: flips ^= {rec_of[j]}
                    X.discard(a); Z.discard(a)
            return flips

        faults = []                                   # (probability, set of flipped record indices)
        pauli = {1: (1, 0), 2: (1, 1), 3: (0, 1)}

        def frame(pairs):
            X, Z = set(), set()
            for q, pc in pairs:
                if pc:
                    x, z = pauli[pc]
                    if x: X ^= {q}
                    if z: Z ^= {q}
            return X, Z
        for i, (op, a, b) in enumerate(ops):
            pr = probs[i][0]
            if pr <= 0:
                continue
            if op == OP["DEPOL1"]:
                for pc in (1, 2, 3):
                    X, Z = frame([(a, pc)]); faults.append((pr / 3, propagate(X, Z, i + 1)))
            elif op == OP["DEPOL2"]:
                for e in range(1, 16):
                    X, Z = frame([(a, e // 4), (b, e % 4)]); faults.append((pr / 15, propagate(X, Z, i + 1)))
            elif op == OP["X_ERROR"]:
                X, Z = frame([(a, 1)]); faults.append((pr, propagate(X, Z, i + 1)))
            elif op == OP["Z_ERROR"]:
                X, Z = frame([(a, 3)]); faults.append((pr, propagate(X, Z, i + 1)))
            elif op in (OP["MEASURE"], OP["MEASURE_RESET"]):
                faults.append((pr, {rec_of[i]}))                         # classical readout flip
        recs = np.zeros((len(faults), n_rec), dtype=np.uint8)
        for r, (_pr, fl) in enumerate(faults):
            for idx in fl:
                recs[r, idx] = 1
        det, obs = self.detectors(recs, rounds)
        flat = det.reshape(len(faults), -1)
        mech, undetectable = {}, 0.0
        for r, (pr, _fl) in enumerate(faults):
            key = (tuple(int(x) for x in np.nonzero(flat[r])[0]), int(obs[r]))
            if not key[0]:
                if key[1]:
                    undetectable += pr
                continue
            q = mech.get(key, 0.0)
            mech[key] = q + pr - 2 * q * pr                               # independent mechanisms XOR-combine
        return mech, {"n_faults": len(faults), "undetectable_logical_probability": undetectable}

    def _weighted_circuit_graph(self, rounds, noise):
        mech, info = self.fault_mechanisms(rounds, **noise)
        nz = len(self.z_idx)
        simple = {}                                   # detector tuple -> (probability, observable flip)
        conflicts = 0
        for (dets, o), pr in mech.items():
            if len(dets) > 2:
                continue
            if dets not in simple:
                simple[dets] = (pr, o)
            else:                                     # same detectors, different logical flip: keep the likelier flag
                q, ob = simple[dets]
                conflicts += 1
                simple[dets] = (q + pr - 2 * q * pr, o if pr > q else ob)
        decomposed = undecomposed = 0
        undecomposed_p = 0.0
        add = []
        for (dets, o), pr in mech.items():
            if len(dets) <= 2:
                continue
            parts = None
            if len(dets) == 4:
                a, b, c, d = dets
                cands = [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]
            elif len(dets) == 3:
                a, b, c = dets
                cands = [((a, b), (c,)), ((a, c), (b,)), ((b, c), (a,))]
            else:
                cands = []
            best = -1.0
            for cand in cands:
                if all(x in simple for x in cand):
                    ob = 0
                    for x in cand:
                        ob ^= simple[x][1]
                    score = min(simple[x][0] for x in cand)
                    if ob == o and score > best:
                        best, parts = score, cand
            if parts is None:
                undecomposed += 1
                undecomposed_p += pr
            else:
                decomposed += 1
                add.extend((x, pr) for x in parts)
        for x, pr in add:
            q, ob = simple[x]
            simple[x] = (q + pr - 2 * q * pr, ob)
        edges = []
        uniform_pairs = set()
        for t in range(rounds + 1):
            for q in range(self.n_data):
                zs = [a for a in range(nz) if self.Hz[a, q]]
                if len(zs) == 2:
                    uniform_pairs.add(tuple(sorted((t * nz + zs[0], t * nz + zs[1]))))
        for a in range(nz):
            for t in range(rounds):
                uniform_pairs.add((t * nz + a, (t + 1) * nz + a))
        extra = 0
        for dets, (pr, o) in simple.items():
            pr = min(max(pr, 1e-15), 0.5 - 1e-12)
            w = math.log((1 - pr) / pr)
            if len(dets) == 2:
                edges.append((dets[0], dets[1], o, -1, w))
                extra += int(dets not in uniform_pairs)
            else:
                edges.append((dets[0], -1, o, -1, w))
        stats = {"n_mechanisms": len(mech), "n_edges": len(edges), "edges_beyond_uniform_graph": extra,
                 "decomposed_mechanisms": decomposed, "obs_conflicts_merged": conflicts, "undecomposed_mechanisms": undecomposed,
                 "undecomposed_probability": undecomposed_p, **info}
        return _Graph(nz * (rounds + 1), edges, stats)


class _Graph:
    """All-pairs shortest-path weights between real nodes (boundary excluded) + boundary distances, with the
    logical-observable parity of one shortest path per pair.  edges: (u, v, obs_flag, qubit[, weight]); v < 0 = boundary.
    Unit weights reproduce the original BFS graph exactly."""

    def __init__(self, n, edges, stats=None):
        self.n = n
        self.stats = stats or {}
        adj = [[] for _ in range(n)]
        bedge = {}                              # node -> (weight, obs flag) of its cheapest direct boundary edge
        for e in edges:
            u, v, f, q = e[:4]
            w = float(e[4]) if len(e) > 4 else 1.0
            if v < 0:
                if u not in bedge or w < bedge[u][0]:
                    bedge[u] = (w, f)
            else:
                adj[u].append((v, f, w))
                adj[v].append((u, f, w))
        INF = float("inf")
        self.dist = np.full((n, n), INF)
        self.par = np.zeros((n, n), dtype=np.uint8)
        for s0 in range(n):
            dist, par = self.dist[s0], self.par[s0]
            dist[s0] = 0.0
            heap = [(0.0, s0)]
            while heap:
                d_u, u = heapq.heappop(heap)
                if d_u > dist[u]:
                    continue
                for v, f, w in adj[u]:
                    nd = d_u + w
                    if nd < dist[v] - 1e-12:
                        dist[v] = nd
                        par[v] = par[u] ^ f
                        heapq.heappush(heap, (nd, v))
        self.bdist = np.full(n, INF)
        self.bpar = np.zeros(n, dtype=np.uint8)
        for s0 in range(n):
            best = INF
            for u, (wb, flag) in bedge.items():
                dd = self.dist[s0, u] + wb
                if dd < best - 1e-12:
                    best = dd
                    self.bpar[s0] = self.par[s0, u] ^ flag
            self.bdist[s0] = best


# ------------------------------------------------------------------------------------------------------------
# MWPM (exact DP per cluster) -- from scratch
# ------------------------------------------------------------------------------------------------------------
def _solve_cluster(idx, D, B, P, BP, max_exact, stats):
    """Min-weight perfect matching of defects `idx` where each defect may also match the boundary.
    Returns observable parity of the chosen correction."""
    k = len(idx)
    if k == 1:
        return int(BP[idx[0]]), float(B[idx[0]])
    if k <= max_exact:
        full = (1 << k) - 1
        memo = {0: (0, 0)}

        def f(mask):
            hit = memo.get(mask)
            if hit is not None:
                return hit
            i = (mask & -mask).bit_length() - 1
            rest = mask & ~(1 << i)
            best = (float(B[idx[i]]) + f(rest)[0], int(BP[idx[i]]) ^ f(rest)[1])
            m = rest
            while m:
                j = (m & -m).bit_length() - 1
                m &= m - 1
                sub = f(rest & ~(1 << j))
                cost = float(D[idx[i], idx[j]]) + sub[0]
                if cost < best[0]:
                    best = (cost, int(P[idx[i], idx[j]]) ^ sub[1])
            memo[mask] = best
            return best
        cost, par = f(full)
        return par, cost
    stats["inexact_clusters"] = stats.get("inexact_clusters", 0) + 1
    return _greedy_two_opt(idx, D, B, P, BP)


def _greedy_two_opt(idx, D, B, P, BP):
    """Fallback for huge clusters: greedy nearest pairing, then pairwise re-matching until no improvement."""
    left = list(idx)
    pairs = []
    while left:
        i = left.pop(0)
        best, bj = float(B[i]), None
        for j in left:
            if D[i, j] < best - 1e-12:
                best, bj = float(D[i, j]), j
        if bj is None:
            pairs.append((i, None))
        else:
            left.remove(bj)
            pairs.append((i, bj))
    improved = True
    while improved:
        improved = False
        for x in range(len(pairs)):
            for y in range(x + 1, len(pairs)):
                (a, b), (c, d_) = pairs[x], pairs[y]
                if b is None or d_ is None:
                    continue
                cur = D[a, b] + D[c, d_]
                alt = D[a, c] + D[b, d_]
                if alt < cur:
                    pairs[x], pairs[y] = (a, c), (b, d_)
                    improved = True
    par, tot = 0, 0
    for a, b in pairs:
        par ^= int(BP[a]) if b is None else int(P[a, b])
        tot += float(B[a]) if b is None else float(D[a, b])
    return par, tot


def mwpm_decode(graph, defects, max_exact=18, stats=None, return_cost=False):
    """Predicted logical-observable flip for a list of defect node indices
    (and the total matching weight with return_cost=True)."""
    stats = {} if stats is None else stats
    defects = list(defects)
    if not defects:
        return (0, 0) if return_cost else 0
    D, P, B, BP = graph.dist, graph.par, graph.bdist, graph.bpar
    k = len(defects)
    # cluster: defects i, j are linked only if pairing them can beat sending both to the boundary
    parent = list(range(k))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a in range(k):
        for b in range(a + 1, k):
            if D[defects[a], defects[b]] < B[defects[a]] + B[defects[b]] - 1e-12:
                parent[find(a)] = find(b)
    clusters = {}
    for a in range(k):
        clusters.setdefault(find(a), []).append(defects[a])
    obs, total = 0, 0
    for members in clusters.values():
        par, cost = _solve_cluster(members, D, B, P, BP, max_exact, stats)
        obs ^= par
        total += cost
    return (obs, total) if return_cost else obs


# ------------------------------------------------------------------------------------------------------------
# lookup decoder (minimum-weight table on the final syndrome)
# ------------------------------------------------------------------------------------------------------------
class LookupDecoder:
    """Minimum-weight X-error table indexed by the Z-syndrome. Built by BFS over error weight; exact for
    d=3 (weights 0..2 cover every syndrome) and valid for any d up to the weight explored."""

    def __init__(self, code, max_weight=None):
        self.code = code
        nz = len(code.z_idx)
        max_weight = (code.d - 1) // 2 + 1 if max_weight is None else max_weight
        if not 0 <= max_weight <= 6:                 # C(n_data, w) table entries
            raise ValueError("max_weight must be between 0 and 6")
        self.table = {0: 0}
        for w in range(1, max_weight + 1):
            for qs in itertools.combinations(range(code.n_data), w):
                syn = 0
                for q in qs:
                    syn ^= int("".join(str(int(v)) for v in code.Hz[:, q][::-1]), 2)
                if syn not in self.table:
                    self.table[syn] = int(code.obs_mask[list(qs)].sum()) & 1
        self.n_syndromes = 1 << nz

    def coverage(self):
        return len(self.table) / self.n_syndromes

    def decode_final(self, final_syndrome_bits):
        syn = 0
        for a, b in enumerate(final_syndrome_bits):
            syn |= int(b) << a
        return self.table.get(syn)


# ------------------------------------------------------------------------------------------------------------
# experiments
# ------------------------------------------------------------------------------------------------------------
def run_memory_experiment(d, rounds, p, shots, seed=0, decoder="mwpm", p_meas=None, max_exact=18, weighting="circuit"):
    """Circuit-level Z-memory. weighting: "circuit" = non-uniform, hook-error-aware MWPM weights from the fault model
    (default); "uniform" = unit weights (the v3.2 decoder).  Returns logical error rate and decoder statistics."""
    if weighting not in ("circuit", "uniform"):
        raise ValueError("weighting must be 'circuit' or 'uniform'")
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 1:
        raise ValueError("shots must be a positive integer")
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    if not 0 <= p <= 1 or (p_meas is not None and not 0 <= p_meas <= 1):
        raise ValueError("error probabilities must be in [0, 1]")
    if not 1 <= max_exact <= 22:                    # the exact matcher memoises 2^max_exact states
        raise ValueError("max_exact must be between 1 and 22")
    code = SurfaceCode(d)
    from core_engine import guards
    guards.require_memory(shots * (rounds * code.n_stab + code.n_data), f"{shots:,} surface-code shots",
                          hint="reduce shots or rounds")
    circ = code.memory_circuit(rounds, p=p, p_meas=p_meas)
    recs = circ.sample(shots, seed=seed)
    det, obs = code.detectors(recs, rounds)
    nz = len(code.z_idx)
    stats = {}
    fails = 0
    g = None
    if decoder == "mwpm":
        g = code.matching_graph(rounds, noise=dict(p=p, p_meas=p_meas) if weighting == "circuit" else None)
        flat = det.reshape(shots, -1)
        for s in range(shots):
            pred = mwpm_decode(g, np.nonzero(flat[s])[0], max_exact=max_exact, stats=stats)
            fails += int(pred != obs[s])
    elif decoder == "lookup":
        if (p_meas if p_meas is not None else p) > 0:
            raise ValueError("lookup decoder uses only the final syndrome; it is valid for noiseless measurements "
                             "(set p_meas=0) -- use decoder='mwpm' otherwise")
        lk = LookupDecoder(code)
        for s in range(shots):
            pred = lk.decode_final(np.bitwise_xor.reduce(det[s], axis=0))
            fails += int(pred is None or pred != obs[s])
    else:
        raise ValueError("decoder must be 'mwpm' or 'lookup'")
    return {"d": d, "rounds": rounds, "p": p, "shots": shots, "decoder": decoder, "logical_errors": int(fails),
            "logical_error_rate": fails / shots, "defect_rate": float(det.mean()),
            "inexact_clusters": stats.get("inexact_clusters", 0), "n_qubits": code.n_data + code.n_stab,
            "weighting": weighting if decoder == "mwpm" else "n/a",
            "graph": dict(g.stats) if decoder == "mwpm" and g.stats else None}


def code_capacity_logical_error_rate(d, p, shots, seed=0, decoder="mwpm", qubit_probs=None, weighted=False):
    """Independent X errors, perfect syndrome. Fast Monte Carlo.  p: uniform error probability, or pass qubit_probs
    (one probability per data qubit) for non-uniform noise; weighted=True makes MWPM use w_q = ln((1-p_q)/p_q)."""
    code = SurfaceCode(d)
    rng = np.random.default_rng(seed)
    pq = np.full(code.n_data, p) if qubit_probs is None else np.asarray(qubit_probs, dtype=float)
    err = (rng.random((shots, code.n_data)) < pq).astype(np.uint8)
    syn = (err.astype(np.int64) @ code.Hz.T.astype(np.int64) % 2).astype(np.uint8)
    obs = (err.astype(np.int64) @ code.obs_mask.astype(np.int64) % 2).astype(np.uint8)
    fails = 0
    if decoder == "lookup":
        lk = LookupDecoder(code)
        for s in range(shots):
            pred = lk.decode_final(syn[s])
            fails += int(pred is None or pred != obs[s])
    else:
        g = code.matching_graph(0, qubit_probs=pq if weighted else None)
        for s in range(shots):
            fails += int(mwpm_decode(g, np.nonzero(syn[s])[0]) != obs[s])
    return fails / shots
