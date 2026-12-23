"""
protein_folding_qaoa.py -- lattice HP protein folding and rigid-ligand docking with QAOA (algorithms/qaoa.py).

Folding (2D square-lattice hydrophobic-polar model)
    Turn encoding: the first bond is fixed (symmetry), the second bond is one bit {right, up} (reflection symmetry), every further bond is 2 bits
    {right, up, left, down}  ->  n = 1 + 2 (N - 3) qubits for N residues (N = 10 -> 15 qubits).
    Cost Hamiltonian (diagonal): E = - (# non-bonded H-H lattice contacts) + lambda (# self-overlapping residue pairs), lambda = N, so no
    overlapping fold can beat a valid one. The diagonal is built for all 2^n bitstrings with vectorised NumPy (on hardware it would be compiled to
    k-local Pauli-Z strings) and handed to the repo's QAOA kernels through a QUBO subclass. Validation: exact enumeration of the same vector and an
    independent self-avoiding-walk depth-first search.

Docking (rigid ligand on a fixed receptor conformation)
    All lattice poses (translation window x 4 rotations x 2 reflections) are scored with an HP-style interaction energy
    (H-H contact -1.0, P-P polar contact -0.3, H-P mismatch +0.3, steric clash +10 per overlap) and indexed by ceil(log2 #poses) qubits;
    QAOA minimises the diagonal pose energy. A ligand library can be ranked (virtual screening).

Honest scope: toy lattice model. QAOA at low depth has no advantage over exact enumeration at these sizes (classical DFS solves them in
milliseconds); the module demonstrates a verified encoding, constraint handling and benchmarking harness, not a drug-design speed-up.
"""
import itertools
import math
import time

import numpy as np

from algorithms import qaoa as A
from verticals.common import DISCLAIMER, md_table, fmt

DX = np.array([1, 0, -1, 0])
DY = np.array([0, 1, 0, -1])
MOVE_NAMES = "RULD"


# ------------------------------------------------------------------------------------------------ helpers
def validate_sequence(seq):
    seq = seq.strip().upper()
    if not seq or set(seq) - set("HP"):
        raise ValueError("sequence must be a non-empty string over {H, P}")
    return seq


def contacts_of(coords, seq):
    """Non-bonded H-H lattice contacts of a coordinate list; None if the walk self-intersects."""
    pos = {}
    for i, c in enumerate(coords):
        if c in pos:
            return None
        pos[c] = i
    n = 0
    for (x, y), i in pos.items():
        if seq[i] != "H":
            continue
        for dx, dy in ((1, 0), (0, 1)):
            j = pos.get((x + dx, y + dy))
            if j is not None and seq[j] == "H" and abs(i - j) > 1:
                n += 1
    return n


def render_ascii(coords, seq):
    xs, ys = [c[0] for c in coords], [c[1] for c in coords]
    x0, ymax = min(xs), max(ys)
    W, Hh = (max(xs) - x0) * 2 + 1, (ymax - min(ys)) * 2 + 1
    grid = [[" "] * W for _ in range(Hh)]
    canvas = [((x - x0) * 2, (ymax - y) * 2) for x, y in coords]
    for i, (cx, cy) in enumerate(canvas):
        grid[cy][cx] = seq[i]
        if i:
            px, py = canvas[i - 1]
            grid[(cy + py) // 2][(cx + px) // 2] = "-" if cy == py else "|"
    return "\n".join("".join(r).rstrip() for r in grid)


# ------------------------------------------------------------------------------------------------ problem classes
class DiagonalProblem(A.QUBO):
    """QUBO-compatible wrapper around an arbitrary diagonal cost vector, so that algorithms.qaoa.QAOA can run unchanged."""

    def __init__(self, n, cost, name, decoder=None):
        super().__init__(n, name)
        self._cost = np.asarray(cost, float)
        if self._cost.shape != (1 << n,):
            raise ValueError("cost vector must have 2^n entries")
        self._decoder = decoder

    def cost_vector(self):
        return self._cost

    def cost(self, bitstring):
        return float(self._cost[int(bitstring, 2)])


class HPFolding:
    MAX_RESIDUES = 12

    def __init__(self, sequence, overlap_penalty=None):
        self.seq = validate_sequence(sequence)
        self.N = len(self.seq)
        if not 4 <= self.N <= self.MAX_RESIDUES:
            raise ValueError(f"sequence length must be 4..{self.MAX_RESIDUES} for the statevector QAOA (got {self.N})")
        self.n_qubits = 1 + 2 * (self.N - 3)
        self.lam = float(overlap_penalty or self.N)

    # decoding ------------------------------------------------------------------------------------------------
    def moves_from_bits(self, bits):
        b = [int(c) for c in bits]
        mv = [0, b[0]]
        for k in range(self.N - 3):
            mv.append(2 * b[1 + 2 * k] + b[2 + 2 * k])
        return mv

    def coords_from_moves(self, mv):
        x = y = 0
        out = [(0, 0)]
        for m in mv:
            x += int(DX[m]); y += int(DY[m])
            out.append((x, y))
        return out

    def coords_from_bits(self, bits):
        return self.coords_from_moves(self.moves_from_bits(bits))

    def energy_of_bits(self, bits):
        coords = self.coords_from_bits(bits)
        c = contacts_of(coords, self.seq)
        if c is None:
            over = len(coords) - len(set(coords))
            return -float(self._contacts_ignoring_overlap(coords)) + self.lam * self._overlap_pairs(coords)
        return -float(c)

    def _overlap_pairs(self, coords):
        n = 0
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                n += coords[i] == coords[j]
        return n

    def _contacts_ignoring_overlap(self, coords):
        n = 0
        for i in range(len(coords)):
            for j in range(i + 3, len(coords)):
                if self.seq[i] == "H" and self.seq[j] == "H" and abs(coords[i][0] - coords[j][0]) + abs(coords[i][1] - coords[j][1]) == 1:
                    n += 1
        return n

    # vectorised diagonal over all 2^n conformations ----------------------------------------------------------------------
    def energy_vector(self):
        n, N = self.n_qubits, self.N
        dim = 1 << n
        idx = np.arange(dim, dtype=np.int64)
        bit = lambda q: ((idx >> (n - 1 - q)) & 1)
        mv = [np.zeros(dim, np.int64), bit(0)]
        for k in range(N - 3):
            mv.append(2 * bit(1 + 2 * k) + bit(2 + 2 * k))
        X = np.zeros((N, dim), np.int16)
        Y = np.zeros((N, dim), np.int16)
        for i in range(1, N):
            X[i] = X[i - 1] + DX[mv[i - 1]]
            Y[i] = Y[i - 1] + DY[mv[i - 1]]
        contacts = np.zeros(dim)
        overlaps = np.zeros(dim)
        for i in range(N):
            for j in range(i + 1, N):
                dxy = np.abs(X[i] - X[j]) + np.abs(Y[i] - Y[j])
                overlaps += (dxy == 0)
                if j - i >= 3 and self.seq[i] == "H" and self.seq[j] == "H":
                    contacts += (dxy == 1)
        return -contacts + self.lam * overlaps

    def problem(self):
        e = self.energy_vector()
        def dec(bits):
            c = self.coords_from_bits(bits)
            k = contacts_of(c, self.seq)
            return {"valid": k is not None, "contacts": k, "moves": "".join(MOVE_NAMES[m] for m in self.moves_from_bits(bits)), "coords": c}
        return DiagonalProblem(self.n_qubits, e, f"HP-fold-{self.seq}", dec), e

    # classical references -------------------------------------------------------------------------------------------------
    def dfs_exact(self, time_limit_s=60.0):
        """Independent exact optimum by depth-first enumeration of self-avoiding walks (first bond fixed)."""
        t0 = time.time()
        N, seq = self.N, self.seq
        best = [0, None]
        count = [0]
        occ = {(0, 0): 0, (1, 0): 1}

        def rec(i, x, y, moves):
            if time.time() - t0 > time_limit_s:
                raise TimeoutError
            if i == N:
                count[0] += 1
                coords = [(0, 0)]
                for m in moves:
                    coords.append((coords[-1][0] + int(DX[m]), coords[-1][1] + int(DY[m])))
                k = contacts_of(coords, seq)
                if k is not None and k > best[0]:
                    best[0], best[1] = k, moves[:]
                return
            for m in range(4):
                nx, ny = x + int(DX[m]), y + int(DY[m])
                if (nx, ny) in occ:
                    continue
                occ[(nx, ny)] = i
                moves.append(m)
                rec(i + 1, nx, ny, moves)
                moves.pop()
                del occ[(nx, ny)]
        try:
            rec(2, 1, 0, [0])
        except TimeoutError:
            return {"timeout": True}
        return {"max_contacts": best[0], "ground_energy": -float(best[0]), "n_self_avoiding_walks": count[0], "moves": "".join(MOVE_NAMES[m] for m in best[1]) if best[1] else None,
                "seconds": time.time() - t0, "timeout": False}

    def simulated_annealing(self, steps=4000, seed=0, t0=2.0, t1=0.05):
        rng = np.random.default_rng(seed)
        bits = list(rng.integers(0, 2, self.n_qubits))
        e = self.energy_of_bits(bits)
        best_e, best_b = e, bits[:]
        for s in range(steps):
            T = t0 * (t1 / t0) ** (s / steps)
            q = int(rng.integers(self.n_qubits))
            bits[q] ^= 1
            e2 = self.energy_of_bits(bits)
            if e2 <= e or rng.random() < math.exp(-(e2 - e) / T):
                e = e2
                if e < best_e:
                    best_e, best_b = e, bits[:]
            else:
                bits[q] ^= 1
        return best_e, best_b


def fold_protein(sequence="HPHPPHHPHH", p=2, restarts=3, maxiter=80, seed=0, run_qaoa=True, dfs_limit_s=60.0):
    t0 = time.time()
    hp = HPFolding(sequence)
    prob, e = hp.problem()
    out = {"module": "hp_protein_folding", "sequence": hp.seq, "residues": hp.N, "qubits": hp.n_qubits, "lattice": "2D square", "overlap_penalty": hp.lam,
           "conformations_total": int(1 << hp.n_qubits), "valid_conformations": int(np.sum(e <= 0))}
    emin = float(e.min())
    out["ground_energy_vector"] = emin
    best_idx = int(np.argmin(e))
    bits = format(best_idx, f"0{hp.n_qubits}b")
    out["exact_ground_state"] = {"energy": emin, "contacts": int(-emin), "moves": "".join(MOVE_NAMES[m] for m in hp.moves_from_bits(bits)),
                                 "degenerate_encodings": int(np.sum(e <= emin + 1e-9))}
    if hp.N <= 13:
        d = hp.dfs_exact(dfs_limit_s)
        out["dfs_cross_check"] = d
        if not d.get("timeout"):
            out["dfs_cross_check"]["agrees_with_vector"] = bool(abs(d["ground_energy"] - emin) < 1e-9)
    t = time.time()
    sa_e, sa_b = hp.simulated_annealing(seed=seed)
    out["classical_simulated_annealing"] = {"energy": sa_e, "reached_optimum": bool(sa_e <= emin + 1e-9), "seconds": time.time() - t}
    if run_qaoa:
        t = time.time()
        r = A.QAOA(prob, p=p).run(restarts=restarts, maxiter=maxiter, seed=seed)
        dec = r["decoded"]
        out["qaoa"] = {"p": p, "approximation_ratio": r["approximation_ratio"], "optimum_probability": r["optimum_probability"],
                       "uniform_random_probability": out["exact_ground_state"]["degenerate_encodings"] / out["conformations_total"],
                       "enhancement_over_random": r["optimum_probability"] / max(out["exact_ground_state"]["degenerate_encodings"] / out["conformations_total"], 1e-300),
                       "expected_energy": r["expected_cost"], "best_bitstring": r["best_bitstring"], "best_energy": r["best_cost"], "found_optimum": r["found_optimum"],
                       "improvement_over_random": r["improvement_over_random"], "valid_fold": dec["valid"], "contacts": dec["contacts"], "moves": dec["moves"],
                       "seconds": time.time() - t}
        coords = dec["coords"]
        out["best_fold"] = {"coords": coords, "ascii": render_ascii(coords, hp.seq) if dec["valid"] else None}
    else:
        coords = hp.coords_from_bits(bits)
        out["best_fold"] = {"coords": coords, "ascii": render_ascii(coords, hp.seq)}
    out["seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------ docking
LIGAND_LIBRARY = {
    "HH": "HH", "HP": "HP", "PP": "PP", "HPH": "HPH", "HHP": "HHP", "PHP": "PHP", "HHH": "HHH", "HPPH": "HPPH",
}


def _ligand_shape(seq, shape="chain"):
    """Straight chain or bent (L) rigid ligand coordinates for the bead sequence."""
    n = len(seq)
    if shape == "bent" and n >= 3:
        coords = [(i, 0) for i in range(n - 1)] + [(n - 2, 1)]
    else:
        coords = [(i, 0) for i in range(n)]
    return coords


def _orientations(coords):
    out = []
    for refl in (1, -1):
        for rot in range(4):
            cs = [(refl * x, y) for x, y in coords]
            for _ in range(rot):
                cs = [(-y, x) for x, y in cs]
            out.append(cs)
    return out


def enumerate_poses(receptor_coords, receptor_seq, ligand_seq, shape="chain", margin=2, weights=None):
    w = {"hh": -1.0, "pp": -0.3, "hp": 0.3, "clash": 10.0}
    w.update(weights or {})
    rec = {c: receptor_seq[i] for i, c in enumerate(receptor_coords)}
    xs, ys = [c[0] for c in receptor_coords], [c[1] for c in receptor_coords]
    poses = []
    for oi, orient in enumerate(_orientations(_ligand_shape(ligand_seq, shape))):
        for tx in range(min(xs) - margin - 3, max(xs) + margin + 4):
            for ty in range(min(ys) - margin - 3, max(ys) + margin + 4):
                cells = [(x + tx, y + ty) for x, y in orient]
                if len(set(cells)) < len(cells):
                    continue
                e, clash = 0.0, 0
                for (cx, cy), lt in zip(cells, ligand_seq):
                    if (cx, cy) in rec:
                        clash += 1
                        continue
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        rt = rec.get((cx + dx, cy + dy))
                        if rt is None:
                            continue
                        e += w["hh"] if (lt == "H" and rt == "H") else w["pp"] if (lt == "P" and rt == "P") else w["hp"]
                poses.append({"orientation": oi, "translation": (tx, ty), "cells": cells, "interaction": e, "clashes": clash, "energy": e + w["clash"] * clash})
    return poses


def dock_ligand(receptor_coords, receptor_seq, ligand_seq, shape="chain", p=3, restarts=3, maxiter=80, seed=0, run_qaoa=True, max_qubits=14):
    """Dock one rigid ligand; poses are indexed by a binary register, padding indices carry a prohibitive energy."""
    t0 = time.time()
    poses = enumerate_poses(receptor_coords, receptor_seq, ligand_seq, shape)
    # keep every pose but cap the register: if too many poses, drop the highest-energy clashing ones first (they can never win)
    if len(poses) > (1 << max_qubits):
        poses = sorted(poses, key=lambda q: q["energy"])[: 1 << max_qubits]
    n = max(2, math.ceil(math.log2(len(poses))))
    pad = max(q["energy"] for q in poses) + 5.0
    cost = np.full(1 << n, pad)
    for i, q in enumerate(poses):
        cost[i] = q["energy"]
    best_i = int(np.argmin(cost))
    out = {"ligand": ligand_seq, "shape": shape, "poses": len(poses), "qubits": n, "exact_best_energy": float(cost[best_i]),
           "exact_best_pose": {k: poses[best_i][k] for k in ("orientation", "translation", "interaction", "clashes")}, "valid_poses": sum(q["clashes"] == 0 for q in poses)}
    if run_qaoa:
        dp = DiagonalProblem(n, cost, f"dock-{ligand_seq}")
        r = A.QAOA(dp, p=p).run(restarts=restarts, maxiter=maxiter, seed=seed)
        bi = int(r["best_bitstring"], 2)
        out["qaoa"] = {"p": p, "best_energy": float(cost[bi]), "found_optimum": bool(cost[bi] <= cost[best_i] + 1e-9), "optimum_probability": r["optimum_probability"],
                       "uniform_probability": float(np.sum(cost <= cost[best_i] + 1e-9)) / len(cost), "approximation_ratio": r["approximation_ratio"],
                       "best_pose": {k: poses[bi][k] for k in ("orientation", "translation", "interaction", "clashes")} if bi < len(poses) else None}
    out["seconds"] = time.time() - t0
    return out


def virtual_screen(receptor_coords, receptor_seq, ligands=None, p=3, run_qaoa=True, seed=0):
    ligands = ligands or LIGAND_LIBRARY
    rows = []
    for name, seq in ligands.items():
        for shape in (("chain", "bent") if len(seq) >= 3 else ("chain",)):
            d = dock_ligand(receptor_coords, receptor_seq, seq, shape, p=p, run_qaoa=run_qaoa, seed=seed)
            rows.append({"ligand": f"{name}-{shape}", "sequence": seq, "shape": shape, "exact_energy": d["exact_best_energy"], "poses": d["poses"], "qubits": d["qubits"],
                         "qaoa_energy": d.get("qaoa", {}).get("best_energy"), "qaoa_found_optimum": d.get("qaoa", {}).get("found_optimum"),
                         "qaoa_optimum_probability": d.get("qaoa", {}).get("optimum_probability"), "uniform_probability": d.get("qaoa", {}).get("uniform_probability")})
    rows.sort(key=lambda r: r["exact_energy"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return rows


def run_biopharma_folding(sequence="HPHPPHHPHH", p=2, dock_p=3, run_qaoa=True, seed=0):
    fold = fold_protein(sequence, p=p, run_qaoa=run_qaoa, seed=seed)
    coords = [tuple(c) for c in fold["best_fold"]["coords"]]
    screen = virtual_screen(coords, fold["sequence"], p=dock_p, run_qaoa=run_qaoa, seed=seed)
    return {"folding": fold, "docking_screen": screen}


def folding_markdown(res):
    f = res["folding"]
    L = ["# HP protein folding & docking (QAOA) -- proof report", "", f"> {DISCLAIMER}", "",
         f"## 1. Folding: `{f['sequence']}` ({f['residues']} residues, {f['qubits']} qubits, {fmt(f['conformations_total'])} encoded conformations)", "",
         f"* Exact ground state (full enumeration of the encoded diagonal): **{fmt(f['exact_ground_state']['contacts'])} H-H contacts**, energy {fmt(f['exact_ground_state']['energy'])}, "
         f"{f['exact_ground_state']['degenerate_encodings']} degenerate encodings (rotations/reflections not fully removed).",
         ]
    if "dfs_cross_check" in f and not f["dfs_cross_check"].get("timeout"):
        d = f["dfs_cross_check"]
        L.append(f"* Independent DFS over {fmt(d['n_self_avoiding_walks'])} self-avoiding walks: ground energy {fmt(d['ground_energy'])} -> agrees: **{fmt(d['agrees_with_vector'])}** ({fmt(d['seconds'])} s).")
    sa = f["classical_simulated_annealing"]
    L.append(f"* Classical simulated annealing: energy {fmt(sa['energy'])}, reached optimum: {fmt(sa['reached_optimum'])} ({fmt(sa['seconds'])} s).")
    if "qaoa" in f:
        q = f["qaoa"]
        L += [f"* QAOA p={q['p']}: approximation ratio {fmt(q['approximation_ratio'])}, P(optimal fold) = {fmt(q['optimum_probability'])} vs {fmt(q['uniform_random_probability'])} for random guessing "
              f"(**{fmt(q['enhancement_over_random'])}x** enhancement), best sampled fold has {fmt(q['contacts'])} contacts, found the optimum: **{fmt(q['found_optimum'])}** ({fmt(q['seconds'])} s)."]
    L += ["", "Best fold (H/P residues, `-`/`|` bonds):", "", "```", f["best_fold"]["ascii"] or "(no valid fold sampled)", "```", ""]
    L += ["## 2. Docking / virtual screening against the folded receptor", "",
          md_table(res["docking_screen"], ["rank", "ligand", "poses", "qubits", "exact_energy", "qaoa_energy", "qaoa_found_optimum", "qaoa_optimum_probability", "uniform_probability"],
                   ["Rank", "Ligand", "Poses", "Qubits", "Best energy (exact)", "QAOA energy", "QAOA found optimum", "P(opt) QAOA", "P(opt) random"]), "",
          "Energies: H-H contact -1.0, P-P polar contact -0.3, H-P mismatch +0.3, clash +10. Lower is better.", "",
          "Honest reading: classical enumeration solves every instance here instantly; QAOA's measured enhancement over random sampling is the relevant figure of merit for a hardware roadmap.", ""]
    return "\n".join(L)
