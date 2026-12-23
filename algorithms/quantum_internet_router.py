"""
quantum_internet_router.py -- multi-node quantum-internet topology simulator and repeater planner.

    from algorithms.quantum_internet_router import india_backbone, evaluate_route, satellite_ground_scenario
    topo = india_backbone()                                   # Delhi - Mumbai - Bengaluru (+ Hyderabad, Chennai) fiber backbone
    rep = evaluate_route(topo, "Delhi", "Mumbai", memory="trapped_ion_cavity")
    rep["secret_key_rate_bps"], rep["end_to_end_fidelity"], rep["latency_s"], rep["memory_utilisation"], rep["plob"]

For a route the planner chooses the repeater spacing, link/nested purification rounds and memory cut-off by a fast analytic scan,
then validates the best candidates with the exact recursive Monte Carlo of algorithms/quantum_repeater.py. Every report compares
against (i) the PLOB repeaterless bound at the same clock and (ii) practical decoy-state BB84 over the same unassisted fiber.

Honest scope: fiber lengths are great-circle distance x a route factor (an assumption, NOT surveyed cable routes); satellite
passes are modelled as one symmetric overhead geometry; planning is a heuristic scan, not a global optimiser.
"""
import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

from algorithms import quantum_repeater as QR
from core_engine.quantum_memory import QuantumMemory, get_platform, LogicalMemory

EARTH_R_KM = 6371.0
CITIES = {                      # (lat, lon) degrees
    "Delhi": (28.6139, 77.2090), "Mumbai": (19.0760, 72.8777), "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867), "Chennai": (13.0827, 80.2707), "Kolkata": (22.5726, 88.3639),
    "Ahmedabad": (23.0225, 72.5714), "Pune": (18.5204, 73.8567), "Gorakhpur": (26.7606, 83.3732),
    "Hanle": (32.7790, 78.9640), "Shillong": (25.5788, 91.8933),
}


def great_circle_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(h)))


@dataclass
class QNode:
    name: str
    lat: float = 0.0
    lon: float = 0.0
    memory: str = None            # optional per-node platform override


class QuantumTopology:
    def __init__(self, name="topology", route_factor=1.25):
        self.name, self.route_factor = name, route_factor
        self.nodes, self.edges = {}, {}

    def add_node(self, name, lat=None, lon=None, memory=None):
        if lat is None:
            lat, lon = CITIES[name]
        self.nodes[name] = QNode(name, lat, lon, memory)
        return self

    def add_fiber(self, a, b, length_km=None, alpha_db_per_km=0.2):
        if length_km is None:
            length_km = self.route_factor * great_circle_km((self.nodes[a].lat, self.nodes[a].lon), (self.nodes[b].lat, self.nodes[b].lon))
        self.edges[frozenset((a, b))] = {"a": a, "b": b, "kind": "fiber", "length_km": float(length_km), "alpha": alpha_db_per_km}
        return self

    def neighbours(self, n):
        for e in self.edges.values():
            if e["a"] == n:
                yield e["b"], e
            elif e["b"] == n:
                yield e["a"], e

    def shortest_path(self, src, dst):
        """Dijkstra on fiber length (= loss for equal attenuation)."""
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError(f"unknown node(s): {src!r}, {dst!r}; available {sorted(self.nodes)}")
        dist, prev, pq = {src: 0.0}, {}, [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == dst:
                break
            if d > dist.get(u, float("inf")):
                continue
            for v, e in self.neighbours(u):
                nd = d + e["length_km"]
                if nd < dist.get(v, float("inf")):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
        if dst not in dist:
            raise ValueError(f"no route from {src} to {dst}")
        path, n = [dst], dst
        while n != src:
            n = prev[n]
            path.append(n)
        path.reverse()
        return path, [self.edges[frozenset((a, b))] for a, b in zip(path[:-1], path[1:])]

    def summary(self):
        return {"name": self.name, "route_factor": self.route_factor, "nodes": sorted(self.nodes),
                "edges": [{"a": e["a"], "b": e["b"], "length_km": round(e["length_km"], 1), "kind": e["kind"]} for e in self.edges.values()]}


def india_backbone(route_factor=1.25, extended=False):
    t = QuantumTopology("Delhi-Mumbai-Bengaluru fiber backbone", route_factor)
    names = ["Delhi", "Mumbai", "Bengaluru"] + (["Hyderabad", "Chennai", "Ahmedabad", "Pune"] if extended else [])
    for n in names:
        t.add_node(n)
    t.add_fiber("Delhi", "Mumbai"); t.add_fiber("Mumbai", "Bengaluru"); t.add_fiber("Delhi", "Bengaluru")
    if extended:
        for a, b in (("Delhi", "Ahmedabad"), ("Ahmedabad", "Mumbai"), ("Mumbai", "Pune"), ("Pune", "Bengaluru"),
                     ("Bengaluru", "Chennai"), ("Hyderabad", "Bengaluru"), ("Hyderabad", "Chennai"), ("Delhi", "Hyderabad")):
            t.add_fiber(a, b)
    return t


# --------------------------------------------------------------------------------------------------------------- planning
def _chain_for(lengths_km, memory, segment_km, rr, sr, cutoff, protocol, logical, link_kwargs, alpha, p_meas=0.0, bsm=None):
    mem = memory if isinstance(memory, QuantumMemory) else QuantumMemory(memory)
    links = []
    for L in lengths_km:
        m = max(1, int(math.ceil(L / segment_km)))
        for _ in range(m):
            links.append(QR.heralded_fiber_link(L / m, mem, alpha, **(link_kwargs or {})) if protocol == "heralded"
                         else QR.dlcz_fiber_link(L / m, mem, alpha_db_per_km=alpha, **(link_kwargs or {})))
    pol = QR.PurificationPolicy(rr, sr, "dejmps", mem.p.p_gate_error, p_meas)
    return QR.RepeaterChain(links, mem, bsm=bsm, purification=pol, tau_cutoff_s=cutoff, logical=logical)


def plan_route(lengths_km, memory="trapped_ion_cavity", protocol="heralded", logical=None, alpha=0.2, link_kwargs=None,
               segment_options=(25, 50, 100, 200), max_segments=40, mc_trials=60, seed=1, verbose=False):
    """Heuristic design scan -> best (segment_km, purification rounds, swap-purification rounds, cut-off).
    Stage 1: analytic mean-field ranking. Stage 2: Monte Carlo of the leading candidates."""
    mem = memory if isinstance(memory, QuantumMemory) else QuantumMemory(memory)
    t2 = mem.p.t2_s
    cands = []
    for seg in segment_options:
        if sum(max(1, math.ceil(L / seg)) for L in lengths_km) > max_segments:
            continue
        for rr in (0, 1, 2, 3):
            for sr in (0, 1, 2):
                try:
                    ch = _chain_for(lengths_km, mem, seg, rr, sr, None, protocol, logical, link_kwargs, alpha)
                    a = ch.analytic()
                except Exception:
                    continue
                if not math.isfinite(a["mean_latency_s"]) or a["mean_latency_s"] > 3600.0 * 6:
                    continue
                cands.append({"segment_km": seg, "rr": rr, "sr": sr, "an": a, "n": ch.n_segments})
    if not cands:
        return None
    # stage 1 ranking: analytic key rate, then analytic fidelity; the mean-field model is pessimistic (no cut-off), so the
    # leading candidates AND the highest-fidelity ones are all screened by a short Monte Carlo.
    by_rate = sorted(cands, key=lambda c: (c["an"]["secret_key_rate_bps"], c["an"]["end_to_end_fidelity"]), reverse=True)[:4]
    by_fid = sorted(cands, key=lambda c: (-c["an"]["end_to_end_fidelity"], c["an"]["mean_latency_s"]))[:6]
    shortlist, seen_c = [], set()
    for c in by_rate + by_fid:
        k = (c["segment_km"], c["rr"], c["sr"])
        if k not in seen_c:
            seen_c.add(k); shortlist.append(c)
    screened = []
    for c in shortlist:
        for cut in (None, 0.3 * t2):
            ch = _chain_for(lengths_km, mem, c["segment_km"], c["rr"], c["sr"], cut, protocol, logical, link_kwargs, alpha)
            try:
                r = ch.simulate(max(10, mc_trials // 5), seed=seed)
            except RuntimeError:
                continue
            if verbose:
                print("  screen", c["segment_km"], c["rr"], c["sr"], cut, r["secret_key_rate_bps"], r["end_to_end_fidelity"])
            screened.append(((r["secret_key_rate_bps"], r["end_to_end_fidelity"]), (c["segment_km"], c["rr"], c["sr"], cut), c))
    if not screened:
        return None
    screened.sort(key=lambda x: x[0], reverse=True)
    best = None
    for _, key, c in screened[:2]:
        ch = _chain_for(lengths_km, mem, key[0], key[1], key[2], key[3], protocol, logical, link_kwargs, alpha)
        try:
            r = ch.simulate(mc_trials, seed=seed + 1)
        except RuntimeError:
            continue
        score = (r["secret_key_rate_bps"], r["end_to_end_fidelity"])
        if best is None or score > best[0]:
            best = (score, key, ch, r, c)
    if best is None:
        return None
    _, key, ch, r, c = best
    return {"segment_km": key[0], "purification_rounds": key[1], "swap_purification_rounds": key[2], "tau_cutoff_s": key[3],
            "n_segments": ch.n_segments, "chain": ch, "mc": r, "analytic": c["an"]}


def baseline_block(total_km, alpha=0.2, clock_hz=1e9, rep_attempt_clock_hz=None):
    eta = 10 ** (-alpha * total_km / 10)
    out = {"direct_transmittance": eta, "direct_loss_db": alpha * total_km, "reference_clock_hz": clock_hz,
           "plob_bits_per_use": QR.plob_bits_per_use(eta), "plob_bound_bps_at_clock": QR.plob_bits_per_use(eta) * clock_hz,
           "direct_decoy_bb84_bps_at_clock": QR.direct_decoy_bb84_rate_bps(total_km, clock_hz, alpha)}
    if rep_attempt_clock_hz:
        out["plob_bound_bps_at_repeater_attempt_clock"] = QR.plob_bits_per_use(eta) * rep_attempt_clock_hz
    return out


def evaluate_route(topo, src, dst, memory="trapped_ion_cavity", protocol="heralded", logical=None, mc_trials=80, seed=1,
                   segment_options=(25, 50, 100, 200), clock_hz=1e9, plan=None):
    path, edges = topo.shortest_path(src, dst)
    lengths = [e["length_km"] for e in edges]
    total = float(sum(lengths))
    alpha = edges[0]["alpha"]
    t0 = time.time()
    pl = plan_route(lengths, memory, protocol, logical, alpha, segment_options=segment_options, mc_trials=mc_trials, seed=seed)
    base = baseline_block(total, alpha, clock_hz)
    out = {"src": src, "dst": dst, "path": path, "edge_lengths_km": [round(x, 1) for x in lengths], "total_fiber_km": total,
           "great_circle_km": great_circle_km((topo.nodes[src].lat, topo.nodes[src].lon), (topo.nodes[dst].lat, topo.nodes[dst].lon)),
           "memory": memory if isinstance(memory, str) else memory.p.key, "protocol": protocol, "baseline": base}
    if pl is None:
        out.update(feasible=False, reason="no repeater configuration reached a finite generation time within a day")
        return out
    r = pl["mc"]
    plob = base["plob_bound_bps_at_clock"]
    out.update(feasible=True, plan={k: pl[k] for k in ("segment_km", "purification_rounds", "swap_purification_rounds", "tau_cutoff_s", "n_segments")},
               secret_key_rate_bps=r["secret_key_rate_bps"], end_to_end_fidelity=r["end_to_end_fidelity"], latency_s=r["mean_latency_s"],
               latency_p95_s=r["latency_p95_s"], entanglement_rate_hz=r["entanglement_rate_hz"], memory_utilisation=r["memory_utilisation_mean"],
               memory_utilisation_peak=r["memory_utilisation_max_mean"], key_fraction_per_pair=r["key_fraction_per_pair"],
               bits_per_channel_use=r["secret_key_bits_per_channel_use"], plob=base["plob_bound_bps_at_clock"],
               exceeds_plob=bool(r["secret_key_rate_bps"] > plob and r["secret_key_rate_bps"] > 0),
               plob_ratio=(r["secret_key_rate_bps"] / plob if plob > 0 else float("inf")),
               speedup_vs_direct_decoy=(r["secret_key_rate_bps"] / base["direct_decoy_bb84_bps_at_clock"]
                                        if base["direct_decoy_bb84_bps_at_clock"] > 0 else float("inf")),
               classical_latency_s=total / QR.C_FIBER_KM_S, monte_carlo=r, seconds=time.time() - t0)
    return out


def network_report(topo, memory="trapped_ion_cavity", pairs=None, mc_trials=60, **kw):
    names = sorted(topo.nodes)
    pairs = pairs or [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    return {"topology": topo.summary(), "routes": [evaluate_route(topo, a, b, memory, mc_trials=mc_trials, **kw) for a, b in pairs]}


# --------------------------------------------------------------------------------------------------------------- satellite
def satellite_geometry(ground_distance_km, altitude_km):
    """Satellite above the midpoint of two ground stations: zenith angle and slant range seen from each."""
    theta = ground_distance_km / (2 * EARTH_R_KM)
    rs = EARTH_R_KM + altitude_km
    slant = math.sqrt(EARTH_R_KM ** 2 + rs ** 2 - 2 * EARTH_R_KM * rs * math.cos(theta))
    # law of cosines at the station: cos(zenith) = (Rs^2 - R^2 - s^2) / (2 R s)
    cz = (rs ** 2 - EARTH_R_KM ** 2 - slant ** 2) / (2.0 * EARTH_R_KM * slant) if slant > 0 else 1.0
    z = math.degrees(math.acos(min(1.0, max(-1.0, cz))))
    return {"zenith_deg": z, "slant_range_km": slant}


def satellite_ground_scenario(src="Delhi", dst="Bengaluru", altitude_km=500.0, wavelength_nm=810.0, tx_aperture_m=0.4, rx_aperture_m=1.2,
                              memory="rare_earth_afc", source_rate_hz=1e8, daytime=False, purification_rounds=0, mc_trials=200,
                              max_zenith_deg=70.0, seed=2, clock_hz=1e9, passes_per_day=3.0, pass_duration_s=300.0, fiber_alpha=0.2):
    """Entangled-pair satellite dual-downlink between two ground stations (+ comparison with unassisted fiber over the ground
    distance). Passes: the satellite is above the midpoint only for part of a pass; rates are reported at peak and daily average."""
    a, b = CITIES[src], CITIES[dst]
    D = great_circle_km(a, b)
    geo = satellite_geometry(D, altitude_km)
    out = {"scenario": "satellite_dual_downlink", "src": src, "dst": dst, "ground_distance_km": D, "altitude_km": altitude_km,
           "geometry": geo, "memory": memory if isinstance(memory, str) else memory.p.key}
    if geo["zenith_deg"] > max_zenith_deg:
        out.update(feasible=False, reason=f"zenith angle {geo['zenith_deg']:.1f} deg exceeds the {max_zenith_deg:.0f} deg link limit at the "
                                          f"symmetric (midpoint) geometry; use a higher orbit, larger apertures or relay through intermediate ground stations")
        out["baseline"] = baseline_block(D, fiber_alpha, clock_hz)
        return out
    mem = QuantumMemory(memory) if isinstance(memory, str) else memory
    sat = QR.SatelliteLink(altitude_km, geo["zenith_deg"], wavelength_nm, tx_aperture_m, rx_aperture_m, direction="downlink",
                           daytime=daytime, passes_per_day=passes_per_day, pass_duration_s=pass_duration_s)
    link = QR.satellite_pair_link(sat, sat, D, mem, source_rate_hz=source_rate_hz, seed=seed)
    pol = QR.PurificationPolicy(purification_rounds, 0, "dejmps", mem.p.p_gate_error, 0.0)
    ch = QR.RepeaterChain([link], mem, purification=pol, classical_speed_km_s=QR.C_LIGHT_KM_S, attempt_dephasing_aware=False)
    r = ch.simulate(mc_trials, seed=seed)
    base = baseline_block(D, fiber_alpha, clock_hz)
    out.update(feasible=True, link=link.summary(), channel_pdt=sat.pdt_summary(4000, seed),
               secret_key_rate_bps_daily_average=r["secret_key_rate_bps"], secret_key_rate_bps_peak_pass=r["key_rate_peak_during_pass_bps"],
               end_to_end_fidelity=r["end_to_end_fidelity"], latency_s=r["mean_latency_s"], memory_utilisation=r["memory_utilisation_mean"],
               entanglement_rate_hz_peak=(1.0 / r["mean_latency_s"] if r["mean_latency_s"] > 0 else 0.0), pass_duty_cycle=r["pass_duty_cycle"],
               baseline=base, exceeds_plob=bool(r["key_rate_peak_during_pass_bps"] > base["plob_bound_bps_at_clock"]),
               plob_ratio_peak=(r["key_rate_peak_during_pass_bps"] / base["plob_bound_bps_at_clock"] if base["plob_bound_bps_at_clock"] > 0 else float("inf")),
               monte_carlo=r)
    return out


def hybrid_scenario(mc_trials=80, **kw):
    """Delhi - Bengaluru: satellite dual-downlink vs fiber repeater chain via Mumbai, same metrics side by side."""
    topo = india_backbone()
    fiber = evaluate_route(topo, "Delhi", "Bengaluru", mc_trials=mc_trials, **{k: v for k, v in kw.items() if k in ("memory",)})
    sat = {}
    for alt in (500.0, 1200.0, 20200.0):
        sat[str(int(alt))] = satellite_ground_scenario("Delhi", "Bengaluru", altitude_km=alt, mc_trials=mc_trials, **{k: v for k, v in kw.items() if k in ("tx_aperture_m", "rx_aperture_m")})
    return {"fiber_repeater_chain": fiber, "satellite_options": sat}


def _cli():
    import argparse, json
    ap = argparse.ArgumentParser(description="Quantum-internet route evaluator")
    ap.add_argument("--src", default="Delhi"); ap.add_argument("--dst", default="Mumbai")
    ap.add_argument("--memory", default="trapped_ion_cavity"); ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--satellite", action="store_true")
    a = ap.parse_args()
    out = satellite_ground_scenario(a.src, a.dst, mc_trials=a.trials) if a.satellite else evaluate_route(india_backbone(), a.src, a.dst, a.memory, mc_trials=a.trials)
    out.pop("monte_carlo", None)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    _cli()
