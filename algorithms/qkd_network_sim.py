"""
qkd_network_sim.py - discrete-event simulator of a multi-hop trusted-node QKD network.

Each link runs decoy-state BB84 (rates from qkd_channel.link_budget) and fills a KMS key buffer.
End-to-end keys are relayed hop by hop with one-time-pad XOR through trusted nodes.

Behaviour that matters for security:
* a key block enters a buffer only after its sampled QBER passes, so an attacked link stops
  producing keys at the next monitoring tick and is taken out of routing;
* PNS does not raise QBER: it is caught by decoy-state statistics. Passive beam splitting is not
  detected at all and is covered by privacy amplification;
* a captured trusted node causes no QBER change. It must be reported by physical tamper / intrusion
  monitoring (the `compromise_node` event). Keys it already relayed are listed as exposed.

Simulation only: key bytes come from a seeded PRNG and are not secret; the classical channel is
assumed authenticated.
"""
import heapq
import itertools
import json
import math
from dataclasses import dataclass, field

import numpy as np

from algorithms import qkd_channel as QC
from algorithms.quantum_networking import trusted_node_relay, xor_bytes

TOPOLOGIES = ("chain", "mesh", "border", "custom")
ROUTING = ("widest", "shortest")
MAX_NODES = 500
_FIBER_US_PER_KM, _AIR_US_PER_KM = 4.9, 3.336


@dataclass
class Link:
    a: str
    b: str
    channel: object
    rate_bps: float = 0.0
    buffer_bits: float = 0.0
    capacity_bits: float = 1_000_000
    up: bool = True
    status: str = "ok"                    # ok | cut | aborted
    attack: str = "none"
    fraction: float = 1.0
    qber_percent: float = 0.0
    index: int = 0
    consumed_bits: int = 0
    rng: object = None

    @property
    def key(self):
        return frozenset((self.a, self.b))

    @property
    def distance_km(self):
        return float(self.channel.info.get("distance_km", 0.0))


@dataclass
class Session:
    time_s: float
    path: list
    bits: int
    exposed_to: list = field(default_factory=list)


class QKDNetwork:
    def __init__(self, seed=0, rep_rate_hz=1e9, capacity_bits=1_000_000, monitor_interval_s=1.0,
                 processing_ms=0.5, sample_bits=2000):
        if monitor_interval_s <= 0 or capacity_bits <= 0:
            raise ValueError("monitor_interval_s and capacity_bits must be positive")
        self.seed, self.rep_rate_hz, self.capacity_bits = seed, rep_rate_hz, capacity_bits
        self.monitor_interval_s, self.processing_ms, self.sample_bits = monitor_interval_s, processing_ms, sample_bits
        self.nodes, self.links, self.adj = [], {}, {}
        self.compromised = set()
        self.sessions, self.log = [], []
        self.now = 0.0
        self._next_tick = monitor_interval_s
        self._events, self._order = [], itertools.count()
        self._rng = np.random.default_rng(seed)

    # -- topology -----------------------------------------------------------
    def add_node(self, name):
        if name not in self.adj:
            if len(self.nodes) >= MAX_NODES:
                raise ValueError(f"at most {MAX_NODES} nodes are supported")
            self.nodes.append(name)
            self.adj[name] = []

    def add_link(self, a, b, channel=None, distance_km=40.0):
        if a == b:
            raise ValueError("a link needs two different nodes")
        if frozenset((a, b)) in self.links:
            raise ValueError(f"duplicate link {a}-{b}")
        self.add_node(a)
        self.add_node(b)
        channel = channel or QC.fiber_channel(distance_km)
        idx = len(self.links)
        link = Link(a, b, channel, capacity_bits=self.capacity_bits, index=idx,
                    rng=np.random.default_rng([self.seed, idx, 99]))
        budget = QC.cached_budget(channel.loss_db, channel.detector_eff, channel.dark_count,
                                  channel.misalignment, self.rep_rate_hz)
        link.rate_bps, link.qber_percent = budget["skr_finite_bps"], budget["qber_percent"]
        self.links[link.key] = link
        self.adj[a].append(b)
        self.adj[b].append(a)
        return link

    def link(self, a, b):
        try:
            return self.links[frozenset((a, b))]
        except KeyError:
            raise ValueError(f"no link between {a} and {b}") from None

    # -- time, monitoring and events ----------------------------------------
    def schedule(self, time_s, kind, *target, **kw):
        kinds = ("fiber_cut", "eavesdrop", "compromise_node", "restore_link", "key_request")
        if kind not in kinds:
            raise ValueError(f"event must be one of {kinds}")
        if time_s < self.now:
            raise ValueError("cannot schedule in the past")
        heapq.heappush(self._events, (float(time_s), next(self._order), kind, target, kw))

    def run(self, until_s):
        """Process events and monitoring ticks in time order up to until_s. Returns key_request results."""
        results = []
        while True:
            t_event = self._events[0][0] if self._events else math.inf
            t = min(t_event, self._next_tick)
            if t > until_s:
                break
            self.now = t
            if t_event <= self._next_tick:           # an event at tick time happens before the check
                _, _, kind, target, kw = heapq.heappop(self._events)
                out = self._apply(kind, target, kw)
                if out is not None:
                    results.append(out)
            else:
                self._monitor()
                self._next_tick += self.monitor_interval_s
        self.now = max(self.now, until_s)
        return results

    def _note(self, message):
        self.log.append({"time_s": round(self.now, 3), "event": message})

    def _apply(self, kind, target, kw):
        if kind == "key_request":
            return self.relay_key(*target, **kw)
        if kind == "compromise_node":
            self.compromise_node(*target)
        elif kind == "fiber_cut":
            ln = self.link(*target)
            ln.up, ln.status = False, "cut"
            self._note(f"link {ln.a}-{ln.b} cut (loss of signal)")
        elif kind == "eavesdrop":
            ln = self.link(*target)
            attack = kw.get("attack", "intercept_resend")
            if attack not in QC.ATTACKS:
                raise ValueError(f"attack must be one of {QC.ATTACKS}")
            ln.attack, ln.fraction = attack, kw.get("fraction", 1.0)
            self._note(f"Eve starts {attack} on {ln.a}-{ln.b}")
        else:
            ln = self.link(*target)
            ln.up, ln.status, ln.attack = True, "ok", "none"
            self._note(f"link {ln.a}-{ln.b} restored")
        return None

    def _monitor(self):
        """One key block per link: check it, then (only if it passes) store its secret bits."""
        for ln in self.links.values():
            if not ln.up:
                continue
            ch = ln.channel
            error, alarm = ch.misalignment, False
            if ln.attack != "none":
                alarm = QC.evaluate_attack(ch, ln.attack, ln.fraction)["decoy_alarm"]
                if ln.attack == "intercept_resend":      # disturbance below the abort line still costs key
                    error = (1 - ln.fraction) * error + ln.fraction * (0.25 + error / 2)
            budget = QC.cached_budget(ch.loss_db, ch.detector_eff, ch.dark_count, error, self.rep_rate_hz)
            ln.rate_bps, ln.qber_percent = budget["skr_finite_bps"], budget["qber_percent"]
            expected = ln.qber_percent
            observed = 100 * ln.rng.binomial(self.sample_bits, min(expected / 100, 1)) / self.sample_bits
            if observed > 100 * QC.QBER_ABORT or alarm:
                ln.up, ln.status = False, "aborted"
                why = f"QBER {observed:.1f}%" if observed > 100 * QC.QBER_ABORT else "decoy statistics anomaly"
                self._note(f"ABORT link {ln.a}-{ln.b}: {why}")
                continue
            ln.buffer_bits = min(ln.capacity_bits, ln.buffer_bits + ln.rate_bps * self.monitor_interval_s)

    def compromise_node(self, node):
        if node not in self.adj:
            raise ValueError(f"unknown node {node}")
        self.compromised.add(node)
        hit = sum(1 for s in self.sessions if node in s.exposed_to)
        self._note(f"node {node} compromised (tamper alarm); {hit} earlier session(s) passed through it")

    # -- routing ------------------------------------------------------------
    def find_path(self, src, dst, routing="widest", min_bits=0, avoid_nodes=(), avoid_links=()):
        """widest: maximise the bottleneck key rate, then fewest hops. shortest: fewest hops, then
        least loss. Down links, compromised nodes, zero-rate links and drained buffers are excluded."""
        if routing not in ROUTING:
            raise ValueError(f"routing must be one of {ROUTING}")
        for n in (src, dst):
            if n not in self.adj:
                raise ValueError(f"unknown node {n}")
        if src == dst:
            raise ValueError("source and destination must differ")
        blocked = self.compromised | set(avoid_nodes)
        if src in blocked or dst in blocked:
            return None
        start = (-math.inf, 0, 0.0) if routing == "widest" else (0, 0.0)
        best = {src: start}
        heap = [(start, next(self._order), [src])]
        while heap:
            cost, _, path = heapq.heappop(heap)
            u = path[-1]
            if u == dst:
                return path
            if cost > best[u]:
                continue
            for v in self.adj[u]:
                ln = self.links[frozenset((u, v))]
                if (v in blocked or v in path or not ln.up or ln.rate_bps <= 0
                        or ln.buffer_bits < min_bits or ln.key in avoid_links):
                    continue
                if routing == "widest":
                    new = (max(cost[0], -ln.rate_bps), cost[1] + 1, cost[2] + ln.channel.loss_db)
                else:
                    new = (cost[0] + 1, cost[1] + ln.channel.loss_db)
                if v not in best or new < best[v]:
                    best[v] = new
                    heapq.heappush(heap, (new, next(self._order), path + [v]))
        return None

    def path_metrics(self, path, bits=256, classical_rate_bps=1e9):
        links = [self.link(u, v) for u, v in zip(path, path[1:])]
        hop_ms = []
        for ln in links:
            us = _AIR_US_PER_KM if ln.channel.info.get("medium") == "fso" else _FIBER_US_PER_KM
            hop_ms.append(ln.distance_km * us / 1000 + self.processing_ms + bits / classical_rate_bps * 1000)
        return {"path": list(path), "hops": len(links),
                "e2e_key_rate_kbps": min(ln.rate_bps for ln in links) / 1000,
                "latency_ms": sum(hop_ms), "hop_latency_ms": [round(x, 4) for x in hop_ms],
                "total_distance_km": sum(ln.distance_km for ln in links),
                "max_link_qber_percent": max(ln.qber_percent for ln in links)}

    # -- key relay ------------------------------------------------------------
    def _disjoint_paths(self, src, dst, k, routing, bits):
        """Greedy node-disjoint paths (may miss a valid set that an exact max-flow search would find)."""
        paths, used_nodes, used_links = [], set(), set()
        for _ in range(k):
            p = self.find_path(src, dst, routing, bits, used_nodes, used_links)
            if p is None:
                return None
            paths.append(p)
            used_nodes.update(p[1:-1])
            used_links.update(frozenset(e) for e in zip(p, p[1:]))
        return paths

    def relay_key(self, src, dst, bits=256, routing="widest", multipath=1):
        """Deliver a fresh `bits`-long key from src to dst. multipath=k XOR-shares it over k node-disjoint
        routes, so an adversary needs a node on every route to learn it."""
        if bits <= 0 or bits % 8:
            raise ValueError("bits must be a positive multiple of 8")
        if multipath < 1:
            raise ValueError("multipath must be >= 1")
        paths = self._disjoint_paths(src, dst, multipath, routing, bits)
        if paths is None:
            reason = "no usable route" if self._disjoint_paths(src, dst, multipath, routing, 0) is None \
                else "insufficient key in KMS buffers"
            self._note(f"key request {src}->{dst} failed: {reason}")
            return {"ok": False, "reason": reason, "src": src, "dst": dst, "time_s": self.now}
        nbytes = bits // 8
        final, delivered = bytes(nbytes), bytes(nbytes)
        for p in paths:
            share = self._rng.bytes(nbytes)
            pads = []
            for u, v in zip(p, p[1:]):
                ln = self.link(u, v)
                ln.buffer_bits -= bits
                ln.consumed_bits += bits
                pads.append(ln.rng.bytes(nbytes))
            out = trusted_node_relay(share, pads)
            final, delivered = xor_bytes(final, share), xor_bytes(delivered, out["delivered_key"])
        relays = [p[1:-1] for p in paths]
        exposed = sorted({n for r in relays for n in r}) if multipath == 1 else []
        self.sessions.append(Session(self.now, [list(p) for p in paths], bits, exposed))
        metrics = [self.path_metrics(p, bits) for p in paths]
        self._note(f"key {bits} bit {src}->{dst} via " + " | ".join("-".join(p) for p in paths))
        return {"ok": True, "src": src, "dst": dst, "time_s": self.now, "bits": bits,
                "keys_match": final == delivered, "paths": metrics,
                "e2e_key_rate_kbps": min(m["e2e_key_rate_kbps"] for m in metrics),
                "latency_ms": max(m["latency_ms"] for m in metrics), "trusted_relays": relays}

    def buffer_report(self):
        return [{"link": f"{ln.a}-{ln.b}", "status": ln.status, "loss_db": round(ln.channel.loss_db, 2),
                 "skr_kbps": round(ln.rate_bps / 1000, 3), "buffer_bits": int(ln.buffer_bits),
                 "consumed_bits": ln.consumed_bits} for ln in self.links.values()]


# ---------------------------------------------------------------------------
# Topology builders
# ---------------------------------------------------------------------------
def _edges(nodes, topology):
    n = len(nodes)
    if topology == "chain":
        return [(i, i + 1) for i in range(n - 1)]
    if topology == "mesh":                                   # near-square grid; last partial row closed
        cols = max(2, math.ceil(math.sqrt(n)))
        e = [(i, i + 1) for i in range(n - 1) if (i + 1) % cols]
        e += [(i, i + cols) for i in range(n - cols)]
        if n % cols == 1 and n > cols:                       # avoid a single-homed last node
            e.append((n - 1, n - cols))
        return e
    # border: forward rail (even ids), rear rail (odd ids), rungs: two independent routes along the sector
    e = [(i, i + 2) for i in range(n - 2)]
    e += [(i, i + 1) for i in range(0, n - 1, 2)]
    if n % 2 and n > 2:
        e.append((n - 2, n - 1))
    return e


def build_network(topology="mesh", nodes=25, loss_db=None, distance_km=40.0, misalignment=None,
                  prefill_s=10.0, **kw):
    """Generated topology. loss_db fixes the optical loss of EVERY link (Chandipur-style optics unless
    misalignment is given); otherwise links are distance_km of fiber."""
    if topology not in TOPOLOGIES[:3]:
        raise ValueError("topology must be chain, mesh or border (use load_network for custom)")
    if not 2 <= nodes <= MAX_NODES:
        raise ValueError(f"nodes must be between 2 and {MAX_NODES}")
    net = QKDNetwork(**kw)
    names = [f"N{i:02d}" for i in range(nodes)]
    for name in names:
        net.add_node(name)
    for i, j in _edges(names, topology):
        if loss_db is None:
            ch = QC.fiber_channel(distance_km, **({} if misalignment is None else {"misalignment": misalignment}))
        else:
            ch = QC.channel_from_loss(loss_db, misalignment=0.0575 if misalignment is None else misalignment)
        net.add_link(names[i], names[j], ch)
    if prefill_s:
        net.run(prefill_s)
    return net


def load_network(spec, prefill_s=10.0, **kw):
    """Custom topology from a dict or JSON file:
    {"links": [{"a": "HQ", "b": "P1", "type": "fiber", "distance_km": 30},
               {"a": "P1", "b": "UAV", "type": "fso", "distance_km": 2, "weather": "haze"}]}
    Extra keys are passed to fiber_channel / fso_channel / channel_from_loss (type "loss")."""
    if isinstance(spec, str):
        with open(spec, encoding="utf-8-sig") as f:
            spec = json.load(f)
    builders = {"fiber": QC.fiber_channel, "fso": QC.fso_channel, "loss": QC.channel_from_loss}
    if not isinstance(spec, dict) or not spec.get("links"):
        raise ValueError('topology must be an object with a non-empty "links" list')
    net = QKDNetwork(**kw)
    for name in spec.get("nodes", []):
        net.add_node(name)
    for item in spec["links"]:
        item = dict(item)
        try:
            a, b = item.pop("a"), item.pop("b")
            net.add_link(a, b, builders[item.pop("type", "fiber")](**item))
        except (KeyError, TypeError) as e:
            raise ValueError(f"bad link entry: {e}") from None
    if prefill_s:
        net.run(prefill_s)
    return net


# ---------------------------------------------------------------------------
# One-call scenario used by the CLI
# ---------------------------------------------------------------------------
def run_scenario(nodes=25, topology="mesh", loss_db=None, eavesdropper="none", src=None, dst=None,
                 routing="widest", bits=256, multipath=1, cut=None, compromise=None, topology_file=None,
                 seed=0):
    """Baseline key delivery; then an optional fault on the active route; then delivery again."""
    if eavesdropper not in QC.ATTACKS:
        raise ValueError(f"eavesdropper must be one of {QC.ATTACKS}")
    if topology == "custom" or topology_file:
        if not topology_file:
            raise ValueError("custom topology needs a topology file")
        net, topology = load_network(topology_file, seed=seed), "custom"
    else:
        net = build_network(topology, nodes, loss_db, seed=seed)
    src = src or net.nodes[0]
    dst = dst or net.nodes[-1]
    before = net.relay_key(src, dst, bits, routing, multipath)
    report = {"topology": topology, "nodes": len(net.nodes), "links": len(net.links), "routing": routing,
              "eavesdropper": eavesdropper, "baseline": before}
    faulted = False
    if before["ok"] and eavesdropper != "none":
        p = before["paths"][0]["path"]
        mid = (len(p) - 1) // 2
        net.schedule(net.now + 0.5, "eavesdrop", p[mid], p[mid + 1], attack=eavesdropper)
        report["attacked_link"] = f"{p[mid]}-{p[mid + 1]}"
        report["attack_analysis"] = QC.evaluate_attack(net.link(p[mid], p[mid + 1]).channel, eavesdropper)
        faulted = True
    if cut:
        net.schedule(net.now + 0.5, "fiber_cut", *cut)
        faulted = True
    if compromise:
        net.schedule(net.now + 0.5, "compromise_node", compromise)
        faulted = True
    if faulted:
        net.run(net.now + 2 * net.monitor_interval_s)
        report["after_fault"] = net.relay_key(src, dst, bits, routing, multipath)
    report["events"] = net.log
    report["links_not_ok"] = [r for r in net.buffer_report() if r["status"] != "ok"]
    report["buffers"] = net.buffer_report()
    return report
