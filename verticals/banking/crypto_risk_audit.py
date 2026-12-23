"""
crypto_risk_audit.py -- Quantum-Safe Migration & QKD Inter-Branch Link Readiness audit for banks.

What it does
  1. Shor resource model: logical / physical qubits, code distance and wall-clock time needed to break RSA-n and ECC-n
     (Gidney-Ekera 2021 RSA and Roetteler et al. 2017 ECDLP gate counts, surface-code overhead calibrated to the published
     RSA-2048 headline), swept over physical error rate and cycle time. The repo's own Shor simulator (algorithms/shor.py) is run
     on small semiprimes to show the algorithm working, and its exponential memory wall is quantified for real key sizes.
  2. Cryptographic inventory risk (Mosca inequality X + Y > Z, harvest-now-decrypt-later, trust-now-forge-later), PQC replacement
     map (FIPS 203 / 204 / 205) and a phased migration plan.
  3. QKD inter-branch link readiness: decoy-state BB84 key rate (algorithms/qkd_suite.py) per branch link, trusted-node hop planning,
     key-demand coverage and an optional network failover simulation (algorithms/qkd_network_sim.py).
  4. Regulatory readiness matrix for the RBI Q-SAFE / SETU proposals and the SAMA quantum-risk circular.

Honest scope: resource estimates are published-model extrapolations with explicit assumptions; CRQC arrival years are SCENARIO inputs,
not predictions; QKD rates are asymptotic simulations of an ideal-detector model; the compliance matrix is a readiness checklist built from
secondary reporting of the circulars and is NOT a legal opinion or certification -- verify against the primary regulatory texts.
"""
import datetime
import math
import time

import numpy as np

from algorithms import shor
from algorithms import qkd_suite as Q
from verticals.common import DISCLAIMER, md_table, fmt, now_iso

# ------------------------------------------------------------------------------------------------ Shor resource model
P_THRESHOLD = 1e-2            # surface-code threshold used in p_L = 0.1 (p/p_th)^((d+1)/2)
TOFFOLI_TIME_FACTOR = 1.067   # calibrated: 2.7e9 Toffoli in ~8 h at 10 us reaction time (Gidney & Ekera 2021)
SECONDS_PER_DAY = 86400.0


def rsa_logical_resources(n):
    lg = math.log2(n)
    return {"logical_qubits": 3 * n + 0.002 * n * lg, "toffoli": 0.3 * n ** 3 + 0.0005 * n ** 3 * lg,
            "model": "Gidney & Ekera 2021 (windowed arithmetic, 3n + 0.002 n lg n logical qubits)"}


def ecc_logical_resources(n):
    lg = math.log2(n)
    return {"logical_qubits": 9 * n + 2 * math.ceil(lg) + 10, "toffoli": 448 * n ** 3 * lg + 4090 * n ** 3,
            "model": "Roetteler, Naehrig, Svore, Lauter 2017 (ECDLP over n-bit prime fields)"}


def _distance(logical_qubits, cycles, p_phys, fail_budget=0.1):
    if p_phys >= P_THRESHOLD:
        return None
    for d in range(3, 201, 2):
        p_l = 0.1 * (p_phys / P_THRESHOLD) ** ((d + 1) / 2)
        if logical_qubits * cycles * p_l <= fail_budget:
            return d
    return None


def _calibrate_overhead():
    res = rsa_logical_resources(2048)
    t = res["toffoli"] * TOFFOLI_TIME_FACTOR * 10e-6
    d = _distance(res["logical_qubits"], t / 1e-6, 1e-3)
    return 20e6 / (res["logical_qubits"] * 2 * (d + 1) ** 2)


_OVERHEAD = _calibrate_overhead()       # routing + magic-state factory overhead multiplier (fitted to the published 20 M qubits)


def shor_resources(kind, bits, p_phys=1e-3, cycle_time_us=1.0, reaction_time_us=10.0):
    """Physical resources of a fault-tolerant Shor attack. kind: 'rsa' | 'ecc'."""
    res = (rsa_logical_resources if kind == "rsa" else ecc_logical_resources)(bits)
    t_s = res["toffoli"] * TOFFOLI_TIME_FACTOR * reaction_time_us * 1e-6
    cycles = t_s / (cycle_time_us * 1e-6)
    d = _distance(res["logical_qubits"], cycles, p_phys)
    out = {"kind": kind, "bits": bits, "logical_qubits": round(res["logical_qubits"]), "toffoli_gates": res["toffoli"],
           "p_phys": p_phys, "cycle_time_us": cycle_time_us, "reaction_time_us": reaction_time_us, "model": res["model"]}
    if d is None:
        out.update(code_distance=None, physical_qubits=None, runtime_hours=None, runtime_days=None,
                   note="physical error rate at or above the surface-code threshold: no finite-overhead attack in this model")
        return out
    out.update(code_distance=d, physical_qubits=res["logical_qubits"] * 2 * (d + 1) ** 2 * _OVERHEAD,
               runtime_hours=t_s / 3600.0, runtime_days=t_s / SECONDS_PER_DAY)
    return out


PUBLISHED_REFERENCES = [
    {"claim": "RSA-2048 in ~8 hours with ~20 million noisy qubits (p=1e-3, 1 us cycle)", "source": "Gidney & Ekera, Quantum 5, 433 (2021)"},
    {"claim": "RSA-2048 in under a week with fewer than 1 million noisy qubits (improved arithmetic and yoked surface codes)",
     "source": "Gidney, 'How to factor 2048 bit RSA integers with less than a million noisy qubits' (2025)"},
    {"claim": "ECDLP on a 256-bit curve: ~2330 logical qubits and ~1.3e11 Toffoli gates", "source": "Roetteler et al., ASIACRYPT 2017"},
]


def classical_strength_bits(alg, bits):
    alg = alg.upper()
    if alg in ("RSA", "DH", "DSA"):
        table = [(1024, 80), (2048, 112), (3072, 128), (7680, 192), (15360, 256)]
        xs, ys = zip(*table)
        return float(np.interp(bits, xs, ys))
    if alg.startswith("EC") or alg in ("ED25519", "X25519", "ED448"):
        return bits / 2.0
    return float(bits)


def quantum_status(alg, bits):
    """-> (status, effective post-quantum security bits, note)."""
    a = alg.upper()
    if a in ("RSA", "DH", "DSA", "ECDSA", "ECDH", "ED25519", "X25519", "ED448", "EC"):
        return "BROKEN_BY_SHOR", 0, "polynomial-time period finding / discrete log on a fault-tolerant quantum computer"
    if a in ("AES", "CHACHA20"):
        eff = bits / 2.0
        return ("SAFE" if eff >= 128 else "WEAKENED"), eff, "Grover search halves the key length"
    if a.startswith("SHA") or a.startswith("HMAC"):
        return ("SAFE" if bits >= 256 else "WEAKENED"), bits / 2.0, "preimage security halved by Grover; collision security unaffected for >= 256-bit digests"
    if a in ("3DES", "SHA1", "MD5", "RC4"):
        return "LEGACY_DEPRECATED", 0, "deprecated irrespective of quantum computers"
    if a in ("ML-KEM", "ML-DSA", "SLH-DSA", "FN-DSA"):
        return "PQC", bits, "NIST post-quantum standard"
    return "UNKNOWN", None, "classify manually"


# ------------------------------------------------------------------------------------------------ inventory / Mosca
DEFAULT_INVENTORY = [
    # name, algorithm, key bits, purpose, shelf-life X (years confidentiality / signature validity), migration time Y, exposure, criticality 1-5
    {"asset": "Internet banking TLS (certificates + ECDHE key exchange)", "algorithm": "ECDH", "bits": 256, "purpose": "key_exchange", "shelf_life_years": 10, "migration_years": 3, "exposure": "internet", "criticality": 5},
    {"asset": "Customer-facing TLS server certificates", "algorithm": "RSA", "bits": 2048, "purpose": "signature", "shelf_life_years": 1, "migration_years": 2, "exposure": "internet", "criticality": 5},
    {"asset": "Payment messaging PKI (SWIFT/RTGS/UPI gateways) signatures", "algorithm": "RSA", "bits": 2048, "purpose": "signature", "shelf_life_years": 10, "migration_years": 4, "exposure": "partner", "criticality": 5},
    {"asset": "HSM master keys and key-wrapping (card PIN, EMV)", "algorithm": "RSA", "bits": 3072, "purpose": "key_transport", "shelf_life_years": 15, "migration_years": 5, "exposure": "internal", "criticality": 5},
    {"asset": "Inter-branch / DC-DR site-to-site VPN (IKEv2 ECDH)", "algorithm": "ECDH", "bits": 384, "purpose": "key_exchange", "shelf_life_years": 15, "migration_years": 2, "exposure": "wan", "criticality": 4},
    {"asset": "Root and issuing CA of internal PKI", "algorithm": "RSA", "bits": 4096, "purpose": "signature", "shelf_life_years": 20, "migration_years": 4, "exposure": "internal", "criticality": 5},
    {"asset": "Code / firmware signing (ATM, POS, mobile app)", "algorithm": "ECDSA", "bits": 256, "purpose": "signature", "shelf_life_years": 12, "migration_years": 3, "exposure": "internet", "criticality": 4},
    {"asset": "KYC / loan documents archive (AES-128 at rest)", "algorithm": "AES", "bits": 128, "purpose": "encryption", "shelf_life_years": 25, "migration_years": 2, "exposure": "archive", "criticality": 4},
    {"asset": "Core banking database encryption (AES-256)", "algorithm": "AES", "bits": 256, "purpose": "encryption", "shelf_life_years": 15, "migration_years": 1, "exposure": "internal", "criticality": 5},
    {"asset": "Mobile banking app key agreement (X25519)", "algorithm": "X25519", "bits": 256, "purpose": "key_exchange", "shelf_life_years": 8, "migration_years": 3, "exposure": "internet", "criticality": 4},
    {"asset": "Legacy interface still using 3DES (ATM network)", "algorithm": "3DES", "bits": 112, "purpose": "encryption", "shelf_life_years": 5, "migration_years": 2, "exposure": "wan", "criticality": 3},
    {"asset": "Audit-log integrity hashing (SHA-256)", "algorithm": "SHA", "bits": 256, "purpose": "hash", "shelf_life_years": 10, "migration_years": 1, "exposure": "internal", "criticality": 3},
]

CRQC_SCENARIOS = {"aggressive": 2030, "central": 2035, "conservative": 2040}      # SCENARIO inputs, not predictions

PQC_REPLACEMENT = {
    "key_exchange": ("ML-KEM-768 (FIPS 203), hybrid with X25519/ECDH during transition", "ML-KEM-1024 for long-lived secrets"),
    "key_transport": ("ML-KEM-1024 (FIPS 203) wrapping + AES-256 key hierarchy", "re-wrap archived DEKs under PQC KEK"),
    "signature": ("ML-DSA-65 (FIPS 204); SLH-DSA (FIPS 205) for roots / firmware needing conservative assumptions", "dual-sign during migration"),
    "encryption": ("AES-256-GCM (already quantum-resistant at 128-bit equivalent)", "re-key AES-128 stores"),
    "hash": ("SHA-384 / SHA3-384 for long-lived integrity", "no urgency for SHA-256"),
}


def mosca_assessment(inventory=None, scenarios=None, current_year=None):
    """Mosca inequality per asset. at_risk = X + Y > Z. HNDL applies to confidentiality (key exchange / transport / archived ciphertext)
    that an adversary can record today; TNFL applies to long-validity signatures that become forgeable."""
    inventory = inventory or DEFAULT_INVENTORY
    scenarios = scenarios or CRQC_SCENARIOS
    cy = current_year or datetime.date.today().year
    rows = []
    for a in inventory:
        status, eff, note = quantum_status(a["algorithm"], a["bits"])
        X, Y = float(a["shelf_life_years"]), float(a["migration_years"])
        per = {}
        for name, year in scenarios.items():
            Z = max(year - cy, 0)
            per[name] = {"Z_years": Z, "margin_years": Z - (X + Y), "at_risk": bool(X + Y > Z)}
        quantum_vuln = status == "BROKEN_BY_SHOR" or (status == "WEAKENED")
        kind = []
        if quantum_vuln and a["purpose"] in ("key_exchange", "key_transport", "encryption") and a["exposure"] in ("internet", "wan", "partner", "archive"):
            kind.append("HNDL")
        if status == "BROKEN_BY_SHOR" and a["purpose"] == "signature":
            kind.append("TNFL")
        central_margin = per.get("central", next(iter(per.values())))["margin_years"]
        urgency = max(0.0, -(central_margin)) if quantum_vuln else 0.0
        score = a["criticality"] * (1.0 + urgency) * (1.5 if kind else 1.0) * (1.0 if quantum_vuln else 0.2)
        repl = PQC_REPLACEMENT.get(a["purpose"], ("review", ""))
        rows.append({**a, "quantum_status": status, "effective_pq_security_bits": eff, "status_note": note,
                     "classical_strength_bits": classical_strength_bits(a["algorithm"], a["bits"]) if status == "BROKEN_BY_SHOR" else None,
                     "threat_class": "+".join(kind) or ("none" if not quantum_vuln else "direct"), "mosca": per, "priority_score": score,
                     "replacement": repl[0], "replacement_note": repl[1]})
    rows.sort(key=lambda r: -r["priority_score"])
    n = len(rows)
    for i, r in enumerate(rows):                            # phase aligned with the RBI Q-SAFE dates
        if r["quantum_status"] not in ("BROKEN_BY_SHOR", "WEAKENED", "LEGACY_DEPRECATED"):
            r["phase"] = "monitor"
        elif i < max(1, math.ceil(0.4 * n)):
            r["phase"] = "Phase 1 (high priority, complete by Dec 2028)"
        else:
            r["phase"] = "Phase 2 (broad adoption by Dec 2029)"
    vuln = [r for r in rows if r["quantum_status"] in ("BROKEN_BY_SHOR", "WEAKENED")]
    return {"current_year": cy, "scenarios": scenarios, "assets": rows,
            "summary": {"assets": n, "quantum_vulnerable": len(vuln),
                        "at_risk_central": sum(1 for r in vuln if r["mosca"].get("central", {}).get("at_risk")),
                        "at_risk_aggressive": sum(1 for r in vuln if r["mosca"].get("aggressive", {}).get("at_risk")),
                        "hndl_exposed": sum(1 for r in rows if "HNDL" in r["threat_class"]),
                        "tnfl_exposed": sum(1 for r in rows if "TNFL" in r["threat_class"])}}


# ------------------------------------------------------------------------------------------------ simulated Shor (repo engine)
def shor_simulator_demo(moduli=(15, 21, 35, 55, 77, 91)):
    out = []
    for N in moduli:
        t = time.time()
        try:
            f = shor.find_factors_via_shor(N, a=2, verbose=False)
        except MemoryError as e:
            f = None
        n_count, n_work = shor.default_n_count(N), N.bit_length()
        out.append({"N": N, "factors": list(f) if f else None, "success": bool(f and f[0] * f[1] == N), "seconds": round(time.time() - t, 3),
                    "counting_qubits": n_count, "work_qubits": n_work, "state_bytes": (2 ** (n_count + n_work)) * 16})
    return out


def simulator_memory_wall(bits_list=(64, 128, 1024, 2048, 3072, 4096)):
    """log10 of the bytes a statevector Shor simulation would need (2 n + n qubits, 16 B per amplitude)."""
    return [{"bits": b, "qubits_simulated": 3 * b, "log10_bytes": (3 * b) * math.log10(2) + math.log10(16),
             "repo_max_supported_N_bits": int(math.log2(shor.max_supported_N() + 1))} for b in bits_list]


# ------------------------------------------------------------------------------------------------ QKD readiness
DEFAULT_BRANCH_LINKS = [
    {"name": "Mumbai HQ <-> Mumbai data centre (metro)", "km": 28},
    {"name": "Mumbai HQ <-> Pune regional hub", "km": 150},
    {"name": "Mumbai HQ <-> Ahmedabad hub", "km": 530},
    {"name": "Mumbai HQ <-> Bengaluru operations", "km": 1060},
    {"name": "Mumbai HQ <-> Delhi disaster-recovery site", "km": 1440},
]


def hop_key_rate_bps(km, rep_rate_hz=1e9, mu=0.5, nu=0.1, alpha=0.2, detector_eff=0.2, dark_count=1e-6):
    ch = Q.FiberChannel(km, alpha, detector_eff=detector_eff, dark_count=dark_count)
    r, _ = Q.rate_decoy(mu, nu, ch)
    return float(r * rep_rate_hz)


def max_usable_span_km(min_rate_bps, rep_rate_hz=1e9, **kw):
    lo, hi = 0.0, 400.0
    if hop_key_rate_bps(1.0, rep_rate_hz, **kw) < min_rate_bps:
        return 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if hop_key_rate_bps(mid, rep_rate_hz, **kw) >= min_rate_bps:
            lo = mid
        else:
            hi = mid
    return lo


def qkd_link_readiness(branch_links=None, n_tunnels=200, key_bits=256, rekey_interval_s=600.0, rep_rate_hz=1e9, min_hop_rate_bps=1e3,
                       alpha=0.2, monte_carlo_check=True, failover_check=True, seed=1):
    branch_links = branch_links or DEFAULT_BRANCH_LINKS
    demand = n_tunnels * key_bits / rekey_interval_s
    span = max_usable_span_km(min_hop_rate_bps, rep_rate_hz, alpha=alpha)
    rows = []
    for L in branch_links:
        km = float(L["km"])
        hops = max(1, math.ceil(km / span)) if span > 0 else None
        seg = km / hops if hops else None
        rate = hop_key_rate_bps(seg, rep_rate_hz, alpha=alpha) if hops else 0.0       # trusted-node relay: end-to-end rate = slowest hop
        direct = hop_key_rate_bps(km, rep_rate_hz, alpha=alpha)
        ratio = rate / demand if demand > 0 else float("inf")
        status = "READY" if ratio >= 10 else "MARGINAL" if ratio >= 1 else "NOT_READY"
        rows.append({"link": L["name"], "fiber_km": km, "loss_db": alpha * km, "unrelayed_key_rate_bps": direct,
                     "trusted_node_hops": hops, "trusted_nodes_required": (hops - 1) if hops else None, "span_km": seg,
                     "end_to_end_key_rate_bps": rate, "demand_bps": demand, "coverage_ratio": ratio, "status": status,
                     "needs_trusted_nodes": bool(hops and hops > 1), "keys_per_minute_256bit": rate * 60 / key_bits})
    out = {"assumptions": {"protocol": "decoy-state BB84 (asymptotic, GLLP + Lo-Ma-Chen bounds)", "rep_rate_hz": rep_rate_hz, "alpha_db_per_km": alpha,
                           "detector_efficiency": 0.2, "dark_count_per_pulse": 1e-6, "tunnels": n_tunnels, "key_bits": key_bits,
                           "rekey_interval_s": rekey_interval_s, "min_hop_rate_bps": min_hop_rate_bps, "usable_span_km": span,
                           "key_demand_bps": demand},
           "links": rows,
           "summary": {"ready": sum(r["status"] == "READY" for r in rows), "marginal": sum(r["status"] == "MARGINAL" for r in rows),
                       "not_ready": sum(r["status"] == "NOT_READY" for r in rows), "total_trusted_nodes": sum(r["trusted_nodes_required"] or 0 for r in rows)},
           "caveats": ["Trusted-node relays are a physical-security liability: every relay site must be hardened and monitored.",
                       "QKD protects key distribution only; national agencies (NSA, NCSC, ANSSI, BSI) recommend PQC as the primary migration path and QKD only as a complement on selected high-assurance links.",
                       "QKD needs authenticated classical channels (information-theoretic MAC or PQC signatures) and dark/dedicated fiber or DWDM isolation."]}
    if monte_carlo_check:
        ref_km = min(30.0, max(r["fiber_km"] for r in rows)) if rows else 30.0
        ch = Q.FiberChannel(ref_km, alpha)
        mc = Q.decoy_session(1_000_000, 0.5, 0.1, channel=ch, seed=seed)
        out["monte_carlo_cross_check"] = {"link_km": ref_km, "analytic_key_per_pulse": float(Q.rate_decoy(0.5, 0.1, ch)[0]),
                                          "monte_carlo_key_per_pulse": float(mc["secret_key_rate_per_pulse"]), "qber_signal": float(mc["qber_signal"]),
                                          "aborted": bool(mc["aborted"])}
    if failover_check:
        try:
            from algorithms.qkd_network_sim import run_scenario
            rep = run_scenario(nodes=6, topology="mesh", loss_db=14.0, bits=256, seed=seed)
            path = rep["baseline"].get("paths", [{}])[0].get("path") if rep["baseline"].get("ok") else None
            cut = (path[0], path[1]) if path and len(path) > 1 else None
            rep2 = run_scenario(nodes=6, topology="mesh", loss_db=14.0, bits=256, cut=cut, seed=seed) if cut else rep
            out["failover_simulation"] = {"topology": "6-site mesh, 14 dB links", "baseline_ok": bool(rep["baseline"].get("ok")),
                                          "cut_link": list(cut) if cut else None,
                                          "after_fiber_cut_ok": bool(rep2.get("after_fault", {}).get("ok")) if cut else None,
                                          "rerouted_path": (rep2.get("after_fault", {}).get("paths", [{}])[0].get("path") if cut and rep2.get("after_fault", {}).get("ok") else None)}
        except Exception as e:                                       # never let the optional simulation break the audit
            out["failover_simulation"] = {"error": f"{type(e).__name__}: {e}"}
    return out


# ------------------------------------------------------------------------------------------------ regulatory matrix
REGULATORY_FRAMEWORKS = [
    {"regime": "RBI Q-SAFE Committee / SETU framework (India)", "status": "Committee recommendations released for public consultation in Dec 2026; not yet binding RBI directions (scope and reporting would be defined by RBI)",
     "requirements": [
         {"id": "RBI-1", "milestone": "Dec 2027", "requirement": "Foundations: board-approved quantum-readiness strategy, accountable executive", "evidence": "org"},
         {"id": "RBI-2", "milestone": "Dec 2027", "requirement": "Cryptographic bill of materials (CBOM) / cryptographic asset inventory", "evidence": "inventory"},
         {"id": "RBI-3", "milestone": "Dec 2028", "requirement": "Migrate high-priority systems to quantum-safe cryptography", "evidence": "plan"},
         {"id": "RBI-4", "milestone": "Dec 2029", "requirement": "Broad adoption of PQC across the institution (legacy databases, external endpoints, archives)", "evidence": "plan"},
         {"id": "RBI-5", "milestone": "ongoing", "requirement": "Quantum risk assessment feeding enterprise risk management", "evidence": "risk"},
         {"id": "RBI-6", "milestone": "ongoing", "requirement": "Vendor / third-party readiness (core banking, payment intermediaries)", "evidence": "org"}]},
    {"regime": "SAMA circular 482021280 'Enhancement of Operational Resilience to Address Quantum Computing Risks' (Saudi Arabia)",
     "status": "In force for SAMA-supervised institutions (issued 27 Aug 2026) per secondary reporting",
     "requirements": [
         {"id": "SAMA-1", "milestone": "31 Dec 2026", "requirement": "Classify / inventory cryptographic assets", "evidence": "inventory"},
         {"id": "SAMA-2", "milestone": "31 Mar 2027", "requirement": "Enterprise-level quantum risk assessment aligned with ERM, with action plans", "evidence": "risk"},
         {"id": "SAMA-3", "milestone": "ongoing", "requirement": "Quantum risk as a standing agenda item of the risk committees (governance)", "evidence": "org"},
         {"id": "SAMA-4", "milestone": "ongoing", "requirement": "Third-party / vendor oversight on the critical path", "evidence": "org"}]},
]

_EVIDENCE_TEXT = {"inventory": "EVIDENCE: asset inventory + classification table in this report",
                  "risk": "EVIDENCE: Mosca / HNDL / TNFL assessment + Shor resource analysis in this report",
                  "plan": "EVIDENCE: phased PQC migration plan in this report",
                  "org": "INSTITUTION ACTION REQUIRED: governance / third-party evidence cannot be produced by software"}


def regulatory_matrix(audit):
    out = []
    for fw in REGULATORY_FRAMEWORKS:
        rows = [{**r, "this_report": _EVIDENCE_TEXT[r["evidence"]], "covered_by_software": r["evidence"] != "org"} for r in fw["requirements"]]
        out.append({"regime": fw["regime"], "status": fw["status"], "requirements": rows,
                    "covered": sum(r["covered_by_software"] for r in rows), "total": len(rows)})
    return out


# ------------------------------------------------------------------------------------------------ top level
def run_audit(inventory=None, branch_links=None, scenarios=None, p_phys_values=(1e-3, 1e-4), cycle_times_us=(1.0, 10.0),
              rsa_bits=(2048, 3072, 4096), ecc_bits=(256, 384, 521), n_tunnels=200, rekey_interval_s=600.0, monte_carlo_check=True,
              failover_check=True, run_shor_demo=True, current_year=None, institution="Sample Bank (illustrative inventory)"):
    t0 = time.time()
    resources = []
    for p in p_phys_values:
        for ct in cycle_times_us:
            for b in rsa_bits:
                resources.append(shor_resources("rsa", b, p, ct))
            for b in ecc_bits:
                resources.append(shor_resources("ecc", b, p, ct))
    base = [r for r in resources if r["p_phys"] == 1e-3 and r["cycle_time_us"] == 1.0]
    mosca = mosca_assessment(inventory, scenarios, current_year)
    qkd = qkd_link_readiness(branch_links, n_tunnels=n_tunnels, rekey_interval_s=rekey_interval_s, monte_carlo_check=monte_carlo_check,
                             failover_check=failover_check)
    audit = {"report": "Quantum-Safe Migration & QKD Inter-Branch Link Readiness Report", "institution": institution, "generated_utc": now_iso(),
             "disclaimer": DISCLAIMER, "calibration": {"overhead_factor": _OVERHEAD, "toffoli_time_factor": TOFFOLI_TIME_FACTOR,
                                                       "surface_code": f"p_L = 0.1 (p/{P_THRESHOLD})^((d+1)/2)", "references": PUBLISHED_REFERENCES},
             "shor_resources": resources, "shor_baseline": base, "risk": mosca, "qkd_readiness": qkd}
    if run_shor_demo:
        audit["shor_simulator_demo"] = shor_simulator_demo()
        audit["simulator_memory_wall"] = simulator_memory_wall()
    audit["regulatory_readiness"] = regulatory_matrix(audit)
    audit["seconds"] = time.time() - t0
    return audit


def audit_markdown(a):
    L = [f"# {a['report']}", "", f"**Institution:** {a['institution']}  ", f"**Generated (UTC):** {a['generated_utc']}  ", "",
         f"> {a['disclaimer']}", "", "## 1. Executive summary", ""]
    s, q = a["risk"]["summary"], a["qkd_readiness"]["summary"]
    rsa = next((r for r in a["shor_baseline"] if r["kind"] == "rsa" and r["bits"] == 2048), None)
    L += [f"* **{s['quantum_vulnerable']} of {s['assets']}** inventoried cryptographic assets are quantum-vulnerable; "
          f"**{s['at_risk_central']}** violate the Mosca inequality under the central scenario ({a['risk']['scenarios'].get('central')}) and "
          f"**{s['at_risk_aggressive']}** under the aggressive scenario ({a['risk']['scenarios'].get('aggressive')}).",
          f"* **{s['hndl_exposed']}** assets are exposed to *harvest-now-decrypt-later* and **{s['tnfl_exposed']}** to *trust-now-forge-later*.",
          ]
    if rsa and rsa.get("physical_qubits"):
        L.append(f"* Breaking RSA-2048 needs about **{fmt(rsa['physical_qubits'])} physical qubits** and **{fmt(rsa['runtime_hours'])} hours** at p=1e-3 / 1 us cycles "
                 f"(calibrated to Gidney & Ekera 2021). No machine of that class exists today; the risk is timing, not present-day breakability.")
    L += [f"* QKD readiness: **{q['ready']} READY**, **{q['marginal']} MARGINAL**, **{q['not_ready']} NOT READY** inter-branch links; "
          f"{q['total_trusted_nodes']} trusted relay sites required in total.", ""]
    L += ["## 2. Shor's algorithm resource estimates", "",
          "Fault-tolerant attack cost (surface code). Physical-qubit overhead is calibrated so that RSA-2048 at p=1e-3 / 1 us reproduces the published ~20 M qubits.", "",
          md_table(a["shor_resources"], ["kind", "bits", "p_phys", "cycle_time_us", "logical_qubits", "code_distance", "physical_qubits", "runtime_hours"],
                   ["Type", "Bits", "p_phys", "Cycle (us)", "Logical qubits", "Distance", "Physical qubits", "Runtime (h)"]), "",
          "Published reference points:", ""] + [f"* {r['claim']} -- *{r['source']}*" for r in a["calibration"]["references"]] + [""]
    if "shor_simulator_demo" in a:
        L += ["### Shor on this simulator (small semiprimes)", "",
              md_table(a["shor_simulator_demo"], ["N", "factors", "success", "counting_qubits", "work_qubits", "seconds"],
                       ["N", "Factors", "Success", "Counting qubits", "Work qubits", "Time (s)"]), "",
              "Statevector simulation cost explodes with key size -- the reason resource *estimation* (above) is the right tool for real key lengths:", "",
              md_table(a["simulator_memory_wall"], ["bits", "qubits_simulated", "log10_bytes"], ["Key bits", "Qubits to simulate", "log10(bytes needed)"]), ""]
    L += ["## 3. Cryptographic inventory risk (Mosca inequality: X + Y > Z)", "",
          f"CRQC arrival years are **scenario inputs** {a['risk']['scenarios']} relative to {a['risk']['current_year']}; X = data shelf-life, Y = migration time.", ""]
    rows = []
    for r in a["risk"]["assets"]:
        rows.append({"asset": r["asset"], "alg": f"{r['algorithm']}-{r['bits']}", "status": r["quantum_status"], "threat": r["threat_class"], "X": r["shelf_life_years"],
                     "Y": r["migration_years"], "central_margin": r["mosca"]["central"]["margin_years"] if "central" in r["mosca"] else None,
                     "phase": r["phase"], "replacement": r["replacement"]})
    L += [md_table(rows, ["asset", "alg", "status", "threat", "X", "Y", "central_margin", "phase", "replacement"],
                   ["Asset", "Algorithm", "Quantum status", "Threat", "X (yr)", "Y (yr)", "Margin, central (yr)", "Phase", "PQC replacement"]), "",
          "Negative margin = the asset is already inside the danger window under that scenario.", ""]
    ka = a["qkd_readiness"]["assumptions"]
    L += ["## 4. QKD inter-branch link readiness", "",
          f"Decoy-state BB84 at {fmt(ka['rep_rate_hz'])} Hz, {ka['alpha_db_per_km']} dB/km, detector efficiency {ka['detector_efficiency']}; key demand "
          f"{ka['tunnels']} tunnels x {ka['key_bits']} bit / {ka['rekey_interval_s']:.0f} s = **{fmt(ka['key_demand_bps'])} bit/s**; usable single-hop span at "
          f">= {fmt(ka['min_hop_rate_bps'])} bit/s is **{fmt(ka['usable_span_km'])} km**.", "",
          md_table(a["qkd_readiness"]["links"], ["link", "fiber_km", "loss_db", "unrelayed_key_rate_bps", "trusted_node_hops", "end_to_end_key_rate_bps", "coverage_ratio", "status"],
                   ["Link", "Fiber (km)", "Loss (dB)", "Unrelayed key rate (bit/s)", "Hops", "End-to-end key rate (bit/s)", "Coverage x demand", "Status"]), ""]
    if "monte_carlo_cross_check" in a["qkd_readiness"]:
        m = a["qkd_readiness"]["monte_carlo_cross_check"]
        L += [f"Cross-check at {m['link_km']:.0f} km: analytic {fmt(m['analytic_key_per_pulse'])} vs Monte-Carlo {fmt(m['monte_carlo_key_per_pulse'])} key bits/pulse (QBER {fmt(m['qber_signal'])}).", ""]
    if "failover_simulation" in a["qkd_readiness"]:
        L += [f"Failover simulation: `{a['qkd_readiness']['failover_simulation']}`", ""]
    L += ["Caveats:", ""] + [f"* {c}" for c in a["qkd_readiness"]["caveats"]] + [""]
    L += ["## 5. Regulatory readiness matrix (RBI Q-SAFE / SAMA 2026-2027)", "",
          "Readiness checklist built from secondary reporting of the documents (verify against primary texts). Dates for RBI are *recommendations* under consultation.", ""]
    for fw in a["regulatory_readiness"]:
        L += [f"### {fw['regime']}", f"*{fw['status']}*  --  software evidence covers {fw['covered']} of {fw['total']} requirements", "",
              md_table(fw["requirements"], ["id", "milestone", "requirement", "this_report"], ["ID", "Milestone", "Requirement", "Status in this report"]), ""]
    L += ["## 6. Recommended migration programme", "",
          "1. **Inventory first** (CBOM): confirm the asset table with discovery tooling; classify by shelf-life and exposure.",
          "2. **Hybrid now**: deploy X25519+ML-KEM-768 hybrids on internet-facing TLS and site-to-site VPN (blocks harvest-now-decrypt-later).",
          "3. **Signatures**: dual-sign with ML-DSA-65 where verifiers can be upgraded; use SLH-DSA for roots and firmware; plan certificate-lifetime reductions.",
          "4. **Symmetric**: move AES-128 archives to AES-256; no change needed for AES-256 / SHA-256 beyond inventory.",
          "5. **QKD only where justified**: dedicated high-assurance links; keep PQC as the primary mechanism.",
          "6. **Governance**: board-approved policy, accountable executive, vendor roadmap clauses, annual re-run of this audit.", ""]
    return "\n".join(L)
