"""
python -m verticals.run_demo [--suite all|banking|biopharma] [--profile quick|standard] [--out reports/verticals] [--seed 0] [--no-qaoa]

Runs the commercial solution packs end to end and writes client-ready proof reports (JSON + Markdown):
    banking_crypto_risk_audit.{json,md}      Quantum-Safe Migration & QKD Inter-Branch Link Readiness Report
    banking_portfolio_credit.{json,md}       Portfolio QAOA / bSB Sharpe comparison + credit-default amplitude estimation
    biopharma_drug_vqe.{json,md}             Ligand-fragment binding energy, noisy dissociation curves, hardware-profile sweep
    biopharma_protein_folding.{json,md}      HP protein folding + docking / virtual screening with QAOA
    verticals_summary.{json,md}              One-page executive index with the headline numbers
The same functions back POST /api/v3/verticals/banking and /api/v3/verticals/biopharma.
"""
import argparse
import os
import sys
import time

from verticals.common import write_report, jsonable, now_iso, DISCLAIMER, fmt

PROFILES = {"quick": dict(trials=20, sb_steps=600, scale=False, shor=True, mc=False, folding_n=8, qaoa_layers=1, dock_p=1, noisy_points=3),
            "standard": dict(trials=60, sb_steps=1500, scale=True, shor=True, mc=True, folding_n=10, qaoa_layers=2, dock_p=3, noisy_points=10)}
FOLD_SEQS = {8: "HPHPPHHP", 10: "HPHPPHHPHH"}


def run_banking(profile="standard", seed=0, run_qaoa=True, out_dir=None, institution=None, inventory=None, branch_links=None, n_assets=12, budget=None):
    from verticals.banking import crypto_risk_audit as C, portfolio_qaoa as P
    cfg = PROFILES[profile]
    t0 = time.time()
    audit = C.run_audit(inventory=inventory, branch_links=branch_links, monte_carlo_check=cfg["mc"], failover_check=True, run_shor_demo=cfg["shor"],
                        institution=institution or "Sample Bank (illustrative inventory)")
    market = P.generate_market(min(max(n_assets, 6), 20), seed=7 + seed)
    sel = P.solve_portfolio(market, budget=budget, qaoa_layers=cfg["qaoa_layers"], run_qaoa=run_qaoa, seed=seed, sb_steps=cfg["sb_steps"],
                            qaoa_restarts=2 if profile == "quick" else 3, qaoa_maxiter=40 if profile == "quick" else 80)
    scale = P.scale_test_quantum_inspired(seed=seed + 3, sb_steps=cfg["sb_steps"]) if cfg["scale"] else None
    credit = P.credit_risk_amplitude_estimation(trials=cfg["trials"], seed=seed + 1)
    data = {"suite": "banking_financial_security", "profile": profile, "generated_utc": now_iso(), "crypto_risk_audit": audit,
            "portfolio_selection": sel, "portfolio_scale_test": scale, "credit_default_amplitude_estimation": credit, "seconds": time.time() - t0}
    md_audit = C.audit_markdown(audit)
    md_port = P.portfolio_markdown(sel, scale, credit)
    if out_dir:
        write_report("banking_crypto_risk_audit", audit, md_audit, out_dir)
        write_report("banking_portfolio_credit", {k: data[k] for k in ("portfolio_selection", "portfolio_scale_test", "credit_default_amplitude_estimation")}, md_port, out_dir)
    return data, {"crypto_risk_audit": md_audit, "portfolio_credit": md_port}


def run_biopharma(profile="standard", seed=0, run_qaoa=True, out_dir=None, sequence=None, noise_profile="ionq_forte_enterprise"):
    from verticals.biopharma import drug_vqe as D, protein_folding_qaoa as F
    cfg = PROFILES[profile]
    t0 = time.time()
    be = D.binding_energy("water_hf_complex", "water", "hf", ncas=4)
    dists = [0.5, 0.735, 1.0, 1.5, 2.2] if cfg["noisy_points"] <= 3 or profile == "quick" else None
    if profile == "quick":
        dists = [0.5, 0.735, 1.5]
    curve = D.dissociation_curve("H2", distances=dists, noise_profile=noise_profile)
    sweep = D.noise_profile_sweep()
    lih = D.dissociation_curve("LiH", distances=[1.0, 1.595, 2.3, 3.0]) if profile == "standard" else None
    drug = {"binding": be, "dissociation_H2": curve, "noise_sweep": sweep, "dissociation_LiH_noiseless": lih}
    seq = sequence or FOLD_SEQS[cfg["folding_n"]]
    fold = F.run_biopharma_folding(seq, p=cfg["qaoa_layers"] + (1 if profile == "standard" else 0), dock_p=cfg["dock_p"], run_qaoa=run_qaoa, seed=seed)
    data = {"suite": "biopharma_drug_discovery", "profile": profile, "generated_utc": now_iso(), "drug_vqe": drug, "protein_folding_docking": fold, "seconds": time.time() - t0}
    md_drug = D.drug_markdown(drug)
    if lih:
        md_drug += "\n## 4. LiH dissociation (noiseless VQE, 10 qubits)\n\n" + "\n".join(
            f"* R = {r['R_angstrom']:.3f} A: exact {r['e_exact']:.6f} Ha, VQE {r['e_vqe']:.6f} Ha (error {r['vqe_error_mHa']:.2e} mHa)" for r in lih["points"]) + "\n"
    md_fold = F.folding_markdown(fold)
    if out_dir:
        write_report("biopharma_drug_vqe", drug, md_drug, out_dir)
        write_report("biopharma_protein_folding", fold, md_fold, out_dir)
    return data, {"drug_vqe": md_drug, "protein_folding": md_fold}


def summary_markdown(bank, bio):
    L = ["# Vertical solution packs -- executive summary", "", f"Generated {now_iso()}", "", f"> {DISCLAIMER}", ""]
    if bank:
        a, s = bank["crypto_risk_audit"], bank["portfolio_selection"]
        c = bank["credit_default_amplitude_estimation"]
        rsa = next((r for r in a["shor_baseline"] if r["kind"] == "rsa" and r["bits"] == 2048), {})
        L += ["## Banking & Financial Security Suite", "",
              f"* RSA-2048 break cost (Gidney-Ekera calibrated): {fmt(rsa.get('physical_qubits'))} physical qubits, {fmt(rsa.get('runtime_hours'))} h.",
              f"* {a['risk']['summary']['quantum_vulnerable']}/{a['risk']['summary']['assets']} inventoried assets quantum-vulnerable; {a['risk']['summary']['at_risk_central']} breach the Mosca inequality (central scenario).",
              f"* QKD readiness: {a['qkd_readiness']['summary']['ready']} ready / {a['qkd_readiness']['summary']['marginal']} marginal / {a['qkd_readiness']['summary']['not_ready']} not ready links.",
              f"* Portfolio: {s['n_assets']} assets, best method Sharpe " + ", ".join(f"{r['method']} {fmt(r['sharpe_in_sample'])}" for r in s['results'] if r['kind'] in ('quantum_simulated', 'quantum_inspired', 'classical_exact')) + ".",
              f"* Credit risk QAE: expected-loss error {fmt(c['expected_loss_qae']['rel_error_pct'])} %, {fmt(c['expected_loss_qae']['comparison']['rmse_ratio_classical_over_quantum'])}x lower RMSE than Monte Carlo at equal oracle queries.", ""]
    if bio:
        d, f = bio["drug_vqe"], bio["protein_folding_docking"]["folding"]
        b = d["binding"]
        L += ["## Bio-Pharma & Drug Discovery Suite", "",
              f"* H2O...HF binding: Hartree-Fock {fmt(b['binding_hartree_fock_kcal_mol'])} kcal/mol (CAS/VQE {fmt(b['binding_vqe_kcal_mol'])} is NOT size-consistent, see report); VQE reproduces the exact active-space energy of each fragment to < {fmt(max(abs(v['vqe_error_mHa']) for v in b['fragments'].values()))} mHa.",
              f"* H2 curve under `{d['dissociation_H2']['noise_profile']}` noise: mean |error| {fmt(d['dissociation_H2'].get('mean_abs_noisy_error_mHa'))} mHa raw -> {fmt(d['dissociation_H2'].get('mean_abs_zne_error_mHa'))} mHa after zero-noise extrapolation.",
              f"* HP folding `{f['sequence']}`: exact optimum {fmt(f['exact_ground_state']['contacts'])} contacts (DFS-verified)" + (f"; QAOA found optimum: {fmt(f['qaoa']['found_optimum'])}, {fmt(f['qaoa']['enhancement_over_random'])}x over random." if 'qaoa' in f else "."), ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m verticals.run_demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--suite", choices=["all", "banking", "biopharma"], default="all")
    ap.add_argument("--profile", choices=list(PROFILES), default="standard")
    ap.add_argument("--out", default="reports/verticals")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-qaoa", action="store_true", help="skip the QAOA simulations (fast)")
    a = ap.parse_args(argv)
    bank = bio = None
    t0 = time.time()
    if a.suite in ("all", "banking"):
        print("[banking]  crypto-risk audit, portfolio QAOA / bSB, credit-risk amplitude estimation ...", flush=True)
        bank, _ = run_banking(a.profile, a.seed, not a.no_qaoa, a.out)
        print(f"           done in {bank['seconds']:.1f} s", flush=True)
    if a.suite in ("all", "biopharma"):
        print("[biopharma] VQE binding energy, noisy dissociation, protein folding, docking ...", flush=True)
        bio, _ = run_biopharma(a.profile, a.seed, not a.no_qaoa, a.out)
        print(f"           done in {bio['seconds']:.1f} s", flush=True)
    md = summary_markdown(bank, bio)
    jp, mp = write_report("verticals_summary", {"banking": bank and {k: v for k, v in bank.items() if k in ("profile", "seconds")}, "biopharma": bio and {k: v for k, v in bio.items() if k in ("profile", "seconds")}},
                          md, a.out)
    print(f"reports written to {os.path.abspath(a.out)}  (open {os.path.basename(mp)} first)   total {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
