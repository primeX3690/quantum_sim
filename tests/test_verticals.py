"""Vertical packs: banking (crypto-risk audit, portfolio QAOA / bSB, credit amplitude estimation) and bio-pharma (VQE, HP folding, docking), CLI + REST."""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from verticals.banking import crypto_risk_audit as C, portfolio_qaoa as P
from verticals.biopharma import drug_vqe as D, protein_folding_qaoa as F


# ------------------------------------------------------------------------------------------------ banking
def test_shor_resources_reproduce_published_headlines():
    r = C.shor_resources("rsa", 2048)
    assert 15e6 < r["physical_qubits"] < 25e6 and 6.5 < r["runtime_hours"] < 9.5 and r["code_distance"] in (27, 29)
    assert r["logical_qubits"] == 6189                                                    # 3n + 0.002 n lg n
    e = C.shor_resources("ecc", 256)
    assert e["logical_qubits"] == 2330 and 1.2e11 < e["toffoli_gates"] < 1.4e11            # Roetteler et al.
    assert C.shor_resources("rsa", 4096)["physical_qubits"] > r["physical_qubits"]
    assert C.shor_resources("rsa", 2048, p_phys=2e-2)["physical_qubits"] is None           # above threshold
    assert C.shor_resources("rsa", 2048, p_phys=1e-4)["physical_qubits"] < r["physical_qubits"]


def test_quantum_status_and_mosca():
    assert C.quantum_status("RSA", 2048)[0] == "BROKEN_BY_SHOR" and C.quantum_status("AES", 128)[0] == "WEAKENED" and C.quantum_status("AES", 256)[0] == "SAFE"
    m = C.mosca_assessment(current_year=2026)
    by = {a["asset"]: a for a in m["assets"]}
    kx = next(a for a in m["assets"] if a["purpose"] == "key_exchange" and a["exposure"] == "internet")
    assert "HNDL" in kx["threat_class"] and kx["mosca"]["central"]["at_risk"]
    assert m["summary"]["quantum_vulnerable"] >= 7 and m["assets"][0]["priority_score"] >= m["assets"][-1]["priority_score"]
    aes256 = next(a for a in m["assets"] if a["algorithm"] == "AES" and a["bits"] == 256)
    assert aes256["phase"] == "monitor"


def test_qkd_readiness_and_regulatory_matrix():
    q = C.qkd_link_readiness(monte_carlo_check=False, failover_check=False)
    assert q["assumptions"]["usable_span_km"] > 20
    short, long = q["links"][0], q["links"][-1]
    assert short["trusted_node_hops"] == 1 and long["trusted_node_hops"] > 1 and long["needs_trusted_nodes"]
    assert all(r["status"] in ("READY", "MARGINAL", "NOT_READY") for r in q["links"])
    assert short["unrelayed_key_rate_bps"] > long["unrelayed_key_rate_bps"]
    m = C.regulatory_matrix({})
    assert {fw["regime"].split()[0] for fw in m} == {"RBI", "SAMA"} and all(fw["covered"] < fw["total"] for fw in m)


def test_audit_report_end_to_end():
    a = C.run_audit(monte_carlo_check=False, failover_check=False, run_shor_demo=True)
    md = C.audit_markdown(a)
    assert "Quantum-Safe Migration & QKD Inter-Branch Link Readiness Report" in md and "SAMA" in md and "RBI" in md and "Mosca" in md
    assert all(r["success"] for r in a["shor_simulator_demo"] if r["N"] in (15, 21, 35))
    json.dumps(__import__("verticals.common", fromlist=["jsonable"]).jsonable(a))


def test_portfolio_methods_agree_with_exact_optimum():
    s = P.solve_portfolio(P.generate_market(10, seed=3), budget=3, qaoa_layers=2, sb_steps=500, qaoa_restarts=2, qaoa_maxiter=50)
    by = {r["method"]: r for r in s["results"]}
    ex = by["exact_qubo_enumeration"]
    for m in ("simulated_bifurcation", "qaoa_p2", "greedy_local_search"):          # nothing can beat the exact optimum; heuristics stay close to it
        assert ex["qubo_energy"] - 1e-9 <= by[m]["qubo_energy"] <= ex["qubo_energy"] + 0.25 * abs(ex["qubo_energy"]) + 0.1, m
    assert by["qaoa_p2"]["n_selected"] == 3
    assert s["qaoa"]["approximation_ratio"] > 0.8 and s["improvements"]
    w = P.max_sharpe_weights(*[s_ for s_ in (np.array([.1, .12, .08]), np.eye(3) * .04 + .01, .03)])
    assert abs(sum(w.values()) - 1) < 1e-9 and min(w.values()) >= -1e-12


def test_amplitude_estimation_exactness_and_advantage():
    cp = P.CreditPortfolio.sample(8, seed=2)
    p, unit = cp.loss_distribution(7)
    assert abs(p.sum() - 1) < 1e-12 and (p >= 0).all()
    mc = cp.monte_carlo(200000, 1).mean()
    assert abs(float(p @ (np.arange(len(p)) * unit)) - mc) < 0.03 * mc + 0.02
    ae = P.AmplitudeEstimator(p, np.arange(len(p)) / (len(p) - 1))
    assert ae.verify_rotation() < 1e-10                                                   # Grover operator == rotation by 2 theta
    cmp_ = ae.compare_with_monte_carlo(trials=40, seed=3)
    assert cmp_["rmse_ratio_classical_over_quantum"] > 2
    out = P.credit_risk_amplitude_estimation(cp, 7, trials=20)
    assert out["expected_loss_qae"]["rel_error_pct"] < 3 and abs(out["var_via_qae_bisection"]["level_error"]) <= 3


# ------------------------------------------------------------------------------------------------ bio-pharma
def test_xyz_and_json_hamiltonian_io():
    atoms, c = D.read_xyz(os.path.join(D.DATA_DIR, "h2o.xyz"))
    assert [a[0] for a in atoms] == ["O", "H", "H"]
    try:
        D.read_xyz("3\ncomment\nO 0 0 0\n")
    except ValueError:
        pass
    else:
        raise AssertionError("short XYZ must be rejected")
    p = D.load_hamiltonian_json(os.path.join(D.DATA_DIR, "example_pauli_hamiltonian.json"))
    v, r = D.solve_ground_state(p)
    assert abs(r["energy"] - p.fci_energy) < 1e-6 and p.n_qubits == 4
    with tempfile.TemporaryDirectory() as d:
        path = D.export_pauli_json(p, os.path.join(d, "h.json"))
        q = D.load_hamiltonian_json(path)
        assert len(q.hamiltonian) == len(p.hamiltonian)
    try:
        D.load_hamiltonian_json({"n_qubits": 2, "terms": [["XX", 1 + 1j]]})
    except ValueError:
        pass
    else:
        raise AssertionError("non-Hermitian Hamiltonian must be rejected")


def test_binding_energy_pipeline_vqe_matches_exact_active_space():
    b = D.binding_energy("water_hf_complex", "water", "hf", ncas=4)
    for k, v in b["fragments"].items():
        assert abs(v["vqe_error_mHa"]) < 1e-2, k
    assert abs(b["vqe_vs_exact_kcal_mol"]) < 1e-2 and -20 < b["binding_hartree_fock_kcal_mol"] < 0 and b["size_consistent"] is False


def test_noisy_circuit_energy_is_exact_when_noiseless_and_zne_helps():
    p = D._molecule("H2", 0.735)
    v, r = D.solve_ground_state(p)
    assert abs(D.noisy_energy(v, r["params"], "ideal") - r["energy"]) < 1e-9
    nz = D.noisy_vqe_point(p, r["params"], v, "ibm_fez")
    assert nz["raw"] > p.fci_energy and abs(nz["zne_linear"] - p.fci_energy) < abs(nz["raw"] - p.fci_energy)
    qc3 = D.ansatz_circuit(v, r["params"], fold=3, singles=True)
    assert D.circuit_stats(qc3)["two_qubit_gates"] == 3 * D.circuit_stats(D.ansatz_circuit(v, r["params"], singles=True))["two_qubit_gates"]


def test_dissociation_curve_has_physical_shape():
    c = D.dissociation_curve("H2", distances=[0.5, 0.6, 0.735, 0.9, 1.5, 2.2])
    ex = [r["e_exact"] for r in c["points"]]
    assert ex[2] == min(ex) and ex[-1] > ex[2] and 0.65 < c["equilibrium_bond_angstrom"] < 0.85
    assert c["max_vqe_error_mHa"] < 1e-3 and 40 < c["dissociation_energy_exact_kcal_mol"] < 140


def test_hp_folding_encoding_matches_independent_dfs():
    for seq in ("HPHPPHHP", "HHPHPHHH"):
        hp = F.HPFolding(seq)
        e = hp.energy_vector()
        dfs = hp.dfs_exact()
        assert abs(e.min() - dfs["ground_energy"]) < 1e-9
        i = int(np.argmin(e))
        bits = format(i, f"0{hp.n_qubits}b")
        assert abs(hp.energy_of_bits(bits) - e[i]) < 1e-9
    try:
        F.HPFolding("HPXH")
    except ValueError:
        pass
    else:
        raise AssertionError


def test_qaoa_folding_beats_random_and_docking_ranks_ligands():
    r = F.fold_protein("HPHPPHHP", p=2, restarts=2, maxiter=50)
    assert r["qaoa"]["enhancement_over_random"] > 1 and r["qaoa"]["valid_fold"] and r["dfs_cross_check"]["agrees_with_vector"]
    coords = [tuple(c) for c in r["best_fold"]["coords"]]
    rows = F.virtual_screen(coords, r["sequence"], {"HH": "HH", "PP": "PP"}, p=1, run_qaoa=False)
    assert rows[0]["rank"] == 1 and rows[0]["exact_energy"] <= rows[-1]["exact_energy"]
    d = F.dock_ligand(coords, r["sequence"], "HH", "chain", p=2, run_qaoa=True, restarts=2, maxiter=40)
    assert d["valid_poses"] > 0 and d["qaoa"]["optimum_probability"] >= d["qaoa"]["uniform_probability"] * 0.5


# ------------------------------------------------------------------------------------------------ CLI / API
def test_run_demo_cli_writes_json_and_markdown():
    from verticals import run_demo
    with tempfile.TemporaryDirectory() as d:
        assert run_demo.main(["--profile", "quick", "--out", d, "--suite", "all", "--no-qaoa"]) == 0
        files = set(os.listdir(d))
        for n in ("banking_crypto_risk_audit", "banking_portfolio_credit", "biopharma_drug_vqe", "biopharma_protein_folding", "verticals_summary"):
            assert n + ".json" in files and n + ".md" in files, n
        json.load(open(os.path.join(d, "verticals_summary.json")))
        assert "Executive summary" in open(os.path.join(d, "banking_crypto_risk_audit.md")).read()


def test_vertical_and_quantum_endpoints():
    from tests._skip import skip
    try:
        from fastapi.testclient import TestClient
        from api.main import app
    except Exception as e:
        skip(f"FastAPI stack not installed: {e}")
    c = TestClient(app)
    r = c.post("/api/v3/verticals/banking", json={"profile": "quick", "run_qaoa": False, "include_markdown": True})
    assert r.status_code == 200 and "crypto_risk_audit" in r.json()["data"] and "Quantum-Safe" in r.json()["markdown"]["crypto_risk_audit"]
    r = c.post("/api/v3/verticals/biopharma", json={"profile": "quick", "run_qaoa": False})
    assert r.status_code == 200 and r.json()["data"]["drug_vqe"]["binding"]["fragments"]
    assert c.post("/v3/verticals/biopharma", json={"sequence": "HPXZ"}).status_code == 422
    assert c.post("/api/v3/verticals/banking", json={"profile": "weird"}).status_code == 422
    r = c.post("/api/v3/quantum-memory/simulate", json={"platform": "nv_diamond", "overrides": {"t2_s": 0.5}})
    assert r.status_code == 200 and r.json()["platform"]["T2_s"] == 0.5 and r.json()["max_kraus_vs_analytic_error"] < 1e-9
    assert c.post("/api/v3/quantum-memory/simulate", json={"platform": "nv_diamond", "overrides": {"bogus": 1}}).status_code == 400
    r = c.post("/api/v3/quantum-repeater/network", json={"scenario": "distillation", "f_in": 0.75})
    assert r.status_code == 200 and r.json()["F_out"] > 0.98
    r = c.post("/api/v3/quantum-repeater/network", json={"scenario": "chain", "total_km": 200, "segments": 4, "trials": 20, "memory": "trapped_ion_cavity"})
    assert r.status_code == 200 and r.json()["result"]["secret_key_rate_bps"] >= 0 and "baseline" in r.json()["result"]
    assert c.post("/api/v3/quantum-repeater/network", json={"scenario": "fiber_route", "src": "Delhi", "dst": "Delhi"}).status_code == 400


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
