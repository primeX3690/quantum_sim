"""v3 REST API + dashboard page + job queue + export + API-key auth. Skipped when FastAPI/httpx are absent."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._skip import skip

try:
    from fastapi.testclient import TestClient
    from api.main import app
    _client = TestClient(app)
except Exception as _e:                                    # fastapi / httpx missing
    _client, _WHY = None, f"{type(_e).__name__}: {_e}"

BELL = 'OPENQASM 3;include "stdgates.inc";qubit[2] q;bit[2] c;h q[0];cx q[0],q[1];c=measure q;'


def _c():
    if _client is None:
        skip("FastAPI stack not installed: " + _WHY)
    return _client


def _wait(c, job, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        j = c.get(f"/jobs/{job['job_id']}").json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_status_and_dashboard_page():
    c = _c()
    s = c.get("/v3/status").json()
    assert s["version"] and "cpp_core" in s["backends"] and s["limits"]["max_pulses"] > 0
    r = c.get("/dashboard")
    assert r.status_code == 200 and "<title>my_quantum_core dashboard</title>" in r.text and "/v3/qasm/run" in r.text
    assert "https://" not in r.text.replace("https://www.w3.org", "")               # no external assets / CDN


def test_qasm_run_ideal_noisy_and_errors():
    c = _c()
    r = c.post("/v3/qasm/run", json={"qasm": BELL, "shots": 1000, "seed": 1}).json()
    assert set(r["counts"]) == {"00", "11"} and r["n_qubits"] == 2
    n = c.post("/v3/qasm/run", json={"qasm": BELL, "shots": 1000, "seed": 1, "noise": {"profile": "noisy_nisq"}}).json()
    assert n["backend"].startswith("kraus") and 0.7 < n["fidelity_to_ideal"] < 1 and len(n["counts"]) > 2
    custom = c.post("/v3/qasm/run", json={"qasm": BELL, "shots": 500, "noise": {"depolarizing_2q": 0.05, "readout_p01": 0.02}}).json()
    assert sum(custom["counts"].values()) == 500
    bad = c.post("/v3/qasm/run", json={"qasm": "OPENQASM 3;qubit q;foo q;"})
    assert bad.status_code == 400 and "unknown gate" in bad.json()["detail"]
    assert c.post("/v3/qasm/run", json={"qasm": BELL, "shots": 10 ** 7}).status_code == 422
    assert c.post("/v3/qasm/run", json={"qasm": "x" * 300_000}).status_code == 422


def test_qasm_export_and_noise_profiles():
    c = _c()
    out = c.post("/v3/qasm/export", json={"n_qubits": 2, "gates": [{"gate": "h", "qubits": [0]}, {"gate": "cnot", "qubits": [0, 1]}]}).json()
    assert "cx q[0], q[1];" in out["qasm"]
    assert "noisy_nisq" in c.get("/v3/noise/profiles").json()


def test_qkd_endpoints():
    c = _c()
    r = c.post("/v3/qkd/run", json={"protocol": "e91", "pulses": 200000}).json()
    assert r["chsh_violated"] is True
    d = c.post("/v3/qkd/run", json={"protocol": "decoy", "pulses": 500000, "channel": {"km": 40}}).json()
    assert d["secret_key_rate_per_pulse"] > 0 and "_alice_key" not in str(d)
    curve = c.get("/v3/qkd/curve?protocol=decoy&max_km=100&points=5").json()
    assert curve["key_per_pulse"][0] > curve["key_per_pulse"][-1] > 0
    assert c.post("/v3/qkd/run", json={"protocol": "bb84", "pulses": 10 ** 9}).status_code == 422
    assert c.post("/v3/qkd/run", json={"protocol": "nope", "pulses": 100000}).status_code == 400
    sat = c.post("/v3/qkd/run", json={"protocol": "decoy", "pulses": 1000000, "channel": {"type": "satellite"}}).json()
    assert sat["loss_db"] > 5
    m = c.post("/v3/qkd/mitm", json={"authenticated": True, "pulses": 600000}).json()
    assert m["attack_detected"] is True


def test_chemistry_endpoints_and_job_download():
    c = _c()
    assert "H2_0.7350" in c.get("/v3/chemistry/molecules").json()["cached"]
    j = _wait(c, c.post("/v3/chemistry/vqe", json={"molecule": "LiH"}).json())
    assert j["status"] == "done" and j["result"]["chemical_accuracy"] is True
    csv_text = c.get(f"/jobs/{j['id']}/download?format=csv").text
    assert csv_text.startswith("key,value") and "energy," in csv_text
    assert c.get(f"/jobs/{j['id']}/download?format=json").json()["molecule"] == "LIH"
    assert c.get("/jobs/doesnotexist").status_code == 404
    assert c.post("/v3/chemistry/vqe", json={"molecule": "Xe2"}).status_code == 400
    h = c.post("/v3/chemistry/hamiltonian", json={"hamiltonian": "0.7 Z0 Z1 + 0.5 X0 + 0.3 X1", "trotter_time": 1.0}).json()
    assert h["n_terms"] == 3 and h["trotter_order2_infidelity"] < h["trotter_order1_infidelity"]
    assert c.post("/v3/chemistry/hamiltonian", json={"hamiltonian": "0.5 Q0"}).status_code == 400


def test_materials_and_optimisation_jobs():
    c = _c()
    j = _wait(c, c.post("/v3/materials/dmrg", json={"model": "heisenberg", "n": 10, "chi": 16, "sweeps": 4}).json())
    assert j["status"] == "done" and abs(j["result"]["energy"] - j["result"]["exact_energy_ed"]) < 1e-6
    assert c.post("/v3/materials/dmrg", json={"model": "heisenberg", "n": 100000}).status_code == 422
    q = _wait(c, c.post("/v3/optimize/qaoa", json={"problem": "maxcut", "p": 2, "edges": [[0, 1], [1, 2], [2, 3], [3, 0]]}).json())
    assert q["status"] == "done" and q["result"]["found_optimum"] is True
    big = c.post("/v3/optimize/qaoa", json={"problem": "maxcut", "edges": [[i, i + 1] for i in range(30)]})
    assert big.status_code == 400 and "limit" in big.json()["detail"]
    assert c.post("/v3/optimize/qaoa", json={"problem": "tsp"}).status_code == 400


def test_export_csv_endpoint():
    c = _c()
    r = c.post("/v3/export/csv", json={"result": {"a": 1, "counts": {"00": 5, "01": 3, "10": 2, "11": 1, "xx": 1, "yy": 2, "zz": 3}}})
    assert r.status_code == 200 and "a,1" in r.text and "# counts" in r.text


def test_api_key_is_enforced_when_configured():
    c = _c()
    os.environ["QCORE_API_KEY"] = "secret-key"
    try:
        assert c.get("/v3/status").status_code == 401
        assert c.get("/v3/status", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/v3/status", headers={"X-API-Key": "secret-key"}).status_code == 200
        assert c.get("/jobs").status_code == 401
    finally:
        del os.environ["QCORE_API_KEY"]
    assert c.get("/v3/status").status_code == 200
