"""
tests/test_api_endpoints.py -- every API endpoint tested individually.

Needs the optional API dependencies:   pip install fastapi httpx pydantic
(`requirements-test.txt` lists httpx). If FastAPI is not installed the tests
print "SKIPPED" instead of failing, because the core engine never needs it.

Each endpoint has its own test function so a failure names the endpoint:
    pytest -q tests/test_api_endpoints.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from fastapi.testclient import TestClient
    from api.main import app
    _client = TestClient(app)
except Exception as _e:                      # fastapi / httpx / pydantic missing
    _client = None
    _WHY = f"{type(_e).__name__}: {_e}"


class SkipTest(Exception):
    """Raised when the optional FastAPI stack is missing (run_tests.py reports it as SKIP)."""


def _c(name):
    if _client is None:
        msg = f"{name}: FastAPI stack not installed ({_WHY}); pip install fastapi httpx"
        if os.environ.get("PYTEST_CURRENT_TEST"):
            import pytest
            pytest.skip(msg)
        raise SkipTest(msg)
    return _client


BELL_GATES = [{"gate": "h", "qubits": [0]}, {"gate": "cnot", "qubits": [0, 1]}]


def test_get_root_lists_endpoints():
    c = _c("GET /")
    r = c.get("/")
    assert r.status_code == 200
    assert "running" in r.json()["status"]
    assert "/run/circuit" in r.json()["endpoints"]


def test_get_system_reports_kernel_and_limits():
    c = _c("GET /system")
    r = c.get("/system")
    assert r.status_code == 200
    j = r.json()
    assert j["backend"] in ("native", "numpy")
    assert j["max_dense_qubits_double"] >= 1 and j["max_dense_qubits_single"] >= j["max_dense_qubits_double"]


def test_get_gates_lists_gate_set():
    c = _c("GET /gates")
    r = c.get("/gates")
    assert r.status_code == 200
    assert "h" in str(r.json()) and "cnot" in str(r.json())


def test_post_run_bell():
    c = _c("POST /run/bell")
    r = c.post("/run/bell")
    assert r.status_code == 200
    res = r.json()["result"]
    assert abs(res["00"] - 0.5) < 1e-9 and abs(res["11"] - 0.5) < 1e-9


def test_post_run_grover_ok_and_range_check():
    c = _c("POST /run/grover")
    r = c.post("/run/grover", json={"n_qubits": 4, "target_index": 9})
    assert r.status_code == 200
    j = r.json()
    assert j["target_index"] == 9 and j["result"]["1001"] > 0.9
    assert c.post("/run/grover", json={"n_qubits": 3, "target_index": 8}).status_code == 400   # out of range
    assert c.post("/run/grover", json={"n_qubits": 99, "target_index": 0}).status_code == 422  # schema limit


def test_post_run_circuit_dense_mps_and_errors():
    c = _c("POST /run/circuit")
    r = c.post("/run/circuit", json={"n_qubits": 2, "gates": BELL_GATES, "shots": 400, "seed": 1})
    assert r.status_code == 200
    j = r.json()
    assert set(j["counts"]) <= {"00", "11"} and sum(j["counts"].values()) == 400
    assert j["gate_count"] == 2 and j["depth"] == 2
    # 100-qubit GHZ must route to MPS and return only all-0 / all-1
    ghz = [{"gate": "h", "qubits": [0]}] + [{"gate": "cnot", "qubits": [i, i + 1]} for i in range(99)]
    r = c.post("/run/circuit", json={"n_qubits": 100, "gates": ghz, "shots": 50, "seed": 2})
    assert r.status_code == 200 and r.json()["backend"] == "mps"
    assert set(r.json()["counts"]) <= {"0" * 100, "1" * 100}
    # bad gate name -> 400 ; shots above cap -> 422
    assert c.post("/run/circuit", json={"n_qubits": 1, "gates": [{"gate": "nope", "qubits": [0]}]}).status_code == 400
    assert c.post("/run/circuit", json={"n_qubits": 1, "gates": [], "shots": 10 ** 7}).status_code == 422


def test_post_run_circuit_with_noise_profile():
    c = _c("POST /run/circuit (noise)")
    r = c.post("/run/circuit", json={"n_qubits": 2, "gates": BELL_GATES, "shots": 200, "seed": 3,
                                      "noise_profile": "superconducting"})
    assert r.status_code == 200
    assert 0.0 < r.json()["fidelity_vs_ideal"] <= 1.0


def test_post_optimize_removes_cancelling_gates():
    c = _c("POST /optimize")
    gates = [{"gate": "h", "qubits": [0]}, {"gate": "h", "qubits": [0]}, {"gate": "x", "qubits": [1]}]
    r = c.post("/optimize", json={"n_qubits": 2, "gates": gates})
    assert r.status_code == 200
    j = r.json()
    assert j["gates_before"] == 3 and j["gates_after"] == 1


def test_post_run_shor():
    c = _c("POST /run/shor")
    r = c.post("/run/shor", json={"N": 15, "a": 2})
    assert r.status_code == 200
    assert sorted(r.json()["factors"]) == [3, 5]
    assert c.post("/run/shor", json={"N": 1000}).status_code == 422


def test_post_qkd_bb84_detects_eavesdropper():
    c = _c("POST /qkd/bb84")
    clean = c.post("/qkd/bb84", json={"num_qubits": 600, "seed": 5}).json()
    assert clean["eavesdropper_detected"] is False and clean["qber"] < 0.05
    eve = c.post("/qkd/bb84", json={"num_qubits": 600, "eavesdropper": True, "seed": 5}).json()
    assert eve["eavesdropper_detected"] is True and eve["qber"] > 0.15
    assert c.post("/qkd/bb84", json={"num_qubits": 1}).status_code == 422


def test_post_network_teleport():
    c = _c("POST /network/teleport")
    r = c.post("/network/teleport", json={"theta": 1.2, "phi": 0.5, "seed": 1})
    assert r.status_code == 200
    assert r.json()["fidelity_vs_original"] > 0.999999


def test_post_network_entanglement_swap():
    c = _c("POST /network/entanglement-swap")
    r = c.post("/network/entanglement-swap", params={"seed": 1})
    assert r.status_code == 200 and isinstance(r.json(), dict) and r.json()


def test_post_network_superdense_all_four_messages():
    c = _c("POST /network/superdense-coding")
    for b0 in (0, 1):
        for b1 in (0, 1):
            r = c.post("/network/superdense-coding", json={"bit0": b0, "bit1": b1, "seed": 1})
            assert r.status_code == 200
            assert r.json()["match"] is True and list(r.json()["recovered_bits"]) == [b0, b1]
    assert c.post("/network/superdense-coding", json={"bit0": 2, "bit1": 0}).status_code == 422


def test_post_qml_train_xor():
    c = _c("POST /qml/train")
    r = c.post("/qml/train", json={"dataset": "xor", "restarts": 3, "iters": 120, "seed": 0})
    assert r.status_code == 200
    assert r.json()["accuracy"] == 1.0
    assert c.post("/qml/train", json={"dataset": "nope"}).status_code == 400


def test_post_run_qec_cycle_and_monte_carlo():
    c = _c("POST /run/qec")
    r = c.post("/run/qec", json={"code": "bit", "error_qubit": 1, "theta": 1.0})
    assert r.status_code == 200
    assert r.json()["fidelity"] > 0.999999 and r.json()["corrected_qubit"] == 1
    r = c.post("/run/qec", json={"code": "phase", "p_physical": 0.05, "trials": 100})
    assert r.status_code == 200
    assert 0.0 <= r.json()["logical_error_rate"] <= 1.0 and abs(r.json()["theory"] - 0.00725) < 1e-9
    assert c.post("/run/qec", json={"code": "bogus"}).status_code == 400
