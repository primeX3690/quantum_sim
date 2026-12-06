"""tests/test_webapp.py -- web demo: logic layer + the real stdlib HTTP server on a free port."""
import json
import os
import sys
import threading
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from webapp import demo_logic as L          # noqa: E402
from webapp.serve import make_server        # noqa: E402


def test_logic_bell_and_ghz_mps():
    r = L.run_circuit_text(L.PRESETS["Bell state"], 400, 1)
    assert {c["bits"] for c in r["counts"]} <= {"00", "11"} and r["backend"] == "statevector"
    r = L.run_circuit_text(L.PRESETS["GHZ (100 qubits, uses MPS)"], 100, 1)
    assert r["backend"] == "mps" and r["max_bond_dim"] == 2 and r["mps_memory_kib"] < 20


def test_logic_rejects_bad_input_with_readable_errors():
    for bad, frag in (("", "empty"), ("foo 0", "unknown gate"), ("h", "bad arguments"), ("cnot 0 x", "integers"),
                      ("h 0\n" * 2000, "too long")):
        try:
            L.run_circuit_text(bad)
            raise AssertionError("should have failed: " + bad[:10])
        except ValueError as e:
            assert frag in str(e), (frag, str(e))
    for kw in ({"shots": 0}, {"shots": 10 ** 9}, {"backend": "gpu"}, {"seed": "x"}):
        try:
            L.run_circuit_text("h 0", **kw)
            raise AssertionError("should have failed " + str(kw))
        except ValueError:
            pass


def test_logic_qkd_and_teleport():
    assert L.run_qkd(600, True, 5)["eavesdropper_detected"] is True
    clean = L.run_qkd(600, False, 5)
    assert clean["eavesdropper_detected"] is False and clean["key_preview"]
    assert L.run_teleport(1.2, 0.5, 1)["fidelity"] > 0.999999


def _req(base, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    rq = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(rq, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_server_end_to_end():
    srv = make_server("127.0.0.1", 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        code, body = _req(base, "/")
        assert code == 200 and b"my_quantum_core" in body
        code, body = _req(base, "/api/presets")
        assert code == 200 and "Bell state" in json.loads(body)["presets"]
        assert _req(base, "/api/system")[0] == 200
        code, body = _req(base, "/api/circuit", {"text": "h 0\ncnot 0 1", "shots": 200})
        assert code == 200 and json.loads(body)["n_qubits"] == 2
        code, body = _req(base, "/api/circuit", {"text": "zzz 0"})
        assert code == 400 and "unknown gate" in json.loads(body)["error"]
        assert _req(base, "/api/qkd", {"qubits": 400, "eavesdropper": True})[0] == 200
        assert _req(base, "/api/teleport", {"theta": 1, "phi": 0})[0] == 200
        assert _req(base, "/nope")[0] == 404
        # malformed JSON must be a clean 400, never a 500 / traceback
        rq = urllib.request.Request(base + "/api/circuit", data=b"{not json", headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(rq, timeout=10)
            raise AssertionError("expected 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
