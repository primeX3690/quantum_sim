"""Hardening audit, part 2: API / algorithms / chemistry / web demo / build tooling."""
import os
import time

import numpy as np
import pytest

import build_cpp


# ---- build_cpp: stale binaries -------------------------------------------------
def test_build_cpp_removes_only_stale_binaries(tmp_path, monkeypatch):
    native = tmp_path / "native"
    cpp = tmp_path / "native_cpp"
    native.mkdir(); cpp.mkdir()
    (native / "qkernels.c").write_text("//")
    (native / "qk_impl.h").write_text("//")
    old, fresh = native / "libqkernels_linux.so", native / "libqkernels_win32.dll"
    marker = native / "libqkernels_linux.so.failed"
    for f in (old, fresh, marker):
        f.write_text("x")
    t = time.time()
    os.utime(native / "qkernels.c", (t - 100, t - 100)); os.utime(native / "qk_impl.h", (t - 100, t - 100))
    os.utime(old, (t - 1000, t - 1000)); os.utime(fresh, (t, t))
    monkeypatch.setattr(build_cpp, "NATIVE_C", str(native)); monkeypatch.setattr(build_cpp, "NATIVE_CPP", str(cpp))
    monkeypatch.setattr(build_cpp, "HERE", str(tmp_path))
    monkeypatch.setattr(build_cpp, "_kernel_dirs", lambda: [str(native)])
    removed = build_cpp.clean_stale_native(log=lambda *_: None)
    assert {os.path.basename(p) for p in removed} == {old.name, marker.name}
    assert fresh.exists()
    build_cpp.clean_stale_native(force=True, log=lambda *_: None)
    assert not fresh.exists()


def test_header_edit_marks_kernel_library_stale():
    """qk_impl.h is part of the kernel source: editing only the header must invalidate the library."""
    import inspect
    from core_engine import kernels
    assert "qk_impl.h" in inspect.getsource(kernels._load)


# ---- OpenQASM / Pauli parser limits ----------------------------------------------
def test_pauli_parser_rejects_huge_register():
    from chemistry.pauli import PauliSum
    with pytest.raises(ValueError):
        PauliSum.from_string("1.0 Z999999999")
    with pytest.raises(ValueError):
        PauliSum.from_string("1e999 Z0")
    with pytest.raises(ValueError):
        PauliSum(0)


# ---- algorithms -------------------------------------------------------------------
def test_shor_does_not_report_trivial_factors():
    from algorithms.shor import find_factors_via_shor
    assert find_factors_via_shor(15, a=15, verbose=False) == (3, 5)      # base a multiple of N used to return (1, 15)
    assert find_factors_via_shor(21, a=7, verbose=False) == (3, 7)
    with pytest.raises(ValueError):
        find_factors_via_shor(3, a=2, verbose=False)


def test_qaoa_inputs_validated_before_allocation():
    from algorithms import qaoa
    with pytest.raises(ValueError):
        qaoa.maxcut([(0, 10 ** 9)])
    with pytest.raises(ValueError):
        qaoa.maxcut([(0, 0)])
    with pytest.raises(ValueError):
        qaoa.maxcut([(-1, 2)])
    with pytest.raises(ValueError):
        qaoa.tsp([[0, 1, 1], [1, 0, float("nan")], [1, 1, 0]])
    with pytest.raises(ValueError):
        qaoa.unit_commitment([1, 2], [0, 5], 3)
    assert qaoa.tsp(np.zeros((4, 4))).meta["penalty"] >= 1.0


def test_decoy_parameters_validated():
    from algorithms import qkd_suite as Q
    with pytest.raises(ValueError):
        Q.decoy_session(100_000, mu=0.3, nu=0.3)          # mu == nu: division by zero in the LMC bound
    with pytest.raises(ValueError):
        Q.decoy_session(100_000, p_signal=0.7, p_decoy=0.4)


def test_surface_code_limits():
    from algorithms.surface_code import SurfaceCode, run_memory_experiment
    for bad in (2, 4, 3.0 + 0.5, 101, True):
        with pytest.raises(ValueError):
            SurfaceCode(bad)
    with pytest.raises(ValueError):
        SurfaceCode(5).matching_graph(10 ** 6)
    with pytest.raises(ValueError):
        run_memory_experiment(3, 3, 0.01, 10, max_exact=40)
    with pytest.raises(ValueError):
        run_memory_experiment(3, 3, 2.0, 10)


def test_qec_helpers_validate_inputs():
    from algorithms.error_correction import monte_carlo_logical_error, run_qec_cycle
    with pytest.raises(ValueError):
        run_qec_cycle(1.0, error_qubit=3)                       # ancilla, not a data qubit
    with pytest.raises(ValueError):
        monte_carlo_logical_error(0.1, trials=0)


def test_grover_iteration_and_memory_limits(monkeypatch):
    from algorithms.grover_search import grover_statevector
    with pytest.raises(ValueError):
        grover_statevector(4, 3, 10 ** 12)
    monkeypatch.setenv("QCORE_MAX_MEM_GB", "0.0001")
    with pytest.raises(MemoryError):
        grover_statevector(20, 3, 1)


# ---- web demo ---------------------------------------------------------------------
def test_webapp_input_checks():
    from webapp import demo_logic as L
    for bad in (7.9, True, float("inf"), "x"):
        with pytest.raises(ValueError):
            L._check_int("shots", bad, 1, 100)
    with pytest.raises(ValueError):
        L.run_teleport(float("nan"), 0.0)


def test_webapp_rejects_negative_content_length():
    import http.client, threading
    from webapp import serve
    srv = serve.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
        c.putrequest("POST", "/api/circuit"); c.putheader("Content-Length", "-1"); c.endheaders()
        assert c.getresponse().status == 400                     # used to block forever in rfile.read(-1)
    finally:
        srv.shutdown()


# ---- REST API ---------------------------------------------------------------------
@pytest.fixture
def client():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


def test_api_rejects_oversized_and_non_finite_requests(client):
    r = client.post("/v3/optimize/qaoa", json={"problem": "maxcut", "edges": [[0, 10 ** 9]]})
    assert r.status_code == 400
    r = client.post("/v3/optimize/qaoa", json={"problem": "tsp", "distances": [[0] * 400 for _ in range(400)]})
    assert r.status_code == 400
    assert client.post("/qml/train", json={"dataset": "circle", "points": 200, "layers": 4, "restarts": 20,
                                           "iters": 2000}).status_code == 400
    assert client.post("/network/teleport", content='{"theta": NaN}',
                       headers={"content-type": "application/json"}).status_code == 422
    assert client.post("/run/shor", json={"N": 15, "a": 15}).json()["factors"] == [3, 5]


def test_api_key_protects_compute_routes(client, monkeypatch):
    monkeypatch.setenv("QCORE_API_KEY", "s3cret")
    assert client.post("/run/bell").status_code == 401
    assert client.post("/run/bell", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/").status_code == 200                    # health/root stays open


def test_job_queue_is_bounded_and_listing_is_thread_safe(monkeypatch):
    import threading
    from fastapi import HTTPException
    from api import v3
    monkeypatch.setattr(v3, "MAX_JOBS_PENDING", 3)
    gate = threading.Event()
    for _ in range(3):
        v3.submit("t", gate.wait, 5)
    with pytest.raises(HTTPException) as e:
        v3.submit("t", lambda: 1)
    assert e.value.status_code == 429
    errors = []

    def spam():
        try:
            for _ in range(200):
                v3.list_jobs()
        except Exception as ex:                                   # "dictionary changed size during iteration"
            errors.append(ex)
    ts = [threading.Thread(target=spam) for _ in range(4)]
    [t.start() for t in ts]
    gate.set()
    [t.join() for t in ts]
    assert not errors
