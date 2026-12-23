"""
main.py -- FastAPI wrapper for my_quantum_core.
Run with:  uvicorn api.main:app --reload
Docs at http://localhost:8000/docs

Endpoints
  POST /run/bell      quick Bell-state demo
  POST /run/grover    Grover search
  POST /run/circuit   ANY circuit (JSON gate list), statevector / mps / noisy
  POST /run/shor      factor N with simulated Shor
  POST /run/qec       ancilla-syndrome error-correction cycle / Monte Carlo
  GET  /gates         list supported gates
All inputs are validated and size-capped so the server cannot be asked to
allocate unbounded memory.
"""
from typing import List, Optional
import sys
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat
from fastapi import Depends

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_engine.statevector import QuantumState
from core_engine.circuit import QuantumCircuit, GATE_SPEC
from algorithms.grover_search import run_grover, optimal_iterations

app = FastAPI(title="my_quantum_core API", version="3.1")


from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc):
    """FastAPI echoes the rejected value back in its 422 body; a NaN/Infinity there is not valid JSON and
    turned every non-finite input into an HTTP 500. Report location and reason only."""
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": [str(x) for x in e.get("loc", ())], "msg": e.get("msg", ""), "type": e.get("type", "")}
        for e in exc.errors()]})

from api.v3 import router as _v3_router, jobs_router as _jobs_router, compat_router as _v3_compat_router, require_key  # noqa: E402
app.include_router(_v3_router)
app.include_router(_v3_compat_router)       # same v3 routes under /api/v3 (verticals, quantum memory, quantum repeater)
app.include_router(_jobs_router)


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    """No-code web dashboard (single static page, no external assets)."""
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "webapp", "static", "dashboard.html"))

MAX_SHOTS = 100_000
MAX_GATES = 20_000
MAX_QML_WORK = 20_000_000


class GroverRequest(BaseModel):
    n_qubits: int = Field(ge=1, le=20)
    target_index: int = Field(ge=0)


class GateModel(BaseModel):
    gate: str
    qubits: List[int]
    params: List[FiniteFloat] = []


class CircuitRequest(BaseModel):
    n_qubits: int = Field(ge=1, le=500)
    gates: List[GateModel]
    shots: int = Field(default=1024, ge=1, le=MAX_SHOTS)
    backend: str = "auto"
    seed: Optional[int] = None
    max_bond_dim: Optional[int] = Field(default=None, ge=1, le=1024)
    noise_profile: Optional[str] = None   # ideal | superconducting | noisy_nisq | ibm_fez | ibm_marrakesh | ionq_forte_enterprise | qpiai_indus_25q
    noise_method: str = "auto"            # auto | density | trajectory
    trajectories: Optional[int] = Field(default=None, ge=1, le=500)
    precision: str = "double"             # double | single (complex64)
    optimize: bool = False                # run the peephole optimizer first


class QKDRequest(BaseModel):
    num_qubits: int = Field(default=400, ge=10, le=20000)
    eavesdropper: bool = False
    sample_fraction: float = Field(default=0.5, ge=0.05, le=0.95)
    seed: Optional[int] = None


class TeleportRequest(BaseModel):
    theta: FiniteFloat = 1.0
    phi: FiniteFloat = 0.0
    seed: Optional[int] = None


class SuperdenseRequest(BaseModel):
    bit0: int = Field(ge=0, le=1)
    bit1: int = Field(ge=0, le=1)
    seed: Optional[int] = None


class QMLTrainRequest(BaseModel):
    dataset: str = "xor"                  # xor | circle
    points: int = Field(default=16, ge=4, le=200)
    layers: int = Field(default=1, ge=1, le=4)
    restarts: int = Field(default=6, ge=1, le=20)
    iters: int = Field(default=150, ge=10, le=2000)
    seed: int = 0

    def work(self):
        """Parameter-shift cost: restarts * iters * (2 * 4 * layers) circuit evaluations per data point."""
        return self.restarts * self.iters * 8 * self.layers * (4 if self.dataset == "xor" else self.points)


class ShorRequest(BaseModel):
    N: int = Field(ge=4, le=255)
    a: int = Field(default=2, ge=2)


class QECRequest(BaseModel):
    code: str = "bit"
    error_qubit: Optional[int] = Field(default=None, ge=0, le=2)
    theta: FiniteFloat = 1.0
    p_physical: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    trials: int = Field(default=300, ge=1, le=5000)


@app.get("/")
def root():
    return {"status": "my_quantum_core API is running", "version": "3.1",
            "endpoints": ["/run/bell", "/run/grover", "/run/circuit", "/run/shor",
                          "/run/qec", "/optimize", "/system", "/gates",
                          "/qkd/bb84", "/network/teleport",
                          "/network/entanglement-swap", "/network/superdense-coding",
                          "/qml/train", "/dashboard", "/v3/status", "/v3/qasm/run", "/v3/noise/profiles",
                          "/v3/qkd/run", "/v3/qkd/curve", "/v3/qkd/mitm", "/v3/chemistry/vqe", "/v3/materials/dmrg",
                          "/v3/optimize/qaoa", "/api/v3/verticals/banking", "/api/v3/verticals/biopharma",
                          "/api/v3/quantum-memory/simulate", "/api/v3/quantum-repeater/network", "/jobs/{id}"]}


@app.post("/optimize", dependencies=[Depends(require_key)])
def optimize_endpoint(req: CircuitRequest):
    """Peephole-optimize a circuit without running it: returns the reduced
    gate list and before/after gate count + depth."""
    from core_engine.optimizer import optimize_circuit
    try:
        qc = QuantumCircuit.from_dict(req.model_dump() if hasattr(req, "model_dump") else req.dict())
        opt, stats = optimize_circuit(qc)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))
    return {**stats, "circuit": opt.to_dict()}


@app.get("/system", dependencies=[Depends(require_key)])
def system():
    """Which kernel backend is active and how many qubits fit right now."""
    import numpy as np
    from core_engine import kernels
    from core_engine.circuit import dense_limit
    return {**kernels.info(), "max_dense_qubits_double": dense_limit(),
            "max_dense_qubits_single": dense_limit(np.complex64)}


@app.get("/gates", dependencies=[Depends(require_key)])
def gates():
    return {g: {"qubits": nq, "params": npar} for g, (nq, npar) in GATE_SPEC.items()}


@app.post("/run/bell", dependencies=[Depends(require_key)])
def run_bell():
    qs = QuantumState(n_qubits=2)
    qs.apply_h(0)
    qs.apply_cnot(0, 1)
    return {"result": qs.measure_probabilities_dict()}


@app.post("/run/grover", dependencies=[Depends(require_key)])
def run_grover_endpoint(req: GroverRequest):
    if req.target_index >= 2 ** req.n_qubits:
        raise HTTPException(400, "target_index out of range for n_qubits")
    iters = optimal_iterations(req.n_qubits)
    try:
        result = run_grover(n_qubits=req.n_qubits, target_index=req.target_index, iterations=iters)
    except MemoryError as e:
        raise HTTPException(413, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"target_index": req.target_index, "iterations_used": iters, "result": result}


@app.post("/run/circuit", dependencies=[Depends(require_key)])
def run_circuit(req: CircuitRequest):
    if len(req.gates) > MAX_GATES:
        raise HTTPException(400, f"too many gates (max {MAX_GATES})")
    try:
        qc = QuantumCircuit.from_dict(req.model_dump() if hasattr(req, "model_dump") else req.dict())
        noise = None
        if req.noise_profile:
            from noise_channel.pulse_noise import PulseNoiseModel
            noise = PulseNoiseModel.from_profile(req.noise_profile)
        res = qc.run(shots=req.shots, backend=req.backend, seed=req.seed,
                     max_bond_dim=req.max_bond_dim, noise=noise,
                     noise_method=req.noise_method, trajectories=req.trajectories,
                     precision=req.precision, optimize=req.optimize)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))
    except MemoryError as e:
        raise HTTPException(413, str(e))
    res["depth"] = qc.depth()
    res["gate_count"] = len(qc)
    return res


@app.post("/run/shor", dependencies=[Depends(require_key)])
def run_shor(req: ShorRequest):
    from algorithms.shor import find_factors_via_shor
    try:
        f = find_factors_via_shor(req.N, a=req.a, verbose=False)
    except MemoryError as e:
        raise HTTPException(413, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"N": req.N, "factors": list(f) if f else None}


@app.post("/qkd/bb84", dependencies=[Depends(require_key)])
def qkd_bb84(req: QKDRequest):
    """BB84 quantum key distribution. Set eavesdropper=true to see a real
    intercept-resend attack raise the QBER and get detected."""
    from algorithms.qkd_bb84 import simulate_bb84
    return simulate_bb84(num_qubits=req.num_qubits, eavesdropper=req.eavesdropper,
                         sample_fraction=req.sample_fraction, seed=req.seed)


@app.post("/network/teleport", dependencies=[Depends(require_key)])
def network_teleport(req: TeleportRequest):
    from algorithms.quantum_networking import teleport
    return teleport(req.theta, req.phi, seed=req.seed)


@app.post("/network/entanglement-swap", dependencies=[Depends(require_key)])
def network_entanglement_swap(seed: Optional[int] = None):
    from algorithms.quantum_networking import entanglement_swap
    return entanglement_swap(seed=seed)


@app.post("/network/superdense-coding", dependencies=[Depends(require_key)])
def network_superdense(req: SuperdenseRequest):
    from algorithms.quantum_networking import superdense_coding
    return superdense_coding(req.bit0, req.bit1, seed=req.seed)


@app.post("/qml/train", dependencies=[Depends(require_key)])
def qml_train(req: QMLTrainRequest):
    """Train the toy variational quantum classifier on XOR or a small
    circle-boundary dataset."""
    from algorithms.qml_classifier import train_classifier, XOR_X, XOR_Y, make_circle_dataset
    if req.work() > MAX_QML_WORK:
        raise HTTPException(400, f"requested training is too large ({req.work():,} circuit evaluations, max {MAX_QML_WORK:,}); "
                                 "reduce restarts, iters, layers or points")
    if req.dataset not in ("xor", "circle"):
        raise HTTPException(400, "dataset must be 'xor' or 'circle'")
    X, y = (XOR_X, XOR_Y) if req.dataset == "xor" else make_circle_dataset(n=req.points, seed=req.seed)
    return train_classifier(X=X, y=y, layers=req.layers, restarts=req.restarts,
                            iters=req.iters, seed=req.seed)


@app.post("/run/qec", dependencies=[Depends(require_key)])
def run_qec(req: QECRequest):
    from algorithms.error_correction import run_qec_cycle, monte_carlo_logical_error
    if req.code not in ("bit", "phase"):
        raise HTTPException(400, "code must be 'bit' or 'phase'")
    if req.p_physical is not None:
        return monte_carlo_logical_error(req.p_physical, trials=req.trials,
                                         code=req.code, theta=req.theta)
    return run_qec_cycle(req.theta, req.error_qubit, req.code)
