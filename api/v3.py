"""
api/v3.py -- v3 REST API: OpenQASM, hardware-style noise, QKD, chemistry, materials, optimisation,
background jobs and CSV/JSON export. Mounted by api/main.py.

Security / operations
  * API key: set QCORE_API_KEY and every /v3 and /jobs route requires header  X-API-Key: <key>.
    Unset = open (fine for localhost; do NOT expose an open server to the internet).
  * Hard caps on every size parameter (qubits, shots, pulses, chain length, bond dimension ...),
    overridable by env vars (QCORE_MAX_PULSES, QCORE_MAX_SITES, QCORE_WORKERS).
  * Long calculations (VQE, DMRG, QAOA, large QKD) run as background jobs: POST returns a job id,
    poll GET /jobs/{id}. Jobs live in memory (lost on restart) and run in a bounded thread pool;
    a job already running cannot be force-killed (documented limitation).
"""
import csv
import hmac
import io
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

MAX_PULSES = int(os.environ.get("QCORE_MAX_PULSES", 5_000_000))
MAX_SITES = int(os.environ.get("QCORE_MAX_SITES", 200))
WORKERS = int(os.environ.get("QCORE_WORKERS", 2))
MAX_QASM_BYTES = 200_000
MAX_JOBS_KEPT = 200
MAX_JOBS_PENDING = int(os.environ.get("QCORE_MAX_PENDING", 50))     # queued + running; beyond this POSTs get HTTP 429


def require_key(x_api_key: Optional[str] = Header(default=None)):
    key = os.environ.get("QCORE_API_KEY")
    if key and not (x_api_key and hmac.compare_digest(x_api_key, key)):
        raise HTTPException(401, "missing or invalid X-API-Key")


router = APIRouter(prefix="/v3", dependencies=[Depends(require_key)], tags=["v3"])
jobs_router = APIRouter(prefix="/jobs", dependencies=[Depends(require_key)], tags=["jobs"])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def clean(o):
    """Make any result JSON-safe: numpy -> python, drop private (_underscore) keys, tuples -> lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def to_csv(result) -> str:
    """Flatten a result dict: scalars -> key,value rows; a `counts`/`histogram` dict or any list of
    equal-length numbers/dicts -> its own table section."""
    out = io.StringIO()
    w = csv.writer(out)
    scalars, tables = [], []

    def walk(prefix, v):
        if isinstance(v, dict):
            if v and all(isinstance(x, (int, float)) for x in v.values()) and len(v) > 6:
                tables.append((prefix, [["key", "value"]] + [[k, x] for k, x in v.items()]))
            else:
                for k, x in v.items():
                    walk(f"{prefix}.{k}" if prefix else str(k), x)
        elif isinstance(v, list):
            if v and all(isinstance(x, dict) for x in v):
                cols = sorted({k for x in v for k in x})
                tables.append((prefix, [cols] + [[x.get(c) for c in cols] for x in v]))
            elif v and all(isinstance(x, (int, float)) for x in v) and len(v) > 4:
                tables.append((prefix, [["index", "value"]] + [[i, x] for i, x in enumerate(v)]))
            else:
                scalars.append((prefix, json.dumps(v)))
        else:
            scalars.append((prefix, v))

    walk("", result)
    w.writerow(["key", "value"])
    for k, v in scalars:
        w.writerow([k, v])
    for name, rows in tables:
        w.writerow([])
        w.writerow([f"# {name}"])
        w.writerows(rows)
    return out.getvalue()


def _bad(e):
    raise HTTPException(400, str(e))


# ---------------------------------------------------------------------------
# job store
# ---------------------------------------------------------------------------
_pool = ThreadPoolExecutor(max_workers=WORKERS)
_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def submit(kind: str, fn, *args, **kw) -> Dict[str, Any]:
    jid = uuid.uuid4().hex[:12]
    with _jobs_lock:                                            # the pool queue is unbounded: refuse instead of growing forever
        pending = sum(1 for r in _jobs.values() if r["status"] in ("queued", "running"))
    if pending >= MAX_JOBS_PENDING:
        raise HTTPException(429, f"too many unfinished jobs ({pending}); retry later")
    rec = {"id": jid, "kind": kind, "status": "queued", "submitted": time.time(), "result": None, "error": None}
    with _jobs_lock:
        _jobs[jid] = rec
        if len(_jobs) > MAX_JOBS_KEPT:                         # drop oldest finished jobs
            for old in sorted(_jobs, key=lambda k: _jobs[k]["submitted"]):
                if _jobs[old]["status"] in ("done", "error") and len(_jobs) > MAX_JOBS_KEPT:
                    del _jobs[old]

    def run():
        with _jobs_lock:
            rec["status"], rec["started"] = "running", time.time()
        try:
            result = clean(fn(*args, **kw))
            with _jobs_lock:
                rec["result"], rec["status"] = result, "done"
        except BaseException as e:                              # surfaced to the client, never crashes the pool (MemoryError too)
            with _jobs_lock:
                rec["error"], rec["status"] = f"{type(e).__name__}: {e}", "error"
        with _jobs_lock:
            rec["finished"] = time.time()

    _pool.submit(run)
    return {"job_id": jid, "status": "queued", "poll": f"/jobs/{jid}"}


@jobs_router.get("/{job_id}")
def get_job(job_id: str):
    with _jobs_lock:
        rec = _jobs.get(job_id)
    if rec is None:
        raise HTTPException(404, "unknown job id (jobs are kept in memory and cleared on restart)")
    out = {k: v for k, v in dict(rec).items() if k != "result"}
    if rec["status"] == "done":
        out["result"] = rec["result"]
    return out


@jobs_router.get("/{job_id}/download")
def download_job(job_id: str, format: str = Query("json", pattern="^(json|csv)$")):
    with _jobs_lock:
        rec = _jobs.get(job_id)
    if rec is None:
        raise HTTPException(404, "unknown job id")
    if rec["status"] != "done":
        raise HTTPException(409, f"job is {rec['status']}")
    if format == "csv":
        return Response(to_csv(rec["result"]), media_type="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=job_{job_id}.csv"})
    return Response(json.dumps(rec["result"], indent=2), media_type="application/json",
                    headers={"Content-Disposition": f"attachment; filename=job_{job_id}.json"})


@jobs_router.get("")
def list_jobs():
    with _jobs_lock:                                            # was iterated unlocked: RuntimeError while a job was being added
        snapshot = [dict(r) for r in _jobs.values()]
    return [{k: v for k, v in r.items() if k != "result"} for r in sorted(snapshot, key=lambda r: -r["submitted"])]


class ExportRequest(BaseModel):
    result: Dict[str, Any]


@router.post("/export/csv")
def export_csv(req: ExportRequest):
    return Response(to_csv(clean(req.result)), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=result.csv"})


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------
@router.get("/status")
def status():
    from core_engine import kernels, cpp_backend, cuda_backend
    feats = {"c_kernels": kernels.info(), "cpp_core": cpp_backend.info(), "cuda": cuda_backend.info()}
    try:
        import pyscf  # noqa: F401
        feats["pyscf"] = True
    except ImportError:
        feats["pyscf"] = False
    return {"version": "3.1", "workers": WORKERS, "auth_required": bool(os.environ.get("QCORE_API_KEY")),
            "limits": {"max_pulses": MAX_PULSES, "max_sites": MAX_SITES, "max_qasm_bytes": MAX_QASM_BYTES},
            "backends": feats}


# ---------------------------------------------------------------------------
# OpenQASM + noise
# ---------------------------------------------------------------------------
class NoiseSpec(BaseModel):
    profile: Optional[str] = None                      # ideal | ibm_fez | ibm_marrakesh | ionq_forte_enterprise | qpiai_indus_25q | noisy_nisq (ibm_like/ionq_like = aliases)
    depolarizing_1q: Optional[float] = Field(default=None, ge=0, le=0.3)   # average gate error
    depolarizing_2q: Optional[float] = Field(default=None, ge=0, le=0.5)
    t1_us: Optional[float] = Field(default=None, gt=0)
    t2_us: Optional[float] = Field(default=None, gt=0)
    t_1q_ns: Optional[float] = Field(default=None, ge=0)
    t_2q_ns: Optional[float] = Field(default=None, ge=0)
    readout_p01: Optional[float] = Field(default=None, ge=0, le=0.5)
    readout_p10: Optional[float] = Field(default=None, ge=0, le=0.5)
    method: str = "auto"                               # auto | density | trajectory
    trajectories: Optional[int] = Field(default=None, ge=1, le=500)


def build_noise(spec: Optional[NoiseSpec]):
    if spec is None:
        return None, "auto", None
    from noise_channel import kraus as K
    try:
        m = K.NoiseModel.from_profile(spec.profile) if spec.profile else K.NoiseModel("custom")
        if spec.depolarizing_1q:
            m.add_gate_error(K.depolarizing_from_gate_error(spec.depolarizing_1q, 1), gates=["h", "x", "y", "sx", "rx", "ry", "u3"])
        if spec.depolarizing_2q:
            m.add_gate_error(K.depolarizing_from_gate_error(spec.depolarizing_2q, 2), gates=["cnot", "cz", "swap", "cphase", "iswap"])
        if spec.t1_us:
            m.set_relaxation(spec.t1_us, spec.t2_us or spec.t1_us)
        if spec.t_1q_ns is not None or spec.t_2q_ns is not None:
            m.set_durations(spec.t_1q_ns, spec.t_2q_ns)
        if spec.readout_p01 is not None:
            m.set_readout_error(spec.readout_p01, spec.readout_p10)
    except (ValueError, KeyError) as e:
        _bad(e)
    return m, spec.method, spec.trajectories


class QasmRunRequest(BaseModel):
    qasm: str = Field(max_length=MAX_QASM_BYTES)
    shots: int = Field(default=1024, ge=1, le=100_000)
    seed: Optional[int] = None
    backend: str = "auto"
    max_bond_dim: Optional[int] = Field(default=None, ge=1, le=1024)
    params: Dict[str, float] = {}
    noise: Optional[NoiseSpec] = None


@router.post("/qasm/run")
def qasm_run(req: QasmRunRequest):
    """Execute an OpenQASM 2.0/3.0 program (optionally under a noise model). Counts use Qiskit bit order."""
    from qasm import QasmError, parse
    try:
        prog = parse(req.qasm, req.params)
        noise, method, traj = build_noise(req.noise)
        kw = {"noise": noise, "noise_method": method, "trajectories": traj} if noise else {"backend": req.backend, "max_bond_dim": req.max_bond_dim}
        res = dict(prog.circuit.run(shots=req.shots, seed=req.seed, **kw))
    except QasmError as e:
        _bad(e)
    except (ValueError, KeyError) as e:
        _bad(e)
    except MemoryError as e:
        raise HTTPException(413, str(e))
    qc_counts = res["counts"]
    res["qubit_counts"] = qc_counts
    res["counts"] = prog.counts_from_qubit_counts(qc_counts)
    res.pop("probabilities_before_readout", None)
    res.update(n_qubits=prog.circuit.n_qubits, gate_count=len(prog.circuit), depth=prog.circuit.depth(),
               qasm_version=prog.version, measured_bits=prog.n_clbits)
    return clean(res)


class QasmExportRequest(BaseModel):
    n_qubits: int = Field(ge=1, le=500)
    gates: List[Dict[str, Any]]


@router.post("/qasm/export")
def qasm_export(req: QasmExportRequest):
    """JSON gate list -> OpenQASM 3.0 text."""
    from core_engine.circuit import QuantumCircuit
    from qasm import dumps
    try:
        qc = QuantumCircuit.from_dict({"n_qubits": req.n_qubits, "gates": req.gates})
        return {"qasm": dumps(qc)}
    except (ValueError, KeyError) as e:
        _bad(e)


@router.get("/noise/profiles")
def noise_profiles():
    from noise_channel.kraus import PRESETS
    return {k: {kk: (None if (isinstance(vv, float) and not np.isfinite(vv)) else vv) for kk, vv in v.items()}
            for k, v in PRESETS.items()}


# ---------------------------------------------------------------------------
# QKD
# ---------------------------------------------------------------------------
class ChannelSpec(BaseModel):
    type: str = "fiber"                                # fiber | satellite
    km: float = Field(default=20, ge=0, le=1000)
    alpha_db_per_km: float = Field(default=0.2, ge=0, le=5)
    detector_eff: Optional[float] = Field(default=None, gt=0, le=1)
    dark_count: Optional[float] = Field(default=None, ge=0, le=0.1)
    misalignment: Optional[float] = Field(default=None, ge=0, le=0.2)
    altitude_km: float = Field(default=500, ge=200, le=40000)
    zenith_deg: float = Field(default=30, ge=0, le=75)
    daytime: bool = False
    tx_aperture_m: float = Field(default=0.3, gt=0, le=5)
    rx_aperture_m: float = Field(default=1.2, gt=0, le=10)


def build_channel(c: ChannelSpec):
    from algorithms import qkd_suite as Q
    kw = {k: v for k, v in (("detector_eff", c.detector_eff), ("misalignment", c.misalignment)) if v is not None}
    if c.type == "fiber":
        ch = Q.FiberChannel(c.km, c.alpha_db_per_km, **kw, **({"dark_count": c.dark_count} if c.dark_count is not None else {}))
    elif c.type == "satellite":
        ch = Q.SatelliteChannel(daytime=c.daytime, altitude_km=c.altitude_km, zenith_deg=c.zenith_deg,
                                tx_aperture_m=c.tx_aperture_m, rx_aperture_m=c.rx_aperture_m, **kw)
        if c.dark_count is not None:
            ch.dark_count = c.dark_count
    else:
        _bad("channel type must be 'fiber' or 'satellite'")
    return ch


class QKDSuiteRequest(BaseModel):
    protocol: str = "decoy"                            # bb84 | b92 | e91 | decoy
    pulses: int = Field(default=1_000_000, ge=10_000, le=MAX_PULSES)
    channel: ChannelSpec = ChannelSpec()
    attack: str = "none"                               # none | intercept_resend | pns (bb84/decoy) ; e91 uses eve flag
    attack_fraction: float = Field(default=1.0, ge=0, le=1)
    mu: Optional[float] = Field(default=None, gt=0, le=2)
    nu: float = Field(default=0.1, gt=0, le=1)
    visibility: float = Field(default=0.97, ge=0.5, le=1)
    sigma: float = Field(default=0.0, ge=0, le=10)
    seed: int = 0
    background: bool = False                           # run as a background job


def _run_qkd(req: QKDSuiteRequest):
    from algorithms import qkd_suite as Q
    ch = build_channel(req.channel)
    atk = Q.Attack(req.attack, req.attack_fraction) if req.attack != "none" else None
    if req.attack not in ("none", "intercept_resend", "pns"):
        _bad("attack must be none | intercept_resend | pns")
    if req.protocol == "bb84":
        r = Q.bb84_session(req.pulses, req.mu, ch, atk, seed=req.seed)
    elif req.protocol == "decoy":
        r = Q.decoy_session(req.pulses, req.mu or 0.5, req.nu, channel=ch, attack=atk, seed=req.seed, sigma=req.sigma)
    elif req.protocol == "b92":
        r = Q.b92_session(req.pulses, ch, seed=req.seed)
    elif req.protocol == "e91":
        r = Q.e91_session(req.pulses, ch, ch, visibility=req.visibility, eve=(req.attack != "none"), seed=req.seed)
    else:
        _bad("protocol must be bb84 | b92 | e91 | decoy")
    r["channel_loss_db"] = ch.loss_db
    return clean(r)


@router.post("/qkd/run")
def qkd_run(req: QKDSuiteRequest):
    if req.background or req.pulses > 1_500_000:
        return submit("qkd", _run_qkd, req)
    return _run_qkd(req)


@router.get("/qkd/curve")
def qkd_curve(protocol: str = Query("decoy", pattern="^(decoy|bb84|ideal_single_photon)$"),
              max_km: float = Query(150, gt=1, le=500), points: int = Query(31, ge=3, le=200),
              mu: float = Query(0.5, gt=0, le=2), nu: float = Query(0.1, gt=0, le=1),
              alpha_db_per_km: float = Query(0.2, ge=0, le=5)):
    """Asymptotic secret key per pulse vs fiber length."""
    from algorithms import qkd_suite as Q
    d = np.linspace(0, max_km, points)
    rate = Q.key_rate_curve(d, protocol, mu=mu, nu=nu, make_channel=lambda x: Q.FiberChannel(x, alpha_db_per_km))
    return clean({"protocol": protocol, "distance_km": d, "key_per_pulse": rate,
                  "max_distance_km": float(d[np.flatnonzero(rate > 1e-12)[-1]]) if np.any(rate > 1e-12) else 0.0})


class MitmRequest(BaseModel):
    authenticated: bool = True
    pulses: int = Field(default=300_000, ge=50_000, le=2_000_000)
    km: float = Field(default=10, ge=0, le=100)
    seed: int = 0


@router.post("/qkd/mitm")
def qkd_mitm(req: MitmRequest):
    from algorithms import qkd_suite as Q
    return clean(Q.mitm_demo(req.authenticated, req.pulses, req.seed, Q.FiberChannel(req.km)))


# ---------------------------------------------------------------------------
# Chemistry
# ---------------------------------------------------------------------------
@router.get("/chemistry/molecules")
def chemistry_molecules():
    from chemistry.molecules import available_cached
    return {"cached": available_cached(), "builders": ["H2", "LiH", "H2O", "BeH2 (needs PySCF)"],
            "note": "other bond lengths need PySCF installed on the server"}


class VQERequest(BaseModel):
    molecule: str = "H2"
    bond: Optional[float] = Field(default=None, ge=0.3, le=4.0)
    ansatz: str = "uccsd"                              # uccsd | hea
    layers: int = Field(default=2, ge=1, le=6)
    maxiter: int = Field(default=200, ge=5, le=1000)


def _run_vqe(req: VQERequest):
    from chemistry.molecules import molecule
    from chemistry.vqe import VQE
    prob = molecule(req.molecule, req.bond)
    v = VQE(prob.hamiltonian, prob.n_alpha, prob.n_beta, prob.n_orb)
    r = v.run_uccsd(maxiter=req.maxiter) if req.ansatz == "uccsd" else v.run_hea(layers=req.layers, maxiter=req.maxiter)
    r.update(molecule=prob.name, hf_energy=prob.hf_energy, fci_energy=prob.fci_energy,
             correlation_energy_recovered_pct=100 * (prob.hf_energy - r["energy"]) / (prob.hf_energy - prob.fci_energy)
             if prob.hf_energy != prob.fci_energy else None, meta=prob.meta)
    return r


@router.post("/chemistry/vqe")
def chemistry_vqe(req: VQERequest):
    if req.ansatz not in ("uccsd", "hea"):
        _bad("ansatz must be uccsd | hea")
    if req.molecule.upper() not in ("H2", "LIH", "H2O", "BEH2"):
        _bad("molecule must be H2, LiH, H2O or BeH2")
    return submit("vqe", _run_vqe, req)


class HamiltonianRequest(BaseModel):
    hamiltonian: str = Field(max_length=20_000)
    n_qubits: Optional[int] = Field(default=None, ge=1, le=20)
    trotter_time: Optional[float] = Field(default=None, allow_inf_nan=False)
    trotter_steps: int = Field(default=8, ge=1, le=200)


@router.post("/chemistry/hamiltonian")
def chemistry_hamiltonian(req: HamiltonianRequest):
    """Parse a Pauli-sum string; return term count, exact ground energy (n <= 13) and optional Trotter error."""
    from chemistry.pauli import PauliSum, trotter_circuit
    try:
        H = PauliSum.from_string(req.hamiltonian, req.n_qubits)
    except ValueError as e:
        _bad(e)
    out = {"n_qubits": H.n, "n_terms": len(H), "hermitian": H.is_hermitian(), "preview": H.to_string(6)}
    if H.n <= 13 and H.is_hermitian():
        out["exact_ground_energy"] = H.exact_ground_energy()
        if req.trotter_time:
            w, v = np.linalg.eigh(H.to_matrix())
            psi0 = np.zeros(1 << H.n, dtype=complex); psi0[0] = 1
            exact = v @ (np.exp(-1j * w * req.trotter_time) * (v.conj().T @ psi0))
            for order in (1, 2):
                st = trotter_circuit(H, req.trotter_time, req.trotter_steps, order).statevector()
                out[f"trotter_order{order}_infidelity"] = float(1 - abs(np.vdot(exact, st)) ** 2)
    return clean(out)


# ---------------------------------------------------------------------------
# Materials (DMRG)
# ---------------------------------------------------------------------------
class DMRGRequest(BaseModel):
    model: str = "heisenberg"                          # heisenberg | ising
    n: int = Field(default=40, ge=2, le=MAX_SITES)
    lx: Optional[int] = Field(default=None, ge=1, le=20)   # set lx and ly for a 2D lattice
    ly: Optional[int] = Field(default=None, ge=1, le=6)
    J: float = Field(default=1.0, allow_inf_nan=False)
    delta: float = Field(default=1.0, allow_inf_nan=False)   # XXZ anisotropy
    h: float = Field(default=0.0, allow_inf_nan=False)                                  # field (transverse for ising, longitudinal for heisenberg)
    chi: int = Field(default=32, ge=2, le=128)
    sweeps: int = Field(default=8, ge=1, le=30)


def _run_dmrg(req: DMRGRequest):
    from chemistry import lattice as L
    if req.lx and req.ly:
        n = req.lx * req.ly
        bonds = L.ladder_bonds(req.lx, req.ly)
    else:
        n, bonds = req.n, L.chain_bonds(req.n)
    if req.model == "heisenberg":
        two, one = L.heisenberg_terms(bonds, n, req.J, req.delta, req.h)
        prod = [i % 2 for i in range(n)]
    else:
        two, one = L.ising_terms(bonds, n, req.J, req.h if req.h else 1.0)
        prod = None
    r = L.dmrg(n, two, one, chi=req.chi, sweeps=req.sweeps, product=prod, return_mps=False)
    if n <= 10:
        r["exact_energy_ed"] = L.ed_energy(n, two, one)
    r["lattice"] = f"{req.lx}x{req.ly}" if req.lx and req.ly else f"chain({n})"
    r["model"] = req.model
    return r


@router.post("/materials/dmrg")
def materials_dmrg(req: DMRGRequest):
    if req.model not in ("heisenberg", "ising"):
        _bad("model must be heisenberg | ising")
    if req.lx and req.ly and req.lx * req.ly > 64:
        _bad("2D lattices are limited to 64 sites")
    return submit("dmrg", _run_dmrg, req)


# ---------------------------------------------------------------------------
# Optimisation (QAOA)
# ---------------------------------------------------------------------------
class QAOARequest(BaseModel):
    problem: str = "maxcut"                            # maxcut | tsp | portfolio | unit_commitment
    p: int = Field(default=3, ge=1, le=6)
    edges: Optional[List[List[float]]] = None          # maxcut: [[i, j, (w)]]
    distances: Optional[List[List[float]]] = None      # tsp: square matrix (<= 5 cities -> 16 qubits)
    mu: Optional[List[float]] = None                   # portfolio expected returns
    sigma: Optional[List[List[float]]] = None          # portfolio covariance
    risk_aversion: float = Field(default=0.5, ge=0, le=10)
    budget: Optional[int] = Field(default=None, ge=1)
    costs: Optional[List[float]] = None                # unit commitment
    capacities: Optional[List[float]] = None
    demand: Optional[float] = Field(default=None, gt=0)
    seed: int = 0


def _build_qubo(req: QAOARequest):
    from algorithms import qaoa as A
    if req.problem == "maxcut" and req.edges:
        if len(req.edges) > 10_000:
            _bad("maxcut accepts at most 10000 edges")
        top = max((max(e[0], e[1]) for e in req.edges if len(e) >= 2), default=-1)
        if top + 1 > MAX_QAOA_VARS:
            _bad(f"maxcut graph has {int(top) + 1} vertices; the simulator limit is {MAX_QAOA_VARS}")
    if req.problem == "tsp" and req.distances and (len(req.distances) - 1) ** 2 > MAX_QAOA_VARS:
        _bad(f"tsp with {len(req.distances)} cities needs {(len(req.distances) - 1) ** 2} variables; limit {MAX_QAOA_VARS}")
    if req.problem == "portfolio" and req.mu and len(req.mu) > MAX_QAOA_VARS:
        _bad(f"portfolio has {len(req.mu)} assets; limit {MAX_QAOA_VARS}")
    if req.problem == "unit_commitment" and req.costs and len(req.costs) > MAX_QAOA_VARS:
        _bad(f"unit_commitment has {len(req.costs)} units; limit {MAX_QAOA_VARS}")
    if req.problem == "maxcut":
        if not req.edges:
            _bad("maxcut needs edges")
        return A.maxcut([(int(e[0]), int(e[1])) + ((e[2],) if len(e) > 2 else ()) for e in req.edges])
    if req.problem == "tsp":
        if not req.distances:
            _bad("tsp needs a distance matrix")
        return A.tsp(req.distances)
    if req.problem == "portfolio":
        if not req.mu or not req.sigma:
            _bad("portfolio needs mu and sigma")
        return A.portfolio(req.mu, req.sigma, req.risk_aversion, req.budget)
    if req.problem == "unit_commitment":
        if not (req.costs and req.capacities and req.demand):
            _bad("unit_commitment needs costs, capacities and demand")
        return A.unit_commitment(req.costs, req.capacities, req.demand)
    _bad("problem must be maxcut | tsp | portfolio | unit_commitment")


MAX_QAOA_VARS = 20


@router.post("/optimize/qaoa")
def optimize_qaoa(req: QAOARequest):
    try:
        prob = _build_qubo(req)
    except (ValueError, IndexError, TypeError, MemoryError) as e:
        _bad(e)
    if prob.n > MAX_QAOA_VARS:
        _bad(f"problem has {prob.n} variables; the simulator limit is {MAX_QAOA_VARS}")

    def run():
        from algorithms.qaoa import QAOA
        return QAOA(prob, p=req.p).run(seed=req.seed)
    return submit("qaoa", run)


# ===========================================================================
# Vertical solution packs and quantum-memory / quantum-repeater endpoints
# (additive: nothing above this line was changed). Each route is served under /v3/... (like the rest of this
# router) AND under /api/v3/... through `compat_router`, mounted by api/main.py.
# ===========================================================================
compat_router = APIRouter(prefix="/api/v3", dependencies=[Depends(require_key)], tags=["v3-verticals"])


def _both(method: str, path: str):
    """Register one handler on the /v3 router and on the /api/v3 compatibility router."""
    def deco(fn):
        getattr(router, method)(path)(fn)
        getattr(compat_router, method)(path)(fn)
        return fn
    return deco


class BankingRequest(BaseModel):
    profile: str = Field(default="quick", pattern="^(quick|standard)$")
    seed: int = Field(default=0, ge=0, le=10_000)
    run_qaoa: bool = True
    n_assets: int = Field(default=12, ge=6, le=14)
    institution: Optional[str] = Field(default=None, max_length=120)
    inventory: Optional[List[Dict[str, Any]]] = Field(default=None, max_length=200)
    branch_links: Optional[List[Dict[str, Any]]] = Field(default=None, max_length=50)
    include_markdown: bool = False
    background: bool = False


class BiopharmaRequest(BaseModel):
    profile: str = Field(default="quick", pattern="^(quick|standard)$")
    seed: int = Field(default=0, ge=0, le=10_000)
    run_qaoa: bool = True
    sequence: Optional[str] = Field(default=None, min_length=4, max_length=12, pattern="^[HPhp]+$")
    noise_profile: str = Field(default="ionq_forte_enterprise", max_length=60)
    include_markdown: bool = False
    background: bool = False


def _vertical_payload(runner, req, **kw):
    data, md = runner(profile=req.profile, seed=req.seed, run_qaoa=req.run_qaoa, **kw)
    out = {"data": data}
    if req.include_markdown:
        out["markdown"] = md
    return out


def _run_banking(req: BankingRequest):
    from verticals.run_demo import run_banking
    for a in (req.inventory or []):
        for k in ("asset", "algorithm", "bits", "purpose", "shelf_life_years", "migration_years", "exposure", "criticality"):
            if k not in a:
                raise ValueError(f"inventory entry missing field {k!r}")
    return _vertical_payload(run_banking, req, institution=req.institution, inventory=req.inventory, branch_links=req.branch_links, n_assets=req.n_assets)


def _run_biopharma(req: BiopharmaRequest):
    from verticals.run_demo import run_biopharma
    from noise_channel.kraus import PRESETS
    if req.noise_profile not in PRESETS and req.noise_profile not in ("ibm_like", "ionq_like"):
        raise ValueError(f"unknown noise_profile; available: {sorted(PRESETS)}")
    return _vertical_payload(run_biopharma, req, sequence=req.sequence.upper() if req.sequence else None, noise_profile=req.noise_profile)


def _vertical_route(fn, req):
    if req.profile == "standard" or req.background:
        return submit("vertical", fn, req)                   # long-running: poll /jobs/{id}
    try:
        return clean(fn(req))
    except (ValueError, KeyError, MemoryError, ImportError) as e:
        _bad(e)


@_both("get", "/verticals")
def verticals_catalog():
    return {"verticals": [
        {"name": "banking", "endpoint": "/api/v3/verticals/banking", "modules": ["crypto_risk_audit", "portfolio_qaoa"],
         "outputs": ["Quantum-Safe Migration & QKD Link Readiness Report", "Sharpe-ratio comparison", "credit-default amplitude estimation"]},
        {"name": "biopharma", "endpoint": "/api/v3/verticals/biopharma", "modules": ["drug_vqe", "protein_folding_qaoa"],
         "outputs": ["ligand-fragment binding energy", "noisy dissociation curves", "HP folding + docking screen"]}],
        "profiles": {"quick": "synchronous, seconds", "standard": "returns a job id, poll /jobs/{id}"}, "cli": "python -m verticals.run_demo"}


@_both("post", "/verticals/banking")
def verticals_banking(req: BankingRequest):
    return _vertical_route(_run_banking, req)


@_both("post", "/verticals/biopharma")
def verticals_biopharma(req: BiopharmaRequest):
    return _vertical_route(_run_biopharma, req)


# ---- quantum memory ---------------------------------------------------------------------------------------------------
_MEM_OVERRIDES = {"t1_s", "t2_s", "t2_star_s", "eta_write", "eta_read", "dark_rate_hz", "read_window_s", "n_modes", "attempt_time_s", "beta",
                  "p_gate_error", "attempt_dephasing", "emitter_fidelity"}


class LogicalSpec(BaseModel):
    distance: int = Field(default=5, ge=3, le=25)
    cycle_time_s: float = Field(default=1e-3, gt=0, allow_inf_nan=False)
    p_gate: float = Field(default=1e-3, ge=0, lt=0.5, allow_inf_nan=False)


class QuantumMemoryRequest(BaseModel):
    platform: str = Field(default="nv_diamond", max_length=40)
    overrides: Dict[str, float] = Field(default_factory=dict)
    times_s: Optional[List[float]] = Field(default=None, max_length=200)
    mode: str = Field(default="echo", pattern="^(echo|free)$")
    check_lindblad: bool = True
    logical: Optional[LogicalSpec] = None


def _memory_simulate(req: QuantumMemoryRequest):
    from core_engine import quantum_memory as QM
    bad = set(req.overrides) - _MEM_OVERRIDES
    if bad:
        raise ValueError(f"unsupported override(s) {sorted(bad)}; allowed: {sorted(_MEM_OVERRIDES)}")
    ov = dict(req.overrides)
    if "n_modes" in ov:
        ov["n_modes"] = int(ov["n_modes"])
    mem = QM.QuantumMemory(req.platform, **ov)
    times = None
    if req.times_s:
        if any((not np.isfinite(t)) or t < 0 for t in req.times_s):
            raise ValueError("times_s must be finite and >= 0")
        times = sorted(req.times_s)
    out = mem.simulate(times, req.mode, req.check_lindblad)
    out["platforms_available"] = sorted(QM.PLATFORMS)
    if req.logical:
        lm = QM.LogicalMemory(req.platform, req.logical.distance, req.logical.cycle_time_s, req.logical.p_gate, **ov)
        out["logical_memory"] = lm.summary()
    return out


@_both("get", "/quantum-memory/platforms")
def quantum_memory_platforms():
    from core_engine import quantum_memory as QM
    return {"platforms": QM.platform_table()}


@_both("post", "/quantum-memory/simulate")
def quantum_memory_simulate(req: QuantumMemoryRequest):
    try:
        return clean(_memory_simulate(req))
    except (ValueError, KeyError, TypeError) as e:
        _bad(e)


# ---- quantum repeater / quantum internet ---------------------------------------------------------------------------------
class RepeaterRequest(BaseModel):
    scenario: str = Field(default="fiber_route", pattern="^(fiber_route|chain|satellite|distillation|network)$")
    memory: str = Field(default="trapped_ion_cavity_projected", max_length=40)
    overrides: Dict[str, float] = Field(default_factory=dict)
    src: str = Field(default="Mumbai", max_length=30)
    dst: str = Field(default="Bengaluru", max_length=30)
    total_km: float = Field(default=600.0, gt=0, le=5000, allow_inf_nan=False)
    segments: int = Field(default=16, ge=1, le=64)
    purification_rounds: int = Field(default=1, ge=0, le=4)
    swap_purification_rounds: int = Field(default=1, ge=0, le=3)
    tau_cutoff_s: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    protocol: str = Field(default="heralded", pattern="^(heralded|dlcz)$")
    trials: int = Field(default=60, ge=10, le=400)
    seed: int = Field(default=1, ge=0, le=10_000)
    altitude_km: float = Field(default=500.0, ge=200, le=40000, allow_inf_nan=False)
    f_in: float = Field(default=0.75, gt=0.5, lt=1.0, allow_inf_nan=False)
    f_target: float = Field(default=0.98, gt=0.5, lt=1.0, allow_inf_nan=False)
    distill_protocol: str = Field(default="dejmps", pattern="^(dejmps|bbpssw)$")
    p_gate: float = Field(default=0.0, ge=0, le=0.1, allow_inf_nan=False)
    p_meas: float = Field(default=0.0, ge=0, le=0.1, allow_inf_nan=False)
    logical: Optional[LogicalSpec] = None
    background: bool = False


def _repeater_run(req: RepeaterRequest):
    from algorithms import quantum_repeater as QR
    from algorithms import quantum_internet_router as QI
    from core_engine import quantum_memory as QM
    bad = set(req.overrides) - _MEM_OVERRIDES
    if bad:
        raise ValueError(f"unsupported override(s) {sorted(bad)}")
    ov = {k: (int(v) if k == "n_modes" else v) for k, v in req.overrides.items()}
    mem = QM.QuantumMemory(req.memory, **ov)
    logical = req.logical.model_dump() if req.logical else None
    if req.scenario == "distillation":
        return {"scenario": "distillation", **QR.distill(req.f_in, req.distill_protocol, None, req.f_target, req.p_gate, req.p_meas),
                "comparison": {p: QR.distill(req.f_in, p, None, req.f_target, req.p_gate, req.p_meas) for p in ("bbpssw", "dejmps")}}
    if req.scenario == "chain":
        ch = QR.build_fiber_chain(req.total_km, req.segments, mem, req.protocol, req.purification_rounds, req.swap_purification_rounds,
                                  tau_cutoff_s=req.tau_cutoff_s, logical=logical)
        r = ch.simulate(req.trials, seed=req.seed)
        base = QI.baseline_block(req.total_km)
        r.update(baseline=base, exceeds_plob=bool(r["secret_key_rate_bps"] > base["plob_bound_bps_at_clock"] and r["secret_key_rate_bps"] > 0),
                 analytic_estimate=ch.analytic(), links=ch.links[0].summary())
        return {"scenario": "chain", "result": r}
    if req.scenario == "satellite":
        return QI.satellite_ground_scenario(req.src, req.dst, altitude_km=req.altitude_km, memory=mem, mc_trials=req.trials, seed=req.seed,
                                            purification_rounds=req.purification_rounds)
    topo = QI.india_backbone(extended=(req.scenario == "network"))
    if req.scenario == "network":
        return QI.network_report(topo, req.memory, mc_trials=min(req.trials, 40))
    return QI.evaluate_route(topo, req.src, req.dst, mem, req.protocol, logical, mc_trials=req.trials, seed=req.seed)


@_both("get", "/quantum-repeater/scenarios")
def quantum_repeater_scenarios():
    from algorithms import quantum_internet_router as QI
    return {"scenarios": ["fiber_route", "chain", "satellite", "distillation", "network"], "cities": sorted(QI.CITIES),
            "topology": QI.india_backbone().summary(), "note": "fiber lengths = great-circle x 1.25 route factor (assumption, not surveyed cable)"}


@_both("post", "/quantum-repeater/network")
def quantum_repeater_network(req: RepeaterRequest):
    from algorithms import quantum_internet_router as QI
    if req.scenario in ("fiber_route", "satellite") and (req.src not in QI.CITIES or req.dst not in QI.CITIES or req.src == req.dst):
        _bad(f"src and dst must be two different cities from {sorted(QI.CITIES)}")
    heavy = req.scenario in ("network", "fiber_route", "chain") and req.trials * max(req.segments, 8) > 2000
    if req.background or req.scenario == "network" or heavy:
        return submit("quantum_repeater", _repeater_run, req)
    try:
        return clean(_repeater_run(req))
    except (ValueError, KeyError, RuntimeError, MemoryError) as e:
        _bad(e)
