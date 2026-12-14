"""release_checks.py -- fusion, quantum sensing, noisy dynamic circuits and hardware presets for the dossier."""
import numpy as np

from core_engine import cpp_backend as cpp
from core_engine.circuit import QuantumCircuit, apply_unitary_op
from core_engine.statevector import QuantumState
from noise_channel import kraus as K
from noise_channel.hardware_presets import get_preset
from qasm import openqasm
from sensing import protocols, signal_processor as sp
from validation.lab_checks import _c

PRESET_NAMES = ("ibm_fez", "ibm_sherbrooke", "ionq_aria", "ionq_forte")


def fusion_checks(quick):
    S = "H. Multi-gate fusion"
    title = "Fused C++ execution equals gate-by-gate application on random circuits"
    if not cpp.available():
        return [_c("H1", S, title, status="NOT RUN", note=cpp.info()["status"])]
    rng = np.random.default_rng(5)
    worst, trials = 0.0, 8 if quick else 30
    for _ in range(trials):
        n = int(rng.integers(3, 11))
        qc = QuantumCircuit(n)
        for _ in range(20 * n):
            a, b = (int(v) for v in rng.choice(n, 2, replace=False))
            k = int(rng.integers(4))
            if k == 0:
                qc.h(a)
            elif k == 1:
                qc.rz(a, float(rng.normal()))
            elif k == 2:
                qc.add("ry", [a], [float(rng.normal())])
            else:
                qc.cnot(a, b)
        ref = QuantumState(n)
        for name, qs, ps in qc.ops:
            apply_unitary_op(ref, name, qs, ps)
        worst = max(worst, float(np.abs(qc.statevector() - ref.state).max()))
    return [_c("H1", S, title, worst, 0.0, 1e-10, unit="max |amp diff|", how=f"{trials} circuits, 3-10 qubits")]


def sensing_checks(quick):
    S = "I. Quantum sensing (NV diamond, simulation)"
    rabi, t2s, tau, shots = 10e6, 1e-6, 1e-6, 500
    photons = sp.PhotonModel(0.03, 0.021)

    def model(d, s):
        return protocols.ramsey_probability(d, s[0], rabi, s[1], t2_star=t2s)

    settings = [(tau, np.pi / 2), (tau, -np.pi / 2)]
    truth, shots = 5e4, 2_000_000
    rng = np.random.default_rng(3)
    errors = []
    for _ in range(60 if quick else 300):
        est = sp.BayesianFieldEstimator(np.linspace(-4e5, 4e5, 4001), model, photons)
        for s in settings:
            est.update(s, rng.poisson(photons.mean(model(np.asarray(truth), s), shots)), shots)
        errors.append(est.mean() - truth)
    crb = sp.cramer_rao_std(sp.fisher_information(model, truth, settings, shots, photons, step=100.0))
    ratio = float(np.std(errors) / crb)
    return [_c("I1", S, "Bayesian Ramsey estimator scatter vs Cramer-Rao bound", ratio, 1.0, 0.3, unit="std/CRB",
               how=f"{len(errors)} Monte-Carlo repeats, detuning 50 kHz, {shots} shots per setting")]


def noisy_dynamic_checks(quick):
    S = "J. Noisy dynamic circuits"
    out = []
    shots = 2000 if quick else 8000
    src = ('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; '
           'c[0] = measure q[0]; if (c[0] == 1) { x q[1]; } c[1] = measure q[1];')
    qc = openqasm.parse(src).circuit
    p = get_preset("ibm_sherbrooke")["readout_error"]
    r = qc.run(shots=shots, seed=4, noise=K.NoiseModel.from_profile("ibm_sherbrooke"))
    frac = sum(v for k, v in r["counts"].items() if k[-1] == "1") / shots
    out.append(_c("J1", S, "Mid-circuit readout error rate equals the preset value", frac, p,
                  5 * float(np.sqrt(p * (1 - p) / shots)), unit="P(c0=1)", how=f"|0> measured, {shots} shots, 5 sigma"))
    clean = qc.run(shots=200, seed=4)["counts"]
    out.append(_c("J2", S, "Noiseless feed-forward: branch not taken gives only 00",
                  clean.get("00", 0), 200, 0, unit="shots"))
    return out


def preset_checks(quick):
    S = "K. IonQ and IBM noise profiles"
    qc = QuantumCircuit(5)
    qc.h(0)
    for q in range(4):
        qc.cnot(q, q + 1)
    out = []
    for i, name in enumerate(PRESET_NAMES, 1):
        r = K.run_noisy_kraus(qc, K.NoiseModel.from_profile(name), shots=100, method="density", seed=1)
        f = float(r["fidelity_to_ideal"])
        src = get_preset(name)["source"]
        out.append(_c(f"K{i}", S, f"{name}: GHZ-5 state fidelity under the preset", f, None, None,
                      ok=0.8 < f < 1.0, unit="fidelity",
                      how="exact density matrix; sanity range (0.8, 1). This checks the model, NOT a real device",
                      note=src))
    return out


SECTIONS = [("fusion", fusion_checks), ("sensing", sensing_checks), ("noisy_dynamic", noisy_dynamic_checks),
            ("presets", preset_checks)]
