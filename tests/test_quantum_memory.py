"""Quantum memory models: analytic T1/T2 decay vs Kraus and Lindblad, platform validation, efficiencies, QEC logical memory."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from core_engine import quantum_memory as QM


def test_platform_presets_are_physical():
    for k, p in QM.PLATFORMS.items():
        p.validate()
        assert p.t2_s <= 2 * p.t1_s * (1 + 1e-9), k
    assert {"nv_diamond", "trapped_ion_cavity", "neutral_atom_cavity", "rare_earth_afc", "rare_earth_eit"} <= set(QM.PLATFORMS)
    try:
        QM.get_platform("nv_diamond", t2_s=1e9)
    except ValueError:
        pass
    else:
        raise AssertionError("T2 > 2 T1 must be rejected")


def test_kraus_matches_analytic_decay_for_every_platform():
    for k in ("nv_diamond", "trapped_ion_cavity", "rare_earth_afc"):
        m = QM.QuantumMemory(k)
        for t in (0.0, 0.1 * m.p.t2_s, m.p.t2_s, 3 * m.p.t2_s):
            ops = m.kraus(t)
            assert abs(sum(K.conj().T @ K for K in ops) - np.eye(2)).max() < 1e-9          # trace preserving
            fe = sum(abs(np.trace(K)) ** 2 for K in ops) / 4
            assert abs(fe - float(m.process_fidelity(t))) < 1e-9, (k, t)
            out = m.store_retrieve(t)["rho_out"]
            assert abs(2 * out[0, 1].real - float(m.coherence(t))) < 1e-9                     # |+> keeps <X> = coherence


def test_stretched_envelope_and_free_induction():
    m = QM.QuantumMemory("rare_earth_afc", beta=2.0)
    for t in (0.2, 1.0, 2.5):
        c = float(m.coherence(t))
        assert abs(c - math.exp(-(t / m.p.t2_s) ** 2)) < 1e-12
        out = m.store_retrieve(t)["rho_out"]
        assert abs(2 * out[0, 1].real - c) < 1e-9
    free = QM.QuantumMemory("nv_diamond").coherence(0.02, "free")
    assert abs(float(free) - math.exp(-1)) < 1e-9                                            # t = T2*  ->  e^-1 (Gaussian envelope)


def test_lindblad_agrees_with_analytic():
    m = QM.QuantumMemory("nv_diamond")
    plus = np.array([1, 1], complex) / np.sqrt(2)
    t = np.array([0.0, 0.05, 0.3, 1.0, 2.5])
    r = m.lindblad(np.outer(plus, plus.conj()), t)
    for ti, b in zip(t, r["bloch"]):
        assert abs(b[0] - float(m.coherence(ti))) < 1e-5


def test_t1_population_decay_from_excited_state():
    m = QM.QuantumMemory("rare_earth_eit")
    one = np.diag([0.0, 1.0]).astype(complex)               # |1> decays toward |0> with rate 1/T1
    t = 0.7 * m.p.t1_s
    rho = sum(K @ one @ K.conj().T for K in m.kraus(t))
    assert abs(rho[1, 1].real - math.exp(-t / m.p.t1_s)) < 1e-9


def test_efficiency_dark_counts_and_multimode():
    afc = QM.QuantumMemory("rare_earth_afc")
    assert afc.efficiency(0.0) == afc.p.eta_write * afc.p.eta_read
    assert abs(float(afc.efficiency(afc.p.t2_s)) - afc.efficiency(0.0) * math.exp(-2)) < 1e-12      # spin-wave: exp(-2 t/T2)
    nv = QM.QuantumMemory("nv_diamond")
    assert nv.efficiency(100.0) == nv.efficiency(0.0)                                        # qubit memory: efficiency not time dependent
    assert abs(afc.dark_probability() - (1 - math.exp(-afc.p.dark_rate_hz * afc.p.read_window_s))) < 1e-15
    p = 1e-3
    assert abs(afc.multimode_success(p) - (1 - (1 - p) ** afc.n_modes)) < 1e-12
    assert afc.afc_modes(10e6, 5e-6) == 50


def test_classical_fidelity_limit_time_and_attempt_dephasing():
    m = QM.QuantumMemory("trapped_ion_cavity")
    t = m.max_storage_time()
    assert abs(float(m.average_fidelity(t)) - 2 / 3) < 1e-9
    nv = QM.QuantumMemory("nv_diamond")
    assert nv.with_attempt_dephasing(1e5).p.t2_s < nv.p.t2_s / 5


def test_logical_memory_scaling_and_threshold():
    cal = {"A": 0.016, "p_th": 0.0094, "points": []}
    good = {d: QM.LogicalMemory("trapped_ion_cavity", d, 1e-3, 1e-3, calibration=cal).logical_error_per_round() for d in (3, 5, 7)}
    assert good[3] > good[5] > good[7]
    lm = QM.LogicalMemory("trapped_ion_cavity", 7, 1e-3, 1e-3, calibration=cal)
    assert lm.summary()["below_threshold"] and lm.effective_times()["coherence_gain"] > 10
    assert lm.as_memory().p.t2_s > lm.mem.p.t2_s
    bad = QM.LogicalMemory("trapped_ion_cavity", 7, 1e-3, 2e-2, calibration=cal)              # above threshold: the code makes it worse
    assert not bad.summary()["below_threshold"] and bad.effective_times()["coherence_gain"] < 1
    assert QM.LogicalMemory("trapped_ion_cavity", 5, 1e-3, 1e-3).summary()["calibration_source"]


def test_surface_code_scaling_fit_recovers_parameters():
    pts = [{"d": d, "p": p, "p_round": 0.02 * (p / 0.01) ** ((d + 1) / 2)} for d in (3, 5) for p in (0.002, 0.004, 0.006)]
    fit = QM.fit_logical_scaling(pts)
    assert abs(fit["A"] - 0.02) < 1e-6 and abs(fit["p_th"] - 0.01) < 1e-8


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
