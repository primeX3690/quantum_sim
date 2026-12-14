"""Verified hardware presets: exact values, exact physics (T1/T2, depolarizing, readout), NumPy == C++ parity."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests._skip import skip
from core_engine import cpp_backend as cpp
from core_engine.circuit import QuantumCircuit
from noise_channel import kraus as K
from noise_channel.hardware_presets import CALIBRATION_STATEMENT, get_preset, load_presets, preset_names, validate_preset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# the verified numbers, typed once more here on purpose: any drift in the JSON fails this test
EXPECTED = {
    "ibm_fez": dict(t1_us=147.53, t2_us=100.76, gate_time_1q_ns=32.0, gate_time_2q_ns=68.0, error_1q=3.105e-4,
                    error_2q=2.471e-3, readout_error=1.117e-2, connectivity="heavy-hex",
                    source="IBM Quantum Platform Official Telemetry (ibm_fez, Heron r2)"),
    "ibm_marrakesh": dict(t1_us=176.51, t2_us=89.75, gate_time_1q_ns=32.0, gate_time_2q_ns=68.0, error_1q=3.0e-4,
                          error_2q=2.5e-3, readout_error=1.15e-2, connectivity="heavy-hex",
                          source="IBM Quantum Platform Official Telemetry (ibm_marrakesh, Heron r2)"),
    "ionq_forte_enterprise": dict(t1_us=10000000.0, t2_us=1000000.0, gate_time_1q_ns=135000.0, gate_time_2q_ns=600000.0,
                                  error_1q=2.0e-4, error_2q=4.0e-3, readout_error=5.0e-3, connectivity="all-to-all",
                                  source="IonQ Official Hardware Datasheet (Forte Enterprise)"),
    "qpiai_indus_25q": dict(t1_us=30.0, t2_us=25.0, gate_time_1q_ns=40.0, gate_time_2q_ns=150.0, error_1q=3.0e-3,
                            error_2q=4.0e-2, readout_error=3.5e-2, connectivity="planar-grid",
                            source="QpiAI Official Release Specifications (Indus 25-Qubit)"),
    "ionq_aria": dict(t1_us=10000000.0, t2_us=1000000.0, gate_time_1q_ns=135000.0, gate_time_2q_ns=600000.0,
                      error_1q=5.0e-4, error_2q=4.0e-3, readout_error=3.9e-3, connectivity="all-to-all"),
    "ionq_forte": dict(t1_us=10000000.0, t2_us=1000000.0, gate_time_1q_ns=130000.0, gate_time_2q_ns=970000.0,
                       error_1q=2.0e-4, error_2q=4.0e-3, readout_error=5.0e-3, connectivity="all-to-all"),
    "ibm_sherbrooke": dict(t1_us=262.69, t2_us=176.67, gate_time_1q_ns=57.0, gate_time_2q_ns=533.0,
                           error_1q=2.411e-4, error_2q=7.571e-3, readout_error=1.35e-2, connectivity="heavy-hex"),
}
for _n in ("ionq_aria", "ionq_forte", "ibm_sherbrooke"):
    EXPECTED[_n]["source"] = json.load(open(os.path.join(ROOT, "noise_channel", "hardware_presets.json")))[
        "presets"][_n]["source"]
NAMES = list(EXPECTED)


def _need_cpp():
    if not (cpp.available() and cpp.has("noise")):
        skip("C++ core not built: " + cpp.info()["status"])


def test_presets_json_has_exactly_the_verified_numbers():
    assert set(preset_names()) == set(NAMES)
    for name, exp in EXPECTED.items():
        got = get_preset(name)
        for k, v in exp.items():
            assert got[k] == v, (name, k, got[k], v)


def test_kraus_presets_are_built_from_the_json_numbers():
    for name, exp in EXPECTED.items():
        p = K.PRESETS[name]
        assert (p["t1_us"], p["t2_us"], p["err_1q"], p["err_2q"], p["readout"], p["t_1q_ns"], p["t_2q_ns"]) == (
            exp["t1_us"], exp["t2_us"], exp["error_1q"], exp["error_2q"], exp["readout_error"],
            exp["gate_time_1q_ns"], exp["gate_time_2q_ns"])
        assert p["verified"] is True and p["source"] == exp["source"]
        m = K.NoiseModel.from_profile(name)
        assert m.t1_us["*"] == exp["t1_us"] and m.t2_us["*"] == exp["t2_us"]
        assert m.durations_ns["1q"] == exp["gate_time_1q_ns"] and m.durations_ns["2q"] == exp["gate_time_2q_ns"]
        assert m.readout["*"].p01 == m.readout["*"].p10 == exp["readout_error"]
    assert K.PRESETS["ideal"]["verified"] is False and K.PRESETS["noisy_nisq"]["verified"] is False
    assert K.resolve_profile("ibm_like") == "ibm_fez" and K.resolve_profile("ionq_like") == "ionq_forte_enterprise"


def test_unphysical_or_incomplete_presets_are_rejected():
    good = get_preset("ibm_fez")
    for bad in ({**good, "t2_us": 3 * good["t1_us"]}, {**good, "error_2q": 1.5}, {**good, "t1_us": -1.0},
                {k: v for k, v in good.items() if k != "source"}):
        try:
            validate_preset("bad", bad)
            assert False, bad
        except ValueError:
            pass


def _rho_after(kraus, rho0):
    return sum(Kk @ rho0 @ Kk.conj().T for Kk in kraus)


def test_thermal_relaxation_matches_exp_t_over_T1_and_T2():
    for engine in ("numpy", "cpp"):
        if engine == "cpp":
            _need_cpp()
        for name, exp in EXPECTED.items():
            for dur_ns in (exp["gate_time_1q_ns"], exp["gate_time_2q_ns"], 5 * exp["gate_time_2q_ns"]):
                t = dur_ns / 1000.0
                ops = K.thermal_relaxation(exp["t1_us"], exp["t2_us"], t, engine=engine)
                assert K.is_cptp(ops, atol=1e-12)
                pop = _rho_after(ops, np.diag([0.0, 1.0]).astype(complex))[1, 1].real          # excited population
                coh = abs(_rho_after(ops, 0.5 * np.ones((2, 2), dtype=complex))[0, 1]) / 0.5    # |rho01| / |rho01(0)|
                assert abs(pop - np.exp(-t / exp["t1_us"])) <= 1e-13 * max(1.0, abs(pop)), (name, engine)
                assert abs(coh - np.exp(-t / exp["t2_us"])) <= 1e-12, (name, engine, coh)


def test_depolarizing_average_gate_infidelity_equals_preset_error():
    for engine in ("numpy", "cpp"):
        if engine == "cpp":
            _need_cpp()
        for name, exp in EXPECTED.items():
            for nq, key in ((1, "error_1q"), (2, "error_2q")):
                ops = K.depolarizing_from_gate_error(exp[key], nq, engine=engine)
                assert K.is_cptp(ops, atol=1e-12)
                assert abs((1 - K.average_gate_fidelity(ops)) - exp[key]) < 1e-12, (name, nq, engine)


def test_readout_confusion_matrix_is_the_preset_bitflip():
    for name, exp in EXPECTED.items():
        r = K.NoiseModel.from_profile(name).readout["*"]
        r_ = exp["readout_error"]
        assert np.allclose(r.matrix, [[1 - r_, r_], [r_, 1 - r_]], atol=0, rtol=0)
        p = K.apply_readout_to_probs(np.array([1.0, 0.0]), r, 1, engine="numpy")
        assert np.allclose(p, [1 - r_, r_], atol=1e-15)


def test_numpy_and_cpp_kraus_builders_agree_operator_by_operator():
    _need_cpp()
    for name, exp in EXPECTED.items():
        for dur in (exp["gate_time_1q_ns"], exp["gate_time_2q_ns"]):
            a = K.thermal_relaxation(exp["t1_us"], exp["t2_us"], dur / 1000.0, engine="numpy")
            b = K.thermal_relaxation(exp["t1_us"], exp["t2_us"], dur / 1000.0, engine="cpp")
            assert len(a) == len(b) and all(np.allclose(x, y, atol=1e-14, rtol=1e-13) for x, y in zip(a, b))
        for nq, key in ((1, "error_1q"), (2, "error_2q")):
            a = K.depolarizing_from_gate_error(exp[key], nq, engine="numpy")
            b = K.depolarizing_from_gate_error(exp[key], nq, engine="cpp")
            assert len(a) == len(b) and all(np.allclose(x, y, atol=1e-14, rtol=1e-13) for x, y in zip(a, b))
    a = K.thermal_relaxation(50.0, 80.0, 3.0, p_excited=0.02, engine="numpy")      # thermal population too
    b = K.thermal_relaxation(50.0, 80.0, 3.0, p_excited=0.02, engine="cpp")
    assert len(a) == len(b) and all(np.allclose(x, y, atol=1e-14) for x, y in zip(a, b))


def _circ(n=4):
    qc = QuantumCircuit(n)
    qc.h(0).cnot(0, 1).ry(2, 0.7).cz(1, 2).cnot(2, 3).rx(3, 1.1).swap(0, 3).sx(1)
    return qc


def test_density_engine_numpy_equals_cpp_for_every_preset():
    _need_cpp()
    for name in NAMES:
        for qc in (_circ(4), _circ(5)):
            m = K.NoiseModel.from_profile(name)
            a = K.run_noisy_kraus(qc, m, shots=500, method="density", seed=3, engine="numpy")
            b = K.run_noisy_kraus(qc, m, shots=500, method="density", seed=3, engine="cpp")
            assert a["engine"] == "numpy" and b["engine"] == "cpp"
            assert abs(a["fidelity_to_ideal"] - b["fidelity_to_ideal"]) < 1e-12
            assert abs(a["purity"] - b["purity"]) < 1e-12
            assert np.allclose(a["probabilities_before_readout"], b["probabilities_before_readout"], atol=1e-12)
            assert a["counts"] == b["counts"]


def test_trajectory_engine_numpy_equals_cpp_with_same_seed():
    _need_cpp()
    m = K.NoiseModel.from_profile("qpiai_indus_25q")
    qc = _circ(4)
    a = K.run_noisy_kraus(qc, m, shots=300, method="trajectory", seed=5, trajectories=40, engine="numpy")
    b = K.run_noisy_kraus(qc, m, shots=300, method="trajectory", seed=5, trajectories=40, engine="cpp")
    assert abs(a["fidelity_to_ideal"] - b["fidelity_to_ideal"]) < 1e-10
    assert a["counts"] == b["counts"]


def test_ghz5_fidelity_ordering_and_table_runs():
    from benchmarks.hardware_ghz_comparison import main
    rows = {r["preset"]: r for r in main(write=False)}
    assert set(rows) == set(NAMES)
    for r in rows.values():
        assert 0 < r["F_ghz"] <= 1 and 0 < r["P_ghz"] <= 1
    assert rows["qpiai_indus_25q"]["F_ghz"] < min(rows[n]["F_ghz"] for n in NAMES if n != "qpiai_indus_25q")
    assert rows["ibm_fez"]["F_ghz"] > 0.97
    if cpp.available():
        assert all(r["engine_diff_F"] < 1e-12 for r in rows.values())


def test_calibration_statement_is_in_json_readme_and_report_generators():
    assert json.load(open(os.path.join(ROOT, "noise_channel", "hardware_presets.json")))["_meta"]["statement"] == CALIBRATION_STATEMENT
    for rel in ("README.md", "benchmarks/performance_report.py", "validation/make_validation_report.py",
                "benchmarks/hardware_ghz_comparison.py", "reports/hardware/ghz5_fidelity.md"):
        path = os.path.join(ROOT, rel)
        assert os.path.exists(path), rel
        text = open(path, encoding="utf-8").read()
        assert (CALIBRATION_STATEMENT in text) or ("CALIBRATION_STATEMENT" in text), rel
