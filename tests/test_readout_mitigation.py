import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core_engine.measurement_channel import (ReadoutCalibration, apply_readout_error, simulated_readout_runner,
                                             project_to_simplex)

P01 = [0.02, 0.04, 0.03, 0.05]
P10 = [0.06, 0.08, 0.05, 0.10]


def _tv(a, b, n):
    keys = set(a) | set(b)
    sa, sb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) / sa - b.get(k, 0) / sb) for k in keys)


def test_calibration_recovers_rates():
    cal = ReadoutCalibration.calibrate(simulated_readout_runner(P01, P10, shots=200000, seed=1), 4)
    for q in range(4):
        assert abs(cal.single[q][1, 0] - P01[q]) < 0.003 and abs(cal.single[q][0, 1] - P10[q]) < 0.003


def test_inverse_and_ibu_recover_ghz_distribution():
    n, shots = 4, 400000
    ideal = {"0000": shots // 2, "1111": shots // 2}
    noisy = apply_readout_error(ideal, P01, P10, seed=2)
    cal = ReadoutCalibration.calibrate(simulated_readout_runner(P01, P10, shots=200000, seed=3), n)
    raw_err = _tv(noisy, ideal, n)
    for method in ("inverse", "ibu", "lstsq"):
        mit = cal.mitigate(noisy, method=method)
        assert abs(sum(mit.values()) - shots) < 1e-6 * shots
        assert _tv(mit, ideal, n) < raw_err / 8, (method, _tv(mit, ideal, n), raw_err)


def test_exact_inversion_with_expected_distribution():
    cal = ReadoutCalibration.from_rates(P01, P10)
    n = 4
    p_true = np.zeros(16); p_true[0] = 0.3; p_true[5] = 0.2; p_true[15] = 0.5
    p_obs = cal.assignment_matrix() @ p_true
    counts = {format(i, "04b"): float(v) * 1e9 for i, v in enumerate(p_obs)}
    inv, _ = cal.mitigate(counts, method="inverse", return_vector=True)
    assert np.abs(inv - p_true).max() < 1e-9
    ibu, info = cal.mitigate(counts, method="ibu", iterations=5000, tol=1e-15, return_vector=True)
    assert np.abs(ibu - p_true).max() < 1e-4


def test_full_model_captures_correlated_readout():
    # correlated error: reading |11> flips to |00> with prob 0.2, otherwise ideal
    n = 2
    A = np.eye(4); A[0b11, 0b11] = 0.8; A[0b00, 0b11] = 0.2
    runner = lambda prep: {format(i, "02b"): int(round(1e6 * A[i, int(prep, 2)])) for i in range(4) if A[i, int(prep, 2)] > 0}
    cal = ReadoutCalibration.calibrate(runner, 2, mode="full")
    raw = {"00": 400000 + 100000 * 1, "11": 400000}      # ideal 50/50 Bell, observed with 20% of |11> -> |00>
    ideal = {"00": 500000, "11": 500000}
    noisy = {"00": 500000 + 100000, "11": 400000}
    mit = cal.mitigate(noisy, method="inverse")
    assert abs(mit["00"] - 500000) < 1 and abs(mit["11"] - 500000) < 1
    tensor = ReadoutCalibration.from_rates([0, 0], [0.1, 0.1])
    assert abs(tensor.mitigate(noisy, method="inverse").get("11", 0) - 500000) > 1000      # tensor model cannot fix it


def test_expectation_value_estimators_agree():
    n, shots = 4, 500000
    ideal = {"0000": shots // 2, "1111": shots // 2}
    noisy = apply_readout_error(ideal, P01, P10, seed=4)
    cal = ReadoutCalibration.from_rates(P01, P10)
    # <Z0 Z1> of GHZ is +1 ; <Z0> is 0
    zz = cal.expectation_inverse(noisy, [0, 1])
    assert abs(zz - 1.0) < 0.01
    assert abs(cal.mitigate_expectation(noisy, [0, 1], method="ibu") - 1.0) < 0.01
    raw = sum(c * (-1) ** (int(k[0]) + int(k[1])) for k, c in noisy.items()) / shots
    assert abs(zz - 1.0) < abs(raw - 1.0) / 3


def test_reverse_key_order_and_validation():
    cal = ReadoutCalibration.from_rates([0.0, 0.2], [0.0, 0.0], reverse=True)    # qubit 1 reads 0 as 1 with 20%
    noisy = {"10": 200, "00": 800}                                               # highest bit = qubit 1
    mit = cal.mitigate(noisy, method="inverse")
    assert abs(mit["00"] - 1000) < 1e-6 and mit.get("10", 0) < 1e-6
    for bad in (lambda: ReadoutCalibration(2, single=[np.eye(2)]),
                lambda: ReadoutCalibration(1, single=[np.array([[0.5, 0.5], [0.4, 0.5]])]),
                lambda: cal.mitigate({}, method="ibu"),
                lambda: cal.mitigate({"00": 1}, method="nope"),
                lambda: apply_readout_error({"0": 1}, [1.5], 0.0)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")


def test_simplex_projection():
    p = project_to_simplex(np.array([0.7, 0.5, -0.2]))
    assert abs(p.sum() - 1) < 1e-12 and (p >= 0).all()
