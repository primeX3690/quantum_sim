"""Drop-in OpenQASM 2.0 / 3.0 circuits through the qsim CLI and the Python API; presets; auto-MPS."""
import json
import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from noise_channel.hardware_presets import get_preset  # noqa: E402
from public_api.quantum_core.runner import choose_backend, run_qasm_text  # noqa: E402
from public_api.quantum_core.sense import run_sense  # noqa: E402

H2 = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
H3 = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
BELL = H2 + "qreg q[2]; creg c[2]; h q[0]; cx q[0],q[1]; measure q -> c;"
GHZ = H3 + "qubit[5] q; bit[5] c; h q[0]; for int i in [0:3] { cx q[i], q[i+1]; } c = measure q;"
# QFT of |000> is the uniform superposition
QFT = H2 + ("qreg q[3]; creg c[3]; h q[2]; cu1(pi/2) q[1],q[2]; cu1(pi/4) q[0],q[2]; h q[1]; "
            "cu1(pi/2) q[0],q[1]; h q[0]; swap q[0],q[2]; measure q -> c;")
# 2-qubit Grover marking |11>: one iteration is exact
GROVER = H2 + ("qreg q[2]; creg c[2]; h q; cz q[0],q[1]; h q; x q; cz q[0],q[1]; x q; h q; measure q -> c;")
VQE = H3 + ("input float theta; qubit[2] q; bit[2] c; ry(theta) q[0]; cx q[0], q[1]; c = measure q;")
TELEPORT = H3 + """
qubit[3] q; bit[1] m0; bit[1] m1; bit[1] out;
ry(1.2) q[0];
h q[1]; cx q[1], q[2];
cx q[0], q[1]; h q[0];
m0[0] = measure q[0];
m1[0] = measure q[1];
if (m1[0] == 1) { x q[2]; }
if (m0[0] == 1) { z q[2]; }
out[0] = measure q[2];
"""


def cli(*args, cwd=None):
    env = dict(os.environ, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-m", "public_api.quantum_core", *args], capture_output=True,
                          text=True, cwd=cwd or ROOT, env=env, timeout=300)


def cli_json(tmp_path, src, *extra):
    f = tmp_path / "c.qasm"
    f.write_text(src, encoding="utf-8")
    r = cli("run", str(f), "--json", "--seed", "7", "--shots", "2000", *extra)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.parametrize("src,support", [
    (BELL, {"00", "11"}), (GHZ, {"00000", "11111"}),
    (QFT, {format(i, "03b") for i in range(8)}), (GROVER, {"11"})])
def test_cli_and_api_run_standard_circuits(tmp_path, src, support):
    a = cli_json(tmp_path, src)
    assert set(a["counts"]) == support and sum(a["counts"].values()) == 2000
    assert run_qasm_text(src, shots=2000, seed=7)["counts"] == a["counts"]


def test_vqe_ansatz_with_input_parameter():
    from qasm import openqasm
    prog = openqasm.parse(VQE, params={"theta": 1.0})
    counts = prog.circuit.run(shots=20000, seed=1)["counts"]
    assert set(counts) == {"00", "11"}
    assert abs(counts["11"] / 20000 - math.sin(0.5) ** 2) < 0.015


def test_dynamic_teleportation(tmp_path):
    a = cli_json(tmp_path, TELEPORT)
    assert a["dynamic"]
    # printed register order is highest bit first: the first character is `out`
    p1 = sum(v for k, v in a["counts"].items() if k[0] == "1") / 2000
    assert abs(p1 - math.sin(0.6) ** 2) < 0.05


@pytest.mark.parametrize("noise", ["ibm_fez", "ibm_sherbrooke", "ionq_aria", "ionq_forte", "ideal"])
def test_every_requested_noise_profile_runs(tmp_path, noise):
    a = cli_json(tmp_path, BELL, "--noise", noise)
    good = (a["counts"].get("00", 0) + a["counts"].get("11", 0)) / 2000
    assert a["noise"] == noise and good > 0.93
    assert (good == 1.0) == (noise == "ideal")


def test_ionq_presets_values():
    for name in ("ionq_aria", "ionq_forte"):
        p = get_preset(name)
        assert p["connectivity"] == "all-to-all" and p["t1_us"] == 1e7 and p["t2_us"] == 1e6
        assert p["gate_time_2q_ns"] >= 6e5 and 0 < p["error_1q"] < p["error_2q"] < 0.01


def ghz(n):
    return H2 + f"qreg q[{n}]; creg c[{n}]; h q[0]; " + "".join(
        f"cx q[{i}],q[{i + 1}]; " for i in range(n - 1)) + "measure q -> c;"


@pytest.mark.parametrize("extra", [[], ["--noise", "ionq_forte"]])
def test_auto_mps_routes_26_and_more_qubits(tmp_path, extra):
    f = tmp_path / "g.qasm"
    f.write_text(ghz(28), encoding="utf-8")
    r = cli("run", str(f), "--auto-mps", "--shots", "40", "--seed", "1", "--json", *extra)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert "auto-mps" in r.stderr and d["backend"] == "mps"
    assert all(len(k) == 28 for k in d["counts"])
    if not extra:
        assert set(d["counts"]) <= {"0" * 28, "1" * 28}


def test_auto_mps_memory_rule():
    assert choose_backend(25, "auto", True, available=1e12)[0] == "mps"
    assert choose_backend(20, "auto", True, available=1e12) == ("auto", None)
    assert choose_backend(20, "cpp", True, available=2e7)[0] == "mps"     # 16.8 MB > 60 % of 20 MB
    assert choose_backend(26, "auto", False) == ("auto", None)


def test_sense_commands_and_physics_guards():
    r = run_sense("nv_diamond", "ramsey", field_nt=50)
    assert abs(r["estimated_field_nt"] - 50) < 5 * r["cramer_rao_std_nt"]
    for proto in ("odmr", "hahn_echo", "cpmg"):
        assert run_sense("nv_diamond", proto, field_nt=50)["protocol"] == proto
    assert run_sense("rydberg_rf", "odmr")["resolved"]
    with pytest.raises(ValueError):
        run_sense("rydberg_rf", "odmr", field_nt=50)
    with pytest.raises(ValueError):
        run_sense("rydberg_rf", "ramsey")


def test_cli_errors_are_clean(tmp_path):
    f = tmp_path / "bad.qasm"
    f.write_text("OPENQASM 2.0; qreg q[1]; nope q[0];", encoding="utf-8")
    for args in (("run", str(f)), ("run", str(tmp_path / "missing.qasm"))):
        r = cli(*args)
        assert r.returncode == 2 and "qsim: error:" in r.stderr and "Traceback" not in r.stderr
