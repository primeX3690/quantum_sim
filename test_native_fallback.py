"""tests/test_native_fallback.py -- the engine must stay correct and say WHY when native C is unavailable."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SNIPPET = (
    "import sys; sys.path.insert(0, %r)\n"
    "from core_engine import kernels\n"
    "from core_engine.circuit import QuantumCircuit\n"
    "i = kernels.info()\n"
    "qc = QuantumCircuit(3).h(0).cnot(0, 1).cnot(1, 2)\n"
    "sv = qc.statevector()\n"
    "print(i['backend'], '|', i['status'], '|', round(abs(sv[0])**2, 6), round(abs(sv[7])**2, 6))\n"
) % ROOT


def _run(env_extra, build_dir=None):
    env = dict(os.environ)
    env.update(env_extra)
    env["PYTHONPATH"] = ROOT
    return subprocess.run([sys.executable, "-c", _SNIPPET], capture_output=True, text=True, env=env, timeout=120)


def test_disabled_by_env_uses_numpy_and_stays_correct():
    r = _run({"QCORE_NATIVE": "0"})
    assert r.returncode == 0, r.stderr
    backend, status, probs = [x.strip() for x in r.stdout.strip().split("|")]
    assert backend == "numpy" and "QCORE_NATIVE=0" in status
    assert probs == "0.5 0.5"


def test_missing_compiler_falls_back_cleanly():
    """No compiler on PATH and no prebuilt library: status explains it, results are still right."""
    import tempfile
    import shutil
    work = tempfile.mkdtemp()
    try:
        # copy the package WITHOUT the prebuilt library so a build would be required
        shutil.copytree(os.path.join(ROOT, "core_engine"), os.path.join(work, "core_engine"),
                        ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.dll", "*.dylib", "*.failed"))
        shutil.copytree(os.path.join(ROOT, "algorithms"), os.path.join(work, "algorithms"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        snippet = _SNIPPET.replace(repr(ROOT), repr(work))
        empty = os.path.join(work, "empty_path")
        os.makedirs(empty)
        env = dict(os.environ, PATH=empty, PYTHONPATH=work)   # no gcc/clang/cc/cl reachable
        env.pop("CC", None)
        r = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, env=env, timeout=120)
        assert r.returncode == 0, r.stderr
        backend, status, probs = [x.strip() for x in r.stdout.strip().split("|")]
        assert backend == "numpy" and "no working C compiler" in status, status
        assert probs == "0.5 0.5"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_native_and_numpy_agree_when_native_present():
    from core_engine import kernels
    if kernels.info()["backend"] != "native":
        class SkipTest(Exception):
            pass
        raise SkipTest("native kernel not available on this machine")
    import numpy as np
    rng = np.random.default_rng(3)
    g = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    base = rng.normal(size=1 << 8) + 1j * rng.normal(size=1 << 8)
    a = kernels.apply_1q(base.copy(), g, 3, 8, use_native=True)
    b = kernels.apply_1q(base.copy(), g, 3, 8, use_native=False)
    assert np.max(np.abs(a - b)) < 1e-10
