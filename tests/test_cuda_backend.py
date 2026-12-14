"""cuda_backend.py end-to-end against a CuPy STAND-IN whose kernels are the real qcore_cuda.cu compiled on the CPU
(native_cuda/cuda_cpu_shim.h).  Checks argument order/types, grids, fusion, device sampling, Kraus noise, measurement,
dynamic circuits, fallback.  (Not a substitute for running on a real GPU -- see cuda_backend.py header.)"""
import ctypes, os, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from core_engine import cuda_backend as gpu
from core_engine.circuit import QuantumCircuit
from noise_channel import kraus as K

_P, _I32, _I64, _U64, _F = "P", "i32", "i64", "u64", "f"
SPEC = {
    "apply_1q": [_P, _P, _I32, _I64], "apply_diag_1q": [_P, _F, _F, _F, _F, _I32, _I64],
    "apply_2q": [_P, _P, _I32, _I32, _I32, _I64], "apply_mc_1q": [_P, _P, _U64, _U64, _I64],
    "apply_mcx": [_P, _U64, _U64, _I64], "apply_mc_phase": [_P, _F, _F, _U64, _I64],
    "apply_swap": [_P, _U64, _U64, _I64], "abs2": [_P, _P, _I64], "sample_cdf": [_P, _I64, _P, _I64, _P],
    "prob_one": [_P, _I32, _I64, _P], "collapse": [_P, _I32, _I32, _F, _I64], "rdm_1q": [_P, _I32, _I64, _P],
    "rdm_2q": [_P, _I32, _I32, _I32, _I64, _P], "pauli_terms": [_P, _P, _P, _U64, _U64, _I64]}
CT = {_I32: (np.int32, ctypes.c_int), _I64: (np.int64, ctypes.c_longlong), _U64: (np.uint64, ctypes.c_ulonglong),
      _F: (np.float64, ctypes.c_double)}
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        out = os.path.join(tempfile.mkdtemp(), "shim.so")
        subprocess.run(["g++", "-O2", "-std=c++14", "-fPIC", "-shared", "-o", out,
                        os.path.join(HERE, "core_engine", "native_cuda", "cuda_shim_harness.cpp")], check=True)
        _LIB = ctypes.CDLL(out)
    return _LIB


class FakeModule:
    def __init__(self, broken=()):
        self.broken = set(broken)

    def get_function(self, name):
        fn = getattr(_lib(), "h_" + name)
        spec = SPEC[name]

        def call(grid, block, args):
            assert len(args) == len(spec), f"{name}: expected {len(spec)} args, got {len(args)}"
            if name in self.broken:
                return
            cargs = []
            for a, s in zip(args, spec):
                if s == _P:
                    assert isinstance(a, np.ndarray) and a.flags["C_CONTIGUOUS"], f"{name}: pointer arg must be a contiguous array"
                    cargs.append(a.ctypes.data_as(ctypes.c_void_p))
                else:
                    nt, ct = CT[s]
                    assert type(a) is nt, f"{name}: argument {a!r} must be {nt.__name__}, got {type(a).__name__}"
                    cargs.append(ct(a.item()))
            fn(*cargs, ctypes.c_int(grid[0]), ctypes.c_int(block[0]))
        return call


class FakeCP:
    complex128, float64, int64 = np.complex128, np.float64, np.int64
    random = np.random
    zeros, empty, cumsum = staticmethod(np.zeros), staticmethod(np.empty), staticmethod(np.cumsum)

    @staticmethod
    def asarray(a): return np.ascontiguousarray(a)
    @staticmethod
    def asnumpy(a): return np.asarray(a)


class installed:
    def __init__(self, broken=()): self.broken = broken
    def __enter__(self): gpu._install_for_testing(FakeCP, FakeModule(self.broken)); return self
    def __exit__(self, *a): gpu._uninstall_for_testing()


def _random_circuit(n, depth, seed):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(depth):
        k = int(rng.integers(8))
        a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        if k == 0: qc.h(a)
        elif k == 1: qc.rz(a, float(rng.normal()))
        elif k == 2: qc.cnot(a, b)
        elif k == 3: qc.cnot(a, b).cnot(b, a).cnot(a, b)           # same pair repeatedly -> fusion
        elif k == 4: qc.cphase(a, b, float(rng.normal())).rx(a, float(rng.normal()))
        elif k == 5: qc.swap(a, b)
        elif k == 6: qc.cz(a, b).u3(b, *[float(v) for v in rng.normal(size=3)])
        else: qc.add("ccx", [a, b, int(rng.choice([q for q in range(n) if q not in (a, b)]))]) if n >= 3 else qc.iswap(a, b)
    return qc


def test_fusion_is_exact_and_saves_launches():
    for seed in range(15):
        qc = _random_circuit(5, 40, seed)
        fused = gpu.fuse_gates(qc.ops)
        st = gpu.CPUState(5, force_numpy=True)
        for _k, qs, M in fused:
            st.apply_unitary_matrix(M, list(qs))
        assert abs(abs(np.vdot(st.to_host(), qc.statevector())) - 1) < 1e-12, seed
        assert np.allclose(st.to_host(), qc.statevector(), atol=1e-12)           # exact, including global phase
        assert len(fused) <= len(qc.ops)
    qc = QuantumCircuit(3)
    qc.h(0).h(1).cnot(0, 1).rz(1, 0.3).cnot(1, 0).cz(0, 1).rx(0, 0.4).cnot(1, 2).h(2)
    f = gpu.fuse_gates(qc.ops)
    assert len(f) <= 3 and gpu.fusion_stats(qc.ops, f)["saved"] >= 6


def test_fusion_handles_reversed_pair_orientation():
    qc = QuantumCircuit(2)
    qc.cnot(0, 1).cphase(1, 0, 0.7).cnot(1, 0)
    f = gpu.fuse_gates(qc.ops)
    assert len(f) == 1 and f[0][0] == "m2"
    st = gpu.CPUState(2, force_numpy=True); st.apply_unitary_matrix(f[0][2], list(f[0][1]))
    ref = QuantumCircuit(2); ref.h(0); ref.h(1)
    qc2 = QuantumCircuit(2); qc2.cnot(0, 1).cphase(1, 0, 0.7).cnot(1, 0)
    assert np.allclose(st.to_host(), qc2.statevector(), atol=1e-12)


def test_cpu_fallback_states_match_reference_for_every_dispatch_path():
    for force_numpy in (True, False):
        for seed in range(6):
            qc = _random_circuit(6, 30, seed)
            for fuse in (False, True):
                st = gpu.CPUState(6, force_numpy=force_numpy)
                gpu._apply_ops(st, qc.ops, fuse)
                assert np.allclose(st.to_host(), qc.statevector(), atol=1e-12), (force_numpy, seed, fuse)
    st = gpu.CPUState(5, force_numpy=True)
    st.apply_1q(gpu.gate_matrix("h"), 0); st.apply_1q(gpu.gate_matrix("h"), 1)
    st.apply_toffoli(0, 1, 4)
    ref = QuantumCircuit(5); ref.h(0).h(1); ref.add("ccx", [0, 1, 4])
    assert np.allclose(st.to_host(), ref.statevector(), atol=1e-12)


def test_gpu_state_with_cpu_compiled_kernels_matches_reference():
    with installed():
        assert gpu.available()
        for seed in range(6):
            qc = _random_circuit(6, 30, seed)
            for fuse in (False, True):
                st = gpu.GPUState(6)
                gpu._apply_ops(st, qc.ops, fuse)
                assert np.allclose(st.to_host(), qc.statevector(), atol=1e-12), (seed, fuse)
        st = gpu.GPUState(5)
        for q in range(5): st.apply_1q(gpu.gate_matrix("h"), q)
        st.apply_mcx([0, 1, 2], 4)                                   # 3-control MCX
        st.apply_cu(gpu.gate_matrix("rz", (0.8,)), 3, 0)             # CRZ
        ref = gpu.CPUState(5, force_numpy=True)               # independent NumPy implementation of the same ops
        for q in range(5): ref.apply_1q(gpu.gate_matrix("h"), q)
        ref.apply_mcx([0, 1, 2], 4)
        ref.apply_cu(gpu.gate_matrix("rz", (0.8,)), 3, 0)
        v = st.to_host()
        assert np.allclose(v, ref.to_host(), atol=1e-12)
        # truth table of the 3-control MCX itself on basis states
        for basis in range(32):
            t = gpu.GPUState(5); t.dev[:] = 0; t.dev[basis] = 1.0
            t.apply_mcx([0, 1, 2], 4)
            want = basis ^ 1 if (basis >> 4) & 1 and (basis >> 3) & 1 and (basis >> 2) & 1 else basis
            assert abs(t.to_host()[want] - 1) < 1e-14
        assert abs(np.linalg.norm(v) - 1) < 1e-12
        assert abs(st.pauli_expectation("ZIIII") - float(np.real(np.vdot(v, _apply_z0(v, 5))))) < 1e-12


def _apply_z0(v, n):
    w = v.copy()
    w[(np.arange(1 << n) >> (n - 1)) & 1 == 1] *= -1
    return w


def test_device_sampling_distribution_and_determinism():
    with installed():
        qc = QuantumCircuit(8)
        for q in range(8): qc.ry(q, 0.3 + 0.2 * q)
        qc.cnot(0, 7)
        res = gpu.run_circuit(qc, shots=200000, seed=3)
        assert res["backend"] == "cuda" and sum(res["counts"].values()) == 200000
        p = np.abs(qc.statevector()) ** 2
        emp = np.zeros(256)
        for k, v in res["counts"].items(): emp[int(k, 2)] = v / 200000
        assert 0.5 * np.abs(emp - p).sum() < 0.01
        assert res["counts"] == gpu.run_circuit(qc, shots=200000, seed=3)["counts"]
        assert res["fusion"]["gates_in"] >= res["fusion"]["launches_out"]


def test_kraus_amplitude_damping_on_device_matches_analytics():
    with installed():
        gamma = 0.3
        ops = K.amplitude_damping(gamma)
        rng = np.random.default_rng(1)
        decayed = 0
        T = 4000
        for _ in range(T):
            st = gpu.GPUState(3)
            st.apply_1q(gpu.gate_matrix("x"), 1)
            st.apply_kraus(ops, [1], rng)
            assert abs(np.linalg.norm(st.to_host()) - 1) < 1e-12
            decayed += int(st.probability_of_one(1) < 0.5)
        assert abs(decayed / T - gamma) < 0.03
        # 2-qubit channel: depolarizing on an entangled pair keeps the state normalised and trace-weights sum to 1
        st = gpu.GPUState(4); st.apply_1q(gpu.gate_matrix("h"), 0); st.apply_mcx([0], 3)
        st.apply_kraus(K.depolarizing(0.2, 2), [0, 3], rng)
        assert abs(np.linalg.norm(st.to_host()) - 1) < 1e-12


def test_noise_model_run_on_device_agrees_with_density_matrix():
    with installed():
        m = K.NoiseModel.from_profile("noisy_nisq")
        qc = QuantumCircuit(3); qc.h(0).cnot(0, 1).cnot(1, 2)
        res = gpu.run_circuit(qc, shots=6000, seed=5, noise=m, trajectories=300)
        ref = K.run_noisy_kraus(qc, m, shots=60000, method="density", seed=1)
        a = np.zeros(8); b = np.zeros(8)
        for k, v in res["counts"].items(): a[int(k, 2)] = v / 6000
        for k, v in ref["counts"].items(): b[int(k, 2)] = v / 60000
        assert 0.5 * np.abs(a - b).sum() < 0.06


def test_measurement_collapse_and_dynamic_circuit_on_device():
    with installed():
        rng = np.random.default_rng(2)
        st = gpu.GPUState(3); st.apply_1q(gpu.gate_matrix("h"), 0); st.apply_mcx([0], 2)
        out = st.measure_qubit(0, rng)
        assert abs(st.probability_of_one(2) - out) < 1e-12 and abs(np.linalg.norm(st.to_host()) - 1) < 1e-12
        qc = QuantumCircuit(2)
        qc.h(0).measure(0, 0).c_if("x", [1], bits=[0], value=1).measure(1, 1)
        r = gpu.run_circuit(qc, shots=2000, seed=4)
        assert set(r["counts"]) == {"00", "11"} and abs(r["counts"]["11"] / 2000 - 0.5) < 0.05


def test_failed_self_test_falls_back_to_cpu_and_says_so():
    with installed(broken=("apply_mcx",)):
        st = gpu.create_state(6)
        assert st.engine in ("cpp", "numpy")
        assert "GPU disabled" in gpu.info()["status"]
        try:
            gpu.create_state(6, prefer="cuda")
        except RuntimeError:
            pass
        else:
            raise AssertionError("prefer='cuda' must not silently fall back")


def test_no_gpu_environment_is_graceful():
    assert not gpu.available()                                     # this test env has no CuPy / GPU
    info = gpu.info()
    assert info["tested_on_hardware"] is False and info["engine_for_run_circuit"] in ("C++ core", "NumPy")
    qc = QuantumCircuit(4); qc.h(0).cnot(0, 1).cnot(1, 2).cnot(2, 3)
    r = gpu.run_circuit(qc, shots=2000, seed=1)
    assert r["backend"] in ("cpp", "numpy") and set(r["counts"]) == {"0000", "1111"}
    try:
        gpu.GPUState(4)
    except RuntimeError:
        pass
    else:
        raise AssertionError("GPUState must refuse to run without a GPU")
    for bad in (lambda: gpu.create_state(4, prefer="nope"), lambda: gpu.CPUState(3).apply_1q(np.eye(2), 7)):
        try:
            bad()
        except (ValueError, RuntimeError):
            continue
        raise AssertionError("invalid input accepted")
