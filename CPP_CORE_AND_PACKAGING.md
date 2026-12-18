# C++ core, CUDA backend, parity guarantees and packaging (v3.3)

## Layout

| file | content |
|---|---|
| `core_engine/native_cpp/qcore_common.hpp` | types, validation helpers (`check_qubits`, shape checks), zero-copy array access |
| `qcore_statevector.hpp` | 1q / 2q / kq gate kernels (OpenMP), Pauli kernels, Kraus-trajectory weights without state copies |
| `qcore_mps.hpp` | MPS contraction + gate + truncated SVD (fused), QR gauge moves, overlap/expectation/amplitude, canonical copy, perfect sampling, Schmidt values, Kraus jumps |
| `qcore_noise.hpp` | T1/T2 and depolarizing Kraus builders, in-place density-matrix channel (superoperator), readout, BB84 kernel; **v3.3:** explicit amplitude damping, phase damping, T1/T2 idle channel (`gamma = 1-exp(-t/T1)`, `lambda = 1-exp(-2t/Tphi)`), ZZ crosstalk `exp(-i phi/4 ZZ)`, `phi = 2 pi xi t` on statevectors and density matrices |
| `qcore_stabilizer.hpp` | **v3.3** bit-packed Clifford tableau (Aaronson-Gottesman CHP), Z measurement/reset, noisy multi-shot circuit executor (Pauli noise, measurement flips) |
| `qcore_cpp.cpp` | pybind11 module `_qcore_cpp` |
| `core_engine/native_cuda/qcore_cuda.cu` | **v3.3** GPU kernels (see below); `cuda_cpu_shim.h` + `cuda_shim_harness.cpp` compile the same file on a CPU for testing |
| `core_engine/cpp_backend.py` | loader, self-test, thin Python wrappers; `info()` / `has(feature)` |

## How the Python code uses it

`MPSState(engine="auto")`, `run_noisy_kraus(..., engine="auto")`, `DensityMatrix(n, engine=...)`, `simulate_bb84(..., backend="auto")`.
"auto" = C++ when the module is built and `QCORE_CPP != 0`; `"numpy"` is the untouched reference implementation; `"cpp"` raises if not available.
MPS tensors stay a plain Python list of complex128 C-contiguous arrays; C++ mutates the list entries, so all existing code that touches `.tensors` keeps working.

## Parity contract (what "identical" means)

* Primitives (SVD reconstruction, contraction, QR, Kraus operators, channel application): max difference <= 1e-12 (tests use 1e-13..1e-14 on small cases).
* Whole circuits: amplitudes / fidelity / probabilities / truncation error agree to <= 1e-10. SVD and QR are **gauge-dependent** (singular-vector phases, degenerate Schmidt values), so
  individual tensors differ between LAPACK and Eigen; every gauge-invariant quantity agrees.
* Random draws are consumed in the same order, so seeded sampling and BB84 results are *bit-identical*, not just close.
* Known edge: if a truncation cut falls exactly inside a degenerate pair of singular values, the two SVD libraries may keep different (equally valid) subspaces.

## Memory notes

Density-matrix channels are applied in place as a single superoperator `sum_k K (x) conj(K)` on the (ket, bra) index pair, so peak memory is 1 x 4^n (the NumPy reference allocates 2-3 x).
`sv_kraus_weights` computes trajectory branch probabilities from a d x d reduced matrix without copying the state.
Python-side results are written straight into freshly allocated NumPy arrays through `Eigen::Map` (no intermediate Eigen buffer for tensors).

## Safety checks performed

Compiled with `-Wall -Wextra` (no project warnings); the parity + C++ test files were run against an **AddressSanitizer** build: no errors.
UBSan/TSan were **not** run (the sandbox could not compile Eigen with UBSan). No `new/delete`/raw owning pointers in the module; exceptions never cross OpenMP regions.

## Platform status

Verified: Linux x86-64, GCC 13, Python 3.12, 1 core. **Not tested:** Windows (MSVC / MinGW), macOS, multi-core scaling, other Python versions.

## Building the C++ core (v3.3)

```bash
pip install pybind11
python build_cpp.py            # g++ -O3 -std=c++17 -fopenmp, Eigen is bundled in ./third_party/eigen; writes core_engine/native_cpp/_qcore_cpp*.so
```

Compiled clean with `-Wall -Wextra`. **The v3.3 additions (stabilizer, damping, ZZ) were not run under AddressSanitizer/UBSan** - only the v3.2 code was (see above).

## CUDA GPU backend (v3.3)

Status: kernel logic verified on a CPU (the `.cu` file is compiled unchanged through `cuda_cpu_shim.h`, tests in
`tests/test_cuda_kernels_cpu_shim.py` and `tests/test_cuda_backend.py`); **never executed on an NVIDIA GPU** (none was available).
`GPUState` runs a GPU-vs-NumPy self-test before first use and refuses to run if it fails. `info()["tested_on_hardware"]` is `False` until you change that.

### Run-time compilation (default, no nvcc needed)

```bash
pip install cupy-cuda12x            # or cupy-cuda11x; must match the installed CUDA toolkit
python -c "from core_engine import cuda_backend as g; print(g.info()); g.self_test()"
```

CuPy compiles `qcore_cuda.cu` with NVRTC (`--std=c++14`). The file has no external includes (own `double2`-style `cdbl` struct).

### Ahead-of-time compilation with nvcc (optional; for CI or to catch compile errors early)

```bash
cd core_engine/native_cuda
# pick the SM of your card: 70 V100, 75 T4/RTX20, 80 A100, 86 RTX30/A40, 89 RTX40/L4, 90 H100
nvcc -O3 -std=c++14 -arch=sm_80 --cubin -o qcore_cuda_sm80.cubin qcore_cuda.cu
nvcc -O3 -std=c++14 -arch=sm_80 --ptx   -o qcore_cuda_sm80.ptx   qcore_cuda.cu      # portable PTX
# fat binary for several GPUs:
nvcc -O3 -std=c++14 --cubin \
     -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_86,code=sm_86 -gencode arch=compute_90,code=sm_90 \
     -o qcore_cuda_fat.cubin qcore_cuda.cu
```

* **Do not** add `--use_fast_math`: it changes `double` rounding behaviour and would void the 1e-10 parity contract.
* `atomicAdd(double*, double)` (used by the reduction kernels) needs compute capability >= 6.0.
* Load a cubin from Python with `cupy.RawModule(path="qcore_cuda_sm80.cubin")`.
* Windows: use the "x64 Native Tools" prompt so `cl.exe` is on PATH, otherwise the same flags (`-allow-unsupported-compiler` only if your CUDA/MSVC pair requires it).

### What the GPU engine contains

| Kernel | Use |
|---|---|
| `apply_1q`, `apply_diag_1q` | arbitrary 1-qubit unitary; diagonal fast path (Z, S, T, RZ, P) |
| `apply_2q` | arbitrary 4x4 (the target of 2-qubit **gate fusion**) |
| `apply_mc_1q` | multi-controlled arbitrary 1-qubit gate (CRZ, CRX, CU, ...) |
| `apply_mcx` | CNOT / Toffoli / MCX as a pure amplitude swap on the controlled subspace |
| `apply_mc_phase` | CZ / CCZ / CP / MCZ |
| `apply_swap` | SWAP |
| `abs2` + `cupy.cumsum` + `sample_cdf` | shot sampling: every shot binary-searches the device CDF; only the shot indices return to the host |
| `rdm_1q`, `rdm_2q` | reduced density matrix of the target -> Kraus branch weights `tr(K rho K^dag)` (trajectory noise) |
| `prob_one`, `collapse` | mid-circuit measurement / reset |
| `pauli_terms` | Pauli expectation values |

Controlled kernels enumerate only the `2^(n-1-#controls)` amplitude groups that the gate touches (index rebuilt by inserting zero bits at the target/control
positions, controls forced to 1), so no thread idles. Fusion (`fuse_gates`) merges consecutive gates on the same qubit pair, including adjacent 1-qubit gates.

### Automatic fallback

`cuda_backend.create_state(n)` / `run_circuit(circuit)` return a `GPUState` only when CuPy imports, a device exists and the self-test passes; otherwise a `CPUState`
with the identical API running on `_qcore_cpp` (or plain NumPy if the C++ module is not built). `prefer="cuda"` raises instead of silently falling back;
`prefer="cpu"` forces the CPU.
