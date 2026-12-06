# C++ core, parity guarantees and packaging (v3.2)

## Layout

| file | content |
|---|---|
| `core_engine/native_cpp/qcore_common.hpp` | types, validation helpers (`check_qubits`, shape checks), zero-copy array access |
| `qcore_statevector.hpp` | 1q / 2q / kq gate kernels (OpenMP), Pauli kernels, Kraus-trajectory weights without state copies |
| `qcore_mps.hpp` | MPS contraction + gate + truncated SVD (fused), QR gauge moves, overlap/expectation/amplitude, canonical copy, perfect sampling, Schmidt values, Kraus jumps |
| `qcore_noise.hpp` | T1/T2 and depolarizing Kraus builders, in-place density-matrix channel (superoperator), readout, BB84 kernel |
| `qcore_cpp.cpp` | pybind11 module `_qcore_cpp` |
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
