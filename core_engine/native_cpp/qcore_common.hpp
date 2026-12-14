// qcore_common.hpp -- shared types and helpers for the C++17 / Eigen / OpenMP core.
//
// Design rules (the "memory-safe" contract of this module):
//   * No raw owning pointers: buffers are numpy arrays (pybind11) or Eigen/std containers (RAII).
//   * Inputs are read through Eigen::Map views of the numpy buffers: no NumPy<->Eigen copies for
//     tensors, statevectors and density matrices; results are written straight into the output array.
//   * Every shape / index / qubit argument is validated BEFORE any pointer arithmetic; violations throw
//     std::invalid_argument (-> Python ValueError) and never read or write out of bounds.
//   * Exceptions never cross an OpenMP region boundary.
//   * Convention (identical to the Python engine): qubit 0 is the MOST significant bit of an index.
#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <pybind11/stl.h>

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace qcore {

using cd = std::complex<double>;
using u64 = std::uint64_t;
using i64 = std::int64_t;
using CMatRM = Eigen::Matrix<cd, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using CMat = Eigen::Matrix<cd, Eigen::Dynamic, Eigen::Dynamic>;      // column-major (Eigen decompositions)
using CVec = Eigen::Matrix<cd, Eigen::Dynamic, 1>;
using RVec = Eigen::Matrix<double, Eigen::Dynamic, 1>;
using RMap = Eigen::Map<CMatRM>;
using CRMap = Eigen::Map<const CMatRM>;
using Arr = py::array_t<cd, py::array::c_style | py::array::forcecast>;   // converts only if it must
using ArrStrict = py::array_t<cd, py::array::c_style>;
using ArrD = py::array_t<double, py::array::c_style | py::array::forcecast>;
using ArrI = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

static constexpr int kParallelQubits = 14;       // statevectors below 2^14 amplitudes run single-threaded

inline int popc(u64 x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x) { x &= x - 1; ++c; }
    return c;
#endif
}

inline u64 bit_of(int q, int n) { return 1ULL << (n - 1 - q); }

[[noreturn]] inline void fail(const std::string& msg) { throw std::invalid_argument(msg); }

// complex128 view of any array-like; copies only when dtype/layout force it.
inline Arr as_arr(py::handle h, const char* what) {
    Arr a = Arr::ensure(h);
    if (!a) {
        PyErr_Clear();
        fail(std::string(what) + ": expected a complex128-convertible numpy array");
    }
    return a;
}

inline void need_shape(const Arr& a, int ndim, const char* what) {
    if (a.ndim() != ndim) fail(std::string(what) + ": expected a " + std::to_string(ndim) + "-D array");
}

// writable complex128 copy of the same shape (used when an input array is read-only)
inline Arr writable_copy(const Arr& a) {
    std::vector<py::ssize_t> shape(a.shape(), a.shape() + a.ndim());
    Arr c(shape);
    if (a.size()) std::memcpy(c.mutable_data(), a.data(), sizeof(cd) * static_cast<size_t>(a.size()));
    return c;
}

inline void check_qubits(const std::vector<int>& qs, int n, int kmax, const char* what) {
    const int k = static_cast<int>(qs.size());
    if (k < 1 || k > kmax) fail(std::string(what) + ": supports 1.." + std::to_string(kmax) + " qubits");
    if (n < 1 || n > 40) fail(std::string(what) + ": n_qubits must be in [1, 40]");
    u64 mask = 0;
    for (int q : qs) {
        if (q < 0 || q >= n) fail(std::string(what) + ": qubit index out of range");
        const u64 b = bit_of(q, n);
        if (mask & b) fail(std::string(what) + ": repeated qubit");
        mask |= b;
    }
}

}  // namespace qcore
