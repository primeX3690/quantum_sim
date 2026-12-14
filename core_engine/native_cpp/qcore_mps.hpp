// qcore_mps.hpp -- Matrix-Product-State kernels: tensor contraction, truncated SVD two-site update,
// QR gauge moves, overlaps / expectation values, perfect sampling and Kraus-jump helpers.
//
// Tensor layout (identical to core_engine/mps_engine.py): site tensor T has shape (chi_left, 2, chi_right),
// C-contiguous complex128; qubit 0 = site 0 = most significant bit. A "state" is a Python list of such
// arrays; functions that change the state replace list entries in place, so MPSState.tensors stays a plain
// Python list and the Python API does not change. Tensors are read through Eigen::Map (no copies).
#pragma once
#include "qcore_common.hpp"
#include <memory>

namespace qcore {
namespace mps {

using Stride = Eigen::Stride<Eigen::Dynamic, 1>;
using SliceMap = Eigen::Map<const CMatRM, 0, Stride>;       // A[:, s, :] as an (l x r) matrix, no copy

inline py::ssize_t n_sites(const py::list& L) { return static_cast<py::ssize_t>(py::len(L)); }

inline Arr site(const py::list& L, py::ssize_t i) {
    if (i < 0 || i >= n_sites(L)) fail("MPS site index out of range");
    Arr a = as_arr(L[static_cast<size_t>(i)], "MPS tensor");
    if (a.ndim() != 3 || a.shape(1) != 2) fail("MPS tensor must have shape (chi_left, 2, chi_right)");
    return a;
}

inline void check_chain(const py::list& L) {
    const py::ssize_t n = n_sites(L);
    if (n < 1) fail("empty MPS");
    Arr prev = site(L, 0);
    if (prev.shape(0) != 1) fail("MPS: left boundary bond must be 1");
    for (py::ssize_t i = 1; i < n; ++i) {
        Arr cur = site(L, i);
        if (cur.shape(0) != prev.shape(2)) fail("MPS: neighbouring bond dimensions do not match");
        prev = cur;
    }
    if (prev.shape(2) != 1) fail("MPS: right boundary bond must be 1");
}

inline Arr new_tensor(i64 l, i64 r) {
    std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(l), 2, static_cast<py::ssize_t>(r)};
    return Arr(shape);
}

// ---- thin QR ------------------------------------------------------------------------------------------
struct QR { CMat Q; CMat R; };

inline QR thin_qr(const CMat& M) {
    Eigen::HouseholderQR<CMat> qr(M);
    const Eigen::Index k = std::min(M.rows(), M.cols());
    QR o;
    o.Q = qr.householderQ() * CMat::Identity(M.rows(), k);
    o.R = qr.matrixQR().topRows(k).template triangularView<Eigen::Upper>();
    return o;
}

// site c -> left-orthonormal, R pushed into site c+1  (gauge centre c -> c+1)
inline void shift_right(py::list& L, py::ssize_t c) {
    Arr Tc = site(L, c), Tn = site(L, c + 1);
    const i64 l = Tc.shape(0), r = Tc.shape(2), r2 = Tn.shape(2);
    if (Tn.shape(0) != r) fail("shift_right: bond mismatch");
    const QR qr = thin_qr(CMat(CRMap(Tc.data(), 2 * l, r)));
    const i64 k = qr.Q.cols();
    Arr Qn = new_tensor(l, k), Nn = new_tensor(k, r2);
    RMap(Qn.mutable_data(), 2 * l, k) = qr.Q;
    RMap(Nn.mutable_data(), k, 2 * r2).noalias() = qr.R * CRMap(Tn.data(), r, 2 * r2);
    L[static_cast<size_t>(c)] = Qn;
    L[static_cast<size_t>(c + 1)] = Nn;
}

// site c -> right-orthonormal (QR of the plain transpose, exactly as the NumPy engine), R pushed into c-1
inline void shift_left(py::list& L, py::ssize_t c) {
    Arr Tc = site(L, c), Tp = site(L, c - 1);
    const i64 l = Tc.shape(0), r = Tc.shape(2), l0 = Tp.shape(0);
    if (Tp.shape(2) != l) fail("shift_left: bond mismatch");
    const QR qr = thin_qr(CMat(CRMap(Tc.data(), l, 2 * r).transpose()));      // (2r x l) = Q R
    const i64 k = qr.Q.cols();
    Arr Qn = new_tensor(k, r), Nn = new_tensor(l0, k);
    RMap(Qn.mutable_data(), k, 2 * r) = qr.Q.transpose();
    RMap(Nn.mutable_data(), 2 * l0, k).noalias() = CRMap(Tp.data(), 2 * l0, l) * qr.R.transpose();
    L[static_cast<size_t>(c)] = Qn;
    L[static_cast<size_t>(c - 1)] = Nn;
}

inline int move_center(py::list& L, int center, int target) {
    const int n = static_cast<int>(n_sites(L));
    if (center < 0 || center >= n || target < 0 || target >= n) fail("move_center: site out of range");
    while (center < target) { shift_right(L, center); ++center; }
    while (center > target) { shift_left(L, center); --center; }
    return center;
}

// ---- single-site gate ---------------------------------------------------------------------------------
inline void apply_1q(py::list& L, int q, const Arr& gate) {
    if (gate.ndim() != 2 || gate.shape(0) != 2 || gate.shape(1) != 2) fail("apply_1q: gate must be 2x2");
    Arr T = site(L, q);
    if (!T.writeable()) T = writable_copy(T);
    // site() may return a CONVERTED copy (wrong dtype / strided input): always store T back, or the gate is lost
    L[static_cast<size_t>(q)] = T;
    const i64 l = T.shape(0), r = T.shape(2);
    const cd* g = gate.data();
    cd* p = T.mutable_data();
    #pragma omp parallel for schedule(static) if (l * r >= 65536)
    for (i64 i = 0; i < l; ++i) {
        cd* b0 = p + i * 2 * r;
        cd* b1 = b0 + r;
        for (i64 j = 0; j < r; ++j) {
            const cd a = b0[j], b = b1[j];
            b0[j] = g[0] * a + g[1] * b;
            b1[j] = g[2] * a + g[3] * b;
        }
    }
}

// ---- SVD ----------------------------------------------------------------------------------------------
struct Split { i64 keep = 0; double total = 0, kept = 0; bool guard_hit = false; };

template <class SVD>
inline Split split_two_site(const SVD& svd, i64 l, i64 r, int max_bond, double cutoff, int guard,
                            Arr& outA, Arr& outB) {
    const RVec& S = svd.singularValues();
    Split sp;
    const double thr = cutoff * std::max(S.size() ? S(0) : 0.0, 1e-300);
    i64 keep = 0;
    for (Eigen::Index i = 0; i < S.size(); ++i) if (S(i) > thr) ++keep;
    keep = std::max<i64>(keep, 1);
    if (guard > 0 && keep > guard) { sp.keep = keep; sp.guard_hit = true; return sp; }
    if (max_bond > 0) keep = std::min<i64>(keep, max_bond);
    keep = std::min<i64>(keep, S.size());
    for (Eigen::Index i = 0; i < S.size(); ++i) sp.total += S(i) * S(i);
    for (i64 i = 0; i < keep; ++i) sp.kept += S(i) * S(i);
    RVec Sk = S.head(keep);
    if (sp.kept > 0) Sk /= std::sqrt(sp.kept);                        // pin norm to 1 (truncation loss and round-off drift)
    sp.keep = keep;
    outA = new_tensor(l, keep);
    outB = new_tensor(keep, r);
    RMap(outA.mutable_data(), 2 * l, keep) = svd.matrixU().leftCols(keep);
    RMap(outB.mutable_data(), keep, 2 * r).noalias() =
        Sk.template cast<cd>().asDiagonal() * svd.matrixV().leftCols(keep).adjoint();
    return sp;
}

// Fused two-site update on sites (q, q+1): contract -> apply 4x4 gate -> SVD -> truncate -> renormalise.
// Returns guard keep (>0) if the bond guard tripped (state untouched), else 0. `te` / `fid` are the running
// truncation-error and fidelity-estimate accumulators of the Python object (updated like the NumPy engine).
inline int apply_adjacent(py::list& L, int& center, int q, const CMatRM& G, int max_bond, double cutoff,
                          int guard, double& te, double& fid) {
    const int n = static_cast<int>(n_sites(L));
    if (q < 0 || q + 1 >= n) fail("two-site update: qubit out of range");
    center = move_center(L, center, q);
    Arr A = site(L, q), B = site(L, q + 1);
    const i64 l = A.shape(0), m = A.shape(2), r = B.shape(2);
    if (B.shape(0) != m) fail("two-site update: bond mismatch");
    CMat M;
    {
        CMatRM theta(2 * l, 2 * r);
        theta.noalias() = CRMap(A.data(), 2 * l, m) * CRMap(B.data(), m, 2 * r);
        CMatRM tmp(4, r);
        for (i64 i = 0; i < l; ++i) {                                   // (l, s, t, r): per l a (4 x r) block
            RMap blk(theta.data() + i * 4 * r, 4, r);
            tmp.noalias() = G * blk;
            blk = tmp;
        }
        M = theta;                                                      // column-major for the SVD
    }
    Arr nA, nB;
    Split sp;
    if (std::min(M.rows(), M.cols()) <= 24) {
        Eigen::JacobiSVD<CMat> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
        sp = split_two_site(svd, l, r, max_bond, cutoff, guard, nA, nB);
    } else {
        Eigen::BDCSVD<CMat> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
        sp = split_two_site(svd, l, r, max_bond, cutoff, guard, nA, nB);
    }
    if (sp.guard_hit) return static_cast<int>(sp.keep);
    if (sp.total > 0) { te += (sp.total - sp.kept) / sp.total; fid *= sp.kept / sp.total; }
    L[static_cast<size_t>(q)] = nA;
    L[static_cast<size_t>(q + 1)] = nB;
    center = q + 1;
    return 0;
}

inline CMatRM swap_gate() {
    CMatRM S = CMatRM::Zero(4, 4);
    S(0, 0) = 1; S(1, 2) = 1; S(2, 1) = 1; S(3, 3) = 1;
    return S;
}

// Any 4x4 gate on ANY pair (SWAP routing, exact). Returns (center, te, fid, guard_keep).
inline py::tuple apply_2q(py::list L, int center, Arr gate, int q0, int q1, int max_bond, double cutoff,
                          int guard, double te, double fid) {
    const int n = static_cast<int>(n_sites(L));
    if (q0 < 0 || q0 >= n || q1 < 0 || q1 >= n) fail("apply_2q: qubit out of range");
    if (q0 == q1) fail("two-qubit gate needs two distinct qubits");
    if (gate.ndim() != 2 || gate.shape(0) != 4 || gate.shape(1) != 4) fail("apply_2q: gate must be 4x4");
    CMatRM G = CRMap(gate.data(), 4, 4);
    const CMatRM SW = swap_gate();
    if (q0 > q1) { G = SW * G * SW; std::swap(q0, q1); }
    int hit = 0;
    for (int k = q1 - 1; k > q0 && !hit; --k) hit = apply_adjacent(L, center, k, SW, max_bond, cutoff, guard, te, fid);
    if (!hit) hit = apply_adjacent(L, center, q0, G, max_bond, cutoff, guard, te, fid);
    for (int k = q0 + 1; k < q1 && !hit; ++k) hit = apply_adjacent(L, center, k, SW, max_bond, cutoff, guard, te, fid);
    return py::make_tuple(center, te, fid, hit);
}

// Whole-program execution (v3.4): a list of (matrix, qubits) blocks of 1 or 2 qubits, normally the output of
// fusion with max_fused = 2, so that runs of gates on one pair cost ONE SVD instead of one per gate, and there
// is no Python round trip per gate. Returns (center, te, fid, guard_keep, blocks_done).
inline py::tuple run_program(py::list L, int center, py::list program, int max_bond, double cutoff, int guard,
                             double te, double fid) {
    check_chain(L);
    const int n = static_cast<int>(n_sites(L));
    if (center < 0 || center >= n) fail("run_program: orthogonality centre out of range");
    i64 done = 0;
    for (py::handle h : program) {
        const py::sequence pair = py::cast<py::sequence>(h);
        const Arr G = as_arr(pair[0], "gate matrix");
        const std::vector<int> qs = py::cast<std::vector<int>>(pair[1]);
        if (qs.size() < 1 || qs.size() > 2 || qs[0] < 0 || qs[0] >= n || qs.back() < 0 || qs.back() >= n)
            fail("run_program: gates must act on 1 or 2 qubits inside the register");
        if (qs.size() == 1) {
            apply_1q(L, qs[0], G);
        } else {
            const py::tuple r = apply_2q(L, center, G, qs[0], qs[1], max_bond, cutoff, guard, te, fid);
            center = r[0].cast<int>();
            te = r[1].cast<double>();
            fid = r[2].cast<double>();
            const int hit = r[3].cast<int>();
            if (hit) return py::make_tuple(center, te, fid, hit, done);
        }
        ++done;
    }
    return py::make_tuple(center, te, fid, 0, done);
}

// ---- contractions: overlap / expectation / amplitude -----------------------------------------------------
// <B|A> = sum A[...] conj(B[...]); optional op (2x2) applied to A's site q (expectation values).
inline cd overlap(const py::list& LA, const py::list& LB, const Arr* op, int q) {
    const py::ssize_t n = n_sites(LA);
    if (n != n_sites(LB)) fail("overlap: chains have different length");
    check_chain(LA);
    check_chain(LB);
    CMatRM env = CMatRM::Ones(1, 1);
    for (py::ssize_t i = 0; i < n; ++i) {
        Arr A = site(LA, i), B = site(LB, i);
        if (A.shape(1) != 2 || B.shape(1) != 2) fail("overlap: physical dimension must be 2");
        if (op && i == q) {
            const cd* g = op->data();
            Arr Ao = writable_copy(A);
            const i64 a = A.shape(0), c = A.shape(2);
            cd* p = Ao.mutable_data();
            for (i64 x = 0; x < a; ++x)
                for (i64 y = 0; y < c; ++y) {
                    const cd u = A.data()[(x * 2 + 0) * c + y], v = A.data()[(x * 2 + 1) * c + y];
                    p[(x * 2 + 0) * c + y] = g[0] * u + g[1] * v;
                    p[(x * 2 + 1) * c + y] = g[2] * u + g[3] * v;
                }
            A = Ao;
        }
        const i64 a = A.shape(0), c = A.shape(2), b = B.shape(0), d = B.shape(2);
        if (env.rows() != a || env.cols() != b) fail("overlap: environment shape mismatch");
        CMatRM nxt = CMatRM::Zero(c, d);
        for (int s = 0; s < 2; ++s) {
            SliceMap As(A.data() + s * c, a, c, Stride(2 * c, 1));
            SliceMap Bs(B.data() + s * d, b, d, Stride(2 * d, 1));
            nxt.noalias() += As.transpose() * env * Bs.conjugate();
        }
        env = std::move(nxt);
    }
    return env(0, 0);
}

inline cd amplitude(const py::list& L, const std::string& bits) {
    check_chain(L);
    if (static_cast<py::ssize_t>(bits.size()) != n_sites(L)) fail("bitstring length must equal n_qubits");
    CVec v = CVec::Ones(1);
    for (py::ssize_t i = 0; i < n_sites(L); ++i) {
        const char ch = bits[static_cast<size_t>(i)];
        if (ch != '0' && ch != '1') fail("bitstring must contain only 0 and 1");
        Arr A = site(L, i);
        const i64 a = A.shape(0), c = A.shape(2);
        SliceMap As(A.data() + (ch - '0') * c, a, c, Stride(2 * c, 1));
        CVec nv = (v.transpose() * As).transpose();
        v = std::move(nv);
    }
    return v(0);
}

inline py::array_t<cd> to_statevector(const py::list& L) {
    check_chain(L);
    const py::ssize_t n = n_sites(L);
    if (n > 30) fail("to_statevector: refusing to build a 2^n vector for n > 30");
    CMatRM psi = CMatRM::Ones(1, 1);                                    // (rows x chi)
    for (py::ssize_t i = 0; i < n; ++i) {
        Arr A = site(L, i);
        const i64 a = A.shape(0), c = A.shape(2);
        CMatRM nxt(psi.rows() * 2, c);
        CMatRM prod = psi * CRMap(A.data(), a, 2 * c);                  // (rows x 2c)
        for (i64 row = 0; row < psi.rows(); ++row)
            for (int s = 0; s < 2; ++s)
                nxt.row(row * 2 + s) = prod.row(row).segment(s * c, c);
        psi = std::move(nxt);
    }
    py::array_t<cd> out(static_cast<py::ssize_t>(psi.rows()));
    std::memcpy(out.mutable_data(), psi.data(), sizeof(cd) * static_cast<size_t>(psi.rows()));
    return out;
}

// ---- right-canonical copy + perfect sampling -----------------------------------------------------------
inline py::list canonical_copy(const py::list& L) {
    check_chain(L);
    const py::ssize_t n = n_sites(L);
    py::list C;
    for (py::ssize_t i = 0; i < n; ++i) C.append(writable_copy(site(L, i)));
    for (py::ssize_t i = n - 1; i >= 1; --i) shift_left(C, i);
    return C;
}

inline py::dict sample(const py::list& canon, ArrD u) {
    check_chain(canon);
    const int n = static_cast<int>(n_sites(canon));
    if (u.ndim() != 2 || u.shape(1) != n) fail("sample: uniforms must have shape (shots, n_qubits)");
    const i64 shots = u.shape(0);
    std::vector<Arr> keep;                                              // keeps the arrays alive
    std::vector<const cd*> P(static_cast<size_t>(n));
    std::vector<i64> Lc(static_cast<size_t>(n)), Rc(static_cast<size_t>(n));
    i64 maxchi = 1;
    for (int i = 0; i < n; ++i) {
        keep.push_back(site(canon, i));
        P[static_cast<size_t>(i)] = keep.back().data();
        Lc[static_cast<size_t>(i)] = keep.back().shape(0);
        Rc[static_cast<size_t>(i)] = keep.back().shape(2);
        maxchi = std::max(maxchi, std::max(Lc[static_cast<size_t>(i)], Rc[static_cast<size_t>(i)]));
    }
    std::vector<std::string> keys(static_cast<size_t>(shots), std::string(static_cast<size_t>(n), '0'));
    const double* U = u.data();
    {
        py::gil_scoped_release nogil;
        #pragma omp parallel if (shots >= 64)
        {
            std::vector<cd> v(static_cast<size_t>(maxchi)), w0(static_cast<size_t>(maxchi)), w1(static_cast<size_t>(maxchi));
            #pragma omp for schedule(static)
            for (i64 sh = 0; sh < shots; ++sh) {
                v[0] = 1.0;
                std::string& key = keys[static_cast<size_t>(sh)];
                for (int i = 0; i < n; ++i) {
                    const i64 l = Lc[static_cast<size_t>(i)], r = Rc[static_cast<size_t>(i)];
                    const cd* A = P[static_cast<size_t>(i)];
                    for (i64 j = 0; j < r; ++j) { w0[static_cast<size_t>(j)] = 0; w1[static_cast<size_t>(j)] = 0; }
                    for (i64 a = 0; a < l; ++a) {
                        const cd va = v[static_cast<size_t>(a)];
                        const cd* r0 = A + (a * 2 + 0) * r;
                        const cd* r1 = A + (a * 2 + 1) * r;
                        for (i64 j = 0; j < r; ++j) { w0[static_cast<size_t>(j)] += va * r0[j]; w1[static_cast<size_t>(j)] += va * r1[j]; }
                    }
                    double p0 = 0, p1 = 0;
                    for (i64 j = 0; j < r; ++j) { p0 += std::norm(w0[static_cast<size_t>(j)]); p1 += std::norm(w1[static_cast<size_t>(j)]); }
                    const double tot = p0 + p1;
                    const int b = (U[sh * n + i] < p0 / tot) ? 0 : 1;
                    const std::vector<cd>& wb = b == 0 ? w0 : w1;
                    const double nb = std::sqrt(b == 0 ? p0 : p1);
                    for (i64 j = 0; j < r; ++j) v[static_cast<size_t>(j)] = wb[static_cast<size_t>(j)] / nb;
                    key[static_cast<size_t>(i)] = b ? '1' : '0';
                }
            }
        }
    }
    std::vector<std::pair<std::string, i64>> order;                     // first-occurrence order, like the dict in NumPy
    std::unordered_map<std::string, size_t> index;
    for (const std::string& k : keys) {
        auto it = index.find(k);
        if (it == index.end()) { index.emplace(k, order.size()); order.emplace_back(k, 1); }
        else ++order[it->second].second;
    }
    py::dict out;
    for (const auto& kv : order) out[py::str(kv.first)] = static_cast<py::int_>(kv.second);
    return out;
}

// singular values across the cut between qubit `bond` and `bond+1` (entanglement spectrum)
inline py::array_t<double> bond_singular_values(const py::list& L, int bond) {
    check_chain(L);
    const int n = static_cast<int>(n_sites(L));
    if (bond < 0 || bond > n - 2) fail("bond must be in [0, n_qubits-2]");
    py::list C;
    for (int i = 0; i < n; ++i) C.append(writable_copy(site(L, i)));
    for (int i = 0; i <= bond; ++i) shift_right(C, i);
    for (int i = n - 1; i > bond + 1; --i) shift_left(C, i);
    Arr T = site(C, bond + 1);
    const CMat M = CRMap(T.data(), T.shape(0), 2 * T.shape(2));
    RVec s;
    if (std::min(M.rows(), M.cols()) <= 24) s = Eigen::JacobiSVD<CMat>(M).singularValues();
    else s = Eigen::BDCSVD<CMat>(M).singularValues();
    py::array_t<double> out(static_cast<py::ssize_t>(s.size()));
    std::memcpy(out.mutable_data(), s.data(), sizeof(double) * static_cast<size_t>(s.size()));
    return out;
}

// ---- Kraus jump helpers (quantum trajectories on an MPS) ------------------------------------------------
inline py::array_t<double> kraus_weights(const py::list& L, int q, Arr ops) {
    Arr T = site(L, q);
    if (ops.ndim() != 3 || ops.shape(1) != 2 || ops.shape(2) != 2) fail("kraus_weights: ops must have shape (nk, 2, 2)");
    const i64 l = T.shape(0), r = T.shape(2), nk = ops.shape(0);
    py::array_t<double> out(static_cast<py::ssize_t>(nk));
    double* o = out.mutable_data();
    const cd* t = T.data();
    for (i64 k = 0; k < nk; ++k) {
        const cd* g = ops.data() + k * 4;
        double acc = 0;
        for (i64 a = 0; a < l; ++a)
            for (i64 j = 0; j < r; ++j) {
                const cd u = t[(a * 2) * r + j], v = t[(a * 2 + 1) * r + j];
                acc += std::norm(g[0] * u + g[1] * v) + std::norm(g[2] * u + g[3] * v);
            }
        o[k] = acc;
    }
    return out;
}

inline double site_norm2(const py::list& L, int q) {
    Arr T = site(L, q);
    double acc = 0;
    const cd* t = T.data();
    for (py::ssize_t i = 0; i < T.size(); ++i) acc += std::norm(t[i]);
    return acc;
}

// tensors[q] <- scale * (K . tensors[q])   (new array; the old one is released)
inline void apply_1q_scaled(py::list& L, int q, Arr K, double scale) {
    if (K.ndim() != 2 || K.shape(0) != 2 || K.shape(1) != 2) fail("apply_1q_scaled: operator must be 2x2");
    Arr T = site(L, q);
    Arr out = writable_copy(T);
    const i64 l = T.shape(0), r = T.shape(2);
    const cd* g = K.data();
    const cd* t = T.data();
    cd* o = out.mutable_data();
    for (i64 a = 0; a < l; ++a)
        for (i64 j = 0; j < r; ++j) {
            const cd u = t[(a * 2) * r + j], v = t[(a * 2 + 1) * r + j];
            o[(a * 2) * r + j] = scale * (g[0] * u + g[1] * v);
            o[(a * 2 + 1) * r + j] = scale * (g[2] * u + g[3] * v);
        }
    L[static_cast<size_t>(q)] = out;
}

}  // namespace mps
}  // namespace qcore
