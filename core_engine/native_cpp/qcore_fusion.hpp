// qcore_fusion.hpp -- gate fusion, DAG sweep scheduling and cache-blocked execution.
//
//   1. fuse():     merges gates that are adjacent in the circuit DAG into dense blocks (<= max_fused qubits) or
//                  diagonal blocks (<= 8 qubits), only when the estimated cost does not go up.
//   2. schedule(): groups blocks into "sweeps". A sweep touches at most block_bits distinct index bits for its
//                  dense blocks, so the whole group runs inside one cache-sized chunk per memory pass. Blocks on
//                  disjoint qubits commute, so the scheduler may pull a later block forward (DAG order is kept).
//                  Diagonal blocks never consume a slot: a bit outside the chunk is a constant inside it.
//   3. run():      one OpenMP parallel region for the whole program (no fork/join per gate), static schedule,
//                  64-byte aligned per-thread scratch. Results do not depend on the thread count.
#pragma once
#include "qcore_common.hpp"
#include "qcore_simd.hpp"

#include <cstdlib>
#include <iterator>
#include <memory>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace qcore {
namespace fusion {

using simd::kMaxDense;
using simd::kMaxDiag;

struct Block {
    std::vector<int> bits;           // global bit positions, ascending; matrix-index bit j <-> bits[j]
    bool diag = false;
    bool alive = true;
    CMatRM M;                        // dense blocks
    std::vector<cd> d;               // diagonal blocks
    // bit mask for the scheduler; only meaningful for registers of at most 64 qubits
    u64 mask() const {
        u64 m = 0;
        for (int b : bits) m |= 1ULL << b;
        return m;
    }
};

inline std::vector<int> bit_union(const Block& a, const Block& b) {
    std::vector<int> u;
    std::set_union(a.bits.begin(), a.bits.end(), b.bits.begin(), b.bits.end(), std::back_inserter(u));
    return u;
}

struct Stats {
    i64 input_gates = 0, fused_blocks = 0, sweeps = 0, chunked_sweeps = 0;
    int block_bits = 0, level = 0;
};

// ---- aligned memory --------------------------------------------------------------------------------------
inline void* aligned_alloc64(std::size_t bytes) {
    void* p = nullptr;
#if defined(_MSC_VER) || defined(__MINGW32__)
    p = _aligned_malloc(bytes, 64);
#else
    if (posix_memalign(&p, 64, bytes) != 0) p = nullptr;
#endif
    if (!p) throw std::bad_alloc();
    return p;
}
inline void aligned_free64(void* p) {
#if defined(_MSC_VER) || defined(__MINGW32__)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// ---- building blocks -------------------------------------------------------------------------------------
// Gate in the engine convention (qubits[0] = most significant bit of the gate index) -> canonical Block.
inline Block make_block(const CMatRM& G, const std::vector<int>& qubits, int n) {
    const int k = static_cast<int>(qubits.size());
    const int dim = 1 << k;
    std::vector<std::pair<int, int>> order;                       // (bit position, input matrix bit)
    for (int i = 0; i < k; ++i) order.emplace_back(n - 1 - qubits[static_cast<size_t>(i)], k - 1 - i);
    std::sort(order.begin(), order.end());
    Block b;
    for (const auto& pr : order) b.bits.push_back(pr.first);
    std::vector<int> perm(static_cast<size_t>(dim), 0);
    for (int m = 0; m < dim; ++m)
        for (int j = 0; j < k; ++j)
            if (m & (1 << j)) perm[static_cast<size_t>(m)] |= 1 << order[static_cast<size_t>(j)].second;
    CMatRM C(dim, dim);
    b.diag = true;
    for (int r = 0; r < dim; ++r)
        for (int c = 0; c < dim; ++c) {
            C(r, c) = G(perm[static_cast<size_t>(r)], perm[static_cast<size_t>(c)]);
            if (r != c && C(r, c) != cd(0, 0)) b.diag = false;
        }
    if (b.diag) {
        b.d.resize(static_cast<size_t>(dim));
        for (int r = 0; r < dim; ++r) b.d[static_cast<size_t>(r)] = C(r, r);
    } else {
        b.M = std::move(C);
    }
    return b;
}

// index of `sub` (bits of b) inside the union index m
inline int sub_index(int m, const std::vector<int>& where) {
    int s = 0;
    for (size_t j = 0; j < where.size(); ++j) s |= ((m >> where[j]) & 1) << j;
    return s;
}
inline std::vector<int> positions_in(const std::vector<int>& bits, const std::vector<int>& uni) {
    std::vector<int> w;
    for (int b : bits) w.push_back(static_cast<int>(std::lower_bound(uni.begin(), uni.end(), b) - uni.begin()));
    return w;
}
inline CMatRM embed_dense(const Block& b, const std::vector<int>& uni) {
    const int dim = 1 << static_cast<int>(uni.size());
    const std::vector<int> w = positions_in(b.bits, uni);
    int own = 0;
    for (int p : w) own |= 1 << p;
    CMatRM E = CMatRM::Zero(dim, dim);
    for (int r = 0; r < dim; ++r) {
        const int sr = sub_index(r, w);
        if (b.diag) { E(r, r) = b.d[static_cast<size_t>(sr)]; continue; }
        for (int c = 0; c < dim; ++c)
            if ((r & ~own) == (c & ~own)) E(r, c) = b.M(sr, sub_index(c, w));
    }
    return E;
}

// first then second  ->  second * first
inline Block merge(const Block& first, const Block& second) {
    Block out;
    out.bits = bit_union(first, second);
    out.diag = first.diag && second.diag;
    if (out.diag) {
        const int dim = 1 << static_cast<int>(out.bits.size());
        const auto w1 = positions_in(first.bits, out.bits), w2 = positions_in(second.bits, out.bits);
        out.d.resize(static_cast<size_t>(dim));
        for (int m = 0; m < dim; ++m)
            out.d[static_cast<size_t>(m)] = first.d[static_cast<size_t>(sub_index(m, w1))] *
                                            second.d[static_cast<size_t>(sub_index(m, w2))];
    } else {
        out.M.noalias() = embed_dense(second, out.bits) * embed_dense(first, out.bits);
    }
    return out;
}

// relative cost of one block per amplitude: fixed per-block overhead + 2^k complex multiply-adds
inline double block_cost(int k, bool diag) { return diag ? 1.0 : 3.0 + static_cast<double>(1 << k); }

inline bool worth_merging(const Block& a, const Block& b, int max_fused, int max_diag) {
    const int k = static_cast<int>(bit_union(a, b).size());
    const bool diag = a.diag && b.diag;
    if (diag) return k <= max_diag;
    if (k > max_fused) return false;
    return block_cost(k, false) <= block_cost(static_cast<int>(a.bits.size()), a.diag) +
                                       block_cost(static_cast<int>(b.bits.size()), b.diag);
}

inline std::vector<Block> fuse(std::vector<Block>&& gates, int n, int max_fused, int max_diag = kMaxDiag) {
    std::vector<Block> out;
    out.reserve(gates.size());
    std::vector<i64> last(static_cast<size_t>(n), -1);          // last block touching each bit
    auto is_latest = [&](i64 idx) {                             // nothing after block idx touches its bits
        for (int b : out[static_cast<size_t>(idx)].bits) if (last[static_cast<size_t>(b)] != idx) return false;
        return true;
    };
    for (Block& g : gates) {
        i64 cand = -1;
        for (int b : g.bits) cand = std::max(cand, last[static_cast<size_t>(b)]);
        i64 home;
        if (cand >= 0 && max_fused > 0 && worth_merging(out[static_cast<size_t>(cand)], g, max_fused, max_diag)) {
            out[static_cast<size_t>(cand)] = merge(out[static_cast<size_t>(cand)], g);
            home = cand;
        } else {
            home = static_cast<i64>(out.size());
            out.push_back(std::move(g));
        }
        const std::vector<int> bits = out[static_cast<size_t>(home)].bits;
        for (int b : bits) {
            const i64 p = last[static_cast<size_t>(b)];
            // pull an older neighbour forward into `home` when it is still the latest block on all of its bits
            if (p >= 0 && p != home && p < home && out[static_cast<size_t>(p)].alive && max_fused > 0 && is_latest(p) &&
                worth_merging(out[static_cast<size_t>(p)], out[static_cast<size_t>(home)], max_fused, max_diag)) {
                const std::vector<int> pbits = out[static_cast<size_t>(p)].bits;
                out[static_cast<size_t>(home)] = merge(out[static_cast<size_t>(p)], out[static_cast<size_t>(home)]);
                out[static_cast<size_t>(p)].alive = false;
                for (int q : pbits) last[static_cast<size_t>(q)] = home;
            }
        }
        for (int b : out[static_cast<size_t>(home)].bits)          // never move a bit's pointer backwards: a block
            last[static_cast<size_t>(b)] = std::max(last[static_cast<size_t>(b)], home);   // after `home` may own it
    }
    std::vector<Block> alive;
    alive.reserve(out.size());
    for (Block& b : out) if (b.alive) alive.push_back(std::move(b));
    return alive;
}

// ---- scheduling ------------------------------------------------------------------------------------------
struct Sweep {
    std::vector<int> blocks;
    u64 active = 0;                  // index bits held inside one chunk
};

inline std::vector<Sweep> schedule(const std::vector<Block>& blocks, int n, int block_bits, int high_bits) {
    std::vector<Sweep> sweeps;
    if (blocks.empty()) return sweeps;
    if (n <= block_bits) {
        Sweep s;
        s.active = (n >= 64) ? ~0ULL : ((1ULL << n) - 1);
        for (int i = 0; i < static_cast<int>(blocks.size()); ++i) s.blocks.push_back(i);
        sweeps.push_back(std::move(s));
        return sweeps;
    }
    const int low = block_bits - high_bits;
    const u64 low_mask = (1ULL << low) - 1;
    const u64 full = (1ULL << n) - 1;
    std::vector<int> pending(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) pending[i] = static_cast<int>(i);
    while (!pending.empty()) {
        Sweep s;
        u64 blocked = 0, high = 0;
        std::vector<int> rest;
        size_t i = 0;
        for (; i < pending.size() && blocked != full && i < 4096; ++i) {
            const Block& b = blocks[static_cast<size_t>(pending[i])];
            const u64 mask = b.mask();
            bool take = !(mask & blocked);
            if (take && !b.diag) {
                const u64 need = high | (mask & ~low_mask);
                if (popc(need) <= high_bits) high = need;
                else take = false;
            }
            if (take) s.blocks.push_back(pending[i]);
            else { blocked |= mask; rest.push_back(pending[i]); }
        }
        rest.insert(rest.end(), pending.begin() + static_cast<std::ptrdiff_t>(i), pending.end());
        s.active = low_mask | high;
        for (int bit = low; bit < n && popc(s.active) < block_bits; ++bit) s.active |= 1ULL << bit;
        sweeps.push_back(std::move(s));
        pending.swap(rest);
    }
    return sweeps;
}

// ---- execution -------------------------------------------------------------------------------------------
struct Prepared {
    simd::Gate gate;                              // dense, or diagonal with all bits inside the chunk
    std::vector<simd::Gate> variants;             // diagonal with outer bits: one gate per outer pattern
    std::vector<int> outer_bits;
};

inline void set_dense(simd::Gate& g, const CMatRM& M) {
    const int dim = static_cast<int>(M.rows());
    g.mre.resize(static_cast<size_t>(dim) * static_cast<size_t>(dim));
    g.mim.resize(g.mre.size());
    g.col.resize(g.mre.size());
    for (int r = 0; r < dim; ++r)
        for (int c = 0; c < dim; ++c) {
            g.mre[static_cast<size_t>(r * dim + c)] = M(r, c).real();
            g.mim[static_cast<size_t>(r * dim + c)] = M(r, c).imag();
            g.col[static_cast<size_t>(c * dim + r)] = M(r, c);
        }
}

inline Prepared prepare(const Block& b, u64 active) {
    Prepared p;
    auto local = [&](int bit) { return popc(active & ((1ULL << bit) - 1)); };
    std::vector<int> in_idx, out_idx;
    for (int j = 0; j < static_cast<int>(b.bits.size()); ++j) {
        if (active & (1ULL << b.bits[static_cast<size_t>(j)])) in_idx.push_back(j);
        else out_idx.push_back(j);
    }
    if (!b.diag) {                                // the scheduler guarantees every dense bit is active
        p.gate.k = static_cast<int>(b.bits.size());
        for (int j = 0; j < p.gate.k; ++j) p.gate.pos[j] = local(b.bits[static_cast<size_t>(j)]);
        set_dense(p.gate, b.M);
        return p;
    }
    auto make = [&](int outer_value) {
        simd::Gate g;
        g.diag = true;
        g.k = static_cast<int>(in_idx.size());
        for (int j = 0; j < g.k; ++j) g.pos[j] = local(b.bits[static_cast<size_t>(in_idx[static_cast<size_t>(j)])]);
        g.table.resize(static_cast<size_t>(1) << g.k);
        for (int m = 0; m < (1 << g.k); ++m) {
            int full = 0;
            for (int j = 0; j < g.k; ++j) full |= ((m >> j) & 1) << in_idx[static_cast<size_t>(j)];
            for (size_t j = 0; j < out_idx.size(); ++j) full |= ((outer_value >> j) & 1) << out_idx[j];
            g.table[static_cast<size_t>(m)] = b.d[static_cast<size_t>(full)];
        }
        return g;
    };
    if (out_idx.empty()) { p.gate = make(0); return p; }
    for (int j : out_idx) p.outer_bits.push_back(b.bits[static_cast<size_t>(j)]);
    for (int v = 0; v < (1 << static_cast<int>(out_idx.size())); ++v) p.variants.push_back(make(v));
    return p;
}

// scatter the low bits of v into the set positions of mask (software PDEP)
inline u64 deposit(u64 v, u64 mask) {
    u64 out = 0;
    while (mask) {
        const u64 low = mask & (~mask + 1);
        if (v & 1) out |= low;
        v >>= 1;
        mask ^= low;
    }
    return out;
}

inline void run_sweep(cd* psi, int n, u64 active, const std::vector<Prepared>& gates, cd* scratch, i64 chunk, int level) {
    const int nb = popc(active);
    const u64 full = (1ULL << n) - 1;
    const u64 base = deposit(static_cast<u64>(chunk), full & ~active);
    int lead = 0;
    while (lead < nb && (active & (1ULL << lead))) ++lead;        // contiguous run length of one segment
    const u64 seg = 1ULL << lead;
    const u64 upper = active & ~(seg - 1);
    const i64 nseg = 1LL << (nb - lead);
    cd* work = psi + base;
    if (nseg > 1) {
        for (i64 s = 0; s < nseg; ++s)
            std::memcpy(static_cast<void*>(scratch + s * static_cast<i64>(seg)), psi + (base | deposit(static_cast<u64>(s), upper)),
                        seg * sizeof(cd));
        work = scratch;
    }
    for (const Prepared& p : gates) {
        if (p.variants.empty()) { simd::run_gate(work, nb, p.gate, level); continue; }
        int v = 0;
        for (size_t j = 0; j < p.outer_bits.size(); ++j) v |= static_cast<int>((base >> p.outer_bits[j]) & 1) << j;
        simd::run_gate(work, nb, p.variants[static_cast<size_t>(v)], level);
    }
    if (nseg > 1)
        for (i64 s = 0; s < nseg; ++s)
            std::memcpy(static_cast<void*>(psi + (base | deposit(static_cast<u64>(s), upper))), scratch + s * static_cast<i64>(seg),
                        seg * sizeof(cd));
}

struct Options {
    int max_fused = 3;
    int block_bits = 14;             // 2^14 amplitudes = 256 KiB, fits the L2 cache of common desktop CPUs
    int high_bits = 7;
};

inline Stats run(cd* psi, int n, std::vector<Block>&& gates, const Options& opt) {
    Stats st;
    st.input_gates = static_cast<i64>(gates.size());
    st.level = simd::active_level();
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    int bb = std::max(8, std::min(opt.block_bits, 24));
    if (threads > 1 && n >= 14) {                                  // leave at least 4 chunks per thread
        int lg = 0;
        while ((1 << lg) < threads) ++lg;
        bb = std::max(10, std::min(bb, n - lg - 2));
    }
    const int hb = std::max(kMaxDense, std::min(opt.high_bits, bb - 3));
    st.block_bits = std::min(bb, n);
    const std::vector<Block> blocks = fuse(std::move(gates), n, opt.max_fused);
    st.fused_blocks = static_cast<i64>(blocks.size());
    const std::vector<Sweep> sweeps = schedule(blocks, n, bb, hb);
    st.sweeps = static_cast<i64>(sweeps.size());

    std::vector<std::vector<Prepared>> prepared(sweeps.size());
    for (size_t s = 0; s < sweeps.size(); ++s)
        for (int i : sweeps[s].blocks) prepared[s].push_back(prepare(blocks[static_cast<size_t>(i)], sweeps[s].active));

    const bool chunked = n > bb;
    st.chunked_sweeps = chunked ? st.sweeps : 0;
    std::vector<std::unique_ptr<cd, void (*)(void*)>> scratch;
    const bool par = chunked && threads > 1;
    for (int t = 0; t < (par ? threads : 1); ++t)
        scratch.emplace_back(chunked ? static_cast<cd*>(aligned_alloc64(sizeof(cd) << bb)) : nullptr,
                             [](void* p) { if (p) aligned_free64(p); });

#ifdef _OPENMP
#pragma omp parallel if (par)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        for (size_t s = 0; s < sweeps.size(); ++s) {
            const i64 chunks = 1LL << (n - popc(sweeps[s].active));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (i64 c = 0; c < chunks; ++c)
                run_sweep(psi, n, sweeps[s].active, prepared[s], scratch[static_cast<size_t>(tid)].get(), c, st.level);
        }
    }
    return st;
}

// ---- python-facing ---------------------------------------------------------------------------------------
// like check_qubits, but without the 40-qubit statevector limit (fusion is also used by the MPS engine)
inline void check_wires(const std::vector<int>& qs, int n, int kmax) {
    const int k = static_cast<int>(qs.size());
    if (k < 1 || k > kmax) fail("gate must act on 1.." + std::to_string(kmax) + " qubits");
    for (int i = 0; i < k; ++i) {
        if (qs[static_cast<size_t>(i)] < 0 || qs[static_cast<size_t>(i)] >= n) fail("qubit index out of range");
        for (int j = 0; j < i; ++j)
            if (qs[static_cast<size_t>(i)] == qs[static_cast<size_t>(j)]) fail("repeated qubit");
    }
}

inline std::vector<Block> parse_gates(const py::list& gates, int n) {
    if (n < 1 || n > 4096) fail("n_qubits out of range");
    std::vector<Block> out;
    out.reserve(py::len(gates));
    for (py::handle h : gates) {
        const py::sequence pair = py::cast<py::sequence>(h);
        if (py::len(pair) != 2) fail("each gate must be a (matrix, qubits) pair");
        const Arr G = as_arr(pair[0], "gate matrix");
        const std::vector<int> qs = py::cast<std::vector<int>>(pair[1]);
        check_wires(qs, n, kMaxDense);
        const int dim = 1 << static_cast<int>(qs.size());
        if (G.ndim() != 2 || G.shape(0) != dim || G.shape(1) != dim) fail("gate matrix shape does not match its qubits");
        out.push_back(make_block(CRMap(G.data(), dim, dim), qs, n));
    }
    return out;
}

inline py::dict run_fused(ArrStrict state, py::list gates, int n, int max_fused, int block_bits, int high_bits) {
    if (max_fused < 0 || max_fused > kMaxDense) fail("max_fused must be in [0, 5]");
    if (n < 1 || n > 34) fail("n_qubits must be in [1, 34] for the fused executor");
    std::vector<Block> blocks = parse_gates(gates, n);
    if (state.ndim() != 1 || static_cast<u64>(state.shape(0)) != (1ULL << n))
        fail("state must be a 1-D complex128 array of length 2**n");
    cd* psi = state.mutable_data();
    Options opt;
    opt.max_fused = max_fused;
    opt.block_bits = block_bits;
    opt.high_bits = high_bits;
    Stats st;
    {
        py::gil_scoped_release nogil;
        st = run(psi, n, std::move(blocks), opt);
    }
    py::dict d;
    d["input_gates"] = st.input_gates;
    d["fused_blocks"] = st.fused_blocks;
    d["memory_passes"] = st.sweeps;
    d["pass_reduction"] = st.input_gates ? 1.0 - static_cast<double>(st.sweeps) / static_cast<double>(st.input_gates) : 0.0;
    d["block_bits"] = st.block_bits;
    d["simd"] = simd::level_name(st.level);
    return d;
}

// Fused program as [(matrix, qubits), ...] in the engine convention (used by MPS and for verification).
inline py::list fuse_program(py::list gates, int n, int max_fused, int max_diag) {
    if (max_fused < 0 || max_fused > kMaxDense) fail("max_fused must be in [0, 5]");
    if (max_diag < 1 || max_diag > kMaxDiag) fail("max_diag must be in [1, 8]");
    const std::vector<Block> blocks = fuse(parse_gates(gates, n), n, max_fused, max_diag);
    py::list out;
    for (const Block& b : blocks) {
        const int k = static_cast<int>(b.bits.size());
        const int dim = 1 << k;
        py::array_t<cd> M({dim, dim});
        RMap m(M.mutable_data(), dim, dim);
        if (b.diag) {
            m.setZero();
            for (int i = 0; i < dim; ++i) m(i, i) = b.d[static_cast<size_t>(i)];
        } else {
            m = b.M;
        }
        std::vector<int> qs;
        for (int j = k - 1; j >= 0; --j) qs.push_back(n - 1 - b.bits[static_cast<size_t>(j)]);
        out.append(py::make_tuple(M, qs));
    }
    return out;
}

// Zero-initialised complex128 vector on a 64-byte boundary, owned by NumPy through a capsule.
inline py::array_t<cd> aligned_zeros(i64 size) {
    if (size < 1 || size > (1LL << 34)) fail("aligned_zeros: size out of range");
    cd* p = static_cast<cd*>(aligned_alloc64(sizeof(cd) * static_cast<size_t>(size)));
    std::memset(static_cast<void*>(p), 0, sizeof(cd) * static_cast<size_t>(size));
    py::capsule owner(p, [](void* q) { aligned_free64(q); });
    return py::array_t<cd>(static_cast<py::ssize_t>(size), p, owner);
}

}  // namespace fusion
}  // namespace qcore
