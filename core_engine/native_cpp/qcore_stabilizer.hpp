// qcore_stabilizer.hpp -- Clifford tableau (Aaronson-Gottesman "CHP", improved) stabilizer simulator.
//
//   * Bit-packed rows (64 qubits per word): every Clifford gate is O(n) word operations over 2n rows,
//     a Z-measurement is O(n^2 / 64).  100-qubit GHZ prepare + full readout runs in well under a millisecond.
//   * Gates: H S Sdg X Y Z CX CZ SWAP (everything else is a composition done in Python).
//   * Measurement / reset in the Z basis (X / Y basis = basis change gates around it).
//   * run_circuit(): executes a flat instruction table for many shots with Pauli noise channels
//     (X/Z/depolarizing errors, depolarizing 2q, measurement flips) -> records matrix (shots x n_meas).
//
// Qubit labelling here is plain "qubit i" (no MSB/LSB convention is involved: there is no amplitude index).
// The random stream is SplitMix64, re-implemented bit-for-bit in core_engine/stabilizer.py so the pure
// NumPy fallback produces IDENTICAL measurement records for the same seed.
#pragma once
#include "qcore_common.hpp"

namespace qcore {
namespace stab {

struct SplitMix64 {
    u64 s;
    explicit SplitMix64(u64 seed = 0) : s(seed) {}
    inline u64 next() {
        u64 z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }  // [0,1)
    inline int bit() { return static_cast<int>(next() >> 63); }
};

enum Op : std::int64_t {
    OP_H = 0, OP_S = 1, OP_SDG = 2, OP_X = 3, OP_Y = 4, OP_Z = 5, OP_CX = 6, OP_CZ = 7, OP_SWAP = 8,
    OP_RESET = 9,        // noiseless reset to |0>
    OP_MEASURE = 10,     // Z measurement, probs[0] = classical flip probability of the recorded bit
    OP_MEASURE_RESET = 11,
    OP_PAULI1 = 12,      // probs = (pX, pY, pZ)
    OP_DEPOL2 = 13,      // probs[0] = p, uniform over the 15 non-identity two-qubit Paulis
    OP_X_ERROR = 14, OP_Z_ERROR = 15, OP_TICK = 16, OP_DEPOL1 = 17
};

class Tableau {
public:
    int n = 0, W = 0;
    std::vector<u64> x, z;          // (2n+1) rows x W words: rows 0..n-1 destabilizers, n..2n-1 stabilizers, 2n scratch
    std::vector<std::uint8_t> r;    // phase bit per row

    explicit Tableau(int n_) { init(n_); }

    void init(int n_) {
        if (n_ < 1 || n_ > 100000) fail("stabilizer: n_qubits must be in [1, 100000]");
        n = n_; W = (n + 63) / 64;
        x.assign(static_cast<size_t>(2 * n + 1) * W, 0);
        z.assign(static_cast<size_t>(2 * n + 1) * W, 0);
        r.assign(static_cast<size_t>(2 * n + 1), 0);
        reset_all();
    }
    void reset_all() {
        std::fill(x.begin(), x.end(), 0); std::fill(z.begin(), z.end(), 0); std::fill(r.begin(), r.end(), 0);
        for (int i = 0; i < n; ++i) { set(x, i, i, true); set(z, n + i, i, true); }
    }

    // ---- bit access -------------------------------------------------------------------------------
    inline bool get(const std::vector<u64>& v, int row, int q) const {
        return (v[static_cast<size_t>(row) * W + (q >> 6)] >> (q & 63)) & 1ULL;
    }
    inline void set(std::vector<u64>& v, int row, int q, bool b) {
        u64& w = v[static_cast<size_t>(row) * W + (q >> 6)];
        const u64 m = 1ULL << (q & 63);
        w = b ? (w | m) : (w & ~m);
    }
    inline void chk(int q) const { if (q < 0 || q >= n) fail("stabilizer: qubit index out of range"); }

    // ---- Clifford gates (all rows, including scratch, so the tableau stays a valid group at all times) ----
    void h(int a) {
        chk(a);
        for (int i = 0; i < 2 * n; ++i) {
            const bool xa = get(x, i, a), za = get(z, i, a);
            r[i] ^= static_cast<std::uint8_t>(xa & za);
            set(x, i, a, za); set(z, i, a, xa);
        }
    }
    void s(int a) {
        chk(a);
        for (int i = 0; i < 2 * n; ++i) {
            const bool xa = get(x, i, a), za = get(z, i, a);
            r[i] ^= static_cast<std::uint8_t>(xa & za);
            set(z, i, a, za ^ xa);
        }
    }
    void zgate(int a) { chk(a); for (int i = 0; i < 2 * n; ++i) r[i] ^= static_cast<std::uint8_t>(get(x, i, a)); }
    void xgate(int a) { chk(a); for (int i = 0; i < 2 * n; ++i) r[i] ^= static_cast<std::uint8_t>(get(z, i, a)); }
    void ygate(int a) { chk(a); for (int i = 0; i < 2 * n; ++i) r[i] ^= static_cast<std::uint8_t>(get(x, i, a) ^ get(z, i, a)); }
    void sdg(int a) { s(a); zgate(a); }
    void cx(int a, int b) {
        chk(a); chk(b);
        if (a == b) fail("stabilizer: CX needs two distinct qubits");
        for (int i = 0; i < 2 * n; ++i) {
            const bool xa = get(x, i, a), za = get(z, i, a), xb = get(x, i, b), zb = get(z, i, b);
            r[i] ^= static_cast<std::uint8_t>(xa & zb & (xb ^ za ^ true));
            set(x, i, b, xb ^ xa); set(z, i, a, za ^ zb);
        }
    }
    void cz(int a, int b) { h(b); cx(a, b); h(b); }
    void swap(int a, int b) { cx(a, b); cx(b, a); cx(a, b); }

    // ---- row product with phase tracking:  row h <- row h * row i ----------------------------------
    void rowsum(int h_, int i_) {
        long long sum = 2 * static_cast<long long>(r[h_]) + 2 * static_cast<long long>(r[i_]);
        for (int w = 0; w < W; ++w) {
            const u64 x1 = x[static_cast<size_t>(i_) * W + w], z1 = z[static_cast<size_t>(i_) * W + w];
            const u64 x2 = x[static_cast<size_t>(h_) * W + w], z2 = z[static_cast<size_t>(h_) * W + w];
            const u64 Y1 = x1 & z1, X1 = x1 & ~z1, Z1 = ~x1 & z1;
            const u64 plus = (Y1 & z2 & ~x2) | (X1 & z2 & x2) | (Z1 & x2 & ~z2);
            const u64 minus = (Y1 & x2 & ~z2) | (X1 & z2 & ~x2) | (Z1 & x2 & z2);
            sum += popc(plus) - popc(minus);
            x[static_cast<size_t>(h_) * W + w] = x1 ^ x2;
            z[static_cast<size_t>(h_) * W + w] = z1 ^ z2;
        }
        const long long m = ((sum % 4) + 4) % 4;
        // Destabilizer rows (h_ < n) may legitimately anticommute with the row being multiplied in; their phase
        // is never read.  For stabilizer / scratch rows the product must be Hermitian (m even).
        if (h_ >= n && (m == 1 || m == 3)) fail("stabilizer: internal error (non-commuting rowsum)");
        r[h_] = static_cast<std::uint8_t>(m >= 2);
    }

    // ---- Z-basis measurement; `forced` in {0,1} overrides the random outcome (post-selection) -------
    // Returns the outcome; deterministic = true if the outcome was already fixed by the state.
    int measure(int a, SplitMix64& rng, bool* deterministic = nullptr) {
        chk(a);
        int p = -1;
        for (int i = n; i < 2 * n; ++i) if (get(x, i, a)) { p = i; break; }
        if (p >= 0) {                                         // random outcome
            for (int i = 0; i < 2 * n; ++i) if (i != p && get(x, i, a)) rowsum(i, p);
            for (int w = 0; w < W; ++w) {
                x[static_cast<size_t>(p - n) * W + w] = x[static_cast<size_t>(p) * W + w];
                z[static_cast<size_t>(p - n) * W + w] = z[static_cast<size_t>(p) * W + w];
                x[static_cast<size_t>(p) * W + w] = 0; z[static_cast<size_t>(p) * W + w] = 0;
            }
            r[p - n] = r[p];
            const int out = rng.bit();
            r[p] = static_cast<std::uint8_t>(out);
            set(z, p, a, true);
            if (deterministic) *deterministic = false;
            return out;
        }
        const int sc = 2 * n;                                  // deterministic outcome via the scratch row
        for (int w = 0; w < W; ++w) { x[static_cast<size_t>(sc) * W + w] = 0; z[static_cast<size_t>(sc) * W + w] = 0; }
        r[sc] = 0;
        for (int i = 0; i < n; ++i) if (get(x, i, a)) rowsum(sc, i + n);
        if (deterministic) *deterministic = true;
        return r[sc];
    }
    // +1 / -1 if <Z_a> is deterministic, 0 if the outcome would be random. Does not modify the state.
    int peek_z(int a) {
        chk(a);
        for (int i = n; i < 2 * n; ++i) if (get(x, i, a)) return 0;
        const int sc = 2 * n;
        for (int w = 0; w < W; ++w) { x[static_cast<size_t>(sc) * W + w] = 0; z[static_cast<size_t>(sc) * W + w] = 0; }
        r[sc] = 0;
        for (int i = 0; i < n; ++i) if (get(x, i, a)) rowsum(sc, i + n);
        return r[sc] ? -1 : 1;
    }
    int measure_reset(int a, SplitMix64& rng) {
        const int out = measure(a, rng);
        if (out) xgate(a);
        return out;
    }

    // ---- inspection --------------------------------------------------------------------------------
    std::string row_string(int row) const {
        std::string s(1, r[row] ? '-' : '+');
        for (int q = 0; q < n; ++q) {
            const bool xx = get(x, row, q), zz = get(z, row, q);
            s += xx ? (zz ? 'Y' : 'X') : (zz ? 'Z' : 'I');
        }
        return s;
    }
    std::vector<std::string> stabilizers() const {
        std::vector<std::string> out;
        for (int i = n; i < 2 * n; ++i) out.push_back(row_string(i));
        return out;
    }
    std::vector<std::string> destabilizers() const {
        std::vector<std::string> out;
        for (int i = 0; i < n; ++i) out.push_back(row_string(i));
        return out;
    }
};

// ---- Pauli application used by the noise channels ------------------------------------------------------
inline void apply_pauli(Tableau& t, int q, int p /*0=I 1=X 2=Y 3=Z*/) {
    if (p == 1) t.xgate(q); else if (p == 2) t.ygate(q); else if (p == 3) t.zgate(q);
}

inline void apply_gate(Tableau& t, std::int64_t op, int a, int b) {
    switch (op) {
        case OP_H: t.h(a); break;     case OP_S: t.s(a); break;     case OP_SDG: t.sdg(a); break;
        case OP_X: t.xgate(a); break; case OP_Y: t.ygate(a); break; case OP_Z: t.zgate(a); break;
        case OP_CX: t.cx(a, b); break; case OP_CZ: t.cz(a, b); break; case OP_SWAP: t.swap(a, b); break;
        default: fail("stabilizer: not a Clifford gate opcode");
    }
}

// Executes one shot of an instruction table; appends measurement records to `rec`.
inline void run_shot(Tableau& t, const std::int64_t* ops, const double* pr, i64 m, SplitMix64& rng,
                     std::uint8_t* rec) {
    int k = 0;
    for (i64 i = 0; i < m; ++i) {
        const std::int64_t op = ops[3 * i];
        const int a = static_cast<int>(ops[3 * i + 1]), b = static_cast<int>(ops[3 * i + 2]);
        const double* p = pr + 3 * i;
        switch (op) {
            case OP_RESET: t.measure_reset(a, rng); break;
            case OP_MEASURE: case OP_MEASURE_RESET: {
                int out = (op == OP_MEASURE) ? t.measure(a, rng) : t.measure_reset(a, rng);
                if (p[0] > 0 && rng.uniform() < p[0]) out ^= 1;
                rec[k++] = static_cast<std::uint8_t>(out);
                break;
            }
            case OP_PAULI1: {
                const double u = rng.uniform();
                if (u < p[0]) t.xgate(a); else if (u < p[0] + p[1]) t.ygate(a); else if (u < p[0] + p[1] + p[2]) t.zgate(a);
                break;
            }
            case OP_X_ERROR: if (rng.uniform() < p[0]) t.xgate(a); break;
            case OP_Z_ERROR: if (rng.uniform() < p[0]) t.zgate(a); break;
            case OP_DEPOL1: if (rng.uniform() < p[0]) apply_pauli(t, a, 1 + static_cast<int>(rng.next() % 3)); break;
            case OP_DEPOL2:
                if (rng.uniform() < p[0]) {
                    const int e = 1 + static_cast<int>(rng.next() % 15);      // 1..15 -> (pa, pb) != (I, I)
                    apply_pauli(t, a, e / 4); apply_pauli(t, b, e % 4);
                }
                break;
            case OP_TICK: break;
            default: apply_gate(t, op, a, b);
        }
    }
}

inline i64 count_measurements(const std::int64_t* ops, i64 m) {
    i64 c = 0;
    for (i64 i = 0; i < m; ++i) if (ops[3 * i] == OP_MEASURE || ops[3 * i] == OP_MEASURE_RESET) ++c;
    return c;
}

inline py::array_t<std::uint8_t> run_circuit(int n, py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> ops,
                                              py::array_t<double, py::array::c_style | py::array::forcecast> probs,
                                              i64 shots, u64 seed) {
    if (ops.ndim() != 2 || ops.shape(1) != 3) fail("stab_run: ops must have shape (m, 3)");
    if (probs.ndim() != 2 || probs.shape(1) != 3 || probs.shape(0) != ops.shape(0)) fail("stab_run: probs must have shape (m, 3)");
    if (shots < 1) fail("stab_run: shots must be >= 1");
    const i64 m = ops.shape(0);
    const std::int64_t* o = ops.data();
    const double* p = probs.data();
    for (i64 i = 0; i < m; ++i) {                                 // validate everything before running
        const std::int64_t op = o[3 * i];
        if (op < 0 || op > OP_DEPOL1) fail("stab_run: unknown opcode");
        const bool two = (op == OP_CX || op == OP_CZ || op == OP_SWAP || op == OP_DEPOL2);
        if (op != OP_TICK) {
            if (o[3 * i + 1] < 0 || o[3 * i + 1] >= n) fail("stab_run: qubit out of range");
            if (two && (o[3 * i + 2] < 0 || o[3 * i + 2] >= n || o[3 * i + 2] == o[3 * i + 1])) fail("stab_run: bad second qubit");
        }
        for (int j = 0; j < 3; ++j) if (!(p[3 * i + j] >= 0.0 && p[3 * i + j] <= 1.0)) fail("stab_run: probability outside [0, 1]");
    }
    const i64 nm = count_measurements(o, m);
    py::array_t<std::uint8_t> out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(shots), static_cast<py::ssize_t>(nm)});
    std::uint8_t* rec = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        Tableau t(n);
        for (i64 s = 0; s < shots; ++s) {
            SplitMix64 rng(seed + 0x632BE59BD9B4E019ULL * static_cast<u64>(s + 1));   // independent stream per shot
            t.reset_all();
            run_shot(t, o, p, m, rng, rec + s * nm);
        }
    }
    return out;
}

}  // namespace stab
}  // namespace qcore
