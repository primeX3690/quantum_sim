// qcore_simd_impl.inc -- chunk kernels, included once per instruction set by qcore_simd.hpp.
//
// The includer defines:  QC_NS (namespace), QC_TARGET (function attribute), QC_W (complex per vector),
// vec_t and QV_LOAD / QV_LOADU / QV_STORE / QV_STOREU / QV_SET1 / QV_ZERO / QV_FMA / QV_MUL / QV_SWAP /
// QV_ADDSUB (even lane a-b, odd lane a+b) / QV_ADD.
//
// Gate convention used by every kernel: pos[0..k-1] are LOCAL bit positions in ascending order and bit j of the
// matrix index belongs to pos[j]. mre/mim are the row-major real/imag parts, cre/cim the column-major ones
// stored as interleaved "duplicated" pairs for broadcast-free column access.

namespace QC_NS {

QC_TARGET static inline vec_t cmul_acc_finish(vec_t ar, vec_t ai) { return QV_ADDSUB(ar, QV_SWAP(ai)); }

// Dense k-qubit gate, all targets >= log2(W): W independent groups are processed per iteration.
template <int K>
QC_TARGET static void dense_across(cd* psi, int nbits, const Gate& g) {
    constexpr int D = 1 << K;
    const std::size_t groups = std::size_t(1) << (nbits - K);
    std::size_t off[D];
    for (int m = 0; m < D; ++m) {
        std::size_t o = 0;
        for (int j = 0; j < K; ++j)
            if (m & (1 << j)) o |= std::size_t(1) << g.pos[j];
        off[m] = o;
    }
    double* base = reinterpret_cast<double*>(psi);
    for (std::size_t gi = 0; gi < groups; gi += QC_W) {
        std::size_t x = gi;
        for (int j = 0; j < K; ++j) {                              // pos ascending: open holes one by one
            const std::size_t low = (std::size_t(1) << g.pos[j]) - 1;
            x = ((x & ~low) << 1) | (x & low);
        }
        vec_t v[D], vs[D];
        for (int m = 0; m < D; ++m) {
            v[m] = QV_LOADU(base + 2 * (x | off[m]));
            vs[m] = QV_SWAP(v[m]);
        }
        for (int r = 0; r < D; ++r) {
            const double* mr = g.mre.data() + r * D;
            const double* mi = g.mim.data() + r * D;
            vec_t a = QV_MUL(QV_SET1(mr[0]), v[0]);
            vec_t b = QV_MUL(QV_SET1(mi[0]), vs[0]);
            for (int c = 1; c < D; ++c) {
                a = QV_FMA(QV_SET1(mr[c]), v[c], a);
                b = QV_FMA(QV_SET1(mi[c]), vs[c], b);
            }
            QV_STOREU(base + 2 * (x | off[r]), QV_ADDSUB(a, b));
        }
    }
}

// Dense k-qubit gate with a target below log2(W): vectorise over matrix ROWS instead of over groups.
// Needs D >= W. Matrix columns are read from g.col (column-major, interleaved complex).
template <int K>
QC_TARGET static void dense_rows(cd* psi, int nbits, const Gate& g) {
    constexpr int D = 1 << K;
    constexpr int NV = D / QC_W > 0 ? D / QC_W : 1;
    const std::size_t groups = std::size_t(1) << (nbits - K);
    std::size_t off[D];
    for (int m = 0; m < D; ++m) {
        std::size_t o = 0;
        for (int j = 0; j < K; ++j)
            if (m & (1 << j)) o |= std::size_t(1) << g.pos[j];
        off[m] = o;
    }
    const double* col = reinterpret_cast<const double*>(g.col.data());
    alignas(64) double out[2 * D > 8 ? 2 * D : 8];
    double* base = reinterpret_cast<double*>(psi);
    for (std::size_t gi = 0; gi < groups; ++gi) {
        std::size_t x = gi;
        for (int j = 0; j < K; ++j) {
            const std::size_t low = (std::size_t(1) << g.pos[j]) - 1;
            x = ((x & ~low) << 1) | (x & low);
        }
        vec_t a[NV], b[NV];
        for (int v = 0; v < NV; ++v) { a[v] = QV_ZERO(); b[v] = QV_ZERO(); }
        for (int c = 0; c < D; ++c) {
            const double* amp = base + 2 * (x | off[c]);
            const vec_t xr = QV_SET1(amp[0]), xi = QV_SET1(amp[1]);
            for (int v = 0; v < NV; ++v) {
                const vec_t m = QV_LOADU(col + 2 * (c * D + v * QC_W));
                a[v] = QV_FMA(m, xr, a[v]);
                b[v] = QV_FMA(m, xi, b[v]);
            }
        }
        for (int v = 0; v < NV; ++v) QV_STOREU(out + 2 * v * QC_W, cmul_acc_finish(a[v], b[v]));
        for (int r = 0; r < D; ++r) {
            double* dst = base + 2 * (x | off[r]);
            dst[0] = out[2 * r];
            dst[1] = out[2 * r + 1];
        }
    }
}

// Diagonal gate (phase table indexed by the gate bits). Always vectorised: the table is pre-expanded so that
// each high-bit pattern owns one ready-made vector of W phases.
QC_TARGET static void diagonal(cd* psi, int nbits, const int* pos, int k, const cd* table) {
    constexpr int LOGW = QC_W == 4 ? 2 : (QC_W == 2 ? 1 : 0);
    int nlow = 0;
    while (nlow < k && pos[nlow] < LOGW) ++nlow;
    const int nhigh = k - nlow;
    const std::size_t npat = std::size_t(1) << nhigh;
    alignas(64) double re[(std::size_t(1) << kMaxDiag) * QC_W * 2];
    alignas(64) double im[(std::size_t(1) << kMaxDiag) * QC_W * 2];
    for (std::size_t h = 0; h < npat; ++h)
        for (int w = 0; w < QC_W; ++w) {
            std::size_t idx = h << nlow;
            for (int j = 0; j < nlow; ++j) idx |= std::size_t((w >> pos[j]) & 1) << j;
            const cd ph = table[idx];
            re[(h * QC_W + w) * 2] = re[(h * QC_W + w) * 2 + 1] = ph.real();
            im[(h * QC_W + w) * 2] = im[(h * QC_W + w) * 2 + 1] = ph.imag();
        }
    double* base = reinterpret_cast<double*>(psi);
    const std::size_t dim = std::size_t(1) << nbits;
    for (std::size_t i = 0; i < dim; i += QC_W) {
        std::size_t h = 0;
        for (int j = nlow; j < k; ++j) h |= ((i >> pos[j]) & 1) << (j - nlow);
        const vec_t v = QV_LOADU(base + 2 * i);
        const vec_t a = QV_MUL(QV_LOAD(re + h * QC_W * 2), v);
        const vec_t b = QV_MUL(QV_LOAD(im + h * QC_W * 2), QV_SWAP(v));
        QV_STOREU(base + 2 * i, QV_ADDSUB(a, b));
    }
}

// Returns false when this instruction set cannot handle the case (caller falls back to a narrower one).
QC_TARGET static bool dense(cd* psi, int nbits, const Gate& g) {
    constexpr int LOGW = QC_W == 4 ? 2 : (QC_W == 2 ? 1 : 0);
    const int k = g.k;
    const bool across = g.pos[0] >= LOGW && nbits - k >= LOGW;
    if (across) {
        switch (k) {
            case 1: dense_across<1>(psi, nbits, g); return true;
            case 2: dense_across<2>(psi, nbits, g); return true;
            case 3: dense_across<3>(psi, nbits, g); return true;
            case 4: dense_across<4>(psi, nbits, g); return true;
            case 5: dense_across<5>(psi, nbits, g); return true;
            default: return false;
        }
    }
    if ((1 << k) < QC_W) return false;
    switch (k) {
        case 1: dense_rows<1>(psi, nbits, g); return true;
        case 2: dense_rows<2>(psi, nbits, g); return true;
        case 3: dense_rows<3>(psi, nbits, g); return true;
        case 4: dense_rows<4>(psi, nbits, g); return true;
        case 5: dense_rows<5>(psi, nbits, g); return true;
        default: return false;
    }
}

}  // namespace QC_NS
