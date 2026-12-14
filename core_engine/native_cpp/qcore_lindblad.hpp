// qcore_lindblad.hpp -- Lindblad master equation for time-dependent Hamiltonians.
//
//   d rho/dt = -i [H(t), rho] + sum_k g_k(t) ( L_k rho L_k^+ - 1/2 {L_k^+ L_k, rho} )
//   H(t)     = H0 + s * H_sweep + sum_j f_j(t) H_j
//
// Units: hbar = 1, H in rad/s, t in s, rates absorbed into L_k as sqrt(1/s).
// f_j and g_k are built-in waveforms evaluated in C++, so there is no Python callback inside the time loop.
//
// Methods
//   "rk4"    classical 4th-order Runge-Kutta. Steps are aligned to the output times AND to the edges of square
//            pulses, so a discontinuity never falls inside a step.
//   "krylov" Arnoldi exp(dt * Liouvillian) with an a-posteriori error estimate and adaptive sub-stepping.
//            Exact to `tol` for constant generators; for time-dependent ones it is the exponential-midpoint rule
//            (2nd order in dt).
//   steady_state()  null vector of the full superoperator with the trace constraint (dim <= 40).
//
// Small Hilbert spaces (2, 3, 4, 9) use fixed-size Eigen matrices, which is where most of the speed comes from.
#pragma once
#include "qcore_common.hpp"

#include <Eigen/LU>
#include <array>

namespace qcore {
namespace lindblad {

enum Kind { CONSTANT = 0, COSINE = 1, GAUSSIAN = 2, SQUARE = 3, SAMPLED = 4 };

struct Wave {
    int kind = CONSTANT;
    std::vector<double> p;
    double operator()(double t) const {
        switch (kind) {
            case CONSTANT: return p[0];
            case COSINE:   return p[3] + p[0] * std::cos(6.283185307179586 * p[1] * t + p[2]);          // amp, f, phase, offset
            case GAUSSIAN: { const double x = (t - p[1]) / p[2]; return p[0] * std::exp(-0.5 * x * x); }  // amp, t0, sigma
            case SQUARE:   return (t >= p[1] && t < p[2]) ? p[0] : 0.0;                                 // amp, t_on, t_off
            default: {                                                                                  // t0, dt, v0, v1, ...
                const double u = (t - p[0]) / p[1];
                const std::size_t n = p.size() - 2;
                if (u <= 0) return p[2];
                if (u >= static_cast<double>(n - 1)) return p.back();
                const std::size_t i = static_cast<std::size_t>(u);
                const double f = u - static_cast<double>(i);
                return p[2 + i] * (1 - f) + p[3 + i] * f;
            }
        }
    }
    double max_abs() const {
        switch (kind) {
            case COSINE: return std::abs(p[0]) + std::abs(p[3]);
            case SAMPLED: { double m = 0; for (std::size_t i = 2; i < p.size(); ++i) m = std::max(m, std::abs(p[i])); return m; }
            default: return std::abs(p[0]);
        }
    }
    // largest step that still resolves the waveform
    double max_step() const {
        if (kind == COSINE && p[1] != 0) return 1.0 / (40.0 * std::abs(p[1]));
        if (kind == GAUSSIAN) return p[2] / 8.0;
        if (kind == SAMPLED) return p[1];
        return 1e300;
    }
};

inline Wave make_wave(int kind, const std::vector<double>& p) {
    static const std::size_t need[] = {1, 4, 3, 3, 4};
    if (kind < 0 || kind > SAMPLED) fail("unknown waveform kind");
    if (kind == SAMPLED ? p.size() < need[kind] : p.size() != need[kind]) fail("wrong number of waveform parameters");
    for (double v : p) if (!std::isfinite(v)) fail("waveform parameters must be finite");
    if (kind == GAUSSIAN && !(p[2] > 0)) fail("gaussian sigma must be > 0");
    if (kind == SQUARE && !(p[2] >= p[1])) fail("square pulse needs t_off >= t_on");
    if (kind == SAMPLED && !(p[1] > 0)) fail("sampled waveform needs dt > 0");
    return Wave{kind, p};
}

struct Problem {
    int d = 0;
    CMat H0, Hsweep;
    std::vector<CMat> H, L;
    std::vector<Wave> fH, gL;
    bool has_sweep = false;
};

template <int N>
struct Solver {
    using M = Eigen::Matrix<cd, N, N>;
    struct Jump { int out, in; cd v; };      // drho[out] += v * rho[in]   (column-major flat indices)
    const Problem& P;
    M H0;                                    // includes -i/2 sum L^+L of all constant-rate channels
    std::vector<M> H, L, Ld, LdL;            // L* only for channels with a time-dependent rate
    std::vector<const Wave*> g;
    std::vector<Jump> jumps;                 // sum_k g_k L rho L^+ of the constant channels, as sparse triples
    mutable M Heff, A;

    Solver(const Problem& p, double sweep_value) : P(p) {
        const int d = p.d;
        H0 = p.H0;
        if (p.has_sweep) H0 += sweep_value * M(p.Hsweep);
        for (const CMat& h : p.H) H.emplace_back(h);
        CMat S;                                        // constant jump superoperator, built only if needed
        for (std::size_t k = 0; k < p.L.size(); ++k) {
            const CMat& l = p.L[k];
            if (p.gL[k].kind != CONSTANT) {
                L.emplace_back(l);
                Ld.emplace_back(l.adjoint());
                LdL.emplace_back(l.adjoint() * l);
                g.push_back(&p.gL[k]);
                continue;
            }
            const double rate = p.gL[k].p[0];
            H0 += cd(0, -0.5 * rate) * M(l.adjoint() * l);
            if (S.size() == 0) S = CMat::Zero(d * d, d * d);
            for (int a = 0; a < d; ++a)                 // (L rho L^+)(a,b) = sum L(a,c) conj(L(b,e)) rho(c,e)
                for (int c = 0; c < d; ++c) {
                    if (l(a, c) == cd(0, 0)) continue;
                    for (int b = 0; b < d; ++b)
                        for (int e = 0; e < d; ++e)
                            if (l(b, e) != cd(0, 0)) S(a + b * d, c + e * d) += rate * l(a, c) * std::conj(l(b, e));
                }
        }
        for (int in = 0; in < S.cols(); ++in)
            for (int out = 0; out < S.rows(); ++out)
                if (S(out, in) != cd(0, 0)) jumps.push_back({out, in, S(out, in)});
        Heff = H0;
        A = H0;
    }

    void build(double t) const {
        Heff = H0;
        for (std::size_t j = 0; j < H.size(); ++j) Heff += P.fH[j](t) * H[j];
        for (std::size_t k = 0; k < L.size(); ++k) Heff += cd(0, -0.5 * (*g[k])(t)) * LdL[k];
    }

    void add_jumps(double t, const M& x, M& out) const {
        const cd* src = x.data();
        cd* dst = out.data();
        for (const Jump& j : jumps) dst[j.out] += cmul(j.v, src[j.in]);
        for (std::size_t k = 0; k < L.size(); ++k) {
            const double rate = (*g[k])(t);
            if (rate == 0) continue;
            A.noalias() = L[k] * x;
            out.noalias() += rate * (A * Ld[k]);
        }
    }

    // std::complex operator* carries NaN recovery branches; this is the plain formula
    static cd cmul(const cd& a, const cd& b) {
        return cd(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
    }

    // Hermitian rho: one product and its adjoint
    void rhs_hermitian(double t, const M& r, M& out) const {
        build(t);
        A.noalias() = Heff * r;
        A *= cd(0, -1);
        out = A + A.adjoint();
        add_jumps(t, r, out);
    }

    // any X (Krylov basis vectors are not Hermitian)
    void apply_general(double t, const M& x, M& out) const {
        build(t);
        out.noalias() = cd(0, -1) * (Heff * x);
        out.noalias() += cd(0, 1) * (x * Heff.adjoint());
        add_jumps(t, x, out);
    }
};

// Scaling-and-squaring Pade(13) matrix exponential (Higham 2005).
inline CMat expm(const CMat& A) {
    static const double b[] = {64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0,
                               129060195264000.0, 10559470521600.0, 670442572800.0, 33522128640.0, 1323241920.0,
                               40840800.0, 960960.0, 16380.0, 182.0, 1.0};
    const double nrm = A.cwiseAbs().colwise().sum().maxCoeff();
    if (!std::isfinite(nrm)) fail("expm: non-finite matrix");
    int s = 0;
    if (nrm > 5.371920351148152) s = static_cast<int>(std::ceil(std::log2(nrm / 5.371920351148152)));
    const CMat X = A / std::pow(2.0, s);
    const CMat I = CMat::Identity(A.rows(), A.cols());
    const CMat X2 = X * X, X4 = X2 * X2, X6 = X4 * X2;
    const CMat U = X * (X6 * (b[13] * X6 + b[11] * X4 + b[9] * X2) + b[7] * X6 + b[5] * X4 + b[3] * X2 + b[1] * I);
    const CMat V = X6 * (b[12] * X6 + b[10] * X4 + b[8] * X2) + b[6] * X6 + b[4] * X4 + b[2] * X2 + b[0] * I;
    CMat R = (V - U).partialPivLu().solve(V + U);
    for (int i = 0; i < s; ++i) R = R * R;
    return R;
}

template <int N>
inline void krylov_step(const Solver<N>& S, typename Solver<N>::M& rho, double t_mid, double dt, double tol, i64& steps) {
    using M = typename Solver<N>::M;
    const int d = static_cast<int>(rho.rows());
    const int mmax = std::min(32, d * d);
    auto dot = [](const M& a, const M& b) { return (a.conjugate().cwiseProduct(b)).sum(); };
    double done = 0, h = dt;
    int guard = 0;
    while (done < dt * (1 - 1e-12)) {
        if (++guard > 100000) fail("krylov: step size collapsed (problem too stiff for this dt)");
        h = std::min(h, dt - done);
        const double beta = rho.norm();
        if (beta == 0) return;
        std::vector<M> V;
        V.reserve(static_cast<std::size_t>(mmax) + 1);
        V.push_back(rho / beta);
        CMat Hm = CMat::Zero(mmax + 1, mmax + 1);
        M w = rho;
        int m = 0;
        bool breakdown = false;
        for (; m < mmax; ++m) {
            S.apply_general(t_mid, V[static_cast<std::size_t>(m)], w);
            const double wn = w.norm();
            for (int pass = 0; pass < 2; ++pass)               // re-orthogonalised modified Gram-Schmidt
                for (int i = 0; i <= m; ++i) {
                    const cd c = dot(V[static_cast<std::size_t>(i)], w);
                    Hm(i, m) += c;
                    w -= c * V[static_cast<std::size_t>(i)];
                }
            const double nw = w.norm();
            Hm(m + 1, m) = nw;
            if (nw <= 1e-12 * std::max(wn, 1.0)) { breakdown = true; ++m; break; }
            V.push_back(w / nw);
        }
        const CMat Hsm = Hm.topLeftCorner(m, m);
        const double hlast = std::abs(Hm(m, m - 1));
        double err;
        CVec y;
        for (;;) {
            const CMat E = expm(h * Hsm);
            y = E.col(0);
            err = (breakdown || m == d * d) ? 0.0 : beta * h * hlast * std::abs(y(m - 1));
            if (err <= tol) break;
            h *= 0.5;
            if (h < dt * 1e-9) fail("krylov: cannot reach the requested tolerance");
        }
        M acc = M::Zero(d, d);
        for (int i = 0; i < m; ++i) acc += (beta * y(i)) * V[static_cast<std::size_t>(i)];
        rho = 0.5 * (acc + acc.adjoint());
        done += h;
        ++steps;
        if (err < tol / 32) h *= 2;
    }
}

struct Run {
    std::vector<cd> expect;          // (n_t, n_e)
    std::vector<cd> states;          // (n_t, d, d) row-major
    CMat final_state;
    i64 steps = 0;
};

template <int N>
inline Run integrate(const Problem& P, double sweep_value, const CMat& rho0, const std::vector<double>& t,
                     const std::vector<double>& edges, const std::vector<CMat>& eops, double dt, bool krylov,
                     double tol, bool store) {
    using M = typename Solver<N>::M;
    Solver<N> S(P, sweep_value);
    std::vector<M> E;
    for (const CMat& e : eops) E.emplace_back(e);
    const int d = P.d;
    M r = rho0;
    Run out;
    const std::size_t nt = t.size(), ne = E.size();
    out.expect.resize(nt * ne);
    if (store) out.states.resize(nt * static_cast<std::size_t>(d * d));
    M k1 = r, k2 = r, k3 = r, k4 = r, tmp = r;
    std::size_t edge = 0;
    double now = t[0];
    auto record = [&](std::size_t i) {
        for (std::size_t j = 0; j < ne; ++j) {
            cd acc = 0;                                              // tr(E rho)
            for (int a = 0; a < d; ++a)
                for (int b = 0; b < d; ++b) acc += E[j](a, b) * r(b, a);
            out.expect[i * ne + j] = acc;
        }
        if (store)
            for (int a = 0; a < d; ++a)
                for (int b = 0; b < d; ++b) out.states[i * static_cast<std::size_t>(d * d) + static_cast<std::size_t>(a * d + b)] = r(a, b);
    };
    record(0);
    for (std::size_t i = 1; i < nt; ++i) {
        while (now < t[i]) {
            while (edge < edges.size() && edges[edge] <= now + 1e-18) ++edge;
            const double stop = (edge < edges.size() && edges[edge] < t[i]) ? edges[edge] : t[i];
            const double span = stop - now;
            const i64 n = std::max<i64>(1, static_cast<i64>(std::ceil(span / dt - 1e-9)));
            const double h = span / static_cast<double>(n);
            for (i64 s = 0; s < n; ++s) {
                const double t0 = now + static_cast<double>(s) * h;
                if (krylov) {
                    krylov_step<N>(S, r, t0 + 0.5 * h, h, tol, out.steps);
                    continue;
                }
                // stage times are kept strictly inside the step so square pulses are sampled on the right side
                S.rhs_hermitian(t0 + h * 1e-9, r, k1);
                tmp = r + 0.5 * h * k1;
                S.rhs_hermitian(t0 + 0.5 * h, tmp, k2);
                tmp = r + 0.5 * h * k2;
                S.rhs_hermitian(t0 + 0.5 * h, tmp, k3);
                tmp = r + h * k3;
                S.rhs_hermitian(t0 + h * (1 - 1e-9), tmp, k4);
                r += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                ++out.steps;
            }
            now = stop;
        }
        if (!r.allFinite()) fail("integration diverged: reduce dt");
        record(i);
    }
    out.final_state = r;
    return out;
}

inline Run dispatch(const Problem& P, double sv, const CMat& rho0, const std::vector<double>& t,
                    const std::vector<double>& edges, const std::vector<CMat>& eops, double dt, bool krylov,
                    double tol, bool store) {
    switch (P.d) {
        case 2: return integrate<2>(P, sv, rho0, t, edges, eops, dt, krylov, tol, store);
        case 3: return integrate<3>(P, sv, rho0, t, edges, eops, dt, krylov, tol, store);
        case 4: return integrate<4>(P, sv, rho0, t, edges, eops, dt, krylov, tol, store);
        case 9: return integrate<9>(P, sv, rho0, t, edges, eops, dt, krylov, tol, store);
        default: return integrate<Eigen::Dynamic>(P, sv, rho0, t, edges, eops, dt, krylov, tol, store);
    }
}

// spread of the spectrum of the shifted operator, bounded by the infinity norm
inline double shifted_norm(const CMat& H) {
    const cd tr = H.trace() / static_cast<double>(H.rows());
    return (H - tr * CMat::Identity(H.rows(), H.cols())).cwiseAbs().rowwise().sum().maxCoeff();
}

inline CMat to_cmat(py::handle h, int d, const char* what) {
    const Arr a = as_arr(h, what);
    if (a.ndim() != 2 || a.shape(0) != a.shape(1) || (d > 0 && a.shape(0) != d))
        fail(std::string(what) + ": expected a square matrix of the system dimension");
    CMat M = CRMap(a.data(), a.shape(0), a.shape(1));
    if (!M.allFinite()) fail(std::string(what) + ": entries must be finite");
    return M;
}

inline void need_hermitian(const CMat& M, const char* what) {
    if ((M - M.adjoint()).cwiseAbs().maxCoeff() > 1e-9 * std::max(1.0, M.cwiseAbs().maxCoeff()))
        fail(std::string(what) + " must be Hermitian");
}

// terms: [(matrix, kind, params), ...]
inline Problem parse_problem(py::handle H0, const py::list& terms, const py::list& cops) {
    Problem P;
    P.H0 = to_cmat(H0, 0, "H0");
    P.d = static_cast<int>(P.H0.rows());
    if (P.d < 2 || P.d > 64) fail("Hilbert-space dimension must be in [2, 64]");
    need_hermitian(P.H0, "H0");
    for (py::handle h : terms) {
        const py::sequence s = py::cast<py::sequence>(h);
        P.H.push_back(to_cmat(s[0], P.d, "H term"));
        need_hermitian(P.H.back(), "H term");
        P.fH.push_back(make_wave(py::cast<int>(s[1]), py::cast<std::vector<double>>(s[2])));
    }
    for (py::handle h : cops) {
        const py::sequence s = py::cast<py::sequence>(h);
        P.L.push_back(to_cmat(s[0], P.d, "collapse operator"));
        P.gL.push_back(make_wave(py::cast<int>(s[1]), py::cast<std::vector<double>>(s[2])));
    }
    return P;
}

inline py::dict solve(py::handle H0, py::list terms, py::list cops, py::handle rho0, ArrD tlist, py::list eops,
                      double dt, const std::string& method, double tol, py::object sweep_op, py::object sweep_values,
                      bool store_states) {
    Problem P = parse_problem(H0, terms, cops);
    const int d = P.d;
    if (method != "rk4" && method != "krylov") fail("method must be 'rk4' or 'krylov'");
    const bool krylov = method == "krylov";
    const CMat r0 = to_cmat(rho0, d, "rho0");
    need_hermitian(r0, "rho0");
    if (std::abs(r0.trace() - cd(1, 0)) > 1e-8) fail("rho0 must have unit trace");
    if (tlist.ndim() != 1 || tlist.shape(0) < 1) fail("tlist must be a non-empty 1-D array");
    const std::vector<double> t(tlist.data(), tlist.data() + tlist.shape(0));
    for (std::size_t i = 0; i < t.size(); ++i)
        if (!std::isfinite(t[i]) || (i && t[i] < t[i - 1])) fail("tlist must be finite and non-decreasing");
    std::vector<CMat> E;
    for (py::handle h : eops) E.push_back(to_cmat(h, d, "e_op"));

    std::vector<double> sweep{0.0};
    if (!sweep_op.is_none()) {
        P.Hsweep = to_cmat(sweep_op, d, "sweep_op");
        need_hermitian(P.Hsweep, "sweep_op");
        P.has_sweep = true;
        const ArrD v = ArrD::ensure(sweep_values);
        if (!v || v.ndim() != 1 || v.shape(0) < 1) fail("sweep_values must be a non-empty 1-D array");
        sweep.assign(v.data(), v.data() + v.shape(0));
    }

    double rate = shifted_norm(P.H0), wave_step = 1e300;
    if (P.has_sweep) {
        double mx = 0;
        for (double v : sweep) mx = std::max(mx, std::abs(v));
        rate += mx * shifted_norm(P.Hsweep);
    }
    std::vector<double> edges;
    auto note = [&](const Wave& w) {
        wave_step = std::min(wave_step, w.max_step());
        if (w.kind == SQUARE) { edges.push_back(w.p[1]); edges.push_back(w.p[2]); }
    };
    for (std::size_t j = 0; j < P.H.size(); ++j) { rate += P.fH[j].max_abs() * shifted_norm(P.H[j]); note(P.fH[j]); }
    for (std::size_t k = 0; k < P.L.size(); ++k) { rate += P.gL[k].max_abs() * P.L[k].squaredNorm(); note(P.gL[k]); }
    std::sort(edges.begin(), edges.end());
    const double span = t.back() - t.front();
    if (!(dt > 0)) {
        // RK4: |lambda| dt ~ 0.1 keeps the local error near 1e-7. Krylov sub-steps itself.
        dt = krylov ? (P.H.empty() ? std::max(span, 1e-30) : 1.0 / std::max(rate, 1e-30))
                    : 0.1 / std::max(rate, 1e-30);
        dt = std::min(dt, wave_step);
        if (span > 0) dt = std::min(dt, span);
        else dt = 1.0;
    }
    if (!std::isfinite(dt)) fail("dt must be finite");
    if (span / dt * static_cast<double>(sweep.size()) > 4e8) fail("too many time steps: use a rotating frame or larger dt");

    const std::size_t ns = sweep.size(), nt = t.size(), ne = E.size();
    std::vector<Run> runs(ns);
    std::string error;
    {
        py::gil_scoped_release nogil;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) if (ns > 1)
#endif
        for (i64 s = 0; s < static_cast<i64>(ns); ++s) {
            try {
                runs[static_cast<std::size_t>(s)] =
                    dispatch(P, sweep[static_cast<std::size_t>(s)], r0, t, edges, E, dt, krylov, tol, store_states);
            } catch (const std::exception& ex) {             // exceptions must not cross the OpenMP boundary
#ifdef _OPENMP
#pragma omp critical(qcore_lindblad_error)
#endif
                error = ex.what();
            }
        }
    }
    if (!error.empty()) fail(error);

    py::array_t<cd> expect(std::vector<py::ssize_t>{static_cast<py::ssize_t>(ns), static_cast<py::ssize_t>(nt),
                                                    static_cast<py::ssize_t>(ne)});
    py::array_t<cd> final_states(std::vector<py::ssize_t>{static_cast<py::ssize_t>(ns), d, d});
    for (std::size_t s = 0; s < ns; ++s) {
        if (ne) std::memcpy(expect.mutable_data() + s * nt * ne, runs[s].expect.data(), sizeof(cd) * nt * ne);
        RMap(final_states.mutable_data() + s * static_cast<std::size_t>(d * d), d, d) = runs[s].final_state;
    }
    py::dict out;
    out["expect"] = expect;
    out["final_states"] = final_states;
    out["dt"] = dt;
    out["steps"] = runs[0].steps;
    if (store_states) {
        py::array_t<cd> st(std::vector<py::ssize_t>{static_cast<py::ssize_t>(ns), static_cast<py::ssize_t>(nt), d, d});
        for (std::size_t s = 0; s < ns; ++s)
            std::memcpy(st.mutable_data() + s * nt * static_cast<std::size_t>(d * d), runs[s].states.data(),
                        sizeof(cd) * nt * static_cast<std::size_t>(d * d));
        out["states"] = st;
    }
    return out;
}

inline py::array_t<cd> steady_state(py::handle H, py::list cops) {
    const Problem P = parse_problem(H, py::list(), cops);
    const int d = P.d;
    if (d > 40) fail("steady_state: dimension must be <= 40");
    const int D = d * d;
    CMat A = CMat::Zero(D, D);
    const CMat I = CMat::Identity(d, d);
    auto add_kron = [&](const CMat& X, const CMat& Y, cd c) {           // A += c * (X kron Y)
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                if (X(i, j) != cd(0, 0)) A.block(i * d, j * d, d, d) += c * X(i, j) * Y;
    };
    add_kron(I, P.H0, cd(0, -1));
    add_kron(P.H0.transpose(), I, cd(0, 1));
    for (std::size_t k = 0; k < P.L.size(); ++k) {
        const double g = P.gL[k](0.0);
        const CMat LdL = P.L[k].adjoint() * P.L[k];
        add_kron(P.L[k].conjugate(), P.L[k], g);
        add_kron(I, LdL, -0.5 * g);
        add_kron(LdL.transpose(), I, -0.5 * g);
    }
    const double scale = std::max(A.cwiseAbs().maxCoeff(), 1e-300);
    A /= scale;
    A.row(0).setZero();                                                  // replace one equation by tr(rho) = 1
    for (int i = 0; i < d; ++i) A(0, i * d + i) = 1;
    CVec rhs = CVec::Zero(D);
    rhs(0) = 1;
    Eigen::FullPivLU<CMat> lu(A);
    lu.setThreshold(1e-12);
    if (!lu.isInvertible()) fail("steady_state: steady state is not unique (add relaxation)");
    const CVec x = lu.solve(rhs);
    py::array_t<cd> out(std::vector<py::ssize_t>{d, d});
    RMap o(out.mutable_data(), d, d);
    for (int c = 0; c < d; ++c)
        for (int r = 0; r < d; ++r) o(r, c) = x(c * d + r);
    const CMat h = 0.5 * (CMat(o) + CMat(o).adjoint());
    o = h;
    return out;
}

inline void bind(py::module_& m) {
    m.def("lindblad_solve", &solve, "time-dependent Lindblad solver (rk4 | krylov), optional parallel sweep",
          py::arg("H0"), py::arg("terms"), py::arg("c_ops"), py::arg("rho0"), py::arg("tlist"), py::arg("e_ops"),
          py::arg("dt") = 0.0, py::arg("method") = "rk4", py::arg("tol") = 1e-10,
          py::arg("sweep_op") = py::none(), py::arg("sweep_values") = py::none(), py::arg("store_states") = false);
    m.def("lindblad_steady_state", &steady_state, "steady state of a time-independent Liouvillian",
          py::arg("H"), py::arg("c_ops"));
    m.def("lindblad_expm", [](Arr a) {
        if (a.ndim() != 2 || a.shape(0) != a.shape(1)) fail("expm: square matrix required");
        const CMat R = expm(CRMap(a.data(), a.shape(0), a.shape(1)));
        py::array_t<cd> out(std::vector<py::ssize_t>{a.shape(0), a.shape(1)});
        RMap(out.mutable_data(), a.shape(0), a.shape(1)) = R;
        return out;
    });
}

}  // namespace lindblad
}  // namespace qcore
