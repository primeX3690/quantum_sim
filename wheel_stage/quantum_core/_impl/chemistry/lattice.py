"""
lattice.py
-----------
Spin-lattice models for materials / condensed-matter work, plus a from-scratch
two-site DMRG ground-state solver on matrix-product states.

Why DMRG here: 1D (and thin 2D) magnets have low entanglement, so an MPS with bond
dimension chi holds 100+ sites with O(N chi^3) memory/time and near-exact accuracy --
the regime the MPS engine is built for. VQE on a dense statevector stops around 25 qubits;
this does not.

Models (Pauli units unless noted)
    ising_terms(...)       H = -J sum Z_i Z_j - h sum X_i          (transverse-field Ising)
    heisenberg_terms(...)  H = J sum [Sx Sx + Sy Sy + Delta Sz Sz] - h sum Sz   (S = sigma/2)
    chain_bonds(N) / ladder_bonds(Lx, Ly) / square_bonds(Lx, Ly)   open-boundary geometries,
    2D lattices are mapped onto a snake-ordered 1D chain with longer-range MPO bonds.
Solvers
    to_pauli_sum(...)   -> PauliSum   (exact diagonalisation / VQE, up to ~13 qubits dense)
    dmrg(...)           -> energy, entropies, <Sz>, MPS (loadable into core_engine.mps_engine.MPSState)
    ed_energy(...)      -> exact reference for small systems
Benchmarks verified in tests: Heisenberg chain energy per site -> 1/4 - ln 2 = -0.443147;
critical TFIM (J=h=1) energy per site -> -4/pi = -1.273240.
"""
import time
import numpy as np

from quantum_core._impl.chemistry.pauli import PauliSum

_P = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], dtype=complex),
      "Y": np.array([[0, -1j], [1j, 0]], dtype=complex), "Z": np.array([[1, 0], [0, -1]], dtype=complex)}


# ---------------------------------------------------------------------------
# Geometry (site index = position along the 1D snake used by the MPS)
# ---------------------------------------------------------------------------
def chain_bonds(n):
    return [(i, i + 1) for i in range(n - 1)]


def ladder_bonds(lx, ly):
    """Open lx x ly lattice, site index = x*ly + y (columns of height ly)."""
    b = []
    for x in range(lx):
        for y in range(ly):
            i = x * ly + y
            if y + 1 < ly:
                b.append((i, i + 1))
            if x + 1 < lx:
                b.append((i, i + ly))
    return b


square_bonds = ladder_bonds


# ---------------------------------------------------------------------------
# Models: lists of (coeff, op_a, op_b, i, j) and (coeff, op, i)
# ---------------------------------------------------------------------------
def ising_terms(bonds, n, J=1.0, h=1.0):
    two = [(-J, "Z", "Z", i, j) for i, j in bonds]
    one = [(-h, "X", i) for i in range(n)] if h != 0 else []
    return two, one


def heisenberg_terms(bonds, n, J=1.0, delta=1.0, h=0.0):
    two = []
    for i, j in bonds:
        two += [(J * 0.25, "X", "X", i, j), (J * 0.25, "Y", "Y", i, j), (J * 0.25 * delta, "Z", "Z", i, j)]
    one = [(-h * 0.5, "Z", i) for i in range(n)] if h != 0 else []
    return two, one


def to_pauli_sum(n, two, one):
    H = PauliSum(n)
    for c, a, b, i, j in two:
        lab = ["I"] * n
        lab[i], lab[j] = a, b
        H.add("".join(lab), c)
    for c, a, i in one:
        lab = ["I"] * n
        lab[i] = a
        H.add("".join(lab), c)
    return H


def ed_energy(n, two, one):
    return to_pauli_sum(n, two, one).exact_ground_energy()


# ---------------------------------------------------------------------------
# MPO from two-site + onsite terms (finite-state machine, one channel per term)
# ---------------------------------------------------------------------------
def build_mpo(n, two, one):
    """W[i] has shape (D_left, D_right, 2, 2) with indices (l, r, bra, ket)."""
    terms = []
    for t, (c, a, b, i, j) in enumerate(two):
        if i == j:
            raise ValueError("two-site term on one site")
        if i > j:
            i, j = j, i                                   # operators commute only if we keep the pairing
            a, b = b, a
        terms.append((c, a, b, i, j))
    onsite = [[] for _ in range(n)]
    for c, a, i in one:
        onsite[i].append((c, a))
    # bond k sits between site k and k+1; bond -1 and bond n-1 are the trivial ends
    active = [[t for t, (_, _, _, i, j) in enumerate(terms) if i <= k < j] for k in range(n - 1)]
    left = [[]] + active                                   # states on the left of site s : ['L'] + terms
    right = active + [[]]
    W = []
    for s in range(n):
        lt, rt = left[s], right[s]
        Dl = 1 + len(lt) if s > 0 else 1
        Dr = 1 + len(rt) if s < n - 1 else 1
        # state numbering: 0 = 'L' (nothing started / start), last = 'R' (finished)
        # interior bonds carry [L, terms..., R]; ends carry only L (left end) or R (right end)
        def lidx(t):  return 1 + lt.index(t)
        def ridx(t):  return 1 + rt.index(t)
        Ldim = (2 + len(lt)) if s > 0 else 1
        Rdim = (2 + len(rt)) if s < n - 1 else 1
        w = np.zeros((Ldim, Rdim, 2, 2), dtype=complex)
        Lstart = 0
        Lfin = Ldim - 1 if s > 0 else None               # 'R' state on the left bond
        Rstart = 0 if s < n - 1 else None                # 'L' state on the right bond
        Rfin = Rdim - 1
        I2 = _P["I"]
        if s > 0 and s < n - 1:
            w[Lstart, Rstart] += I2                       # L -> L
            w[Lfin, Rfin] += I2                           # R -> R
        elif s == 0 and n > 1:
            w[0, Rstart] += I2                            # left end is 'L'
        elif s == n - 1 and n > 1:
            w[Lfin, 0] += I2                              # right end is 'R'
        for c, a in onsite[s]:                            # L -> R carrying an onsite term
            lrow = Lstart
            rcol = Rfin
            w[lrow, rcol] += c * _P[a]
        for t, (c, a, b, i, j) in enumerate(terms):
            if i == s:                                    # start channel: L -> t
                rc = 1 + rt.index(t) if t in rt else None
                w[Lstart, rc] += c * _P[a] if rc is not None else 0
            if i < s < j:                                 # pass through: t -> t
                w[1 + lt.index(t), 1 + rt.index(t)] += I2
            if j == s:                                    # finish: t -> R
                w[1 + lt.index(t), Rfin] += _P[b]
        W.append(w)
    # n == 1: only onsite terms
    if n == 1:
        w = np.zeros((1, 1, 2, 2), dtype=complex)
        for c, a in onsite[0]:
            w[0, 0] += c * _P[a]
        W = [w]
    return W


def mpo_to_matrix(W):
    n = len(W)
    T = W[0][0]                                           # (r, p, q)
    out = T.transpose(0, 1, 2)
    cur = out                                             # (r, P, Q)
    for s in range(1, n):
        nxt = np.einsum("rpq,rsab->spaqb", cur, W[s]) if False else np.tensordot(cur, W[s], axes=([0], [0]))
        # cur: (r, P, Q), W: (r, r', a, b) -> (P, Q, r', a, b)
        nxt = nxt.transpose(2, 0, 3, 1, 4)                # (r', P, a, Q, b)
        cur = nxt.reshape(nxt.shape[0], cur.shape[1] * 2, cur.shape[2] * 2)
    return cur[-1]


# ---------------------------------------------------------------------------
# DMRG
# ---------------------------------------------------------------------------
def _lanczos(matvec, v0, k=24, tol=1e-10):
    """Lowest eigenpair of a Hermitian operator via Lanczos with full reorthogonalisation."""
    v = v0 / np.linalg.norm(v0)
    V, alpha, beta = [v], [], []
    w = matvec(v)
    a = np.real(np.vdot(v, w))
    alpha.append(a)
    w = w - a * v
    best = None
    for j in range(1, k):
        b = np.linalg.norm(w)
        if b < 1e-12:
            break
        beta.append(b)
        v = w / b
        for u in V:                                       # full reorthogonalisation
            v = v - np.vdot(u, v) * u
        v /= np.linalg.norm(v)
        V.append(v)
        w = matvec(v)
        a = np.real(np.vdot(v, w))
        alpha.append(a)
        w = w - a * v - b * V[-2]
        T = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
        ev, evec = np.linalg.eigh(T)
        if best is not None and abs(ev[0] - best) < tol:
            best = ev[0]
            break
        best = ev[0]
    T = np.diag(alpha) + (np.diag(beta[:len(alpha) - 1], 1) + np.diag(beta[:len(alpha) - 1], -1) if len(alpha) > 1 else 0)
    ev, evec = np.linalg.eigh(T)
    vec = sum(c * u for c, u in zip(evec[:, 0], V[:len(alpha)]))
    return float(ev[0]), vec / np.linalg.norm(vec)


def _heff_apply(L, W1, W2, R, theta):
    T = np.tensordot(L, theta, axes=([2], [0]))                    # x w q1 q2 yr
    T = np.tensordot(T, W1, axes=([1, 2], [0, 3]))                 # x q2 yr wm p1
    T = np.tensordot(T, W2, axes=([3, 1], [0, 3]))                 # x yr p1 wr p2
    T = np.tensordot(T, R, axes=([1, 3], [2, 1]))                  # x p1 p2 xr
    return T


def _left_env(L, A, W):
    """L[x,w,y] -> L'[a,v,b] = sum conj(A[x,p,a]) W[w,v,p,q] A[y,q,b] L[x,w,y]."""
    T = np.tensordot(L, A, axes=([2], [0]))                        # x w q b
    T = np.tensordot(T, W, axes=([1, 2], [0, 3]))                  # x b v p
    return np.tensordot(A.conj(), T, axes=([0, 1], [0, 3])).transpose(0, 2, 1)   # a, b, v -> a v b


def _right_env(R, A, W):
    """R[x,w,y] -> R'[a,v,b] = sum conj(A[a,p,x]) W[v,w,p,q] A[b,q,y] R[x,w,y]."""
    T = np.tensordot(A, R, axes=([2], [2]))                        # b q x w
    T = np.tensordot(T, W, axes=([1, 3], [3, 1]))                  # b x v p
    return np.tensordot(A.conj(), T, axes=([1, 2], [3, 1])).transpose(0, 2, 1)   # a, b, v -> a v b


def _initial_mps(n, chi, seed, product=None):
    rng = np.random.default_rng(seed)
    A = []
    dims = [min(chi, 2 ** min(i, n - i)) for i in range(n + 1)]
    for i in range(n):
        t = rng.normal(size=(dims[i], 2, dims[i + 1])) + 1j * rng.normal(size=(dims[i], 2, dims[i + 1]))
        A.append(t * 0.1)
    if product is not None:                                # bias toward e.g. a Neel state
        for i, s in enumerate(product):
            A[i][..., :] *= 0.01
            A[i][0, s, 0] += 1.0
    return A


def dmrg(n, two, one, chi=64, sweeps=12, cutoff=1e-10, tol=1e-9, seed=0, product=None,
         verbose=False, return_mps=True):
    """Two-site DMRG ground state of sum(two) + sum(one). Returns a dict (see keys at the bottom)."""
    t0 = time.time()
    if n < 2:
        raise ValueError("DMRG needs at least 2 sites")
    W = build_mpo(n, two, one)
    A = _initial_mps(n, min(chi, 16), seed, product)
    # right-canonicalise
    for i in range(n - 1, 0, -1):
        l, s, r = A[i].shape
        Q, R_ = np.linalg.qr(A[i].reshape(l, s * r).T)
        A[i] = Q.T.reshape(-1, s, r)
        A[i - 1] = np.tensordot(A[i - 1], R_.T, axes=([2], [0]))
    A[0] /= np.linalg.norm(A[0])
    Lenv = [None] * n
    Renv = [None] * n
    Lenv[0] = np.ones((1, 1, 1), dtype=complex)
    Renv[n - 1] = np.ones((1, 1, 1), dtype=complex)
    for i in range(n - 1, 0, -1):
        Renv[i - 1] = _right_env(Renv[i], A[i], W[i])
    E_prev, E, trunc_total, hist = None, 0.0, 0.0, []
    max_chi = 1
    for sw in range(sweeps):
        trunc_total = 0.0
        for direction in ("right", "left"):
            sites = range(n - 1) if direction == "right" else range(n - 2, -1, -1)
            for i in sites:
                theta = np.tensordot(A[i], A[i + 1], axes=([2], [0]))        # l q1 q2 r
                Lc, Rc, W1, W2 = Lenv[i], Renv[i + 1], W[i], W[i + 1]
                shape = theta.shape
                def mv(v):
                    return _heff_apply(Lc, W1, W2, Rc, v.reshape(shape)).reshape(-1)
                dim = theta.size
                if dim <= 64:
                    Hd = np.array([mv(e) for e in np.eye(dim, dtype=complex)]).T
                    w_, v_ = np.linalg.eigh((Hd + Hd.conj().T) / 2)
                    E, vec = float(w_[0]), v_[:, 0]
                else:
                    E, vec = _lanczos(mv, theta.reshape(-1), k=20, tol=1e-11)
                theta = vec.reshape(shape)
                l, q1, q2, r = shape
                U, S, Vh = np.linalg.svd(theta.reshape(l * q1, q2 * r), full_matrices=False)
                w2 = S ** 2
                tail = np.cumsum(w2[::-1])[::-1]
                keep = int(np.searchsorted(-tail, -cutoff * w2.sum(), side="right"))
                keep = max(1, min(keep + 1 if keep < len(S) else keep, chi, len(S)))
                trunc_total += float(w2[keep:].sum() / w2.sum())
                S = S[:keep] / np.linalg.norm(S[:keep])
                U, Vh = U[:, :keep], Vh[:keep]
                max_chi = max(max_chi, keep)
                if direction == "right":
                    A[i] = U.reshape(l, q1, keep)
                    A[i + 1] = (S[:, None] * Vh).reshape(keep, q2, r)
                    Lenv[i + 1] = _left_env(Lenv[i], A[i], W[i])
                else:
                    A[i + 1] = Vh.reshape(keep, q2, r)
                    A[i] = (U * S[None, :]).reshape(l, q1, keep)
                    Renv[i] = _right_env(Renv[i + 1], A[i + 1], W[i + 1])
        hist.append(E)
        if verbose:
            print(f"  sweep {sw + 1:2d}  E = {E:.10f}  chi = {max_chi}  trunc = {trunc_total:.2e}")
        if E_prev is not None and abs(E - E_prev) < tol * max(1.0, abs(E)) and sw >= 2:
            break
        E_prev = E
    # ---- measurements ------------------------------------------------------
    # state is mixed-canonical after the last left sweep: centre at site 0. Make it left-canonical.
    B = [a.copy() for a in A]
    for i in range(n - 1):
        l, s, r = B[i].shape
        Q, R_ = np.linalg.qr(B[i].reshape(l * s, r))
        B[i] = Q.reshape(l, s, -1)
        B[i + 1] = np.tensordot(R_, B[i + 1], axes=([1], [0]))
    B[-1] /= np.linalg.norm(B[-1])
    ent, sz = [], []
    # entropies from a right-to-left QR / SVD pass
    C = [b.copy() for b in B]
    S_list = []
    for i in range(n - 1, 0, -1):
        l, s, r = C[i].shape
        Q, R_ = np.linalg.qr(C[i].reshape(l, s * r).T)
        C[i] = Q.T.reshape(-1, s, r)
        C[i - 1] = np.tensordot(C[i - 1], R_.T, axes=([2], [0]))
    # sweep left to right computing Schmidt values at each bond
    for i in range(n - 1):
        l, s, r = C[i].shape
        U, S, Vh = np.linalg.svd(C[i].reshape(l * s, r), full_matrices=False)
        p = S ** 2 / np.sum(S ** 2)
        p = p[p > 1e-16]
        ent.append(float(-(p * np.log(p)).sum()))
        C[i] = U.reshape(l, s, -1)
        C[i + 1] = np.tensordot(S[:, None] * Vh, C[i + 1], axes=([1], [0]))
    out = {"n": n, "energy": float(E), "energy_per_site": float(E) / n, "max_bond": int(max_chi),
           "sweeps": len(hist), "energy_history": hist, "truncation_weight_last_sweep": trunc_total,
           "entanglement_entropy": ent, "seconds": time.time() - t0, "converged": bool(
               len(hist) > 1 and abs(hist[-1] - hist[-2]) < 1e-7 * max(1, abs(hist[-1])))}
    out["sz"] = [float(np.real(_local_expect(B, _P["Z"] / 2, i))) for i in range(n)]
    if return_mps:
        out["mps_tensors"] = B
    return out


def _local_expect(B, op, site):
    env = np.ones((1, 1), dtype=complex)
    for i, A in enumerate(B):
        M = np.einsum("ps,lsr->lpr", op, A) if i == site else A
        env = np.einsum("ab,asc,bsd->cd", env, M, A.conj())
    return env[0, 0]


def correlation(B, op_a, i, op_b, j):
    """<op_a(i) op_b(j)> on an MPS given as a list of tensors (normalised)."""
    env = np.ones((1, 1), dtype=complex)
    for k, A in enumerate(B):
        M = A
        if k == i:
            M = np.einsum("ps,lsr->lpr", _P[op_a], M)
        if k == j:
            M = np.einsum("ps,lsr->lpr", _P[op_b], M)
        env = np.einsum("ab,asc,bsd->cd", env, M, A.conj())
    return float(np.real(env[0, 0]))


def to_mps_state(tensors):
    """Load DMRG tensors into the circuit engine's MPSState (left-canonical, centre at the last site)."""
    from quantum_core._impl.core_engine.mps_engine import MPSState
    m = MPSState(len(tensors))
    m.tensors = [np.ascontiguousarray(t, dtype=complex) for t in tensors]
    m.center = len(tensors) - 1
    return m


def heisenberg_chain(n, J=1.0, delta=1.0, h=0.0, chi=64, **kw):
    two, one = heisenberg_terms(chain_bonds(n), n, J, delta, h)
    return dmrg(n, two, one, chi=chi, product=[i % 2 for i in range(n)], **kw)


def ising_chain(n, J=1.0, h=1.0, chi=64, **kw):
    two, one = ising_terms(chain_bonds(n), n, J, h)
    return dmrg(n, two, one, chi=chi, **kw)
