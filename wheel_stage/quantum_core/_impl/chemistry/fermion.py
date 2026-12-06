"""
fermion.py
-----------
Second quantisation -> qubits (Jordan-Wigner), written from scratch.

Spin orbitals are numbered in BLOCKED order: alpha orbital p is qubit p, beta orbital p
is qubit p + n_orb. Qubit |1> = occupied. Provides
    annihilation(p, n) / creation(p, n)       JW ladder operators as PauliSum
    molecular_hamiltonian(h1, eri, e_core)    H = E_core + sum h_pq a+_p a_q + 1/2 sum (pq|rs) a+_p a+_r a_s a_q
    hubbard_hamiltonian(...)                  1D / 2D Fermi-Hubbard
    uccsd_generators(n_orb, n_alpha, n_beta)  anti-Hermitian excitation generators as Pauli rotations
    hartree_fock_state(...)                   occupation bit-string vector
Chemist notation (pq|rs) = integral of phi_p(1) phi_q(1) 1/r12 phi_r(2) phi_s(2).
"""
import itertools
import numpy as np
from quantum_core._impl.chemistry.pauli import PauliSum, multiply_labels


def _lab(n, ops):
    s = ["I"] * n
    for q, c in ops:
        s[q] = c
    return "".join(s)


def annihilation(p, n):
    """a_p = (X_p + i Y_p)/2 * Z_{<p}."""
    H = PauliSum(n)
    H.add(_lab(n, [(q, "Z") for q in range(p)] + [(p, "X")]), 0.5)
    H.add(_lab(n, [(q, "Z") for q in range(p)] + [(p, "Y")]), 0.5j)
    return H


def creation(p, n):
    H = PauliSum(n)
    H.add(_lab(n, [(q, "Z") for q in range(p)] + [(p, "X")]), 0.5)
    H.add(_lab(n, [(q, "Z") for q in range(p)] + [(p, "Y")]), -0.5j)
    return H


def number_operator(p, n):
    H = PauliSum(n)
    H.add("I" * n, 0.5)
    H.add(_lab(n, [(p, "Z")]), -0.5)
    return H


def molecular_hamiltonian(h1, eri, e_core=0.0, tol=1e-10):
    """h1: (n_orb, n_orb) one-electron integrals; eri: (n_orb,)*4 chemist-notation
    (pq|rs) with 8-fold symmetry already applied; e_core: constant (nuclear repulsion + frozen core)."""
    norb = h1.shape[0]
    n = 2 * norb
    a = [annihilation(p, n) for p in range(n)]
    ad = [creation(p, n) for p in range(n)]
    H = PauliSum(n, {"I" * n: e_core})
    # one-body
    for p in range(norb):
        for q in range(norb):
            if abs(h1[p, q]) < tol:
                continue
            for s in (0, norb):
                H = H + (ad[p + s] * a[q + s]) * h1[p, q]
    # two-body: 1/2 sum (pq|rs) a+_{p s} a+_{r t} a_{s t} a_{q s}
    pair_cache = {}

    def pair_cr(i, j):                     # a+_i a+_j
        k = ("c", i, j)
        if k not in pair_cache:
            pair_cache[k] = ad[i] * ad[j]
        return pair_cache[k]

    def pair_an(i, j):                     # a_i a_j
        k = ("a", i, j)
        if k not in pair_cache:
            pair_cache[k] = a[i] * a[j]
        return pair_cache[k]

    for p, q, r, s in itertools.product(range(norb), repeat=4):
        g = eri[p, q, r, s]
        if abs(g) < tol:
            continue
        for sp in (0, norb):
            for tp in (0, norb):
                i, j, k, l = p + sp, r + tp, s + tp, q + sp
                if i == j or k == l:
                    continue               # a+_i a+_i = 0
                H = H + (pair_cr(i, j) * pair_an(k, l)) * (0.5 * g)
    H.simplify(tol)
    if not H.is_hermitian(1e-8):
        raise ValueError("assembled Hamiltonian is not Hermitian: check the integrals' symmetry")
    return PauliSum(n, {l: float(np.real(c)) for l, c in H.terms.items()})


def hubbard_hamiltonian(nx, ny=1, t=1.0, U=4.0, mu=0.0, periodic=False):
    """Fermi-Hubbard on an nx*ny lattice: -t sum a+_i a_j + U sum n_up n_dn - mu sum n.
    Site s -> alpha qubit s, beta qubit s + n_sites."""
    ns = nx * ny
    n = 2 * ns
    sites = [(x, y) for y in range(ny) for x in range(nx)]
    index = {s: i for i, s in enumerate(sites)}
    bonds = set()
    for (x, y) in sites:
        for dx, dy in ((1, 0), (0, 1)):
            xx, yy = x + dx, y + dy
            if xx >= nx or yy >= ny:
                if not periodic:
                    continue
                xx, yy = xx % nx, yy % ny
                if (xx, yy) == (x, y) or (dx == 1 and nx < 3 and nx > 1 and xx < x) or (dy == 1 and ny < 3 and ny > 1 and yy < y):
                    if nx < 3 and dx == 1 or ny < 3 and dy == 1:
                        continue
            b = tuple(sorted((index[(x, y)], index[(xx, yy)])))
            if b[0] != b[1]:
                bonds.add(b)
    H = PauliSum(n)
    a = [annihilation(p, n) for p in range(n)]
    ad = [creation(p, n) for p in range(n)]
    for i, j in bonds:
        for s in (0, ns):
            H = H + (ad[i + s] * a[j + s] + ad[j + s] * a[i + s]) * (-t)
    for i in range(ns):
        H = H + (number_operator(i, n) * number_operator(i + ns, n)) * U
        H = H + (number_operator(i, n) + number_operator(i + ns, n)) * (-mu)
    H.simplify(1e-12)
    return PauliSum(n, {l: float(np.real(c)) for l, c in H.terms.items()})


def hartree_fock_state(n_orb, n_alpha, n_beta):
    n = 2 * n_orb
    psi = np.zeros(1 << n, dtype=complex)
    occ = list(range(n_alpha)) + [n_orb + i for i in range(n_beta)]
    idx = sum(1 << (n - 1 - q) for q in occ)
    psi[idx] = 1.0
    return psi


def uccsd_generators(n_orb, n_alpha, n_beta, include_singles=True, include_doubles=True):
    """Spin-conserving UCCSD excitations from the HF reference.
    Returns a list; element k is [(pauli_label, r), ...] such that
        exp(theta_k G_k) = prod exp(-i * (-theta_k * r) P)   with  G_k = T_k - T_k^dagger = i sum r P.
    The Pauli terms inside one excitation commute, so the product is exact."""
    n = 2 * n_orb
    occ_a, vir_a = list(range(n_alpha)), list(range(n_alpha, n_orb))
    occ_b, vir_b = [n_orb + i for i in range(n_beta)], [n_orb + i for i in range(n_beta, n_orb)]
    a = {}

    def A(p):
        if p not in a:
            a[p] = (annihilation(p, n), creation(p, n))
        return a[p]

    def spin(q):
        return 0 if q < n_orb else 1

    exc = []
    if include_singles:
        for occ, vir in ((occ_a, vir_a), (occ_b, vir_b)):
            for i in occ:
                for v in vir:
                    exc.append(([v], [i]))
    if include_doubles:
        occ_all, vir_all = occ_a + occ_b, vir_a + vir_b
        for i, j in itertools.combinations(occ_all, 2):
            for v, w in itertools.combinations(vir_all, 2):
                if spin(i) + spin(j) == spin(v) + spin(w):
                    exc.append(([v, w], [i, j]))
    gens = []
    for creators, annihilators in exc:
        T = PauliSum(n, {"I" * n: 1.0})
        for c in creators:
            T = T * A(c)[1]
        for an in reversed(annihilators):
            T = T * A(an)[0]
        G = (T - T.dagger()).simplify(1e-12)
        terms = []
        for lab, c in G.terms.items():
            if abs(c.real) > 1e-9:
                raise ValueError("excitation generator is not anti-Hermitian")
            terms.append((lab, float(c.imag)))
        if terms:
            gens.append(terms)
    return gens
