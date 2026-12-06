"""
vqe.py
-------
Variational Quantum Eigensolver on the from-scratch engine.

    from quantum_core._impl.chemistry.molecules import molecule
    from quantum_core._impl.chemistry.vqe import VQE
    prob = molecule("LiH")
    res = VQE(prob.hamiltonian, n_alpha=prob.n_alpha, n_beta=prob.n_beta).run_uccsd()
    res["energy"], res["error_mHa"], res["chemical_accuracy"]

Three solvers
  run_uccsd()            particle-number-conserving UCCSD with an exact ANALYTIC gradient (adjoint
                         differentiation: ~3 state evolutions per gradient instead of 2*P circuits)
  run_circuit(builder)   any parametrised QuantumCircuit; statevector OR MPS backend (so 20-40 site
                         chains are reachable); parameter-shift gradients or SPSA
  run_hea(...)           hardware-efficient RY-CNOT ansatz convenience wrapper
All are noiseless-statevector style simulations (an ideal-hardware VQE): no shot noise unless
`shots` is passed to run_circuit. Optimiser: scipy L-BFGS-B if scipy is installed, otherwise a built-in
BFGS (NumPy only).
"""
import time
import numpy as np

from quantum_core._impl.chemistry.pauli import PauliSum, PauliOp
from quantum_core._impl.chemistry.fermion import uccsd_generators, hartree_fock_state

CHEMICAL_ACCURACY = 1.6e-3      # Hartree


# ---------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------
def bfgs(fun_grad, x0, maxiter=200, gtol=1e-6, callback=None):
    """Plain BFGS with Armijo backtracking. fun_grad(x) -> (f, g)."""
    x = np.array(x0, dtype=float)
    f, g = fun_grad(x)
    Hinv = np.eye(len(x))
    nfev = 1
    for it in range(maxiter):
        if np.linalg.norm(g, np.inf) < gtol:
            break
        d = -Hinv @ g
        if d @ g >= 0:
            Hinv = np.eye(len(x)); d = -g
        step, fnew, gnew = 1.0, None, None
        for _ in range(30):
            xn = x + step * d
            fnew, gnew = fun_grad(xn); nfev += 1
            if fnew <= f + 1e-4 * step * (g @ d):
                break
            step *= 0.5
        else:
            break
        s, y = xn - x, gnew - g
        sy = s @ y
        if sy > 1e-12:
            rho = 1.0 / sy
            I = np.eye(len(x))
            Hinv = (I - rho * np.outer(s, y)) @ Hinv @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s)
        dec = f - fnew
        x, f, g = xn, fnew, gnew
        if callback:
            callback(it, x, f)
        if abs(dec) < 1e-13:
            break
    return x, f, nfev, it + 1


def minimize(fun_grad, x0, maxiter=200, gtol=1e-6, callback=None):
    try:
        from scipy.optimize import minimize as sp_min
    except ImportError:
        return bfgs(fun_grad, x0, maxiter, gtol, callback)
    hist = []
    def cb(xk):
        hist.append(1)
        if callback:
            callback(len(hist), xk, None)
    r = sp_min(fun_grad, np.array(x0, float), jac=True, method="L-BFGS-B",
               options={"maxiter": maxiter, "gtol": gtol, "ftol": 1e-14}, callback=cb)
    return r.x, float(r.fun), int(r.nfev), int(r.nit)


def spsa(fun, x0, iters=200, a=0.2, c=0.1, seed=0, callback=None):
    """Simultaneous-perturbation stochastic approximation: 2 evaluations per iteration, any dimension."""
    rng = np.random.default_rng(seed)
    x = np.array(x0, float)
    best_x, best_f = x.copy(), fun(x)
    for k in range(1, iters + 1):
        ak, ck = a / (k + 10) ** 0.602, c / k ** 0.101
        delta = rng.choice([-1.0, 1.0], size=len(x))
        g = (fun(x + ck * delta) - fun(x - ck * delta)) / (2 * ck) * delta
        x = x - ak * g
        if k % 5 == 0 or k == iters:
            f = fun(x)
            if f < best_f:
                best_x, best_f = x.copy(), f
            if callback:
                callback(k, x, f)
    return best_x, best_f, 2 * iters + iters // 5 + 1, iters


# ---------------------------------------------------------------------------
class VQE:
    def __init__(self, hamiltonian, n_alpha=None, n_beta=None, n_orb=None):
        if not hamiltonian.is_hermitian():
            raise ValueError("Hamiltonian must be Hermitian")
        self.H = hamiltonian
        self.n = hamiltonian.n
        self.n_alpha, self.n_beta = n_alpha, n_beta
        self.n_orb = n_orb or self.n // 2
        self._exact = None

    def exact_energy(self, max_qubits=13):
        if self._exact is None and self.n <= max_qubits:
            if self.n_alpha is not None:
                self._exact = self.H.exact_ground_energy(self.n_alpha, self.n_beta)
            else:
                self._exact = self.H.exact_ground_energy()
        return self._exact

    # -- UCCSD with adjoint gradient ---------------------------------------
    def build_uccsd(self, singles=True, doubles=True):
        if self.n_alpha is None:
            raise ValueError("UCCSD needs n_alpha / n_beta (electron counts)")
        gens = uccsd_generators(self.n_orb, self.n_alpha, self.n_beta, singles, doubles)
        cache = {}
        rots = []                                   # flat list of (param_index, PauliOp, factor)
        for k, terms in enumerate(gens):
            for lab, r in terms:
                if lab not in cache:
                    cache[lab] = PauliOp(lab)
                rots.append((k, cache[lab], -r))    # phi = -theta * r
        return len(gens), rots

    def _uccsd_energy_grad(self, theta, rots, psi0):
        psi = psi0
        for k, op, fac in rots:
            psi = op.rotate(psi, fac * theta[k])
        Hpsi = self.H.apply(psi)
        E = float(np.real(np.vdot(psi, Hpsi)))
        grad = np.zeros(len(theta))
        lam, cur = Hpsi, psi
        for k, op, fac in reversed(rots):
            # dE/dphi = 2 Re <lam| (-i P) |cur>
            grad[k] += fac * 2.0 * np.real(np.vdot(lam, -1j * op.apply(cur)))
            ang = -fac * theta[k]                   # undo this rotation
            cur = op.rotate(cur, ang)
            lam = op.rotate(lam, ang)
        return E, grad

    def run_uccsd(self, singles=True, doubles=True, x0=None, maxiter=300, gtol=1e-6, verbose=False):
        t0 = time.time()
        npar, rots = self.build_uccsd(singles, doubles)
        psi0 = hartree_fock_state(self.n_orb, self.n_alpha, self.n_beta)
        x0 = np.zeros(npar) if x0 is None else np.asarray(x0, float)
        e_hf = self.H.expectation(psi0)
        history = []
        def fg(x):
            e, g = self._uccsd_energy_grad(x, rots, psi0)
            history.append(float(e))
            return e, g
        def cb(it, x, f):
            if verbose:
                print(f"  iter {it:3d}  E = {history[-1]:.8f}")
        x, f, nfev, nit = minimize(fg, x0, maxiter, gtol, cb)
        return self._result(f, x, nit, nfev, e_hf, "uccsd", time.time() - t0, npar, history,
                            extra={"n_rotations": len(rots)})

    # -- generic circuit ansatz ---------------------------------------------
    def run_circuit(self, builder, n_params, x0=None, backend="statevector", max_bond_dim=64,
                    optimizer="auto", maxiter=200, seed=0, spsa_iters=300, init_ops=None):
        """builder(params) -> QuantumCircuit. backend 'statevector' or 'mps'.
        optimizer: 'bfgs' (parameter-shift gradients, statevector), 'spsa', or 'auto'."""
        t0 = time.time()
        rng = np.random.default_rng(seed)
        x0 = rng.normal(scale=0.1, size=n_params) if x0 is None else np.asarray(x0, float)

        def energy(x):
            qc = builder(x)
            if backend == "mps":
                m = qc._run_mps(max_bond_dim)
                nrm = m.norm() ** 2 if callable(getattr(m, "norm", None)) else 1.0
                return self.H.expectation_mps(m) / max(nrm, 1e-300)
            return self.H.expectation(qc.statevector())
        e0 = energy(x0)
        if optimizer == "auto":
            optimizer = "bfgs" if (backend == "statevector" and n_params <= 40) else "spsa"
        history = []
        if optimizer == "bfgs":
            def fg(x):
                f = energy(x)
                g = np.zeros(len(x))
                for i in range(len(x)):
                    xp, xm = x.copy(), x.copy()
                    xp[i] += np.pi / 2; xm[i] -= np.pi / 2
                    g[i] = 0.5 * (energy(xp) - energy(xm))     # exact for gates exp(-i theta P / 2)
                return f, g
            x, f, nfev, nit = minimize(fg, x0, maxiter, 1e-6, lambda it, x, f: history.append(f))
        else:
            x, f, nfev, nit = spsa(energy, x0, spsa_iters, seed=seed,
                                   callback=lambda k, x, f: history.append(float(f)))
        return self._result(f, x, nit, nfev, e0, f"circuit/{backend}/{optimizer}", time.time() - t0, n_params, history)

    def run_hea(self, layers=2, **kw):
        from quantum_core._impl.core_engine.circuit import QuantumCircuit
        n = self.n
        init = None
        if self.n_alpha is not None:
            init = [q for q in range(self.n_alpha)] + [self.n_orb + q for q in range(self.n_beta)]
        def builder(p):
            qc = QuantumCircuit(n)
            for q in (init or []):
                qc.x(q)
            it = iter(p)
            for _ in range(layers):
                for q in range(n):
                    qc.ry(q, next(it)); qc.rz(q, next(it))
                for q in range(n - 1):
                    qc.cnot(q, q + 1)
            for q in range(n):
                qc.ry(q, next(it))
            return qc
        return self.run_circuit(builder, layers * 2 * n + n, **kw)

    # -- result --------------------------------------------------------------
    def _result(self, energy, x, nit, nfev, e_start, method, seconds, npar, history, extra=None):
        exact = self.exact_energy()
        r = {"method": method, "energy": float(energy), "params": [float(v) for v in x], "n_params": npar,
             "iterations": int(nit), "evaluations": int(nfev), "start_energy": float(e_start),
             "n_qubits": self.n, "n_pauli_terms": len(self.H), "seconds": seconds,
             "history": [h for h in history if h is not None]}
        if exact is not None:
            r["exact_energy"] = float(exact)
            r["error_mHa"] = float((energy - exact) * 1000)
            r["chemical_accuracy"] = bool(abs(energy - exact) < CHEMICAL_ACCURACY)
        if extra:
            r.update(extra)
        return r
