r"""
sideB_solver_ext
================

Extensions of ``hyqed_endpoint_solver`` (Phase-1 rebuild) for the HYQED pi-flux-line
endpoint with general odd south-pole winding w = 1 - 2 a_S, in particular the
|q_M| = 3/2 endpoint (a_S = A(pi) = -1 in the north gauge, w = 3).

Contents
--------
FluxProfile(P, coeffs, w=3)        profile family generalising the draft ansatz
    A = 1/2 - (w/4)(1 - x) + (1 - x^2) sum_j a_j P_j(x)            (x = cos th)
    H = s F_w(x)/sin th + sum_j b_j eta_j(th)
    F_1 = (1+x)(3-x)/4  (draft),  F_3 = (1+x)^2 (2-x)/4,
    eta_j = sin th cos^{w-1}(th/2) sin^{pc-1}(th/2) P_j(x).
  Near the puncture H - s/sin th = O(th^pc) (seed deviation O(th^3)), A - 1/2 = O(th^2);
  at the south pole H = z^w x (even function of z), A - a_S = O(z^2).  w = 1 reduces
  exactly to DraftAnsatz.  deltaI = c0 + 2 b.L + b.Q.b is computed exactly (polynomial
  division for c0, Gauss-Jacobi for L, Q).
ParallelFluxEnergy                 ParallelEndpointEnergy that also accepts FluxProfile.
solve_sector_signed(basis, pv)     signed eigenpairs of H_m (eigenvectors rotated inside
                                   |E| clusters), plus Gamma = sigma3 tau3 expectation.
basis_eval(basis, theta)           orthonormal Galerkin basis at arbitrary theta.
zero_mode_ode(m, prof, a_S)        Gamma=+1 zero-mode ODE for any m, integrated from the
                                   admissible puncture branch; returns behaviour at south.
NonAxiHessian                      second variation of the regulated leading-order energy
                                   under delta S = eta(theta) e^{i(1+k) phi} (fixed gauge field),
                                   including the |S|^2 counterterm and cutoff improvement.
"""
import math
import numpy as np
from scipy import special as sp
from scipy import linalg as sla
import hyqed_endpoint_solver as base
from hyqed_endpoint_solver import (SIGMA_STAR, P_C, SIG1, SIG3, TAU3, S1T1, S1T3, S3T1, S3T3,
                                   J4, SouthBC, SectorBasis, apply_H, w_lambda, dw_dE2,
                                   improvement_weights, north_residue, _factor_exponents,
                                   jacobi_orthonormal, gauss_jacobi)

GAMMA = S3T3          # chiral matrix: anticommutes with H_m for all m and any (A, B, S)


# --------------------------------------------------------------------------
# Profile family for odd south winding w
# --------------------------------------------------------------------------
def _F_poly(w):
    """Coefficients (numpy poly1d) of F_w with F(1)=1, F'(1)=0, F = O((1+x)^{(w+1)/2})."""
    xp = np.poly1d([1.0, 1.0])            # (1+x)
    if w == 1:
        return xp * np.poly1d([-1.0, 3.0]) * 0.25
    if w == 3:
        return xp * xp * np.poly1d([-1.0, 2.0]) * 0.25
    raise ValueError("w must be 1 or 3")


class FluxProfile:
    """See module docstring. coeffs = concatenate(a, b), each of length P."""

    def __init__(self, P, coeffs=None, w=3, sigma=SIGMA_STAR, pc=P_C):
        self.P, self.w, self.sigma, self.pc = P, w, sigma, pc
        self.coeffs = np.zeros(2 * P) if coeffs is None else np.asarray(coeffs, float).copy()
        self.F = _F_poly(w)
        self.a_S = (1 - w) // 2
        self.gauge = None
        self._dI_cache = None

    @property
    def a(self):
        return self.coeffs[:self.P]

    @property
    def b(self):
        return self.coeffs[self.P:]

    def with_coeffs(self, c):
        new = FluxProfile(self.P, c, self.w, self.sigma, self.pc)
        new._dI_cache = self._dI_cache
        return new

    def spec(self):
        return ('flux', self.P, np.asarray(self.coeffs), self.w, self.sigma, self.pc)

    def _legendre(self, x):
        return np.array([sp.eval_legendre(j, x) for j in range(self.P)]).reshape(self.P, -1)

    def basis_funcs(self, theta):
        th = np.atleast_1d(np.asarray(theta, float))
        x = np.cos(th)
        Pl = self._legendre(x)
        s = np.sin(th)
        dA = s[None, :] * Pl
        eta = s * np.cos(0.5 * th) ** (self.w - 1) * np.sin(0.5 * th) ** (self.pc - 1)
        dH = eta[None, :] * Pl
        return dA, dH

    def A(self, theta):
        th = np.atleast_1d(np.asarray(theta, float))
        x = np.cos(th)
        return 0.5 - 0.25 * self.w * (1 - x) + (1 - x * x) * (self.a @ self._legendre(x))

    def Hfun(self, theta):
        th = np.atleast_1d(np.asarray(theta, float))
        x = np.cos(th)
        _, dH = self.basis_funcs(th)
        return self.sigma * self.F(x) / np.sin(th) + self.b @ dH

    def values(self, theta):
        th = np.atleast_1d(np.asarray(theta, float))
        x = np.cos(th)
        dA, dH = self.basis_funcs(th)
        Aterm = -0.25 * self.w * np.tan(0.5 * th) + self.a @ dA
        H = self.sigma * self.F(x) / np.sin(th) + self.b @ dH
        return {'Aterm': Aterm, 'H': H}

    # folded core integral deltaI = 2 pi int sin H^2 - pi int s^2/sin  (folded, exact)
    def _dI_forms(self):
        if self._dI_cache is not None:
            return self._dI_cache
        P, s, p, w = self.P, self.sigma, self.pc, self.w
        F = self.F
        # c0 = 2 pi s^2 int_0^1 [F(x)^2 + F(-x)^2 - 1]/(1-x^2) dx  (exact division)
        Fm = np.poly1d(F.coeffs * np.array([(-1) ** (F.order - i) for i in range(F.order + 1)]))
        num = F * F + Fm * Fm - np.poly1d([1.0])
        q, r = np.polydiv(num.coeffs, np.array([-1.0, 0.0, 1.0]))
        assert np.max(np.abs(r)) < 1e-12
        qi = np.polyint(np.poly1d(q))
        c0 = 2 * math.pi * s * s * (qi(1.0) - qi(0.0))
        n = P + 20
        x1, w1 = sp.roots_jacobi(n, 0.5 * (p - 1), 0.0)
        Pl1 = self._legendre(x1)
        g1 = F(x1) * (0.5 * (1 + x1)) ** ((w - 1) // 2)
        L = 2 * math.pi * s * 2 ** (0.5 * (1 - p)) * (Pl1 * (g1 * w1)[None, :]).sum(1)
        x2, w2 = sp.roots_jacobi(n, p, 0.0)
        Pl2 = self._legendre(x2)
        g2 = (1 + x2) * (0.5 * (1 + x2)) ** (w - 1)
        Q = 2 * math.pi * 2 ** (1 - p) * (Pl2 * (g2 * w2)[None, :]) @ Pl2.T
        self._dI_cache = (c0, L, Q)
        return self._dI_cache

    def deltaI(self, grad=False):
        c0, L, Q = self._dI_forms()
        b = self.b
        val = c0 + 2 * b @ L + b @ Q @ b
        if not grad:
            return val
        g = np.zeros(2 * self.P)
        g[self.P:] = 2 * L + 2 * Q @ b
        return val, g


def _ext_profile_from_spec(spec):
    if spec[0] == 'flux':
        _, P, coeffs, w, sigma, pc = spec
        return FluxProfile(P, coeffs, w, sigma, pc)
    return base._ORIG_profile_from_spec(spec)


if not hasattr(base, '_ORIG_profile_from_spec'):
    base._ORIG_profile_from_spec = base._profile_from_spec


def _worker_eval_ext(task):
    base._profile_from_spec = _ext_profile_from_spec
    return base._worker_eval(task)


def profile_spec_ext(prof):
    if isinstance(prof, FluxProfile):
        return prof.spec()
    return base.profile_spec(prof)


class ParallelFluxEnergy(base.ParallelEndpointEnergy):
    """ParallelEndpointEnergy accepting FluxProfile (and the base profiles)."""

    def _run(self, prof, Lams, grad, combo, mode='energy', ts=None):
        spec = profile_spec_ext(prof)
        if spec is None:
            raise ValueError("profile not supported in parallel mode")
        futs = []
        for ch, pool in zip(self.chunks, self.pools):
            task = dict(settings=ch, south=self._south_spec, sigma=self.sigma,
                        zero_modes=self.zero_modes, prof=spec, Lams=list(Lams),
                        cw=None if combo is None else list(combo[0]),
                        cL=None if combo is None else list(combo[1]),
                        grad=grad, mode=mode, ts=None if ts is None else np.asarray(ts),
                        cache=self.cache)
            futs.append(pool.submit(_worker_eval_ext, task))
        return [f.result() for f in futs]


# --------------------------------------------------------------------------
# Signed eigenpairs and basis evaluation at arbitrary theta
# --------------------------------------------------------------------------
def solve_sector_signed(basis, pv, cluster_tol=1e-6, method='eigh'):
    """Signed eigenpairs of H_m (real profiles): X^dag X eigenvectors rotated inside |E|
    clusters so that they diagonalise the Galerkin matrix of H.  Returns dict with
    E (signed, ordered by |E|), absE, V (orthonormal-basis coefficients), U = node values
    (nq,4,N) (quadrature weighted), gamma = <Gamma> per eigenvector."""
    X = apply_H(basis, pv)
    N = basis.N
    Xm = X.reshape(-1, N)
    if method == 'svd':
        _, sv, Vh = np.linalg.svd(Xm, full_matrices=False)
        idx = np.argsort(sv)
        absE = sv[idx]
        V = Vh.T[:, idx].copy()
    else:
        E2, V = np.linalg.eigh(Xm.T @ Xm)
        absE = np.sqrt(np.maximum(E2, 0.0))
    Bm = basis.B.reshape(-1, N)
    G = Bm.T @ Xm
    G = 0.5 * (G + G.T)
    E = np.empty(N)
    i = 0
    while i < N:
        j = i + 1
        while j < N and absE[j] - absE[j - 1] < cluster_tol * (1 + absE[j]):
            j += 1
        Hs = V[:, i:j].T @ G @ V[:, i:j]
        ev, R = np.linalg.eigh(0.5 * (Hs + Hs.T))
        o = np.argsort(np.abs(ev))
        ev, R = ev[o], R[:, o]
        V[:, i:j] = V[:, i:j] @ R
        E[i:j] = np.sign(ev) * absE[i:j]
        i = j
    U = (Bm @ V).reshape(basis.nq, 4, N)
    gam = np.einsum('ian,ab,ibn->n', U, GAMMA, U)
    # unpaired (pure-Gamma) Galerkin states have <H> = 0 exactly; this happens for the protected
    # zero modes and for unresolved top-of-spectrum states (|E| >> Lambda).  Give the latter the
    # sign of Gamma so that no spurious exact zeros appear; the zero modes are handled by callers.
    bad = (E == 0) & (absE > 1e-3)
    E[bad] = np.where(gam[bad] >= 0, 1.0, -1.0) * absE[bad]
    return {'E': E, 'absE': absE, 'V': V, 'U': U, 'gamma': gam}


def basis_raw_parts(basis):
    """Residue eigen-data needed to rebuild Q(theta) for a SectorBasis."""
    m, sigma, south = basis.m, basis.sigma, basis.south
    RN = north_residue(m, sigma)
    RS = -J4 @ south.C_residue(m, sigma)
    lamN, VN = np.linalg.eigh(RN)
    lamS, VS = np.linalg.eigh(RS)
    a0, b0 = basis.a0, basis.b0
    return VN, _factor_exponents(lamN, a0), VS, _factor_exponents(lamS, b0)


def basis_eval_unweighted(basis, x, parts=None):
    """Orthonormal-basis functions WITHOUT the scalar weight s^a0 c^b0 at nodes x=cos th:
    returns R (n,4,N) with psi(theta) = 2^{(a0+b0)/2} s^a0 c^b0 R(theta).
    Requires basis.L (Cholesky factor of the raw Gram matrix F^T F)."""
    if parts is None:
        parts = basis_raw_parts(basis)
    VN, eN, VS, eS = parts
    nb = basis.nb
    alpha, beta = basis.a0 - 0.5, basis.b0 - 0.5
    sh = np.sqrt(0.5 * (1 - x))
    ch = np.sqrt(0.5 * (1 + x))
    dN = sh[:, None] ** eN[None, :]
    dS = ch[:, None] ** eS[None, :]
    QN = np.einsum('ab,ib,cb->iac', VN, dN, VN)
    QS = np.einsum('ab,ib,cb->iac', VS, dS, VS)
    Q = QN @ QS
    P, _ = jacobi_orthonormal(nb, alpha, beta, x, deriv=False)
    F = Q[:, :, :, None] * P.T[:, None, None, :]
    F = F.reshape(x.size, 4, 4 * nb)
    # raw functions phi~ with Gram F^T F = L L^T ; orthonormal = phi~ L^{-T}
    R = sla.solve_triangular(basis.L, F.reshape(-1, 4 * nb).T, lower=True).T.reshape(x.size, 4, 4 * nb)
    return R


def basis_eval(basis, theta, parts=None):
    th = np.atleast_1d(np.asarray(theta, float))
    x = np.cos(th)
    R = basis_eval_unweighted(basis, x, parts)
    pref = 2 ** (0.5 * (basis.a0 + basis.b0)) * np.sin(0.5 * th) ** basis.a0 * np.cos(0.5 * th) ** basis.b0
    return pref[:, None, None] * R


# --------------------------------------------------------------------------
# Zero-mode ODE for general m (Gamma = +1 subspace)
# --------------------------------------------------------------------------
def zero_mode_ode(m, prof, sigma=SIGMA_STAR, th0=1e-6, th1=None, rtol=1e-11, n_out=400):
    """Gamma=+1 zero modes u = u1 e(+,+) + u2 e(-,-) of H_m solve
        u1' = -(m - alpha)/sin u1 + H u2 ,   u2' = (m + alpha)/sin u2 + H u1 ,
    alpha = A - 1/2 (alpha/sin = Aterm).  Start on the admissible puncture branch
    u ~ theta^{M_m} (eigenvector of [[-m, s],[s, m]] with eigenvalue +M_m), integrate in
    log form to theta = pi - z_min, and return the solution and its L2 norm on (0, pi)."""
    from scipy.integrate import solve_ivp
    M = math.hypot(m, sigma)
    Rn = np.array([[-m, sigma], [sigma, m]], float)
    lam, V = np.linalg.eigh(Rn)
    v = V[:, np.argmax(lam)]
    v = v * np.sign(v[np.argmax(np.abs(v))])

    def rhs(t, y):
        pv = prof.values(np.array([t]))
        at, H = pv['Aterm'][0], pv['H'][0]
        s = math.sin(t)
        return [-(m / s) * y[0] + at * y[0] + H * y[1], (m / s) * y[1] + at * y[1] + H * y[0]]

    th1 = math.pi - 1e-5 if th1 is None else th1
    y0 = v * th0 ** M
    ts = np.linspace(th0, th1, n_out)
    sol = solve_ivp(rhs, (th0, th1), y0, t_eval=ts, rtol=rtol, atol=1e-30, method='DOP853')
    return sol, M


# --------------------------------------------------------------------------
# Non-axisymmetric second variation  delta S = eta(theta) e^{i(1+k) phi}
# --------------------------------------------------------------------------
_TP = np.array([[0., 1.], [0., 0.]])                 # tau_+ : Nambu (tau3=-1) -> (tau3=+1)
S3TP = np.kron(np.diag([1., -1.]), _TP)             # sigma3 tau_+


def wprime(E, Lam):
    """dw/dE = -(1/4) sgn(E) erfc(|E|/Lam); sgn(0) = 0 (protected zero modes stay at E=0)."""
    E = np.asarray(E, float)
    return -0.25 * np.sign(E) * sp.erfc(np.abs(E) / Lam)


def divided_diff(E, Ep, Lam, zero_mask=None, zero_mask_p=None, tol=1e-9):
    """D[n', n] = (w'(E_n) - w'(E'_n'))/(E_n - E'_n'), with the w'' limit at coincidence and
    D = 0 between two protected zero modes (their coupling vanishes by chirality)."""
    Ec = E[None, :]
    Epc = Ep[:, None]
    num = wprime(Ec, Lam) - wprime(Epc, Lam)
    den = Ec - Epc
    close = np.abs(den) < tol * (1 + np.abs(Ec))
    D = np.where(close, 0.0, num / np.where(close, 1.0, den))
    if np.any(close):
        Em = 0.5 * (Ec + Epc) * np.ones_like(D)
        D = np.where(close, np.exp(-(Em / Lam) ** 2) / (2 * math.sqrt(math.pi) * Lam), D)
    if zero_mask is not None and zero_mask_p is not None:
        D[np.ix_(zero_mask_p, zero_mask)] = 0.0
    return D


class EtaFamily:
    """eta_j(theta) = sin^{pN}(th/2) cos^{pS}(th/2) P_j(x), j < J (Legendre P_j, x = cos th).
    For delta S = eta e^{i(1+k) phi} smoothness at the a_S=-1 south pole needs pS = |3+k| + 2q
    (q >= 0 integer); pN > 0 keeps the puncture core untouched."""

    def __init__(self, pN, pS, J, label=''):
        self.pN, self.pS, self.J, self.label = float(pN), float(pS), int(J), label

    def g(self, x):
        return np.array([sp.eval_legendre(j, x) for j in range(self.J)]).reshape(self.J, -1)

    def __call__(self, theta):
        th = np.atleast_1d(np.asarray(theta, float))
        return (np.sin(0.5 * th) ** self.pN * np.cos(0.5 * th) ** self.pS)[None, :] * self.g(np.cos(th))

    def metric(self):
        """G_ij = 2 pi int sin th eta_i eta_j d th (L2 norm of delta S on S^2)."""
        n = self.J + 10
        x, w = sp.roots_jacobi(n, self.pN, self.pS)
        gg = self.g(x)
        return 2 * math.pi * 2 ** (-(self.pN + self.pS)) * (gg * w[None, :]) @ gg.T

    def spec(self):
        return (self.pN, self.pS, self.J, self.label)


def _sector_data(m, nb, nq, south, sigma, prof, zero_count):
    bas = SectorBasis(m, nb, nq, south, sigma)
    r = solve_sector_signed(bas, prof.values(bas.theta))
    E = r['E'].copy()
    zmask = np.zeros(bas.N, bool)
    if zero_count:
        order = np.argsort(r['absE'])
        zmask[order[:zero_count]] = True
        zraw = np.abs(E[zmask]).copy()
        E[zmask] = 0.0
    else:
        zraw = np.array([])
    parts = basis_raw_parts(bas)

    class _Lite:
        pass
    lite = _Lite()
    for attr in ('m', 'nb', 'nq', 'a0', 'b0', 'L', 'N', 'sigma', 'south'):
        setattr(lite, attr, getattr(bas, attr))
    return dict(basis=lite, parts=parts, E=E, V=r['V'], zmask=zmask, zraw=zraw,
                gamma_zero=r['gamma'][zmask].copy())


def pair_matrix_elements(dA, dB, fam, op, nq_extra=24):
    """M[j, n', n] = int d theta psi^B_{n'}^T op eta_j psi^A_n  (sector A -> sector B)."""
    bA, bB = dA['basis'], dB['basis']
    Aexp = bA.a0 + bB.a0 + fam.pN
    Bexp = bA.b0 + bB.b0 + fam.pS
    n = max(bA.nq, bB.nq) + nq_extra
    x, w = gauss_jacobi(n, 0.5 * (Aexp - 1), 0.5 * (Bexp - 1))
    RA = basis_eval_unweighted(bA, x, dA['parts'])
    RB = basis_eval_unweighted(bB, x, dB['parts'])
    NA0, NB0 = RA.shape[2], RB.shape[2]
    UA = (RA.reshape(n * 4, NA0) @ dA['V']).reshape(n, 4, -1)
    UB = (RB.reshape(n * 4, NB0) @ dB['V']).reshape(n, 4, -1)
    W = np.einsum('ab,ibn->ian', op, UA, optimize=True)     # op psi_A
    gg = fam.g(x) * (w * 2 ** (-0.5 * (fam.pN + fam.pS)))[None, :]
    NA, NB = UA.shape[2], UB.shape[2]
    UBf = UB.reshape(n * 4, NB)
    M = np.empty((fam.J, NB, NA))
    for j in range(fam.J):
        M[j] = UBf.T @ (W * gg[j][:, None, None]).reshape(n * 4, NA)
    return M


def hessian_worker(task):
    """Accumulate K^{(Lam)}_{ij} = sum_pairs sum_{n,n'} M_i M_j D_Lam for the pairs in task."""
    import os
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    prof = _ext_profile_from_spec(task['prof'])
    south = SouthBC(*task['south'])
    sigma = task['sigma']
    fams = {key: EtaFamily(*fs) for key, fs in task['fams'].items()}
    nbmap = task['nbmap']
    zm = task['zero_modes']
    Lams = task['Lams']
    cache = {}

    def get(m):
        if m not in cache:
            nb, nq = nbmap[abs(m)]
            cache[m] = _sector_data(m, nb, nq, south, sigma, prof, zm.get(abs(m), 0))
            if len(cache) > 12:
                for kk in sorted(cache, key=lambda q: abs(q - m))[12:]:
                    del cache[kk]
        return cache[m]

    out = {}
    diag = {}
    for (m, k, fkey) in task['pairs']:
        fam = fams[fkey]
        dA = get(m)
        if k == 0:
            op = S3T1
            dB = dA
        else:
            op = S3TP
            dB = get(m + k)
        M = pair_matrix_elements(dA, dB, fam, op)
        key = (k, fkey)
        if key not in out:
            out[key] = np.zeros((len(Lams), fam.J, fam.J))
        for il, L in enumerate(Lams):
            D = divided_diff(dA['E'], dB['E'], L, dA['zmask'], dB['zmask'])
            if k == 0:
                D = 0.5 * D * (1.0 if m == 0 else 2.0)     # (1/2) sum_ab ; deg 2 for m != 0
            MD = M * D[None, :, :]
            out[key][il] += MD.reshape(fam.J, -1) @ M.reshape(fam.J, -1).T
        if dA['zmask'].any():
            diag[m] = dict(zraw=dA['zraw'].tolist(), gamma=dA['gamma_zero'].tolist())
    return {'K': out, 'diag': diag}


class NonAxiHessian:
    """Second variation of the regulated leading-order endpoint energy per flavor,
        delta^2 Delta_Lam = sum_m sum_{n in m, n' in m+k} |<n'|sigma3 tau_+ eta|n>|^2 D_Lam(E_n, E_n')
                            + Lam/(4 pi^{3/2}) * 2 pi int sin th |eta|^2 ,
    for delta S = eta(theta) e^{i(1+k) phi} at fixed gauge field (k != 0), and the
    axisymmetric k = 0, delta H = eta check (then the quadratic form is (1/2) eta.Hess.eta).
    Sectors m in [-m_max, m_max]; nb(|m|) from the draft settings."""

    def __init__(self, prof, Lam_max=24, nb_max=128, south=None, sigma=SIGMA_STAR,
                 zero_modes=None, n_workers=14, m_max=None):
        self.prof = prof
        self.south = south if south is not None else SouthBC.smooth(-1)
        self.sigma = sigma
        self.zero_modes = {0: 1, 1: 1} if zero_modes is None else zero_modes
        st = base.sector_settings(Lam_max, nb_max, m_max)
        self.nbmap = {m: (nb, nq) for (m, nb, nq) in st}
        self.m_max = max(self.nbmap)
        self.n_workers = n_workers
        self.Lam_max = Lam_max

    def compute(self, ks, fams, Lams, verbose=False):
        """fams: dict key -> EtaFamily, ks: list of (k, fam_key). Returns dict
        (k, fam_key) -> {Lam: spectral K (J,J)} plus diagnostics."""
        from concurrent.futures import ProcessPoolExecutor
        import os
        for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[v] = '1'
        pairs = []
        for (k, fk) in ks:
            for m in range(-self.m_max, self.m_max + 1):
                if abs(m + k) <= self.m_max:
                    if k == 0 and m < 0:
                        continue
                    pairs.append((m, k, fk))
        # chunk by contiguous m (cache locality), balance by cost ~ nb^3
        pairs.sort(key=lambda p: (p[0], p[1]))
        cost = np.array([self.nbmap[abs(p[0])][0] ** 2 * max(self.nbmap[abs(p[0] + p[1])][0], 1) for p in pairs], float)
        cum = np.cumsum(cost) / cost.sum()
        nch = self.n_workers * 3
        idx = np.minimum((cum * nch).astype(int), nch - 1)
        chunks = [[p for p, i in zip(pairs, idx) if i == c] for c in range(nch)]
        chunks = [c for c in chunks if c]
        spec = profile_spec_ext(self.prof)
        tasks = [dict(prof=spec, south=(self.south.kind, self.south.a_S), sigma=self.sigma,
                      fams={key: f.spec() for key, f in fams.items()}, nbmap=self.nbmap,
                      zero_modes=self.zero_modes, Lams=list(Lams), pairs=c) for c in chunks]
        res = {}
        diag = {}
        with ProcessPoolExecutor(max_workers=self.n_workers) as ex:
            for o in ex.map(hessian_worker, tasks):
                for key, arr in o['K'].items():
                    res[key] = res.get(key, 0) + arr
                diag.update(o['diag'])
        out = {}
        for key, arr in res.items():
            out[key] = {L: arr[i] for i, L in enumerate(Lams)}
        return out, diag

    @staticmethod
    def total(Kspec, fam, Lams_w=None, k=1):
        """Add the counterterm. Lams_w: (weights, Lams) for the improved combination or a
        single Lam. Returns the quadratic form Q (delta^2 Delta = eta.Q.eta) for k != 0,
        or the Hessian matrix (2 x form) for k = 0."""
        G = fam.metric()
        ws, Ls = Lams_w
        Q = sum(w * (Kspec[L] + L / (4 * math.pi ** 1.5) * G) for w, L in zip(ws, Ls))
        return 2 * Q if k == 0 else Q


def zero_mode_ode_s(m, prof, sigma=SIGMA_STAR, s0=-16.0, s1=16.0, nstep=32000):
    """Same Gamma=+1 zero-mode system in s = log tan(theta/2) (d theta = sin theta ds), where
    the coefficients are bounded:  du/ds = [[-m + alpha, H sin],[H sin, m + alpha]] u,
    alpha = A - 1/2.  Start on the admissible puncture branch u ~ e^{M_m s} and integrate
    with RK4 (log-scaled).  Returns dict(theta, u (2,n), logscale, M, exps_south = local
    exponents of u1, u2 in z = pi - theta over the last unit of s, norm_tail_fraction)."""
    M = math.hypot(m, sigma)
    Rn = np.array([[-m, sigma], [sigma, m]], float)
    lam, V = np.linalg.eigh(Rn)
    v = V[:, np.argmax(lam)]
    v = v * np.sign(v[np.argmax(np.abs(v))])
    h = (s1 - s0) / nstep
    sg = s0 + h * np.arange(2 * nstep + 1) / 2.0
    thg = 2 * np.arctan(np.exp(sg))
    pv = prof.values(thg)
    al = pv['Aterm'] * np.sin(thg)
    hs = pv['H'] * np.sin(thg)
    u = v.copy()
    logscale = M * s0
    us = np.empty((nstep + 1, 2))
    ls = np.empty(nstep + 1)
    us[0], ls[0] = u, logscale
    for n in range(nstep):
        i = 2 * n
        A0 = np.array([[-m + al[i], hs[i]], [hs[i], m + al[i]]])
        A1 = np.array([[-m + al[i + 1], hs[i + 1]], [hs[i + 1], m + al[i + 1]]])
        A2 = np.array([[-m + al[i + 2], hs[i + 2]], [hs[i + 2], m + al[i + 2]]])
        k1 = A0 @ u
        k2 = A1 @ (u + 0.5 * h * k1)
        k3 = A1 @ (u + 0.5 * h * k2)
        k4 = A2 @ (u + h * k3)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        nr = np.max(np.abs(u))
        u = u / nr
        logscale += math.log(nr)
        us[n + 1], ls[n + 1] = u, logscale
    s_pts = sg[::2]
    th = thg[::2]
    lw = 2 * ls + np.log(np.sin(th))
    ref = np.max(lw)
    dens = np.exp(lw - ref) * np.sum(us ** 2, 1)
    norm_rel = np.trapezoid(dens, s_pts)
    tail = s_pts > s1 - 1.0
    zt = math.pi - th[tail]
    ex = []
    for c in range(2):
        ly = ls[tail] + np.log(np.abs(us[tail, c]) + 1e-300)
        ex.append(np.polyfit(np.log(zt), ly, 1)[0])
    frac_tail = np.trapezoid(dens[tail], s_pts[tail]) / norm_rel
    return dict(theta=th, u=us.T, logscale=ls, M=M, exps_south=ex, norm_tail_fraction=frac_tail)
