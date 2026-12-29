# Copy of ../../../hyqed_mirror_endpoint_20261009/code/common/hyqed_endpoint_solver.py with one change: a thin QR
# replaces the Cholesky factor of the Gram matrix. Used for the runs r3q to r7 and for c20_levels.py.
r"""
hyqed_endpoint_solver
=====================

Large-N_f solver for the endpoint of the pi-flux line in Higgs-Yukawa QED
(HYQED), rebuilt from the written description in the draft
"pi-Flux Line Defects in Three-Dimensional Gauge Theories" (HYQED section and
appendix "Numerical prescriptions and checks").

Conventions (as in the draft)
-----------------------------
* N_f = 2N two-component fermions, Nambu-doubled 4-component operator.
  Component index c = 2*s + t with s the spin index (Pauli sigma) and t the
  Nambu index (Pauli tau).
* Radial-quantization frame: punctured sphere theta in (0, pi), line puncture at
  theta = 0 (north), conjugate boundary at theta = pi (south).
* Reduced ansatz a = A(theta) dphi (+ optional B(theta) dtheta), S_cyl =
  H(theta) e^{i phi} e^{i chi(theta)}.
* Doubled Hamiltonian in sector m (eq. hyqed-ham), generalised:

      H_m = J (d_theta - i B tau3) + (sigma1/sin th) [m - (A - 1/2) tau3]
            + sigma3 (tau1 cos chi - tau2 sin chi) H ,     J = -i sigma2 x 1.

  For real profiles (B = chi = 0) H_m is a real symmetric operator.
* Inner product int_0^pi dtheta u^dag u.

Boundary data
-------------
North (puncture) : paired core with holonomy 1/2, H ~ sigma/theta. Residue
                   matrix R_N = J (m sigma1 + sigma sigma3 tau1); admissible
                   (standard) subspace = positive eigenspace, exponent M_m.
South            : ``SouthBC.smooth(a_S)`` - smooth pole in a regular gauge with
                   A(pi) = a_S (integer; a_S = 0 for the q_M = -1/2 endpoint,
                   a_S = -1 for |q_M| = 3/2). The scalar winding at the south
                   pole in a regular gauge is w_S = 1 - 2 a_S, so H = O(z^|w_S|).
                   R_S = sigma3 (m - (a_S - 1/2) tau3); exponents |m -+ (a_S-1/2)|.
                   ``SouthBC.puncture()`` - a second paired puncture (straight
                   line), R_S = -R_N, exponent M_m.
In general R = -J C_{-1}^{pole} at the south and R = J C_{-1} at the north,
where C_{-1} is the coefficient of the 1/(distance) singularity.

Discretisation (draft appendix)
-------------------------------
Scalar weight sin^{a0}(th/2) cos^{b0}(th/2) with a0, b0 the smallest admissible
exponents at north / south (a0 = M_m; for the smooth south b0 = max(|m|-1/2,1/2)
when a_S = 0), times the ordered product of matrix factors Q_N(th) Q_S(th):
each eigenvector of a residue matrix with eigenvalue lam gets the extra power
x^{lam - a0} if lam > 0 (admissible leading falloff) and x^{|lam| + 1 - a0} if
lam < 0 (excluded component starting one power above its J-partner), with x =
sin(th/2) at the north and cos(th/2) at the south.  Polynomials: orthonormal
Jacobi P_k^{(a0-1/2, b0-1/2)}(cos th), n_b per component, Gauss-Jacobi
quadrature with n_q = max(3 n_b, 120) nodes in x = cos th (the scalar weight is
absorbed exactly by the Gauss-Jacobi weight).  With F the quadrature-weighted
basis matrix and X = H F, F^T F is Cholesky-orthonormalised and X^dag X is
diagonalised (Galerkin approximation to <Hu, Hv>).  Signed eigenpairs are
recovered by diagonalising the Galerkin matrix of H inside clusters of the
X^dag X eigenvectors and rotating the eigenvectors accordingly (solve_sector
with signed=True returns the rotated V, U, HU).

Energy (draft sections "endpoint energy")
-----------------------------------------
w_Lambda(E) = Lambda/(4 sqrt pi) e^{-E^2/Lambda^2} - |E|/4 erfc(|E|/Lambda)
Delta_Lambda / N_f = sum_{m,alpha} w(E_{m alpha}) - 1/2 K_line^w - 1/2 K_vac^w
                     + Lambda deltaI / (4 pi^{3/2}),
K_line^w = 4 sum_{m,k} w(k+1/2+M_m), K_vac^w = 8 sum_l l w(l),
deltaI = folded [2 pi int sin H^2 - pi int sigma^2/sin].  Negative m enter with
degeneracy two (spec H_{-m} = -spec H_m).  Protected zero modes are set to
E = 0 exactly and kept in the trace.  Cutoff improvement: weights
w0 = 1/(2^p - 1), w1 = -1 - 3 w0, w2 = 2 + 2 w0 at Lambda (1/4, 1/2, 1).

Public API
----------
Line:
  line_gap_I(s), line_gap_Iprime(s), solve_line_gap()  -> (sigma*, V'')
  line_spectrum(m, kmax, s)                           exact +-(k+1/2+M_m)
  line_local_gap_residual(Lam, theta, s)              appendix regulated gap test
  solve_cylinder_gap(Lam, theta)                      improved cylinder root
Basis / spectra:
  SouthBC.smooth(a_S), SouthBC.puncture()
  SectorBasis(m, nb, nq=None, south=SouthBC.smooth(0), sigma=SIGMA_STAR)
  solve_sector(basis, prof_vals, vectors=False, signed=False, svd=False)
  Profile objects expose .values(theta) -> dict(Aterm=(A-1/2)/sin, H=..., B=?, chi=?)
  LineProfile(sigma), DraftAnsatz(P, coeffs, sigma, pc), GeneralLinearProfile(...)
  zero_mode_profile(theta, prof)  analytic protected zero mode (m = 0)
Energy:
  w_lambda(E, Lam), dw_dE2(E, Lam)
  ref_line_weighted(Lam, s), ref_vac_weighted(Lam), K_line(t, s), K_vac(t)
  improvement_weights(p)
  sector_settings(Lam, nb_max)  -> list of (m, nb, nq)   (draft settings)
  EndpointEnergy(Lam_max, nb_max, south, sigma, zero_modes={0: 1})
      .evaluate(prof, Lams, grad=False, combo=(weights, Lams))  raw energies (+combination, gradient)
      .improved(prof, Lam, grad=False, extra_Lams=())           draft improved energy at Lam
      .heat_trace(prof, ts)        delta K(t) and residual delta K + deltaI/pi
      .spectrum(prof, ms)          signed spectra per sector (solve_sector output)
  ParallelEndpointEnergy(..., n_workers=12)   same API, sectors split over persistent
      processes (DraftAnsatz / LineProfile only; use as a context manager or .close()).
  optimize_profile(ansatz, evaluator, Lam, improved=True)   BFGS, analytic gradient.
      The BFGS endpoint stalls at |grad| ~ 5e-7 (energy noise ~1e-13); a Newton step
      with a finite-difference Hessian of the analytic gradient converges to |g| ~ 1e-13.

Notes for later phases
----------------------
* zero_modes is keyed by the non-negative sector label used in the m-sum; a protected
  mode in sector m >= 1 is automatically accompanied by its m -> -m partner
  (degeneracy two). E.g. for the a_S = -1 (|q_M| = 3/2) endpoint the Galerkin solver
  finds near-zero modes in m = 0 and m = +-1, i.e. zero_modes={0: 1, 1: 1}.
* Each sector's spectrum (real profiles) is symmetric under E -> -E in addition to
  spec H_{-m} = -spec H_m; X^dag X eigenvalues are therefore pairwise degenerate and the
  signed recovery diagonalises H inside |E| clusters and rotates V (and U, HU) by the
  cluster eigenvectors, so signed=True eigenvectors are sign-resolved H eigenvectors.
  vectors=True without signed returns unrotated X^dag X eigenvectors (valid only for
  cluster-summed functions of E^2, e.g. the leading-order gradient).
* Gradient: d(E^2) = 2 Re <H u, dH u> on the Galerkin eigenvectors (exact for the
  discrete problem); protected zero modes are excluded (their E is pinned to 0).
* GeneralLinearProfile accepts arbitrary seed and variation callables (e.g. a q_M = 3/2
  ansatz with A(pi) = -1, H = O(z^3)); its deltaI uses adaptive quadrature.
"""
import math
import numpy as np
from scipy import special as sp
from scipy import linalg as sla
from scipy import optimize as so

SIGMA_STAR = 0.31358557769656330328   # root of eq. (hyqed-gap), recomputed here
P_C = 0.9090891                       # draft eq. (power), spin-0 amplitude dim - 1
SQPI = math.sqrt(math.pi)

# --------------------------------------------------------------------------
# Pauli algebra (component c = 2*s + t ; s spin, t Nambu)
# --------------------------------------------------------------------------
_s0 = np.eye(2)
_s1 = np.array([[0., 1.], [1., 0.]])
_s2 = np.array([[0., -1j], [1j, 0.]])
_s3 = np.diag([1., -1.])
SIG1 = np.kron(_s1, _s0)
SIG3 = np.kron(_s3, _s0)
TAU3 = np.kron(_s0, _s3)
S1T1 = np.kron(_s1, _s1)
S1T3 = np.kron(_s1, _s3)
S3T1 = np.kron(_s3, _s1)
S3T3 = np.kron(_s3, _s3)
S3T2 = np.kron(_s3, _s2)              # complex
J4 = np.real(np.kron(-1j * _s2, _s0))  # = -i sigma2 x 1, real antisymmetric
JT3 = J4 @ TAU3


# --------------------------------------------------------------------------
# Line gap equation
# --------------------------------------------------------------------------
def line_gap_I(s, dps=30):
    """I(s) of eq. (hyqed-gap), mpmath."""
    import mpmath as mp
    with mp.workdps(dps):
        s = mp.mpf(s)
        f = lambda l: l / mp.sqrt(l**2 + s**2) * (mp.coth(mp.pi * l) * mp.coth(mp.pi * mp.sqrt(l**2 + s**2)) - 1)
        return -s + mp.quad(f, [0, 0.5, 1, 2, 4, 8, 16, 40, mp.inf])


def line_gap_Iprime(s, dps=30):
    """dI/ds, differentiated under the integral."""
    import mpmath as mp
    with mp.workdps(dps):
        s = mp.mpf(s)

        def f(l):
            E = mp.sqrt(l**2 + s**2)
            return (l * (-s / E**3) * (mp.coth(mp.pi * l) * mp.coth(mp.pi * E) - 1)
                    - (l / E) * mp.coth(mp.pi * l) * mp.pi * mp.csch(mp.pi * E)**2 * (s / E))
        return -1 + mp.quad(f, [0, 0.5, 1, 2, 4, 8, 16, 40, mp.inf])


def solve_line_gap(dps=30):
    """Return (sigma*, V''(sigma*) = -sigma* I'(sigma*)) as floats."""
    import mpmath as mp
    with mp.workdps(dps):
        r = mp.findroot(lambda s: line_gap_I(s, dps), mp.mpf('0.3135855776965633'))
        vpp = -r * line_gap_Iprime(r, dps)
        return float(r), float(vpp)


def line_spectrum(m, kmax, s=SIGMA_STAR):
    """Exact signed line spectrum in sector m: +-(k+1/2+M_m), each twice (tau1 blocks)."""
    M = math.hypot(m, s)
    e = np.arange(kmax) + 0.5 + M
    return np.sort(np.concatenate([e, e, -e, -e]))


# --------------------------------------------------------------------------
# Proper-time weights and reference sums
# --------------------------------------------------------------------------
def w_lambda(E, Lam):
    """Per-eigenvalue proper-time weight, eq. (hyqed-weight)."""
    x = np.abs(np.asarray(E, float)) / Lam
    return 0.25 * Lam * np.exp(-x * x) * (1.0 / SQPI - x * sp.erfcx(x))


def dw_dE2(E, Lam):
    """d w / d(E^2) = -(1/8) erfc(|E|/Lam)/|E|."""
    a = np.abs(np.asarray(E, float))
    return -0.125 * sp.erfc(a / Lam) / a


def improvement_weights(p=P_C):
    """Weights at Lambda*(1/4, 1/2, 1) cancelling Lambda^-1 and Lambda^-p."""
    w0 = 1.0 / (2.0**p - 1.0)
    return np.array([w0, -1.0 - 3.0 * w0, 2.0 + 2.0 * w0]), np.array([0.25, 0.5, 1.0])


def ref_line_weighted(Lam, s=SIGMA_STAR, ecut=11.0):
    """K_line^w = 4 sum_{m in Z} sum_k w(k+1/2+M_m)."""
    mmax = int(math.ceil(ecut * Lam)) + 2
    tot = 0.0
    k = np.arange(mmax + 2)
    for m in range(0, mmax + 1):
        M = math.hypot(m, s)
        E = k + 0.5 + M
        E = E[E < ecut * Lam + 1]
        if E.size == 0:
            break
        v = 4.0 * np.sum(w_lambda(E, Lam))
        tot += v if m == 0 else 2.0 * v
    return tot


def ref_vac_weighted(Lam, ecut=11.0):
    """K_vac^w = 8 sum_{l>=1} l w(l)."""
    l = np.arange(1, int(math.ceil(ecut * Lam)) + 2, dtype=float)
    return 8.0 * np.sum(l * w_lambda(l, Lam))


def K_line(t, s=SIGMA_STAR, ecut2=60.0):
    lmax = int(math.ceil(math.sqrt(ecut2 / t))) + 2
    tot = 0.0
    k = np.arange(lmax + 1)
    for m in range(0, lmax + 1):
        E = k + 0.5 + math.hypot(m, s)
        v = 4.0 * np.sum(np.exp(-t * E * E))
        tot += v if m == 0 else 2 * v
    return tot


def K_vac(t, ecut2=60.0):
    l = np.arange(1, int(math.ceil(math.sqrt(ecut2 / t))) + 2, dtype=float)
    return 8.0 * np.sum(l * np.exp(-t * l * l))


# --------------------------------------------------------------------------
# Orthonormal Jacobi polynomials and Gauss-Jacobi quadrature
# --------------------------------------------------------------------------
def _jac_coefs(n, alpha, beta):
    ab = alpha + beta
    b = np.empty(n)
    a = np.zeros(n)          # a[k] couples k-1 and k (k>=1)
    b[0] = (beta - alpha) / (ab + 2.0)
    k = np.arange(1, n, dtype=float)
    b[1:] = (beta**2 - alpha**2) / ((2 * k + ab) * (2 * k + ab + 2))
    if n > 1:
        a[1] = 2.0 / (ab + 2.0) * math.sqrt((1 + alpha) * (1 + beta) / (ab + 3.0))
        k = np.arange(2, n, dtype=float)
        a[2:] = 2.0 / (2 * k + ab) * np.sqrt(k * (k + alpha) * (k + beta) * (k + ab) /
                                             ((2 * k + ab - 1) * (2 * k + ab + 1)))
    lh0 = (ab + 1) * math.log(2.0) + sp.gammaln(alpha + 1) + sp.gammaln(beta + 1) - sp.gammaln(ab + 2)
    return a, b, lh0


def jacobi_orthonormal(n, alpha, beta, x, deriv=True):
    """Orthonormal Jacobi polynomials p_k(x), k < n, w.r.t. (1-x)^alpha (1+x)^beta.
    Returns P (n, len(x)) and dP/dx."""
    x = np.atleast_1d(np.asarray(x, float))
    a, b, lh0 = _jac_coefs(n + 1, alpha, beta)
    P = np.empty((n, x.size))
    dP = np.zeros((n, x.size))
    P[0] = math.exp(-0.5 * lh0)
    if n > 1:
        P[1] = (x - b[0]) * P[0] / a[1]
        dP[1] = P[0] / a[1]
    for k in range(1, n - 1):
        P[k + 1] = ((x - b[k]) * P[k] - a[k] * P[k - 1]) / a[k + 1]
        if deriv:
            dP[k + 1] = ((x - b[k]) * dP[k] + P[k] - a[k] * dP[k - 1]) / a[k + 1]
    return P, dP


def gauss_jacobi(n, alpha, beta, newton=2):
    """Gauss-Jacobi nodes/weights for (1-x)^alpha (1+x)^beta (Golub-Welsch nodes,
    Newton polish, Christoffel weights 1/sum p_k^2 for relative accuracy)."""
    a, b, lh0 = _jac_coefs(n + 1, alpha, beta)
    x = sla.eigh_tridiagonal(b[:n], a[1:n], eigvals_only=True)
    for _ in range(newton):
        P, dP = jacobi_orthonormal(n + 1, alpha, beta, x)
        x = x - P[n] / dP[n]
    P, _ = jacobi_orthonormal(n, alpha, beta, x, deriv=False)
    w = 1.0 / np.sum(P * P, axis=0)
    return x, w


# --------------------------------------------------------------------------
# Boundary conditions
# --------------------------------------------------------------------------
class SouthBC:
    """South-pole boundary data. kind='smooth' (regular gauge, A(pi)=a_S) or
    kind='puncture' (second paired line core, as on the straight line)."""

    def __init__(self, kind='smooth', a_S=0):
        self.kind = kind
        self.a_S = a_S

    @classmethod
    def smooth(cls, a_S=0):
        return cls('smooth', a_S)

    @classmethod
    def puncture(cls):
        return cls('puncture')

    def C_residue(self, m, sigma):
        """Coefficient C_{-1} of 1/z in C_m at the south pole."""
        if self.kind == 'smooth':
            return SIG1 @ (m * np.eye(4) - (self.a_S - 0.5) * TAU3)
        return m * SIG1 + sigma * S3T1

    def winding(self):
        return 1 - 2 * self.a_S if self.kind == 'smooth' else None

    def __repr__(self):
        return f"SouthBC({self.kind!r}, a_S={self.a_S})"


def north_residue(m, sigma):
    return J4 @ (m * SIG1 + sigma * S3T1)


def _factor_exponents(lam, lead):
    return np.where(lam > 0, lam - lead, np.abs(lam) + 1.0 - lead)


# --------------------------------------------------------------------------
# Sector basis
# --------------------------------------------------------------------------
class SectorBasis:
    """Jacobi/Galerkin basis for sector m.

    Attributes after construction:
      theta, x, sin, nq, N=4*nb, B (nq,4,N) orthonormalised basis values (quadrature
      weighted), K0 (nq,4,N) = J (d/dtheta + w'/w) part of H on the basis (same
      normalisation), L Cholesky factor, a0, b0 scalar-weight exponents.
    """

    def __init__(self, m, nb, nq=None, south=None, sigma=SIGMA_STAR, keep_raw=False):
        if south is None:
            south = SouthBC.smooth(0)
        self.m, self.nb, self.sigma, self.south = m, nb, sigma, south
        nq = nq if nq is not None else max(3 * nb, 120)
        self.nq = nq
        RN = north_residue(m, sigma)
        RS = -J4 @ south.C_residue(m, sigma)
        lamN, VN = np.linalg.eigh(RN)
        lamS, VS = np.linalg.eigh(RS)
        if np.min(np.abs(lamN)) < 1e-12 or np.min(np.abs(lamS)) < 1e-12:
            raise ValueError("degenerate residue (zero exponent)")
        a0 = np.min(lamN[lamN > 0])
        b0 = np.min(lamS[lamS > 0])
        self.a0, self.b0 = a0, b0
        self.lamN, self.lamS = lamN, lamS
        eN = _factor_exponents(lamN, a0)
        eS = _factor_exponents(lamS, b0)
        alpha, beta = a0 - 0.5, b0 - 0.5
        x, w = gauss_jacobi(nq, alpha, beta)
        self.x = x
        sh = np.sqrt(0.5 * (1 - x))        # sin(theta/2)
        ch = np.sqrt(0.5 * (1 + x))        # cos(theta/2)
        theta = 2 * np.arctan2(sh, ch)
        sinth = 2 * sh * ch
        self.theta, self.sin, self.sh, self.ch = theta, sinth, sh, ch
        P, dP = jacobi_orthonormal(nb, alpha, beta, x)
        # matrix factors
        dN = sh[:, None] ** eN[None, :]                       # (nq,4)
        ddN = np.where(eN[None, :] == 0, 0.0, eN[None, :] * sh[:, None] ** (eN[None, :] - 1)) * (0.5 * ch)[:, None]
        dS = ch[:, None] ** eS[None, :]
        ddS = np.where(eS[None, :] == 0, 0.0, eS[None, :] * ch[:, None] ** (eS[None, :] - 1)) * (-0.5 * sh)[:, None]
        QN = np.einsum('ab,ib,cb->iac', VN, dN, VN)
        dQN = np.einsum('ab,ib,cb->iac', VN, ddN, VN)
        QS = np.einsum('ab,ib,cb->iac', VS, dS, VS)
        dQS = np.einsum('ab,ib,cb->iac', VS, ddS, VS)
        Q = QN @ QS
        dQ = dQN @ QS + QN @ dQS
        wlog = 0.5 * a0 * ch / sh - 0.5 * b0 * sh / ch      # w_s'/w_s
        sw = np.sqrt(w)
        # basis phi_{c,k} = Q[:, :, c] P[k] ; index (c,k) -> c*nb + k
        F = sw[:, None, None, None] * Q[:, :, :, None] * P.T[:, None, None, :]
        dphi = (dQ + wlog[:, None, None] * Q)[:, :, :, None] * P.T[:, None, None, :] \
            + Q[:, :, :, None] * (-sinth[:, None] * dP.T)[:, None, None, :]
        K0 = sw[:, None, None, None] * np.einsum('ab,ibcn->iacn', J4, dphi)
        N = 4 * nb
        F = F.reshape(nq, 4, N)
        K0 = K0.reshape(nq, 4, N)
        Fm = F.reshape(4 * nq, N)
        G = Fm.T @ Fm
        self.gram_cond = np.linalg.cond(G)
        # The one change from the October file: the Cholesky factor of the Gram matrix is taken
        # from a thin QR of the basis values (F = Q R, G = R^T R, L = R^T with positive diagonal).  Same L in exact
        # arithmetic; np.linalg.cholesky(G) fails for nb > ~300 (G not positive definite in floating point).
        Rq = np.linalg.qr(Fm, mode='r')
        sg = np.sign(np.diag(Rq)); sg[sg == 0] = 1.0
        L = (sg[:, None] * Rq).T
        self.L = L
        self.B = sla.solve_triangular(L, Fm.T, lower=True).T.reshape(nq, 4, N)
        self.K0 = sla.solve_triangular(L, K0.reshape(4 * nq, N).T, lower=True).T.reshape(nq, 4, N)
        self.N = N
        if keep_raw:
            self.F, self.Q, self.P = F, Q, P


def apply_H(basis, pv):
    """X~ = H applied to the orthonormal basis (quadrature weighted), shape (nq,4,N).
    pv: dict with 'Aterm' = (A-1/2)/sin th, 'H', optional 'B' (a_theta), 'chi'."""
    B3 = basis.B
    m = basis.m
    cplx = (pv.get('B') is not None) or (pv.get('chi') is not None)
    X = basis.K0.astype(complex) if cplx else basis.K0.copy()
    X += (m / basis.sin)[:, None, None] * (SIG1 @ B3)
    X -= pv['Aterm'][:, None, None] * (S1T3 @ B3)
    if pv.get('chi') is not None:
        chi = pv['chi']
        X += (pv['H'] * np.cos(chi))[:, None, None] * (S3T1 @ B3)
        X -= (pv['H'] * np.sin(chi))[:, None, None] * (S3T2 @ B3)
    else:
        X += pv['H'][:, None, None] * (S3T1 @ B3)
    if pv.get('B') is not None:
        X += (-1j * pv['B'])[:, None, None] * (JT3 @ B3)
    return X


def solve_sector(basis, pv, vectors=False, signed=False, svd=False, cluster_tol=1e-6):
    """Spectrum of H_m in the Galerkin space.

    Returns a dict with
      'E2' (ascending), 'absE'                     always (from X^dag X, or the SVD of X if svd)
      'V'  (N, N) orthonormal-basis coefficients    if vectors or signed
      'E' (signed), 'E_rayleigh'                    if signed
      'U', 'HU' (nq, 4, N) node values of the      if signed (quadrature weighted, so
            eigenfunctions and of H on them           <f, g> = sum f^* g over nodes/components)

    vectors=True, signed=False: V are eigenvectors of X^dag X (the Galerkin H^2). Inside a
      +-E cluster they are an arbitrary orthonormal basis of the cluster and NOT eigenvectors
      of H. Use them only for functionals of E^2 that are summed over whole clusters with
      E^2-dependent weights (the leading-order gradient d(E^2) = 2 Re <HU, dH U> is of this
      kind and is invariant under rotations inside a cluster).
    signed=True: inside each |E| cluster the projected Galerkin matrix of H is diagonalised
      with eigh and V is rotated by its eigenvectors, so that V[:, n] (and U, HU) is the
      sign-resolved eigenvector belonging to E[n] = sign(E_rayleigh[n]) * absE[n]. Within a
      cluster the eigenpairs are ordered by |E_rayleigh| (the ordering used for E before the
      vectors were rotated), so that the k-th smallest |E_rayleigh| is paired with the k-th
      smallest singular value.
      [Fix, audit item 6: previously only the cluster eigenvalues were computed (eigvalsh)
      and V was returned unrotated, i.e. V[:, n] was a +-E mixture inconsistent with E[n].]
    """
    X = apply_H(basis, pv)
    N = basis.N
    Xm = X.reshape(-1, N)
    out = {}
    if svd:
        _, sv, Vh = np.linalg.svd(Xm, full_matrices=False)
        idx = np.argsort(sv)
        sv = sv[idx]
        V = Vh.conj().T[:, idx]
        E2 = sv**2
        absE = sv
    else:
        Mx = Xm.conj().T @ Xm
        E2, V = np.linalg.eigh(Mx)
        E2 = np.maximum(E2, 0.0)
        absE = np.sqrt(E2)
    out['E2'], out['absE'] = E2, absE
    if vectors and not signed:
        out['V'] = V
    if signed:
        Bm = basis.B.reshape(-1, N)
        G = Bm.T @ Xm                       # Galerkin matrix of H
        Hs = V.conj().T @ G @ V
        Hs = 0.5 * (Hs + Hs.conj().T)
        Eray = np.empty(N)        # Galerkin-H eigenvalues inside |E| clusters
        Esgn = np.empty(N)        # sign(Eray) * |E| from X^dag X
        Vs = V.copy()             # cluster-rotated (sign-resolved) eigenvectors
        i = 0
        while i < N:
            j = i + 1
            while j < N and absE[j] - absE[j - 1] < cluster_tol * (1 + absE[j]):
                j += 1
            if j - i == 1:
                Eray[i] = np.real(Hs[i, i])
                Esgn[i] = np.sign(Eray[i]) * absE[i]
            else:
                ev, R = np.linalg.eigh(Hs[i:j, i:j])
                o = np.argsort(np.abs(ev))
                ev, R = ev[o], R[:, o]
                Vs[:, i:j] = V[:, i:j] @ R
                Eray[i:j] = ev
                Esgn[i:j] = np.sign(ev) * absE[i:j]
            i = j
        out['V'] = Vs
        out['U'] = (Bm @ Vs).reshape(basis.nq, 4, N)
        out['HU'] = (Xm @ Vs).reshape(basis.nq, 4, N)
        out['E_rayleigh'] = Eray
        out['E'] = Esgn
    return out


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------
class LineProfile:
    """Straight line: A = 1/2, H = sigma/sin th."""

    def __init__(self, sigma=SIGMA_STAR):
        self.sigma = sigma

    def values(self, theta):
        th = np.asarray(theta)
        return {'Aterm': np.zeros_like(th), 'H': self.sigma / np.sin(th)}


class DraftAnsatz:
    """Draft profile ansatz (eq. hyqed-profile), x = cos th:
        A = (1+x)/4 + (1-x^2) sum_j a_j P_j(x)
        H = (s/2) cot(th/2) + (s/4) sin th + sin th [sin(th/2)]^{pc-1} sum_j b_j P_j(x)
    coeffs = concatenate(a, b), each of length P. Optional gauge-test extras:
    gauge_lam(theta) -> (lam, lam') applied as S -> e^{2 i lam} S, a_theta -> lam',
    with connection=False to rotate the scalar phase only."""

    def __init__(self, P, coeffs=None, sigma=SIGMA_STAR, pc=P_C):
        self.P, self.sigma, self.pc = P, sigma, pc
        self.coeffs = np.zeros(2 * P) if coeffs is None else np.asarray(coeffs, float).copy()
        self.gauge = None
        self._dI_cache = None

    @property
    def a(self):
        return self.coeffs[:self.P]

    @property
    def b(self):
        return self.coeffs[self.P:]

    def with_coeffs(self, c):
        new = DraftAnsatz(self.P, c, self.sigma, self.pc)
        new.gauge = self.gauge
        new._gauge_spec = getattr(self, '_gauge_spec', None)
        new._dI_cache = self._dI_cache
        return new

    def set_gauge(self, lam_fn, connection=True):
        self.gauge = (lam_fn, connection)
        return self

    def set_gauge_linear(self, amp, connection=True):
        """Draft gauge test: lambda = amp (1 - cos th)/2; S -> e^{2 i lambda} S and,
        if connection, a_theta -> lambda'. (Picklable for parallel evaluation.)"""
        self.gauge = (gauge_lambda_linear(amp), connection)
        self._gauge_spec = (amp, connection)
        return self

    def basis_funcs(self, theta):
        """Variation basis at theta: dAterm_j = delta A_j / sin th = sin th P_j(x),
        dH_j = sin th sin(th/2)^{pc-1} P_j(x)."""
        th = np.asarray(theta, float)
        x = np.cos(th)
        Pl = np.array([sp.eval_legendre(j, x) for j in range(self.P)])
        s = np.sin(th)
        dA = s[None, :] * Pl
        dH = (s * np.sin(0.5 * th) ** (self.pc - 1))[None, :] * Pl
        return dA, dH

    def A(self, theta):
        th = np.asarray(theta, float)
        x = np.cos(th)
        Pl = np.array([sp.eval_legendre(j, x) for j in range(self.P)])
        return (1 + x) / 4 + (1 - x * x) * (self.a @ Pl)

    def Hfun(self, theta):
        th = np.asarray(theta, float)
        x = np.cos(th)
        Pl = np.array([sp.eval_legendre(j, x) for j in range(self.P)])
        s = self.sigma
        return (0.5 * s / np.tan(0.5 * th) + 0.25 * s * np.sin(th)
                + np.sin(th) * np.sin(0.5 * th) ** (self.pc - 1) * (self.b @ Pl))

    def values(self, theta):
        th = np.asarray(theta, float)
        dA, dH = self.basis_funcs(th)
        Aterm = -0.25 * np.tan(0.5 * th) + self.a @ dA
        s = self.sigma
        H = 0.5 * s / np.tan(0.5 * th) + 0.25 * s * np.sin(th) + self.b @ dH
        out = {'Aterm': Aterm, 'H': H}
        if self.gauge is not None:
            lam_fn, conn = self.gauge
            lam, dlam = lam_fn(th)
            out['chi'] = 2 * lam
            if conn:
                out['B'] = dlam
        return out

    # ---- folded core integral deltaI = s^2 pi/6 + 2 b.L + b.Q.b (exact Gauss-Jacobi)
    def _dI_forms(self):
        if self._dI_cache is not None:
            return self._dI_cache
        P, s, p = self.P, self.sigma, self.pc
        n = P + 20
        x1, w1 = sp.roots_jacobi(n, 0.5 * (p - 1), 0.0)
        Pl1 = np.array([sp.eval_legendre(j, x1) for j in range(P)])
        g1 = 0.5 * s * (1 + x1) + 0.25 * s * (1 - x1 * x1)
        L = 2 * math.pi * 2 ** (0.5 * (1 - p)) * (Pl1 * (g1 * w1)[None, :]).sum(1)
        x2, w2 = sp.roots_jacobi(n, p, 0.0)
        Pl2 = np.array([sp.eval_legendre(j, x2) for j in range(P)])
        Q = 2 * math.pi * 2 ** (1 - p) * (Pl2 * ((1 + x2) * w2)[None, :]) @ Pl2.T
        c0 = math.pi * s * s / 6.0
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


class GeneralLinearProfile:
    """Generic linear profile family for later phases:
        (A-1/2)/sin th = Aterm0(th) + sum_j a_j alpha_j(th)
        H = H0(th) + sum_j b_j eta_j(th)
    Aterm0, H0: callables; alphas, etas: lists of callables. deltaI is computed by
    adaptive quadrature of the folded integrand (sigma^2/sin subtraction)."""

    def __init__(self, Aterm0, H0, alphas, etas, coeffs=None, sigma=SIGMA_STAR):
        self.Aterm0, self.H0, self.alphas, self.etas = Aterm0, H0, alphas, etas
        self.na, self.nh = len(alphas), len(etas)
        self.sigma = sigma
        self.coeffs = np.zeros(self.na + self.nh) if coeffs is None else np.asarray(coeffs, float)
        self.gauge = None

    def with_coeffs(self, c):
        return GeneralLinearProfile(self.Aterm0, self.H0, self.alphas, self.etas, c, self.sigma)

    def basis_funcs(self, theta):
        th = np.asarray(theta, float)
        dA = np.array([f(th) for f in self.alphas]) if self.na else np.zeros((0, th.size))
        dH = np.array([f(th) for f in self.etas]) if self.nh else np.zeros((0, th.size))
        return dA, dH

    def values(self, theta):
        th = np.asarray(theta, float)
        dA, dH = self.basis_funcs(th)
        a, b = self.coeffs[:self.na], self.coeffs[self.na:]
        return {'Aterm': self.Aterm0(th) + a @ dA, 'H': self.H0(th) + b @ dH}

    def Hfun(self, theta):
        return self.values(theta)['H']

    def deltaI(self, grad=False):
        from scipy.integrate import quad
        s = self.sigma
        H = self.Hfun
        f = lambda t: 2 * math.pi * (math.sin(t) * (H(np.array([t]))[0] ** 2 + H(np.array([math.pi - t]))[0] ** 2)
                                     - s * s / math.sin(t))
        val = quad(f, 0, math.pi / 2, limit=400, epsabs=1e-14, epsrel=1e-13)[0]
        if not grad:
            return val
        g = np.zeros_like(self.coeffs)
        for j, eta in enumerate(self.etas):
            fj = lambda t: 4 * math.pi * math.sin(t) * H(np.array([t]))[0] * eta(np.array([t]))[0]
            g[self.na + j] = quad(fj, 0, math.pi, limit=400, epsabs=1e-14, epsrel=1e-13)[0]
        return val, g


def zero_mode_profile(theta, prof):
    """Analytic protected zero mode (m = 0): returns (u0 scalar amplitude normalised
    on (0,pi), spinor v) with sigma1 tau1 v = sigma3 tau3 v = v."""
    from scipy.integrate import cumulative_trapezoid
    th = np.asarray(theta, float)
    pv = prof.values(th)
    g = pv['H'] + pv['Aterm']
    # integrate g from pi/2 for stability
    order = np.argsort(th)
    lg = cumulative_trapezoid(g[order], th[order], initial=0.0)
    lg -= np.interp(math.pi / 2, th[order], lg)
    u = np.empty_like(th)
    u[order] = np.exp(lg)
    w, V = np.linalg.eigh(S1T1 + S3T3)
    v = V[:, np.argmax(w)]
    return u, v


# --------------------------------------------------------------------------
# Energy evaluator
# --------------------------------------------------------------------------
def sector_settings(Lam, nb_max, m_max=None):
    """Draft settings: m_max = ceil(6.5 Lam), nb(m) = min(nb_max, max(16, ceil(6 Lam - m + 8))),
    nq = max(3 nb, 120)."""
    if m_max is None:
        m_max = int(math.ceil(6.5 * Lam))
    out = []
    for m in range(0, m_max + 1):
        nb = int(min(nb_max, max(16, math.ceil(6 * Lam - m + 8))))
        out.append((m, nb, max(3 * nb, 120)))
    return out


class EndpointEnergy:
    """Regulated, reference-subtracted, core-matched endpoint energy per flavor.

    Parameters
    ----------
    Lam_max, nb_max : spectral settings (draft: sector_settings(Lam_max, nb_max)).
    south : SouthBC (default smooth, a_S = 0).
    zero_modes : dict m -> number of protected zero modes set to E = 0 (default {0: 1}).
    cache : keep SectorBasis objects (profile independent) in memory.
    """

    def __init__(self, Lam_max=24, nb_max=128, south=None, sigma=SIGMA_STAR,
                 zero_modes=None, cache=True, settings=None, verbose=False):
        self.Lam_max, self.nb_max = Lam_max, nb_max
        self.south = south if south is not None else SouthBC.smooth(0)
        self.sigma = sigma
        self.zero_modes = {0: 1} if zero_modes is None else zero_modes
        self.settings = settings if settings is not None else sector_settings(Lam_max, nb_max)
        self.cache = cache
        self._bases = {}
        self._refs = {}
        self.verbose = verbose
        self.last_zero_mode_raw = {}

    def basis(self, m, nb, nq):
        key = (m, nb, nq)
        if key in self._bases:
            return self._bases[key]
        b = SectorBasis(m, nb, nq, self.south, self.sigma)
        if self.cache:
            self._bases[key] = b
        return b

    def refs(self, Lam):
        if Lam not in self._refs:
            self._refs[Lam] = (ref_line_weighted(Lam, self.sigma), ref_vac_weighted(Lam))
        return self._refs[Lam]

    def evaluate(self, prof, Lams=(24,), grad=False, combo=None):
        """Return dict with raw energies {Lam: Delta_Lam} and, if combo=(weights, Lams)
        given, the combination and (if grad) its gradient w.r.t. prof.coeffs.
        Default combo: None. Use improved(prof, Lam) for the draft improved energy."""
        Lams = list(Lams)
        nL = len(Lams)
        spec_sum = np.zeros(nL)
        if grad:
            cw = np.asarray(combo[0]) if combo is not None else None
            cL = list(combo[1]) if combo is not None else None
            ncoef = len(prof.coeffs)
            gsum = np.zeros(ncoef)
        zm_raw = {}
        for (m, nb, nq) in self.settings:
            bas = self.basis(m, nb, nq)
            pv = prof.values(bas.theta)
            nz = self.zero_modes.get(m, 0)
            res = solve_sector(bas, pv, vectors=grad, svd=(nz > 0))
            absE = res['absE'].copy()
            if nz > 0:
                zm_raw[m] = absE[:nz].copy()
                absE[:nz] = 0.0
            deg = 1.0 if m == 0 else 2.0
            for i, L in enumerate(Lams):
                spec_sum[i] += deg * np.sum(w_lambda(absE, L))
            if grad:
                E = absE[nz:]
                c = np.zeros(bas.N)
                c[nz:] = sum(w * dw_dE2(E, L) for w, L in zip(cw, cL))
                c *= deg
                V = res['V']
                Bm = bas.B.reshape(-1, bas.N)
                X = apply_H(bas, pv).reshape(-1, bas.N)
                U = (Bm @ V).reshape(nq, 4, bas.N)
                HU = (X @ V).reshape(nq, 4, bas.N)
                # dE2 = 2 Re <HU, dH U>; dH_A = -sigma1 tau3 dAterm ; dH_H = sigma3 tau1 dH
                gA = np.real(np.einsum('ian,ian,n->i', HU.conj(), S1T3 @ U, c))
                gH = np.real(np.einsum('ian,ian,n->i', HU.conj(), S3T1 @ U, c))
                dA, dH = prof.basis_funcs(bas.theta)
                gsum += np.concatenate([-2 * dA @ gA, 2 * dH @ gH])
        self.last_zero_mode_raw = zm_raw
        out = {'spec': dict(zip(Lams, spec_sum))}
        dI = prof.deltaI(grad=grad)
        if grad:
            dI, gdI = dI
        out['deltaI'] = dI
        raw = {}
        for i, L in enumerate(Lams):
            rl, rv = self.refs(L)
            raw[L] = spec_sum[i] - 0.5 * rl - 0.5 * rv + L * dI / (4 * math.pi**1.5)
        out['raw'] = raw
        if combo is not None:
            out['combo'] = sum(w * raw[L] for w, L in zip(combo[0], combo[1]))
            if grad:
                out['grad'] = gsum + sum(w * L / (4 * math.pi**1.5) for w, L in zip(combo[0], combo[1])) * gdI
        return out

    def improved(self, prof, Lam=None, grad=False, extra_Lams=(), p=P_C):
        Lam = self.Lam_max if Lam is None else Lam
        w, r = improvement_weights(p)
        Ls = [Lam * ri for ri in r]
        allL = sorted(set(Ls) | set(extra_Lams))
        out = self.evaluate(prof, allL, grad=grad, combo=(w, Ls))
        out['improved'] = out['combo']
        return out

    def heat_trace(self, prof, ts):
        """delta K(t) = K_ep - K_line/2 - K_vac/2 and residual delta K + deltaI/pi."""
        ts = np.atleast_1d(ts)
        Kep = np.zeros(ts.size)
        for (m, nb, nq) in self.settings:
            bas = self.basis(m, nb, nq)
            nz = self.zero_modes.get(m, 0)
            res = solve_sector(bas, prof.values(bas.theta), svd=(nz > 0))
            E2 = res['E2'].copy()
            E2[:nz] = 0.0
            deg = 1.0 if m == 0 else 2.0
            Kep += deg * np.exp(-np.outer(ts, E2)).sum(1)
        dK = np.array([Kep[i] - 0.5 * K_line(t, self.sigma) - 0.5 * K_vac(t) for i, t in enumerate(ts)])
        dI = prof.deltaI()
        return {'t': ts, 'deltaK': dK, 'residual': dK + dI / math.pi, 'deltaI': dI}

    def spectrum(self, prof, ms=range(-4, 5), nlev=10):
        """Signed lowest-|E| levels per sector (negative m via spec H_{-m} = -spec H_m
        is NOT assumed: each sector is solved)."""
        out = {}
        for m in ms:
            st = [s for s in self.settings if s[0] == abs(m)][0]
            bas = SectorBasis(m, st[1], st[2], self.south, self.sigma)
            res = solve_sector(bas, prof.values(bas.theta), signed=True, svd=True)
            out[m] = res
        return out


# --------------------------------------------------------------------------
# Parallel evaluation (static sector chunks, one persistent process per chunk)
# --------------------------------------------------------------------------
_WCACHE = {}


def gauge_lambda_linear(amp):
    """lambda(theta) = amp (1 - cos th)/2 and its derivative (draft gauge test)."""
    return lambda th: (amp * 0.5 * (1 - np.cos(th)), amp * 0.5 * np.sin(th))


def _profile_from_spec(spec):
    kind = spec[0]
    if kind == 'draft':
        _, P, coeffs, sigma, pc, gauge = spec
        pr = DraftAnsatz(P, coeffs, sigma, pc)
        if gauge is not None:
            pr.set_gauge(gauge_lambda_linear(gauge[0]), gauge[1])
        return pr
    if kind == 'line':
        return LineProfile(spec[1])
    raise ValueError(kind)


def profile_spec(prof):
    if isinstance(prof, DraftAnsatz):
        g = None
        if prof.gauge is not None:
            g = getattr(prof, '_gauge_spec', None)
            if g is None:
                raise ValueError("parallel gauge test needs prof._gauge_spec=(amp, connection)")
        return ('draft', prof.P, np.asarray(prof.coeffs), prof.sigma, prof.pc, g)
    if isinstance(prof, LineProfile):
        return ('line', prof.sigma)
    return None


def _worker_eval(task):
    """Evaluate a chunk of sectors. task = dict(settings, south, sigma, zero_modes,
    prof, Lams, cw, cL, grad, mode, ts)."""
    south = SouthBC(*task['south'])
    prof = _profile_from_spec(task['prof'])
    Lams = task['Lams']
    spec_sum = np.zeros(len(Lams))
    gsum = None
    zm = {}
    Kep = None
    if task['mode'] == 'heat':
        Kep = np.zeros(len(task['ts']))
    for (m, nb, nq) in task['settings']:
        key = (m, nb, nq, task['south'], task['sigma'])
        bas = _WCACHE.get(key)
        if bas is None:
            bas = SectorBasis(m, nb, nq, south, task['sigma'])
            if task.get('cache', True):
                _WCACHE[key] = bas
        pv = prof.values(bas.theta)
        nz = task['zero_modes'].get(m, 0)
        res = solve_sector(bas, pv, vectors=task['grad'], svd=(nz > 0))
        absE = res['absE'].copy()
        if nz > 0:
            zm[m] = absE[:nz].copy()
            absE[:nz] = 0.0
        deg = 1.0 if m == 0 else 2.0
        if task['mode'] == 'heat':
            Kep += deg * np.exp(-np.outer(task['ts'], absE**2)).sum(1)
            continue
        for i, L in enumerate(Lams):
            spec_sum[i] += deg * np.sum(w_lambda(absE, L))
        if task['grad']:
            E = absE[nz:]
            c = np.zeros(bas.N)
            c[nz:] = sum(w * dw_dE2(E, L) for w, L in zip(task['cw'], task['cL']))
            c *= deg
            V = res['V']
            Bm = bas.B.reshape(-1, bas.N)
            X = apply_H(bas, pv).reshape(-1, bas.N)
            U = (Bm @ V).reshape(nq, 4, bas.N)
            HU = (X @ V).reshape(nq, 4, bas.N)
            gA = np.real(np.einsum('ian,ian,n->i', HU.conj(), S1T3 @ U, c))
            gH = np.real(np.einsum('ian,ian,n->i', HU.conj(), S3T1 @ U, c))
            dA, dH = prof.basis_funcs(bas.theta)
            g = np.concatenate([-2 * dA @ gA, 2 * dH @ gH])
            gsum = g if gsum is None else gsum + g
    return {'spec': spec_sum, 'grad': gsum, 'zm': zm, 'Kep': Kep}


class ParallelEndpointEnergy(EndpointEnergy):
    """EndpointEnergy with sectors split into n_workers static chunks, each evaluated
    in its own persistent process (bases cached per process). Use as a context
    manager or call .close(). Works for DraftAnsatz / LineProfile profiles."""

    def __init__(self, *args, n_workers=12, **kw):
        super().__init__(*args, **kw)
        import os
        from concurrent.futures import ProcessPoolExecutor
        for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[v] = '1'
        # balance by estimated cost ~ nq * nb^2
        cost = [(s[2] * s[1] ** 2, s) for s in self.settings]
        cost.sort(reverse=True)
        chunks = [[] for _ in range(n_workers)]
        loads = np.zeros(n_workers)
        for cst, s in cost:
            i = int(np.argmin(loads))
            chunks[i].append(s)
            loads[i] += cst
        self.chunks = [c for c in chunks if c]
        self.pools = [ProcessPoolExecutor(max_workers=1) for _ in self.chunks]
        self._south_spec = (self.south.kind, self.south.a_S)

    def close(self):
        for p in self.pools:
            p.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def _run(self, prof, Lams, grad, combo, mode='energy', ts=None):
        spec = profile_spec(prof)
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
            futs.append(pool.submit(_worker_eval, task))
        return [f.result() for f in futs]

    def evaluate(self, prof, Lams=(24,), grad=False, combo=None):
        Lams = list(Lams)
        outs = self._run(prof, Lams, grad, combo)
        spec_sum = sum(o['spec'] for o in outs)
        zm = {}
        for o in outs:
            zm.update(o['zm'])
        self.last_zero_mode_raw = zm
        out = {'spec': dict(zip(Lams, spec_sum))}
        dI = prof.deltaI(grad=grad)
        if grad:
            dI, gdI = dI
            gsum = sum(o['grad'] for o in outs if o['grad'] is not None)
        out['deltaI'] = dI
        raw = {}
        for i, L in enumerate(Lams):
            rl, rv = self.refs(L)
            raw[L] = spec_sum[i] - 0.5 * rl - 0.5 * rv + L * dI / (4 * math.pi**1.5)
        out['raw'] = raw
        if combo is not None:
            out['combo'] = sum(w * raw[L] for w, L in zip(combo[0], combo[1]))
            if grad:
                out['grad'] = gsum + sum(w * L / (4 * math.pi**1.5) for w, L in zip(combo[0], combo[1])) * gdI
        return out

    def heat_trace(self, prof, ts):
        ts = np.atleast_1d(np.asarray(ts, float))
        outs = self._run(prof, [1.0], False, None, mode='heat', ts=ts)
        Kep = sum(o['Kep'] for o in outs)
        dK = np.array([Kep[i] - 0.5 * K_line(t, self.sigma) - 0.5 * K_vac(t) for i, t in enumerate(ts)])
        dI = prof.deltaI()
        return {'t': ts, 'deltaK': dK, 'residual': dK + dI / math.pi, 'deltaI': dI}


def optimize_profile(ansatz, evaluator, Lam=None, improved=True, gtol=1e-7, maxiter=200,
                     callback=None):
    """BFGS minimisation of the (improved) regulated energy w.r.t. ansatz.coeffs,
    with analytic eigenvalue derivatives. Returns (ansatz_opt, scipy result, history)."""
    Lam = evaluator.Lam_max if Lam is None else Lam
    hist = []

    def fg(c):
        pr = ansatz.with_coeffs(c)
        if improved:
            o = evaluator.improved(pr, Lam, grad=True)
            f = o['improved']
        else:
            o = evaluator.evaluate(pr, [Lam], grad=True, combo=([1.0], [Lam]))
            f = o['combo']
        hist.append((c.copy(), f, np.max(np.abs(o['grad']))))
        if callback is not None:
            callback(c, f, o['grad'])
        return f, o['grad']

    res = so.minimize(fg, ansatz.coeffs.copy(), jac=True, method='BFGS',
                      options={'gtol': gtol, 'maxiter': maxiter})
    return ansatz.with_coeffs(res.x), res, hist


# --------------------------------------------------------------------------
# Line checks (appendix)
# --------------------------------------------------------------------------
def line_local_gap(Lam, theta, s=SIGMA_STAR, kcut=12.0):
    """R_Lambda(theta; s) = Lam/sqrt(pi) - sum_{m in Z,k} 2 C_k^2 f_k g_k / M_m erfc(E^+/Lam)."""
    x = math.cos(theta)
    sh2, ch2 = 0.5 * (1 - x), 0.5 * (1 + x)
    tot = 0.0
    mmax = int(kcut * Lam) + 2
    for m in range(0, mmax + 1):
        M = math.hypot(m, s)
        kmax = int(max(0, kcut * Lam - M)) + 2
        k = np.arange(kmax)
        E = k + 0.5 + M
        # orthonormal Jacobi evaluations give C_k^2 f_k g_k directly up to factors:
        Pf, _ = jacobi_orthonormal(kmax, M + 0.5, M - 0.5, np.array([x]), deriv=False)
        Pg, _ = jacobi_orthonormal(kmax, M - 0.5, M + 0.5, np.array([x]), deriv=False)
        # f_k = sh^{M+1} ch^M P_k^{(M+1/2,M-1/2)}, int f_k^2 = 2^{-2M-1} h_k ; C_k^2 = 1/(int f^2 + int g^2)
        # => C_k^2 f_k g_k = 2^{2M} (sh ch)^{2M+1} p_k^f p_k^g  (orthonormal p, positive leading coeff.)
        # evaluated in log form: p = p_scaled * p_0, log pref combined with log p_0^f p_0^g
        lp0f = math.log(abs(Pf[0, 0]))
        lp0g = math.log(abs(Pg[0, 0]))
        lpref = 2 * M * math.log(2.0) + (M + 0.5) * math.log(sh2 * ch2) + lp0f + lp0g
        term = 2 * math.exp(lpref) * (Pf[:, 0] / Pf[0, 0]) * (Pg[:, 0] / Pg[0, 0]) / M * sp.erfc(E / Lam)
        v = np.sum(term)
        tot += v if m == 0 else 2 * v
    return Lam / SQPI - tot


def line_local_gap_artifact(Lam, theta, s=SIGMA_STAR):
    return ((0.5 - s * s) / math.sin(theta) ** 2 - 1.0 / 6.0) / (SQPI * Lam)


def line_local_gap_residual(Lam, theta=math.pi / 2, s=SIGMA_STAR):
    """R_Lambda - artifact - continuum limit (-I(s)/sin th; zero at s = sigma*)."""
    cont = 0.0 if s == SIGMA_STAR else -float(line_gap_I(s)) / math.sin(theta)
    return line_local_gap(Lam, theta, s) - line_local_gap_artifact(Lam, theta, s) - cont


def solve_cylinder_gap(Lam, theta=math.pi / 2):
    """Root in s of the artifact-subtracted regulated cylinder gap R_Lam - artifact = 0."""
    f = lambda s: line_local_gap(Lam, theta, s) - line_local_gap_artifact(Lam, theta, s)
    return so.brentq(f, 0.30, 0.33, xtol=1e-14)
