r"""
hyqed_determinant
=================

O(N_f^0) (one-loop in the collective fields) machinery for large-N_f QED3 / HYQED
backgrounds on S^2 x R, in the Nambu frame of ``hyqed_endpoint_solver``.

    Delta = N_f F + delta + O(1/N_f),   delta = (1/2) sum_M int dw/2pi log det' K_M(w)  - (reference)

See determinant_formulation.md for the derivation.  Summary of conventions
-------------------------------------------------------------------------
* 4-component Nambu spinor, component c = 2 s + t (s spin, t Nambu), exactly as in the
  solver.  Reduced sector Hamiltonian (solver eq. hyqed-ham)
      H_m = J (d_th - i B tau3) + (sigma1/sin th)[m - (A - 1/2) tau3] + sigma3 (tau+ S' + tau- S'^*)
  with S_cyl = e^{i phi} S'.  Euclidean operator  D = d_tau - i a_tau tau3 + H.
* Fluctuation vertices (dD = sum_A phi_A V_A):
      V_tau = -i tau3,  V_th = -sigma2 tau3,  V_ph = -sigma1 tau3   (orthonormal-frame a_theta, a_phihat)
      V_s = sigma3 tau+ (field dS'),  V_t = sigma3 tau- (field dS'^*),  V_gn = sigma3 P_particle (neutral GN check)
* Fermion modes: per sector m, energies E and node values u(theta) with  int dtheta u^dag u = 1.
* Bubble (per (M, w), pairs alpha in sector m, beta in sector m+M):
      K_{Bq,Ap}(M,w) = pref * sum_{alpha,beta} h_{ab}(-w) eta_B conj(G^{Bq}_{ba}) G^{Ap}_{ba} R(E_a) R(E_b)
      G^{Ap}_{ba} = int dtheta  b_{Ap}(theta) u_b^dag V_A u_a ,
      h(-w) = -1/(eps + i w)  (E_a>0>E_b),   -1/(eps - i w)  (E_a<0<E_b),  eps=|E_a|+|E_b|,
  eta = -1 for a_tau (anti-Hermitian vertex), +1 otherwise.  Zero modes carry occupation n0.
* Basis functions are normalised so that  2 pi int sin th |b|^2 dth = 1  (phi dependence e^{iM phi}).

Public API (see each docstring)
-------------------------------
Primitives
  wigner_d_table(js, mp, m, theta=None, x=None)   Wigner d^j_{mp,m}, stable recurrence
  gl_x(n), mapped_theta_grid(n, p)                 quadratures (x = cos th exact for SO(3); pole-clustered)
  monopole_block_labels / monopole_block_modes     analytic flux-qM spinor harmonics in the solver frame
SO(3) validation path (S = 0 monopoles; exact zeta shell regularisation)
  SO3Kernels(qM, J, Lmax, kind in {'gauge','gn','pair'})   .kernel(l, omegas, keys, alpha=ALPHA_EXACT)
  ALPHA_EXACT                                      per-shell contact constants (-1/4pi E,B ; -2/4pi D,P)
  vac_KE, vac_KB, vac_D, calD                      analytic conformal vacuum kernels
  run_so3_store(kind, qM, J, Lmax), tapered_sum(...), taper(x, x0)    outer sums (covariant smooth cutoff)
  delta_qed_so3, delta_scalar_so3, run_so3_parallel                   sharp relativistic cutoff (DBWK style)
General axisymmetric engine (line, endpoint, any solver background)
  SectorData(theta, wq, sectors, n0)               fermion eigen-data on a common grid
  monopole_sector_data(qM, Jmax, theta, wq)        vacuum / monopole data in the same format
  solver_sector_data(prof, south, ms, nb_of_m, theta, wq, zero_modes, emax)   from hyqed_endpoint_solver
  fluct_basis(M, lmax, theta, fields, c_shift)     orthonormal (a_tau, E, B, dS', dS'^*) basis
  bubble_M / bubble_multi / bubble_grouped         K_{Bq,Ap}(M, w) (real or complex w), regulator R(E)=exp(-E^2/2Lam^2)
  vacuum_exact_matrix(basis, w)                    analytic vacuum kernel in the same basis (complex w ok)
  regularised_kernel_multi / _grouped              K_vac^exact + K_X^Lam - K_vac^Lam, Richardson in 1/Lam
  gauge_orbit_general(basis, M, w, th, wq, lams, S')   gauge directions for normalisable lambda(theta)
  gauge_projected_logdet(K, R), coulomb_kernel(K, basis, M)   det' (projection) / Coulomb-gauge restriction
Typical use (endpoint, Phase 3):
  th, wq = mapped_theta_grid(400, 3)
  D1  = solver_sector_data(prof, hs.SouthBC.smooth(0), range(-30,31), nb_of_m, th, wq, zero_modes={0:1}, emax=30)
  vac = monopole_sector_data(0, 30, th, wq)
  basis = fluct_basis(M, lmax, th, ('tau','E','B','s','t'), c_shift=0)
  K, per = regularised_kernel_multi(D1, vac, M, basis, omegas, Lams=[3,4,5], nrich=3, emax=30)
  Kc, bc = coulomb_kernel(K[i], basis, M); logdet = slogdet(Kc)   (minus the same for DD/2 and vacuum)
Status: validated on SO(3) monopoles (QED3 and the neutral-GN kernel reproduce DBWK to ~1e-5);
the endpoint/line pipeline passes kernel-level checks only (Hermiticity, Ward identity -> 0 as
Lam -> inf, line collective spectrum).  The O(1/N) |S|^2 counterterm and the outer sum for
S != 0 are NOT implemented/assessed (see determinant_formulation.md, Sec. 9).
"""
import math
import numpy as np
from scipy import special as sp
from scipy import linalg as sla

try:
    import hyqed_endpoint_solver as hs
except Exception:  # pragma: no cover
    hs = None

# ---------------------------------------------------------------------------
# Pauli algebra (c = 2 s + t), vertices
# ---------------------------------------------------------------------------
_s0 = np.eye(2)
_s1 = np.array([[0., 1.], [1., 0.]])
_s2 = np.array([[0., -1j], [1j, 0.]])
_s3 = np.diag([1., -1.])
_tp = np.array([[0., 1.], [0., 0.]])     # tau+ : hole -> particle
_tm = _tp.T.copy()
_Pp = np.diag([1., 0.])

V_TAU = -1j * np.kron(_s0, _s3)
V_TH = -np.kron(_s2, _s3)
V_PH = -np.kron(_s1, _s3)
V_S = np.kron(_s3, _tp).astype(complex)
V_T = np.kron(_s3, _tm).astype(complex)
V_GN = np.kron(_s3, _Pp).astype(complex)
VERTICES = {'tau': V_TAU, 'th': V_TH, 'ph': V_PH, 's': V_S, 't': V_T, 'gn': V_GN}
ETA = {'tau': -1.0, 'th': 1.0, 'ph': 1.0, 's': 1.0, 't': 1.0, 'gn': 1.0}


# ---------------------------------------------------------------------------
# Wigner d functions (orthonormal Jacobi recurrence; Wikipedia sign convention)
# ---------------------------------------------------------------------------
def _jac_coefs(n, alpha, beta):
    ab = alpha + beta
    b = np.empty(n)
    a = np.zeros(n)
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


def wigner_d_table(js, mp, m, theta=None, x=None):
    """d^j_{mp,m}(theta) for j in js (any order; all j >= max(|mp|,|m|), j-mp integer).
    Returns (len(js), npts).  int_0^pi sin(th) d^2 dth = 2/(2j+1).  Pass theta or x=cos(theta)."""
    if x is None:
        theta = np.asarray(theta, float)
        x = np.cos(theta)
        sh, ch = np.sin(theta / 2), np.cos(theta / 2)
    else:
        x = np.asarray(x, float)
        sh, ch = np.sqrt(np.clip(0.5 * (1 - x), 0, None)), np.sqrt(np.clip(0.5 * (1 + x), 0, None))
    a = abs(mp - m)
    b = abs(mp + m)
    jmin = max(abs(mp), abs(m))
    js = np.atleast_1d(np.asarray(js, float))
    kmax = int(round(js.max() - jmin))
    with np.errstate(divide='ignore'):
        lpre = (a * np.log(sh) if a else 0.0) + (b * np.log(ch) if b else 0.0) + 0.5 * (a + b) * math.log(2.0)
    pre = np.where(lpre < -740, 0.0, np.exp(np.maximum(lpre, -745.0)))
    al, be, lh0 = _jac_coefs(kmax + 2, a, b)
    F = np.empty((kmax + 1, x.size))
    F[0] = pre * math.exp(-0.5 * lh0)
    if kmax >= 1:
        F[1] = (x - be[0]) * F[0] / al[1]
    for k in range(1, kmax):
        F[k + 1] = ((x - be[k]) * F[k] - al[k] * F[k - 1]) / al[k + 1]
    out = np.empty((js.size, x.size))
    for i, j in enumerate(js):
        k = int(round(j - jmin))
        c = {'a': j + m, 'b': j - m, 'c': j + mp, 'd': j - mp}
        key = min(c, key=c.get)
        lam = (mp - m) if key in ('a', 'd') else 0
        sgn = -1.0 if (int(round(lam)) % 2) else 1.0
        out[i] = sgn * math.sqrt(2.0 / (2 * j + 1)) * F[k]
    return out


def gl_x(n):
    """Gauss-Legendre nodes/weights in x = cos(theta) (exact for polynomial integrands in x)."""
    return np.polynomial.legendre.leggauss(n)


def mapped_theta_grid(n, p=3):
    """Gauss-Legendre in s in (0,1) with theta = pi * g(s), g(s) = s^p/(s^p+(1-s)^p): clusters
    nodes at both poles (algebraic singularities theta^nu).  Returns theta, weights (d theta)."""
    s, ws = np.polynomial.legendre.leggauss(n)
    s = 0.5 * (s + 1)
    ws = 0.5 * ws
    a, b = s**p, (1 - s)**p
    g = a / (a + b)
    dg = p * (s**(p - 1) * b + a * (1 - s)**(p - 1)) / (a + b)**2
    return math.pi * g, math.pi * dg * ws


# ---------------------------------------------------------------------------
# Monopole spinor harmonics in the solver frame (A = qM (1 - cos th)/2, north-regular gauge)
# ---------------------------------------------------------------------------
def monopole_block_labels(qM, m, t):
    """(a, b0, b1): J_z and spin weights of components s=0,1 in Nambu block t (0 particle, 1 hole)."""
    q = 0.5 * qM
    if t == 0:
        return m + 0.5 - q, -q - 0.5, -q + 0.5
    return m - 0.5 + q, q - 0.5, q + 0.5


def monopole_block_modes(qM, m, t, Jmax, x, include_zero=True):
    """Modes of Nambu block t in sector m for flux qM (integer), reduced functions
    ub = u/sqrt(sin th) on x-nodes (so int dtheta u^dag V u f = int dx ub^dag V ub f).
    Returns list of dicts: j, E, comps (2, npts) for the block's spin components (s=0,1)."""
    a, b0, b1 = monopole_block_labels(qM, m, t)
    q = 0.5 * qM
    out = []
    jz = abs(a)
    # nonzero modes
    jlo = max(jz, q + 0.5)
    js = np.arange(jlo, Jmax + 0.25, 1.0)
    if js.size:
        d0 = wigner_d_table(js, a, b0, x=x)
        d1 = wigner_d_table(js, a, b1, x=x)
        for i, j in enumerate(js):
            nrm = math.sqrt((2 * j + 1) / 2.0)
            E = math.sqrt(max((j + 0.5)**2 - q * q, 0.0))
            v0, v1 = nrm * d0[i], nrm * d1[i]
            out.append(dict(j=j, E=E, comps=np.stack([v0, -v1]) / math.sqrt(2)))
            out.append(dict(j=j, E=-E, comps=np.stack([v0, v1]) / math.sqrt(2)))
    if include_zero and qM != 0:
        jz0 = q - 0.5
        if jz0 >= jz - 1e-12 and abs((jz0 - jz) - round(jz0 - jz)) < 1e-9:
            nrm = math.sqrt((2 * jz0 + 1) / 2.0)
            if t == 0:   # only s=1 component (|b0| = q+1/2 > j)
                v1 = nrm * wigner_d_table([jz0], a, b1, x=x)[0]
                out.append(dict(j=jz0, E=0.0, comps=np.stack([0 * v1, v1])))
            else:
                v0 = nrm * wigner_d_table([jz0], a, b0, x=x)[0]
                out.append(dict(j=jz0, E=0.0, comps=np.stack([v0, 0 * v0])))
    return out


# ---------------------------------------------------------------------------
# 2x2 block vertices (S = 0 backgrounds: particle/hole blocks decouple)
# ---------------------------------------------------------------------------
_BLOCK_V = {  # particle block (tau3 = +1)
    'tau': -1j * _s0, 'th': -_s2, 'ph': -_s1, 'gn': _s3.astype(complex), 's': _s3.astype(complex)}


def so3_basis_M0(kind, l, x, qM=0):
    """Fluctuation basis function(s) at M = 0 on x-nodes: list of (field, [(vertex2x2, f(x))]).
    kind 'gauge' -> fields tau, E, B ; 'gn' -> D ; 'pair' -> s (charged, d^l_{1-qM,-qM})."""
    Nl = math.sqrt((2 * l + 1) / (4 * math.pi))
    if kind == 'gauge':
        out = []
        d00 = wigner_d_table([l], 0, 0, x=x)[0]
        out.append(('tau', [(_BLOCK_V['tau'], Nl * d00)]))
        if l >= 1:
            dp = wigner_d_table([l], 0, 1, x=x)[0]
            dm = wigner_d_table([l], 0, -1, x=x)[0]
            out.append(('E', [(_BLOCK_V['th'], Nl * (dm - dp) / 2), (_BLOCK_V['ph'], -1j * Nl * (dp + dm) / 2)]))
            out.append(('B', [(_BLOCK_V['th'], 1j * Nl * (dp + dm) / 2), (_BLOCK_V['ph'], Nl * (dm - dp) / 2)]))
        return out
    if kind == 'gn':
        return [('D', [(_BLOCK_V['gn'], Nl * wigner_d_table([l], 0, 0, x=x)[0])])]
    if kind == 'pair':
        a, s = 1 - qM, -qM
        if l < max(abs(a), abs(s)):
            return []
        return [('P', [(_BLOCK_V['s'], Nl * wigner_d_table([l], a, s, x=x)[0])])]
    raise ValueError(kind)


ETA_FIELD = {'tau': -1.0, 'E': 1.0, 'B': 1.0, 'D': 1.0, 'P': 1.0}
ALPHA_EXACT = {('tau', 'tau'): 0.0, ('E', 'E'): -1 / (4 * math.pi), ('B', 'B'): -1 / (4 * math.pi),
               ('tau', 'E'): 0.0, ('E', 'tau'): 0.0, ('D', 'D'): -2 / (4 * math.pi), ('P', 'P'): -2 / (4 * math.pi)}


def _tail_sum(a, c, n, M=4000):
    """sum_{i>=0} (x_i^2 + c^2)^{-n}, x_i = a + i  (direct to M terms + integral + Euler-Maclaurin)."""
    xs = a + np.arange(M)
    s = np.sum((xs**2 + c * c)**(-float(n)))
    X = a + M
    if c > 0:
        u = c * c / (X * X + c * c)
        integ = 0.5 * c**(1 - 2 * n) * sp.beta(n - 0.5, 0.5) * sp.betainc(n - 0.5, 0.5, u)
    else:
        integ = X**(1 - 2 * n) / (2 * n - 1)
    f = (X * X + c * c)**(-float(n))
    fp = -2 * n * X * (X * X + c * c)**(-float(n) - 1)
    return s + integ + 0.5 * f - fp / 12.0


def _tail_sum_odd(a, c, k, M=4000):
    """sum_{i>=0} x_i (x_i^2 + c^2)^{-k}, x_i = a + i, k >= 2."""
    xs = a + np.arange(M)
    s = np.sum(xs * (xs**2 + c * c)**(-float(k)))
    X = a + M
    integ = (X * X + c * c)**(1 - k) / (2 * (k - 1))
    f = X * (X * X + c * c)**(-float(k))
    fp = (X * X + c * c)**(-float(k)) - 2 * k * X * X * (X * X + c * c)**(-float(k) - 1)
    return s + integ + 0.5 * f - fp / 12.0


NODD_DEFAULT = 0   # odd terms tested: they over-fit (J-dependence 1e-7..5e-6 vs 6e-9 without)


def _shell_tail(ell, Sall, om, sel, nfit, alpha, nodd=None):
    """Fit S(ell) - alpha = sum_{n=1}^{nfit} a_n (ell^2 + w^2/4)^{-n}
                          + sum_{n=1}^{nodd} b_n ell (ell^2 + w^2/4)^{-n-1}
    per frequency on shells `sel` (the odd terms capture the small ell^-3, ell^-5 pieces);
    return (alpha(w), tail(w) = sum_{ell' > ell_max} fit, max residual)."""
    nodd = NODD_DEFAULT if nodd is None else nodd
    nw = om.size
    al = np.zeros(nw, complex)
    tail = np.zeros(nw, complex)
    res = 0.0
    lc = ell.max()
    es = ell[sel]
    for iw, w in enumerate(om):
        cc = 0.5 * w
        cols = [(es**2 + cc * cc)**(-float(n)) for n in range(1, nfit + 1)]
        cols += [es * (es**2 + cc * cc)**(-float(n) - 1) for n in range(1, nodd + 1)]
        B = np.stack(cols, 1)
        X = np.concatenate([np.ones((es.size, 1)), B], 1) if alpha is None else B
        y = Sall[sel, iw] - (0.0 if alpha is None else alpha)
        sc = np.max(np.abs(X), axis=0)
        cf, *_ = np.linalg.lstsq(X / sc, y, rcond=None)
        cf = cf / sc
        res = max(res, float(np.max(np.abs(X @ cf - y))))
        if alpha is None:
            al[iw] = cf[0]; an = cf[1:]
        else:
            al[iw] = alpha; an = cf
        t = sum(an[n - 1] * _tail_sum(lc + 1, cc, n) for n in range(1, nfit + 1))
        t += sum(an[nfit + n - 1] * _tail_sum_odd(lc + 1, cc, n + 1) for n in range(1, nodd + 1))
        tail[iw] = t
    return al, tail, res


# ---------------------------------------------------------------------------
# Vacuum (conformal) kernels, per two-component flavor, in the normalisation reproduced by
# the zeta-regularised mode sums (checked to 1e-8):  calD_l(w) = |G((1+l+iw)/2)/(4 G((2+l+iw)/2))|^2
# ---------------------------------------------------------------------------
def calD(l, w):
    w = np.asarray(w, float)
    z = sp.loggamma((1 + l + 1j * w) / 2) - sp.loggamma((2 + l + 1j * w) / 2)
    return np.exp(2 * np.real(z)) / 16.0


def vac_KE(l, w):
    return 0.5 * (l * (l + 1) + np.asarray(w)**2) * calD(l, w)


def vac_KB(l, w):
    return 0.5 * (l * l + np.asarray(w)**2) * calD(l - 1, w)


def vac_D(l, w):
    """Neutral sigma3 (GN / pairing in zero flux) kernel; l >= 0 (continued in l for l=0)."""
    return (l * l + np.asarray(w)**2) * calD(l - 1, w)


# ---------------------------------------------------------------------------
# Outer sum over (l, w) with a relativistic cutoff  lam_l + w^2 <= L(L+1)
# ---------------------------------------------------------------------------
def _panels(wmax, breaks=None):
    if breaks is None:
        b = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
        x = 3.0
        while x < wmax:
            b.append(x)
            x += 1.0
        breaks = np.array(b)
    breaks = breaks[breaks < wmax]
    return np.append(breaks, wmax)


def outer_nodes(lam_l, Ls, ng=10):
    """Nodes/weights for (1/pi) int_0^{wc(L)} dw  for every L in Ls, wc = sqrt(L(L+1)-lam_l).
    Returns (all_nodes, list of (indices, weights) per L)."""
    gx, gw = np.polynomial.legendre.leggauss(ng)
    wcs = [math.sqrt(max(L * (L + 1) - lam_l, 0.0)) for L in Ls]
    wmax = max(wcs)
    br = _panels(wmax)
    nodes, full = [], []
    for a, b in zip(br[:-1], br[1:]):
        nodes.append(0.5 * (b - a) * gx + 0.5 * (a + b)); full.append((a, b, 0.5 * (b - a) * gw))
    nodes_full = np.concatenate(nodes) if nodes else np.zeros(0)
    allnodes = [nodes_full]
    off = nodes_full.size
    plans = []
    for wc in wcs:
        idx, wts = [], []
        for k, (a, b, wk) in enumerate(full):
            if b <= wc + 1e-14:
                idx.append(np.arange(k * ng, (k + 1) * ng)); wts.append(wk)
            elif a < wc:
                xs = 0.5 * (wc - a) * gx + 0.5 * (wc + a)
                allnodes.append(xs); idx.append(np.arange(off, off + ng)); wts.append(0.5 * (wc - a) * gw)
                off += ng
        if idx:
            plans.append((np.concatenate(idx), np.concatenate(wts) / math.pi))
        else:
            plans.append((np.zeros(0, int), np.zeros(0)))
    return np.concatenate(allnodes), plans


def delta_qed_so3(kq, Ls, lmin=1, kvac=None, verbose=False):
    """delta_QED(L) = 1/2 sum_{l>=1}^{L} (2l+1) (1/pi) int_0^{wc} [log KE_q/KE_0 + log KB_q/KB_0].
    kq: SO3Kernels(qM, ..., 'gauge'); vacuum analytic unless kvac given."""
    Ls = list(Ls)
    res = np.zeros(len(Ls))
    per_l = {}
    for l in range(lmin, max(Ls) + 1):
        lam = l * (l + 1)
        Lsub = [L for L in Ls if L >= l]
        nodes, plans = outer_nodes(lam, Lsub)
        _, K = kq.kernel(l, nodes, keys=[('tau', 'tau'), ('E', 'E'), ('B', 'B')], alpha=ALPHA_EXACT)
        KE = np.real(K[('tau', 'tau')] + K[('E', 'E')]); KB = np.real(K[('B', 'B')])
        if kvac is None:
            KE0, KB0 = vac_KE(l, nodes), vac_KB(l, nodes)
        else:
            _, K0 = kvac.kernel(l, nodes, keys=[('tau', 'tau'), ('E', 'E'), ('B', 'B')], alpha=ALPHA_EXACT)
            KE0 = np.real(K0[('tau', 'tau')] + K0[('E', 'E')]); KB0 = np.real(K0[('B', 'B')])
        f = np.log(KE / KE0) + np.log(KB / KB0)
        vals = []
        for L, (idx, wts) in zip(Lsub, plans):
            v = 0.5 * (2 * l + 1) * np.dot(wts, f[idx])
            res[Ls.index(L)] += v
            vals.append(v)
        per_l[l] = vals[0] if vals else 0.0
        if verbose and l % 10 == 0:
            print('l', l, 'done')
    return res, per_l


def delta_scalar_so3(kq, Ls, vac_fn, key, lmin_q, lmin_0, weight=0.5, lam_q=None, lam_0=None,
                     kvac=None):
    """Generic scalar-field delta(L) = weight * [sum_{l>=lmin_q} (2l+1) int log K_q
    - sum_{l>=lmin_0} (2l+1) int log K_0], with covariant cutoff lam(l) + w^2 <= L(L+1).
    lam_q(l), lam_0(l): covariant Laplacian eigenvalues (default l(l+1)).  For a neutral field the
    two sums are combined per l as log(K_q/K_0)."""
    lam_q = lam_q or (lambda l: l * (l + 1))
    lam_0 = lam_0 or (lambda l: l * (l + 1))
    Ls = list(Ls)
    res = np.zeros(len(Ls))
    for l in range(min(lmin_q, lmin_0), max(Ls) + 1):
        for side in ('q', '0'):
            if side == 'q' and l < lmin_q:
                continue
            if side == '0' and l < lmin_0:
                continue
            lam = lam_q(l) if side == 'q' else lam_0(l)
            Lsub = [L for L in Ls if L * (L + 1) >= lam]
            if not Lsub:
                continue
            nodes, plans = outer_nodes(lam, Lsub)
            if side == 'q':
                _, K = kq.kernel(l, nodes, keys=[(key, key)], alpha=ALPHA_EXACT)
                f = np.log(np.real(K[(key, key)]))
                sgn = 1.0
            else:
                if kvac is None:
                    f = np.log(vac_fn(l, nodes))
                else:
                    _, K0 = kvac.kernel(l, nodes, keys=[(key, key)], alpha=ALPHA_EXACT)
                    f = np.log(np.real(K0[(key, key)]))
                sgn = -1.0
            for L, (idx, wts) in zip(Lsub, plans):
                res[Ls.index(L)] += sgn * weight * (2 * l + 1) * np.dot(wts, f[idx])
    return res


class SO3Kernels:
    r"""Shell-regularised l-diagonal kernels for an SO(3)-symmetric monopole background
    (flux qM = 0, 1, 2, ...; S = 0), built from the same spectral bubble as the general engine.

    For each l the M = 0 matrix elements G^p_{ba} = int dx b_p ub_b^dag V ub_a are computed at a
    few fermion sectors m* and promoted to the full sector sum with the Wigner-Eckart factor
        sum_m conj(G^p_m) G^q_m = sum_{m*} conj(G^p_{m*}) G^q_{m*} / [(2l+1) sum_{m*} 3j^2_{m*}],
    3j^2 computed by exact quadrature of three d-functions.  Then
        K^{pq}_l(w) = sum_{a,b} h_ab(-w) eta_p conj(G^p) G^q          (per two-component flavor)
    organised as shells j_a (sum over all j_b), with the large-shell constant alpha removed and
    re-added by zeta regularisation:  sum_{j_a >= j0} alpha -> alpha * zeta(0, j0 + 1/2).
    The tail sum_{j_a > Jeff} (S - alpha) is fitted with even powers of 1/(j_a + 1/2).
    kind: 'gauge' (fields tau,E,B; particle block), 'gn' (neutral sigma3), 'pair' (hole->particle).
    """

    def __init__(self, qM, J, Lmax, kind, n0=0.5, mstar_span=2, nx=None, spread=True):
        self.qM, self.J, self.Lmax, self.kind, self.n0 = qM, J, Lmax, kind, n0
        q = 0.5 * qM
        nx = nx or int(J + Lmax // 2 + 16)
        self.x, self.w = gl_x(nx)
        x = self.x
        # J_z of the *alpha* mode (ket); beta (bra) block: particle.  alpha block: particle
        # (gauge, gn) or hole (pair).  M = 0 in the solver frame.
        self.ta = 1 if kind == 'pair' else 0
        self.tb = 0
        # sectors m*: all with |J_z(alpha)| <= mstar_span, plus (spread=True) a geometric set of
        # larger |J_z| so that sum_{m*} 3j^2 never becomes small (Wigner-Eckart conditioning)
        a_off = (0.5 - q) if self.ta == 0 else (-0.5 + q)
        ms = set(m for m in range(-mstar_span - 2, mstar_span + 3) if abs(m + a_off) <= mstar_span + 1e-9)
        if spread:
            v = 4.0
            while v < 0.75 * J:
                for sgn in (1, -1):
                    ms.add(int(round(sgn * v - a_off)))
                v *= 1.6
        ms = sorted(ms)
        self.mstars = ms
        # global mode lists per block: (j, sign) ordering
        self.modes = {}
        for t in set([self.ta, self.tb]):
            per_m = {m: monopole_block_modes(qM, m, t, J, x) for m in ms}
            keys = sorted({(md['j'], np.sign(md['E'])) for mm in per_m.values() for md in mm})
            idx = {k: i for i, k in enumerate(keys)}
            n = len(keys)
            U = np.zeros((len(ms), n, 2, x.size), complex)
            for im, m in enumerate(ms):
                for md in per_m[m]:
                    U[im, idx[(md['j'], np.sign(md['E']))]] = md['comps']
            jarr = np.array([k[0] for k in keys])
            sarr = np.array([k[1] for k in keys])
            Earr = np.array([math.copysign(math.sqrt(max((k[0] + 0.5)**2 - q * q, 0.0)), k[1]) if k[1] != 0 else 0.0
                             for k in keys])
            Jz = np.array([monopole_block_labels(qM, m, t)[0] for m in ms])
            self.modes[t] = dict(U=U, j=jarr, s=sarr, E=Earr, Jz=Jz)
        self.coef = {}

    # ---- per-l coefficient matrices --------------------------------------------------
    def _den(self, l):
        """sum_{m*} 3j^2(j_b, l, j_a; -Jz_b, mu, Jz_a) on the mode grid (exact quadrature)."""
        x, w = self.x, self.w
        A, B = self.modes[self.ta], self.modes[self.tb]
        jA = np.unique(A['j']); jB = np.unique(B['j'])
        den = np.zeros((jB.size, jA.size))
        for im in range(len(self.mstars)):
            a1 = A['Jz'][im]; a2 = B['Jz'][im]; mu = a2 - a1
            if abs(mu) > l:
                continue
            okA = jA >= abs(a1) - 1e-9; okB = jB >= abs(a2) - 1e-9
            if not okA.any() or not okB.any():
                continue
            dA = wigner_d_table(jA[okA], a1, a1, x=x)
            dB = wigner_d_table(jB[okB], a2, a2, x=x)
            dl = wigner_d_table([l], mu, mu, x=x)[0]
            T = np.abs((dB * (w * dl)[None, :]) @ dA.T) / 2
            den[np.ix_(okB, okA)] += T
        ia = np.searchsorted(jA, A['j']); ib = np.searchsorted(jB, B['j'])
        return den[np.ix_(ib, ia)]

    def coefficients(self, l, fields=None):
        """coef[(p,q)] (nB x nA) = sum_m conj(G^p_m) G^q_m for the full sector sum, per pair
        (Wigner-Eckart promotion from the m* sectors).  Cached per (l, fields)."""
        ck = (l, None if fields is None else tuple(fields))
        if ck in self.coef:
            return self.coef[ck]
        x, w = self.x, self.w
        A, B = self.modes[self.ta], self.modes[self.tb]
        basis = so3_basis_M0(self.kind, l, x, self.qM)
        if fields is not None:
            basis = [b for b in basis if b[0] in fields]
        if not basis:
            return None
        flds = [b[0] for b in basis]
        nA, nB = A['U'].shape[1], B['U'].shape[1]
        # each basis function: overall phase * real tensor  (true for SO(3) monopole data)
        Tens = []
        for (fname, terms) in basis:
            T = np.zeros((2, 2, x.size), complex)
            for (V, f) in terms:
                T += V[:, :, None] * (w * f)[None, None, :]
            k = np.unravel_index(np.argmax(np.abs(T)), T.shape)
            ph = T[k] / abs(T[k])
            Tr = T / ph
            if np.max(np.abs(Tr.imag)) > 1e-12 * np.max(np.abs(Tr)):
                raise ValueError('basis tensor not of the form phase * real')
            Tens.append((ph, Tr.real.copy()))
        num = {(p, q): np.zeros((nB, nA), complex) for p in flds for q in flds}
        for im in range(len(self.mstars)):
            Ua = A['U'][im].real
            Ub = B['U'][im].real.reshape(nB, -1)
            Gs = []
            for (ph, Tr) in Tens:
                Y = np.einsum('stx,atx->asx', Tr, Ua)
                Gs.append(ph * (Ub @ Y.reshape(nA, -1).T))
            for ip, p in enumerate(flds):
                for iq, q in enumerate(flds):
                    num[(p, q)] += Gs[ip].conj() * Gs[iq]
        D = self._den(l)
        jA, jB = A['j'], B['j']
        tri = (np.abs(jB[:, None] - jA[None, :]) <= l + 1e-9) & (jA[None, :] + jB[:, None] >= l - 1e-9)
        safe = (D > 1e-300) & tri
        out = {}
        resid = 0.0
        Dsafe = np.where(safe, D, 1.0) * (2 * l + 1)
        for key, nm in num.items():
            out[key] = np.where(safe, nm / Dsafe, 0.0)
            if key[0] == key[1]:
                resid = max(resid, float(np.max(np.where(~safe, np.abs(nm), 0.0))))
        r = (flds, out, resid)
        self.coef = {k: v for k, v in self.coef.items() if k[0] == l}   # keep only current l
        self.coef[ck] = r
        return r


    # ---- kernel evaluation with shell regularisation --------------------------------------
    def pair_weights(self):
        """Occupation-weighted (type1, type2) masks and eps for (b, a) pairs.
        type1: E_a>0>E_b  -> h(-w) = -1/(eps + i w);  type2: E_a<0<E_b -> -1/(eps - i w)."""
        A, B = self.modes[self.ta], self.modes[self.tb]
        Ea, Eb = A['E'][None, :], B['E'][:, None]
        n0 = self.n0
        za, zb = (Ea == 0), (Eb == 0)
        pa = np.where(za, 1 - n0, (Ea > 0).astype(float))   # weight alpha counts as 'positive' (empty)
        ma = np.where(za, n0, (Ea < 0).astype(float))
        pb = np.where(zb, 1 - n0, (Eb > 0).astype(float))
        mb = np.where(zb, n0, (Eb < 0).astype(float))
        w1 = pa * mb
        w2 = ma * pb
        both0 = za & zb
        w1 = np.where(both0, 0.0, w1); w2 = np.where(both0, 0.0, w2)
        eps = np.abs(Ea) + np.abs(Eb)
        return w1, w2, eps, za | zb

    def kernel(self, l, omegas, keys=None, nfit=6, fit_frac=0.5, alpha=None,
               return_diag=False, chunk=256):
        """Regularised K^{pq}_l(w) for w in omegas (real frequencies).
        keys: list of (p,q) component pairs (default all).  Returns (fields, {key: K(w)}[, diag]).
        Regularisation: K = [pairs with a zero mode] + sum_{shells j<=Jeff}(S_j - alpha)
                            + tail + alpha * zeta(0, j0 + 1/2),
        tail from a least-squares fit S_j - alpha = sum_{n=1}^{nfit} a_n (ell^2 + w^2/4)^{-n},
        ell = j + 1/2, on the upper fit_frac of the shells (alpha fitted unless given)."""
        import scipy.sparse as sps
        flds = None if keys is None else sorted({k for kk in keys for k in kk})
        r = self.coefficients(l, flds)
        if r is None:
            return None
        fields, coef, resid = r
        A = self.modes[self.ta]
        w1, w2, eps, zm = self.pair_weights()
        om = np.atleast_1d(np.asarray(omegas, float))
        jA = A['j']
        nz = A['E'] != 0
        jvals = np.unique(jA[nz])
        j0 = jvals.min()
        Jeff = self.J - l - 1      # shells with complete j_b windows
        shells = jvals[jvals <= Jeff + 1e-9]
        ell = shells + 0.5
        sel = ell >= ell.min() + fit_frac * (ell.max() - ell.min())
        Lc = ell.max()
        keys = list(coef.keys()) if keys is None else keys
        out, diag = {}, {}
        for key in keys:
            c = coef[key]
            eta = ETA_FIELD[key[0]]
            cmax = np.max(np.abs(c)) if c.size else 0.0
            # sparse pair list
            bi, ai = np.nonzero((np.abs(c) > 1e-15 * cmax) & ((w1 + w2) > 0))
            cc = c[bi, ai] * eta
            c1, c2 = cc * w1[bi, ai], cc * w2[bi, ai]
            ep = eps[bi, ai]
            iszm = zm[bi, ai]
            shell_of = np.searchsorted(shells, jA[ai])
            inshell = (~iszm) & (shell_of < shells.size)
            inshell &= np.isclose(shells[np.minimum(shell_of, shells.size - 1)], jA[ai])
            Ind = sps.csr_matrix((np.ones(inshell.sum()), (shell_of[inshell], np.nonzero(inshell)[0])),
                                 shape=(shells.size, bi.size))
            K = np.zeros(om.size, complex)
            Sall = np.zeros((shells.size, om.size), complex)
            for s0 in range(0, om.size, chunk):
                wv = om[s0:s0 + chunk]
                D = 1.0 / (ep[:, None]**2 + wv[None, :]**2)
                T = (-(c1 + c2) * ep)[:, None] * D + 1j * (c1 - c2)[:, None] * wv[None, :] * D
                K[s0:s0 + chunk] = np.sum(T[iszm], axis=0)
                Sall[:, s0:s0 + chunk] = Ind @ T
            alk = alpha.get(key) if isinstance(alpha, dict) else alpha
            al, tail, fitres = _shell_tail(ell, Sall, om, sel, nfit, alk)
            Ssum = np.sum(Sall, axis=0) - shells.size * al
            K = K + Ssum + tail + al * (0.5 - (j0 + 0.5))        # zeta(0,a) = 1/2 - a
            out[key] = K
            if return_diag:
                diag[key] = dict(alpha=al, fitres=fitres, tail=tail, resid=resid,
                                 last_shell=Sall[-1] - al)
        return (fields, out, diag) if return_diag else (fields, out)


# ===========================================================================
# General (axisymmetric) engine
# ===========================================================================
class SectorData:
    """Fermion eigen-data on a common theta grid.
    theta, wq : nodes and weights for int_0^pi dtheta.
    sectors   : dict m -> (E (n,), U (n, nq, 4) complex), int dtheta u^dag u = 1.
    n0        : occupation assigned to exact zero modes (E == 0); the kernel is linear in it.
    info      : provenance dict."""

    def __init__(self, theta, wq, sectors, n0=0.5, info=None):
        self.theta, self.wq, self.sectors, self.n0 = theta, wq, sectors, n0
        self.info = info or {}


def monopole_sector_data(qM, Jmax, theta, wq, ms=None, n0=0.5):
    """Analytic flux-qM monopole (qM = 0: vacuum) Nambu eigen-data in the solver frame.
    Both Nambu blocks (particle t=0 -> c=0,2 ; hole t=1 -> c=1,3); modes with j <= Jmax."""
    x = np.cos(theta)
    s = np.sqrt(np.sin(theta))
    if ms is None:
        ms = range(-int(Jmax + 1), int(Jmax + 2))
    sectors = {}
    for m in ms:
        Es, Us = [], []
        for t in (0, 1):
            for md in monopole_block_modes(qM, m, t, Jmax, x):
                u = np.zeros((theta.size, 4), complex)
                u[:, 0 + t] = s * md['comps'][0]
                u[:, 2 + t] = s * md['comps'][1]
                Es.append(md['E']); Us.append(u)
        if Es:
            sectors[m] = (np.array(Es), np.array(Us))
    return SectorData(theta, wq, sectors, n0, dict(kind='monopole', qM=qM, Jmax=Jmax))


def fluct_basis(M, lmax, theta, fields=('tau', 'E', 'B', 's', 't'), c_shift=0):
    """Orthonormal fluctuation basis for J'-sector M on theta nodes.
    Returns list of (field, l, [(V4x4, f(theta))]) with 2 pi int sin |f|^2 = 1.
      tau, gn : N_l d^l_{M,0}               (l >= |M|)
      E, B    : vector harmonics grad Y / sqrt(l(l+1)), rhat x grad Y / sqrt(l(l+1))
      s       : dS'   ~ e^{iM phi} N_l d^l_{M+1-c, -c}
      t       : dS'^* ~ e^{iM phi} N_l d^l_{-M+1-c, -c}   (= conj of the s basis at -M)
    c = c_shift (charge-2 monopole-harmonic offset; c = qM for a flux-qM monopole in the
    north-regular gauge; any integer gives a complete L^2 basis)."""
    x = np.cos(theta)
    out = []
    for fld in fields:
        if fld in ('tau', 'gn'):
            for l in range(abs(M), lmax + 1):
                Nl = math.sqrt((2 * l + 1) / (4 * math.pi))
                f = Nl * wigner_d_table([l], M, 0, x=x)[0]
                out.append((fld, l, [(V_TAU if fld == 'tau' else V_GN, f)]))
        elif fld in ('E', 'B'):
            for l in range(max(1, abs(M)), lmax + 1):
                Nl = math.sqrt((2 * l + 1) / (4 * math.pi))
                dp = wigner_d_table([l], M, 1, x=x)[0]
                dm = wigner_d_table([l], M, -1, x=x)[0]
                if fld == 'E':
                    terms = [(V_TH, Nl * (dm - dp) / 2), (V_PH, -1j * Nl * (dp + dm) / 2)]
                else:
                    terms = [(V_TH, 1j * Nl * (dp + dm) / 2), (V_PH, Nl * (dm - dp) / 2)]
                out.append((fld, l, terms))
        elif fld in ('s', 't'):
            a = (M + 1 - c_shift) if fld == 's' else (-M + 1 - c_shift)
            b = -c_shift
            for l in range(int(max(abs(a), abs(b))), lmax + 1):
                Nl = math.sqrt((2 * l + 1) / (4 * math.pi))
                f = Nl * wigner_d_table([l], a, b, x=x)[0]
                out.append((fld, l, [(V_S if fld == 's' else V_T, f)]))
        else:
            raise ValueError(fld)
    return out


def regulator_gauss(E, Lam):
    """Per-propagator spectral regulator exp(-E^2/(2 Lam^2)) (pair weight exp(-(Ea^2+Eb^2)/2Lam^2))."""
    return np.exp(-0.5 * (np.asarray(E) / Lam)**2)


def bubble_M(data, M, basis, omegas, Lam=None, reg=regulator_gauss, emax=None, complex_freq=False):
    r"""Kernel K_{Bq,Ap}(M, w), per Nambu doublet (overall prefactor 1):
        K = sum_m sum_{a in m, b in m+M} h_ab(-w) eta_B conj(G^B_ba) G^A_ba R(E_a) R(E_b),
        G^A_ba = int dth b_A(th) u_b^dag V_A u_a,  h(-w) = -1/(eps + i w) (Ea>0>Eb), -1/(eps - i w) (Ea<0<Eb).
    omegas: real frequencies (complex_freq=True allows complex w, e.g. w = -i E for spectra).
    Lam: spectral regulator scale (None: sharp finite mode set).  emax: drop |E| > emax.
    Returns (K (n_w, n_b, n_b), diagnostics)."""
    om = np.atleast_1d(np.asarray(omegas, complex if complex_freq else float))
    wq = data.wq
    nb = len(basis)
    eta = np.array([-1.0 if b[0] == 'tau' else 1.0 for b in basis])
    Vt = []
    for (fld, l, terms) in basis:
        T = np.zeros((wq.size, 4, 4), complex)
        for (V, f) in terms:
            T += (wq * f)[:, None, None] * V[None, :, :]
        Vt.append(T)
    K = np.zeros((om.size, nb, nb), complex)
    n0 = data.n0
    npairs = 0
    for m, (Ea, Ua) in data.sectors.items():
        if (m + M) not in data.sectors:
            continue
        Eb, Ub = data.sectors[m + M]
        if emax is not None:
            ka, kb = np.abs(Ea) <= emax, np.abs(Eb) <= emax
            Ea, Ua, Eb, Ub = Ea[ka], Ua[ka], Eb[kb], Ub[kb]
        if Ea.size == 0 or Eb.size == 0:
            continue
        na, nbm = Ea.size, Eb.size
        Ubc = Ub.conj().reshape(nbm, -1)
        G = np.empty((nb, nbm, na), complex)
        for ip, T in enumerate(Vt):
            Y = np.einsum('xst,axt->axs', T, Ua)
            G[ip] = Ubc @ Y.reshape(na, -1).T
        za, zb = Ea == 0, Eb == 0
        pa = np.where(za, 1 - n0, (Ea > 0) * 1.0)[None, :]; ma = np.where(za, n0, (Ea < 0) * 1.0)[None, :]
        pb = np.where(zb, 1 - n0, (Eb > 0) * 1.0)[:, None]; mb = np.where(zb, n0, (Eb < 0) * 1.0)[:, None]
        w1 = pa * mb; w2 = ma * pb
        both0 = za[None, :] & zb[:, None]
        w1 = np.where(both0, 0.0, w1); w2 = np.where(both0, 0.0, w2)
        eps = np.abs(Ea)[None, :] + np.abs(Eb)[:, None]
        rr = (reg(Eb, Lam)[:, None] * reg(Ea, Lam)[None, :]) if Lam is not None else np.ones_like(eps)
        bi, ai = np.nonzero(((w1 + w2) * rr) > 0)
        npairs += bi.size
        Gp = G[:, bi, ai].T                      # (npair, nb)
        e = eps[bi, ai]; r_ = rr[bi, ai]
        c1 = w1[bi, ai] * r_; c2 = w2[bi, ai] * r_
        Gl = Gp.conj() * eta[None, :]
        for iw, wv in enumerate(om):
            hw = c1 * (-1.0 / (e + 1j * wv)) + c2 * (-1.0 / (e - 1j * wv))
            K[iw] += (Gl * hw[:, None]).T @ Gp
    return K, dict(npairs=npairs)


# ===========================================================================
# Parallel SO(3) validation driver (process pool; one BLAS thread per worker)
# ===========================================================================
_SO3_CACHE = {}


def _so3_worker(task):
    """task: dict(kind, qM, J, Lmax, ls, Ls).  Returns {l: contributions}.
    gauge: [E, B] parts of 1/2 (2l+1) (1/pi) int log(K_q/K_0);  gn: same for D;
    pair:  dict(vac=..., covariant=..., naive=..., ratio=...) (weight 2l+1, complex field)."""
    import os
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[v] = '1'
    kind, qM, J, Lmax, Ls = task['kind'], task['qM'], task['J'], task['Lmax'], task['Ls']
    key = (kind, qM, J, Lmax)
    kq = _SO3_CACHE.get(key)
    if kq is None:
        kq = SO3Kernels(qM, J, Lmax, kind)
        _SO3_CACHE.clear()
        _SO3_CACHE[key] = kq
    out = {}
    for l in task['ls']:
        if kind == 'gauge':
            Lsub = [L for L in Ls if L >= l]
            nodes, plans = outer_nodes(l * (l + 1), Lsub)
            _, K = kq.kernel(l, nodes, keys=[('tau', 'tau'), ('E', 'E'), ('B', 'B')], alpha=ALPHA_EXACT)
            KE = np.real(K[('tau', 'tau')] + K[('E', 'E')]); KB = np.real(K[('B', 'B')])
            fE = np.log(KE / vac_KE(l, nodes)); fB = np.log(KB / vac_KB(l, nodes))
            out[l] = {L: [0.5 * (2 * l + 1) * float(np.dot(w, fE[i])), 0.5 * (2 * l + 1) * float(np.dot(w, fB[i]))]
                      for L, (i, w) in zip(Lsub, plans)}
        elif kind == 'gn':
            Lsub = [L for L in Ls if L >= l]
            nodes, plans = outer_nodes(l * (l + 1), Lsub)
            _, K = kq.kernel(l, nodes, keys=[('D', 'D')], alpha=ALPHA_EXACT)
            f = np.log(np.real(K[('D', 'D')]) / vac_D(l, nodes))
            out[l] = {L: 0.5 * (2 * l + 1) * float(np.dot(w, f[i])) for L, (i, w) in zip(Lsub, plans)}
        elif kind == 'pair':
            rec = {}
            lam0 = l * (l + 1)
            Lsub0 = [L for L in Ls if L * (L + 1) >= lam0]
            n0, p0 = outer_nodes(lam0, Lsub0)
            f0 = np.log(vac_D(l, n0))
            rec['vac'] = {L: (2 * l + 1) * float(np.dot(w, f0[i])) for L, (i, w) in zip(Lsub0, p0)}
            if l >= qM:
                for sch, lamq in (('covariant', l * (l + 1) - qM * qM), ('naive', l * (l + 1))):
                    Lsubq = [L for L in Ls if L * (L + 1) >= lamq]
                    nq_, pq_ = outer_nodes(lamq, Lsubq)
                    _, K = kq.kernel(l, nq_, keys=[('P', 'P')], alpha=ALPHA_EXACT)
                    fq = np.log(np.real(K[('P', 'P')]))
                    rec[sch] = {L: (2 * l + 1) * float(np.dot(w, fq[i])) for L, (i, w) in zip(Lsubq, pq_)}
            out[l] = rec
    return out


def run_so3_parallel(kind, qM, J, Lmax, Ls, n_workers=12, ls=None):
    """Distribute l over worker processes (interleaved for load balance). Returns {l: contrib}."""
    from concurrent.futures import ProcessPoolExecutor
    lmin = 1 if kind == 'gauge' else 0
    ls = list(range(lmin, Lmax + 1)) if ls is None else list(ls)
    chunks = [ls[i::n_workers] for i in range(n_workers)]
    chunks = [c for c in chunks if c]
    res = {}
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        futs = [ex.submit(_so3_worker, dict(kind=kind, qM=qM, J=J, Lmax=Lmax, ls=c, Ls=list(Ls)))
                for c in chunks]
        for f in futs:
            res.update(f.result())
    return res


# ===========================================================================
# Line / endpoint eigen-data from hyqed_endpoint_solver
# ===========================================================================
def _sector_basis_eval(bas, theta):
    """Evaluate the solver's orthonormalised SectorBasis functions at arbitrary theta.
    Returns (ntheta, 4, N) with  int dtheta phi_n^dag phi_n' = delta (to quadrature accuracy)."""
    m, sigma, south = bas.m, bas.sigma, bas.south
    RN = hs.north_residue(m, sigma)
    RS = -hs.J4 @ south.C_residue(m, sigma)
    lamN, VN = np.linalg.eigh(RN)
    lamS, VS = np.linalg.eigh(RS)
    a0, b0 = bas.a0, bas.b0
    eN = hs._factor_exponents(lamN, a0)
    eS = hs._factor_exponents(lamS, b0)
    alpha, beta = a0 - 0.5, b0 - 0.5
    theta = np.asarray(theta, float)
    x = np.cos(theta)
    sh, ch = np.sin(theta / 2), np.cos(theta / 2)
    P, _ = hs.jacobi_orthonormal(bas.nb, alpha, beta, x, deriv=False)
    dN = sh[:, None] ** eN[None, :]
    dS = ch[:, None] ** eS[None, :]
    QN = np.einsum('ab,ib,cb->iac', VN, dN, VN)
    QS = np.einsum('ab,ib,cb->iac', VS, dS, VS)
    Q = QN @ QS
    pref = 2.0 ** (0.5 * (alpha + beta + 1)) * sh ** a0 * ch ** b0
    F = pref[:, None, None, None] * Q[:, :, :, None] * P.T[:, None, None, :]
    N = 4 * bas.nb
    F = F.reshape(theta.size, 4, N)
    Bt = sla.solve_triangular(bas.L, F.reshape(-1, N).T, lower=True).T.reshape(theta.size, 4, N)
    return Bt


def solver_sector_eigs(bas, pv, zero_modes=0, cluster_tol=1e-6):
    """Sign-resolved Galerkin eigenpairs of H_m: returns (E signed (N,), V (N,N) coefficient
    vectors in the orthonormal basis, |E|).  +-|E| clusters are rotated to diagonalise the
    Galerkin H; the `zero_modes` smallest |E| are set to exactly 0 (protected modes)."""
    res = hs.solve_sector(bas, pv, vectors=True, svd=(zero_modes > 0))
    V = res['V']; absE = res['absE'].copy()
    X = hs.apply_H(bas, pv)
    N = bas.N
    Gh = bas.B.reshape(-1, N).T @ X.reshape(-1, N)
    Gh = 0.5 * (Gh + Gh.conj().T)
    Hs = V.conj().T @ Gh @ V
    Vout = V.astype(complex).copy()
    E = np.empty(N)
    i = 0
    while i < N:
        j = i + 1
        while j < N and absE[j] - absE[j - 1] < cluster_tol * (1 + absE[j]):
            j += 1
        blk = Hs[i:j, i:j]
        ev, R = np.linalg.eigh(0.5 * (blk + blk.conj().T))
        Vout[:, i:j] = V[:, i:j] @ R
        E[i:j] = np.sign(ev) * absE[i:j]
        i = j
    if zero_modes:
        idx = np.argsort(np.abs(E))[:zero_modes]
        E[idx] = 0.0
    return E, Vout, absE


def solver_sector_data(prof, south, ms, nb_of_m, theta, wq, sigma=None, zero_modes=None,
                       emax=None, nq_of_m=None, n0=0.5, check=True):
    """Eigen-data of the HYQED solver Hamiltonian on a common theta grid.
    prof: solver profile object (.values(theta)); south: hs.SouthBC; ms: sectors (both signs);
    nb_of_m(m): polynomials per component; emax: keep |E| <= emax (trust window);
    zero_modes: {|m|: n} protected modes."""
    sigma = hs.SIGMA_STAR if sigma is None else sigma
    zero_modes = zero_modes or {}
    sectors, diag = {}, {}
    for m in ms:
        nb = nb_of_m(m)
        nq = nq_of_m(m) if nq_of_m else max(3 * nb, 120)
        bas = hs.SectorBasis(m, nb, nq, south, sigma)
        pv = prof.values(bas.theta)
        nz = zero_modes.get(abs(m), 0)
        E, V, absE = solver_sector_eigs(bas, pv, nz)
        keep = np.ones(E.size, bool) if emax is None else (np.abs(E) <= emax)
        Phi = _sector_basis_eval(bas, theta)               # (nth, 4, N)
        U = np.einsum('xcn,na->axc', Phi, V[:, keep])      # (nmode, nth, 4)
        if check:
            nrm = np.einsum('x,axc->a', wq, np.abs(U)**2)
            diag[m] = dict(norm_err=float(np.max(np.abs(nrm - 1))) if nrm.size else 0.0,
                           nkeep=int(keep.sum()), Emin=float(np.min(np.abs(E))))
        sectors[m] = (E[keep], U)
    return SectorData(theta, wq, sectors, n0, dict(kind='solver', south=repr(south), diag=diag))


# ===========================================================================
# Regularised kernel in a general background and gauge-projected log det
# ===========================================================================
def _cD_cont(l, w):
    """Analytic continuation of calD_l(w) to complex w."""
    w = np.asarray(w, complex)
    z1 = (1 + l + 1j * w) / 2
    z2 = (1 + l - 1j * w) / 2
    return np.exp(sp.loggamma(z1) + sp.loggamma(z2) - sp.loggamma(z1 + 0.5) - sp.loggamma(z2 + 0.5)) / 16.0


def vacuum_exact_matrix(basis, omegas):
    """Conformal vacuum kernel in a fluct_basis basis (c_shift = 0 for s,t), normalised like
    bubble_M (per Nambu doublet: gauge fields count both Nambu blocks -> 2x per flavor; pairing
    and gn fields 1x).  omegas may be complex (analytic continuation)."""
    om = np.atleast_1d(np.asarray(omegas, complex))
    nb = len(basis)
    K = np.zeros((om.size, nb, nb), complex)
    idx = {(b[0], b[1]): i for i, b in enumerate(basis)}
    for (f, l), i in idx.items():
        L2 = l * (l + 1)
        if f == 'B':
            K[:, i, i] = 2 * 0.5 * (l * l + om**2) * _cD_cont(l - 1, om)
        elif f == 'E':
            KE = 2 * 0.5 * (L2 + om**2) * _cD_cont(l, om)
            Ktt = KE * L2 / (L2 + om**2)
            K[:, i, i] = Ktt * om**2 / L2
            if ('tau', l) in idx:
                it = idx[('tau', l)]
                K[:, it, i] = 1j * om * Ktt / math.sqrt(L2)
                K[:, i, it] = -1j * om * Ktt / math.sqrt(L2)
        elif f == 'tau':
            if l > 0:
                KE = 2 * 0.5 * (L2 + om**2) * _cD_cont(l, om)
                K[:, i, i] = KE * L2 / (L2 + om**2)
        elif f in ('s', 't', 'gn'):
            if l == 0:   # w^2 calD_{-1}(w) -> Gamma(1+iw/2)Gamma(1-iw/2) / (4 Gamma((1+iw)/2) Gamma((1-iw)/2))
                z = 1j * om / 2
                K[:, i, i] = np.exp(sp.loggamma(1 + z) + sp.loggamma(1 - z) - sp.loggamma(0.5 + z) - sp.loggamma(0.5 - z)) / 4.0
            else:
                K[:, i, i] = (l * l + om**2) * _cD_cont(l - 1, om)
    return K


def regularised_kernel(data, vac, M, basis, omegas, Lams, richardson=True, **kw):
    """K_X = K_vac^exact + [K_X^Lam - K_vac^Lam] for each Lam in Lams, optionally Richardson-
    extrapolated in 1/Lam (K^Lam = K + a/Lam + b/Lam^2 + ...).  Returns (K_extrap, [K_Lam])."""
    Kex = vacuum_exact_matrix(basis, omegas)
    per = []
    for Lam in Lams:
        KX, _ = bubble_M(data, M, basis, omegas, Lam=Lam, **kw)
        K0, _ = bubble_M(vac, M, basis, omegas, Lam=Lam, **kw)
        per.append(Kex + KX - K0)
    if richardson and len(Lams) > 1:
        x = 1.0 / np.asarray(Lams, float)
        X = np.stack([x**k for k in range(len(Lams))], 1)
        W = np.linalg.inv(X)[0]
        Kr = sum(W[i] * per[i] for i in range(len(Lams)))
    else:
        Kr = per[-1]
    return Kr, per


def gauge_orbit_matrix(basis, M, omega, theta, wq, Sprime=None):
    """R: lambda = Y_{lM} e^{-i w tau} (for each tau-basis l) -> field coefficients:
    tau: -i w ; E: sqrt(l(l+1)) ; s: <b_s|2i S' Y> ; t: <b_t|-2i S'^* Y> (projections).
    Sprime: complex S'(theta) = H e^{i chi} on the grid (None for S = 0)."""
    idx = {(b[0], b[1]): i for i, b in enumerate(basis)}
    ltau = sorted(b[1] for b in basis if b[0] == 'tau')
    R = np.zeros((len(basis), len(ltau)), complex)
    x = np.cos(theta)
    for k, l in enumerate(ltau):
        R[idx[('tau', l)], k] = -1j * omega
        if ('E', l) in idx:
            R[idx[('E', l)], k] = math.sqrt(l * (l + 1))
        if Sprime is not None:
            Y = math.sqrt((2 * l + 1) / (4 * math.pi)) * wigner_d_table([l], M, 0, x=x)[0]
            for i, b in enumerate(basis):
                if b[0] in ('s', 't'):
                    f = b[2][0][1]
                    g = (2j * Sprime) if b[0] == 's' else (-2j * np.conj(Sprime))
                    R[i, k] = 2 * math.pi * np.sum(wq * np.sin(theta) * np.conj(f) * g * Y)
    return R


def gauge_projected_logdet(K, R):
    """log det(Q^dag K Q) - log det(R^dag R), Q orthonormal basis of range(R)^perp.
    Always returns the 3-tuple (value, ward = |K R|/(|K||R|), sign of det).
    If R is None or has no columns (no gauge orbit), returns (log|det K_h|, 0.0, sign)."""
    if R is None or np.asarray(R).ndim < 2 or np.asarray(R).shape[1] == 0:
        Kh = 0.5 * (K + K.conj().T)
        s0, l0 = np.linalg.slogdet(Kh)
        return l0, 0.0, s0
    Qf, _ = np.linalg.qr(R, mode='complete')
    r = np.linalg.matrix_rank(R)
    Q = Qf[:, r:]
    Kp = Q.conj().T @ K @ Q
    Kp = 0.5 * (Kp + Kp.conj().T)
    s1, l1 = np.linalg.slogdet(Kp)
    s2, l2 = np.linalg.slogdet(R.conj().T @ R)
    ward = np.linalg.norm(K @ R) / (np.linalg.norm(K) * np.linalg.norm(R))
    return l1 - l2, ward, s1


def coulomb_kernel(K, basis, M):
    """Coulomb-gauge restriction for spectra: drop E modes (and a_tau at l = 0 when M = 0)."""
    keep = [i for i, b in enumerate(basis) if not (b[0] == 'E' or (b[0] == 'tau' and b[1] == 0))]
    return K[..., keep, :][..., :, keep], [basis[i] for i in keep]



# ===========================================================================
# Store-mode SO(3) runs: log K_l(w) on fixed panel grids, for arbitrary outer regulators
# ===========================================================================
def panel_grid(wmax, ng=10):
    """Gauss-Legendre panel nodes/weights on [0, wmax] (breaks as in _panels)."""
    gx, gw = np.polynomial.legendre.leggauss(ng)
    br = _panels(wmax)
    xs, ws = [], []
    for a, b in zip(br[:-1], br[1:]):
        xs.append(0.5 * (b - a) * gx + 0.5 * (a + b)); ws.append(0.5 * (b - a) * gw)
    return np.concatenate(xs), np.concatenate(ws)


def _so3_store_worker(task):
    import os
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[v] = '1'
    kind, qM, J, Lmax = task['kind'], task['qM'], task['J'], task['Lmax']
    key = (kind, qM, J, Lmax)
    kq = _SO3_CACHE.get(key)
    if kq is None:
        kq = SO3Kernels(qM, J, Lmax, kind)
        _SO3_CACHE.clear()
        _SO3_CACHE[key] = kq
    out = {}
    for l in task['ls']:
        lam = l * (l + 1) - (qM * qM if kind == 'pair' else 0)
        wmax = math.sqrt(max(Lmax * (Lmax + 1) - lam, 0.0)) + 1.0
        nodes, wts = panel_grid(wmax)
        if kind == 'gauge':
            _, K = kq.kernel(l, nodes, keys=[('tau', 'tau'), ('E', 'E'), ('B', 'B')], alpha=ALPHA_EXACT)
            out[l] = dict(w=nodes.tolist(), wt=wts.tolist(),
                          logKE=np.log(np.real(K[('tau', 'tau')] + K[('E', 'E')])).tolist(),
                          logKB=np.log(np.real(K[('B', 'B')])).tolist())
        elif kind == 'gn':
            _, K = kq.kernel(l, nodes, keys=[('D', 'D')], alpha=ALPHA_EXACT)
            out[l] = dict(w=nodes.tolist(), wt=wts.tolist(), logK=np.log(np.real(K[('D', 'D')])).tolist())
        elif kind == 'pair':
            if l < qM:
                continue
            _, K = kq.kernel(l, nodes, keys=[('P', 'P')], alpha=ALPHA_EXACT)
            out[l] = dict(w=nodes.tolist(), wt=wts.tolist(), logK=np.log(np.real(K[('P', 'P')])).tolist())
    return out


def run_so3_store(kind, qM, J, Lmax, n_workers=12):
    from concurrent.futures import ProcessPoolExecutor
    lmin = 1 if kind == 'gauge' else 0
    ls = list(range(lmin, Lmax + 1))
    chunks = [ls[i::n_workers] for i in range(n_workers)]
    res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_so3_store_worker, dict(kind=kind, qM=qM, J=J, Lmax=Lmax, ls=c)) for c in chunks if c]
        for f in futs:
            res.update(f.result())
    return res


def taper(x, x0=0.5):
    """Smooth (C-infinity) outer regulator: 1 for x <= x0, 0 for x >= 1."""
    x = np.asarray(x, float)
    t = np.clip((1.0 - x) / (1.0 - x0), 0.0, 1.0)
    with np.errstate(divide='ignore', over='ignore'):
        a = np.where(t > 0, np.exp(-1.0 / np.where(t > 0, t, 1)), 0.0)
        b = np.where(t < 1, np.exp(-1.0 / np.where(t < 1, 1 - t, 1)), 0.0)
    return np.where(t >= 1, 1.0, np.where(t <= 0, 0.0, a / (a + b)))


def tapered_sum(store, lam_of_l, deg_of_l, Lo, field='logK', vac_fn=None, x0=0.5, sharp=False):
    """sum_l deg(l) (1/pi) int_0^inf dw W((lam_l + w^2)/Lo^2) [f_l(w) - log vac_fn(l, w)]."""
    tot = 0.0
    for l, d in store.items():
        l = int(l)
        w = np.asarray(d['w']); wt = np.asarray(d['wt'])
        f = np.asarray(d[field])
        if vac_fn is not None:
            f = f - np.log(vac_fn(l, w))
        x = (lam_of_l(l) + w**2) / Lo**2
        W = (x <= 1.0) * 1.0 if sharp else taper(x, x0)
        tot += deg_of_l(l) * np.dot(wt, W * f) / math.pi
    return tot


# ===========================================================================
# Faster engine: G computed once (real arithmetic when possible), many regulators/frequencies
# ===========================================================================
def _phase_real(T):
    """Write T = ph * Tr with Tr real if possible; returns (ph, Tr) or (1, T)."""
    k = np.unravel_index(np.argmax(np.abs(T)), T.shape)
    if abs(T[k]) == 0:
        return 1.0, T.real.copy()
    ph = T[k] / abs(T[k])
    Tr = T / ph
    if np.max(np.abs(Tr.imag)) <= 1e-13 * np.max(np.abs(Tr)):
        return ph, Tr.real.copy()
    return 1.0, T


def bubble_multi(data, M, basis, omegas, Lams=(None,), reg=regulator_gauss, emax=None):
    r"""Same kernel as bubble_M, for several regulators at once (G computed once per sector).
    Lams: list of Lam values (None = no regulator).  omegas may be complex.
    Returns K (n_Lam, n_w, n_b, n_b)."""
    om = np.atleast_1d(np.asarray(omegas, complex))
    wq = data.wq
    nb = len(basis)
    eta = np.array([-1.0 if b[0] == 'tau' else 1.0 for b in basis])
    Ts = []
    for (fld, l, terms) in basis:
        T = np.zeros((wq.size, 4, 4), complex)
        for (V, f) in terms:
            T += (wq * f)[:, None, None] * V[None, :, :]
        Ts.append(_phase_real(T))
    K = np.zeros((len(Lams), om.size, nb, nb), complex)
    n0 = data.n0
    for m, (Ea, Ua) in data.sectors.items():
        if (m + M) not in data.sectors:
            continue
        Eb, Ub = data.sectors[m + M]
        if emax is not None:
            ka, kb = np.abs(Ea) <= emax, np.abs(Eb) <= emax
            Ea, Ua, Eb, Ub = Ea[ka], Ua[ka], Eb[kb], Ub[kb]
        if Ea.size == 0 or Eb.size == 0:
            continue
        realU = (np.max(np.abs(Ua.imag)) == 0) and (np.max(np.abs(Ub.imag)) == 0)
        na, nbm = Ea.size, Eb.size
        if realU:
            Uar, Ubr = Ua.real, Ub.real.reshape(nbm, -1)
        Ubc = Ub.conj().reshape(nbm, -1)
        G = np.empty((nb, nbm, na), complex)
        for ip, (ph, Tr) in enumerate(Ts):
            if realU and np.isrealobj(Tr):
                Y = np.einsum('xst,axt->axs', Tr, Uar)
                G[ip] = ph * (Ubr @ Y.reshape(na, -1).T)
            else:
                Y = np.einsum('xst,axt->axs', ph * Tr, Ua)
                G[ip] = Ubc @ Y.reshape(na, -1).T
        za, zb = Ea == 0, Eb == 0
        pa = np.where(za, 1 - n0, (Ea > 0) * 1.0)[None, :]; ma = np.where(za, n0, (Ea < 0) * 1.0)[None, :]
        pb = np.where(zb, 1 - n0, (Eb > 0) * 1.0)[:, None]; mb = np.where(zb, n0, (Eb < 0) * 1.0)[:, None]
        w1 = pa * mb; w2 = ma * pb
        both0 = za[None, :] & zb[:, None]
        w1 = np.where(both0, 0.0, w1); w2 = np.where(both0, 0.0, w2)
        eps = np.abs(Ea)[None, :] + np.abs(Eb)[:, None]
        bi, ai = np.nonzero((w1 + w2) > 0)
        Gp = G[:, bi, ai].T
        e = eps[bi, ai]
        Gl = Gp.conj() * eta[None, :]
        for iL, Lam in enumerate(Lams):
            r_ = (reg(Eb[bi], Lam) * reg(Ea[ai], Lam)) if Lam is not None else np.ones(bi.size)
            c1 = w1[bi, ai] * r_; c2 = w2[bi, ai] * r_
            for iw, wv in enumerate(om):
                hw = c1 * (-1.0 / (e + 1j * wv)) + c2 * (-1.0 / (e - 1j * wv))
                K[iL, iw] += (Gl * hw[:, None]).T @ Gp
    return K


def regularised_kernel_multi(data, vac, M, basis, omegas, Lams, nrich=None, emax=None):
    """K_X = K_vac^exact + K_X^Lam - K_vac^Lam for all Lam; Richardson in 1/Lam using the last
    nrich values (default all).  Returns (K_rich (n_w,nb,nb), K_per (n_Lam, n_w, nb, nb))."""
    Kex = vacuum_exact_matrix(basis, omegas)
    KX = bubble_multi(data, M, basis, omegas, Lams, emax=emax)
    K0 = bubble_multi(vac, M, basis, omegas, Lams, emax=emax)
    per = Kex[None] + KX - K0
    nrich = nrich or len(Lams)
    if nrich > 1:
        x = 1.0 / np.asarray(Lams[-nrich:], float)
        X = np.stack([x**k for k in range(nrich)], 1)
        W = np.linalg.inv(X)[0]
        Kr = np.tensordot(W, per[-nrich:], axes=1)
    else:
        Kr = per[-1]
    return Kr, per


def gauge_orbit_general(basis, M, omega, theta, wq, lam_funcs, Sprime=None):
    """R columns for gauge parameters lam(theta) e^{iM phi} e^{-i w tau} given on the grid
    (list of arrays).  Components by L^2 projection onto the basis:
      tau: <b|-i w lam>,  E/B: <b_vec|grad lam>,  s: <b|2i S' lam>,  t: <b|-2i S'^* lam>.
    grad lam in the orthonormal frame: (d_th lam, i M lam / sin th) (numerical derivative via
    the d-function expansion is avoided: d_th lam supplied by finite differences on the grid)."""
    nb = len(basis)
    R = np.zeros((nb, len(lam_funcs)), complex)
    s = np.sin(theta)
    for k, (lam, dlam) in enumerate(lam_funcs):
        for i, (fld, l, terms) in enumerate(basis):
            if fld == 'tau':
                f = terms[0][1]
                R[i, k] = 2 * math.pi * np.sum(wq * s * np.conj(f) * (-1j * omega) * lam)
            elif fld in ('E', 'B'):
                # terms: [(V_TH, f_th), (V_PH, f_ph)] ; inner product with (dlam, iM lam/sin)
                f_th, f_ph = terms[0][1], terms[1][1]
                R[i, k] = 2 * math.pi * np.sum(wq * s * (np.conj(f_th) * dlam + np.conj(f_ph) * (1j * M * lam / s)))
            elif fld in ('s', 't') and Sprime is not None:
                f = terms[0][1]
                g = (2j * Sprime) if fld == 's' else (-2j * np.conj(Sprime))
                R[i, k] = 2 * math.pi * np.sum(wq * s * np.conj(f) * g * lam)
    return R



def bubble_grouped(data, M, basis, omegas, Lams=(None,), reg=regulator_gauss, emax=None, rtol=1e-10):
    """As bubble_multi, but pairs with (numerically) equal pair energy eps and equal type are
    pre-summed once per regulator, so many (complex) frequencies are cheap.  Efficient for
    degenerate spectra (vacuum, monopole, straight line).  Returns K (n_Lam, n_w, nb, nb)."""
    om = np.atleast_1d(np.asarray(omegas, complex))
    wq = data.wq
    nb = len(basis)
    eta = np.array([-1.0 if b[0] == 'tau' else 1.0 for b in basis])
    Ts = []
    for (fld, l, terms) in basis:
        T = np.zeros((wq.size, 4, 4), complex)
        for (V, f) in terms:
            T += (wq * f)[:, None, None] * V[None, :, :]
        Ts.append(_phase_real(T))
    K = np.zeros((len(Lams), om.size, nb, nb), complex)
    n0 = data.n0
    for m, (Ea, Ua) in data.sectors.items():
        if (m + M) not in data.sectors:
            continue
        Eb, Ub = data.sectors[m + M]
        if emax is not None:
            ka, kb = np.abs(Ea) <= emax, np.abs(Eb) <= emax
            Ea, Ua, Eb, Ub = Ea[ka], Ua[ka], Eb[kb], Ub[kb]
        if Ea.size == 0 or Eb.size == 0:
            continue
        realU = (np.max(np.abs(Ua.imag)) == 0) and (np.max(np.abs(Ub.imag)) == 0)
        na, nbm = Ea.size, Eb.size
        Ubc = Ub.conj().reshape(nbm, -1)
        G = np.empty((nb, nbm, na), complex)
        for ip, (ph, Tr) in enumerate(Ts):
            if realU and np.isrealobj(Tr):
                Y = np.einsum('xst,axt->axs', Tr, Ua.real)
                G[ip] = ph * (Ub.real.reshape(nbm, -1) @ Y.reshape(na, -1).T)
            else:
                Y = np.einsum('xst,axt->axs', ph * Tr, Ua)
                G[ip] = Ubc @ Y.reshape(na, -1).T
        za, zb = Ea == 0, Eb == 0
        pa = np.where(za, 1 - n0, (Ea > 0) * 1.0)[None, :]; ma = np.where(za, n0, (Ea < 0) * 1.0)[None, :]
        pb = np.where(zb, 1 - n0, (Eb > 0) * 1.0)[:, None]; mb = np.where(zb, n0, (Eb < 0) * 1.0)[:, None]
        w1 = pa * mb; w2 = ma * pb
        both0 = za[None, :] & zb[:, None]
        w1 = np.where(both0, 0.0, w1); w2 = np.where(both0, 0.0, w2)
        eps = np.abs(Ea)[None, :] + np.abs(Eb)[:, None]
        for typ, wt in ((1, w1), (2, w2)):
            bi, ai = np.nonzero(wt > 0)
            if bi.size == 0:
                continue
            e = eps[bi, ai]
            key = np.round(e / rtol) * rtol
            order = np.argsort(key, kind='stable')
            bi, ai, e, key = bi[order], ai[order], e[order], key[order]
            starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1, [key.size]])
            Gp = G[:, bi, ai].T
            Gl = Gp.conj() * eta[None, :]
            ww = wt[bi, ai]
            for iL, Lam in enumerate(Lams):
                r_ = ww * ((reg(Eb[bi], Lam) * reg(Ea[ai], Lam)) if Lam is not None else 1.0)
                for g0, g1 in zip(starts[:-1], starts[1:]):
                    C = (Gl[g0:g1] * r_[g0:g1, None]).T @ Gp[g0:g1]
                    eg = e[g0]
                    hw = (-1.0 / (eg + 1j * om)) if typ == 1 else (-1.0 / (eg - 1j * om))
                    K[iL] += hw[:, None, None] * C[None]
    return K


def regularised_kernel_grouped(data, vac, M, basis, omegas, Lams, nrich=None, emax=None):
    """Grouped version of regularised_kernel_multi (same outputs)."""
    Kex = vacuum_exact_matrix(basis, omegas)
    KX = bubble_grouped(data, M, basis, omegas, Lams, emax=emax)
    K0 = bubble_grouped(vac, M, basis, omegas, Lams, emax=emax)
    per = Kex[None] + KX - K0
    nrich = nrich or len(Lams)
    if nrich > 1:
        x = 1.0 / np.asarray(Lams[-nrich:], float)
        X = np.stack([x**k for k in range(nrich)], 1)
        W = np.linalg.inv(X)[0]
        Kr = np.tensordot(W, per[-nrich:], axes=1)
    else:
        Kr = per[-1]
    return Kr, per
