#!/usr/bin/env python3
"""Punctured-sphere Dirac problem with a charge-two pairing field (HYQED endpoints), cylinder frame, staggered lattice.

One 4-component block per Dirac pair (the pair block (psi_1, psi_2^c)) or per Takagi flavor (eta, eta^c): spin (u, v) x
Nambu (tau_3 = +1 charge +1, tau_3 = -1 charge -1).  Channel m in Z (rotating frame that removes the winding of the
pairing field):
    H_m = -i s1 d/drho + s2 K_m(rho) + s3 t1 S(rho),   K_m = m + (1/2 - A(rho)) t3,   (H_m - mu Omega t3) chi = E Omega chi,
Omega = 1/cosh rho, S = H_pairing * sin(vartheta) (-> s* at the puncture rho -> -inf, -> 0 at the smooth pole rho -> +inf),
A -> 1/2 at the puncture, A -> 0 at the smooth pole.  Zero-energy tails:  chi' = [s3 K - s2 t1 S] chi.
At the puncture (A = 1/2, S = s*): decaying tails are the +M_m eigenvectors of  m s3 - s* s2 t1,  M_m = sqrt(m^2 + s*^2):
    standard paired domain:  v = -i ((M_m - m)/s*) t1 u at the puncture (m = 0: v_1 = -i u_2, v_2 = -i u_1), i.e. the
    s2 t1 = -1 components; at a far puncture (line) v = +i ((M_m + m)/s*) t1 u.
Per-component 'theta' conditions v_tau = i tan(theta_tau/2) u_tau; only theta = +-pi/2 are conformal at s* != 0
(they are the one-alternate-real-channel domains U_+-); any theta at s* = 0.
Real form: v = i vt makes the block real symmetric with half bandwidth 2 in the ordering
(u1(n), u2(n), vt1(n+1/2), vt2(n+1/2), ...).  Generalized problem H x = E W x, W = Omega, solved as W^-1/2 H W^-1/2."""
from __future__ import annotations
import numpy as np
from scipy.linalg import eig_banded

BIG = 1.0e6      # decoupled penalty for removed components (they carry no couplings, so they are exact removals)


class NambuSphere:
    def __init__(self, L=10.0, h=0.02):
        self.L = float(L); self.h = float(h)
        self.N = int(round(2 * L / h))
        self.rho_u = -L + self.h * np.arange(self.N + 1)
        self.rho_v = -L + self.h * (np.arange(self.N) + 0.5)
        self.Om_u = 1 / np.cosh(self.rho_u); self.Om_v = 1 / np.cosh(self.rho_v)
        self.M = 4 * self.N + 2
        # index helpers
        self.iu = lambda n, t: 4 * n + t            # t = 0, 1 for tau_3 = +1, -1
        self.iv = lambda n, t: 4 * n + 2 + t        # v at n + 1/2
        w = np.empty(self.M); w[0::4] = self.Om_u; w[1::4] = self.Om_u; w[2::4] = self.Om_v; w[3::4] = self.Om_v
        self.wgt = w

    # ---------- wall matrices ----------
    @staticmethod
    def wall_matrix(spec, m, side, s_star, h=0.0):
        """Ghost relation vt_ghost = Mt u_boundary (real 2x2), or None entries for 'remove u' (per component), given
        spec in {('paired',), ('theta', (th1, th2)), ('regular',), ('free',)}.  Returns (Mt, remove_u list, natural list)."""
        kind = spec[0]
        if kind == "paired":
            Mm = np.hypot(m, s_star)
            c = (Mm - m) / s_star if side == "L" else (Mm + m) / s_star
            sign = -1.0 if side == "L" else 1.0     # decaying tails: left vt = -((M-m)/s) t1 u, right vt = +((M+m)/s) t1 u
            if c > 200:                      # stiff: u ~ 0
                return None, [0, 1], []
            if c < 1 / 200:                  # vt ~ 0
                return None, [], [0, 1]
            return sign * c * np.array([[0.0, 1.0], [1.0, 0.0]]), [], []
        if kind == "theta":
            th = spec[1]; Mt = np.zeros((2, 2)); rem = []; nat = []
            tt = [np.tan(x / 2) for x in th]
            if s_star is not None and s_star > 0 and m == 0 and abs(abs(tt[0]) - 1) < 1e-12 and abs(tt[1] - tt[0]) < 1e-12:
                # unpaired conditions U_+- (v = +-i u) at nonzero pairing: in the Majorana sector sigma the local solution is
                # exp(-s xi rho), xi = t sigma; the ghost v sits half a site outside the wall, so the relation carries the
                # factor exp(c s t sigma h/2), c = +1 (left wall) / -1 (right wall).  In the component basis:
                t = tt[0]; c = 1.0 if side == "L" else -1.0
                ch = np.cosh(s_star * h / 2); sh = np.sinh(s_star * h / 2)
                return np.array([[t * ch, c * sh], [c * sh, t * ch]]), rem, nat
            for k in range(2):
                if abs(tt[k]) > 200: rem.append(k)
                else: Mt[k, k] = tt[k]
            return Mt, rem, nat
        if kind == "regular":
            # kill the growing tail per component from the sign of kappa_tau at the wall (passed via m and A there)
            kap = spec[1]                     # (kappa_1, kappa_2) at the wall
            rem = []; nat = []
            for t in range(2):
                if side == "R":
                    if kap[t] > 0: rem.append(t)      # u ~ e^{kappa rho} grows -> kill u
                    else: nat.append(t)               # v grows -> ghost v = 0
                else:
                    if kap[t] > 0: nat.append(t)      # left wall: v ~ e^{-kappa rho} grows -> kill v
                    else: rem.append(t)
            return np.zeros((2, 2)), rem, nat
        if kind == "free":
            return np.zeros((2, 2)), [], []
        raise ValueError(spec)

    def build(self, m, A_u, A_v, S_u, S_v, left, right, mu_u=None, mu_v=None, s_star=None):
        """Lower band storage (3 rows) of the real symmetric matrix H (before the weight), plus the weight and the
        list of removed indices (decoupled with a large diagonal)."""
        h = self.h; N = self.N; M = self.M
        k3u = 0.5 - A_u; k3v = 0.5 - A_v
        ku = np.stack([m + k3u, m - k3u]); kv = np.stack([m + k3v, m - k3v])          # (2, N+1), (2, N)
        band = np.zeros((3, M))            # band[0] = diagonal, band[1] = first sub, band[2] = second sub
        # bonds u(n) -- vt(n+1/2): a = 1/h + (ku_n + kv_n)/4 ; vt(n+1/2) -- u(n+1): b = -1/h + (ku_{n+1} + kv_n)/4
        a = 1 / h + (ku[:, :-1] + kv) / 4; b = -1 / h + (ku[:, 1:] + kv) / 4          # (2, N)
        for t in range(2):
            band[2, self.iu(np.arange(N), t)] = a[t]         # element (iv(n,t), iu(n,t)) = offset +2
            band[2, self.iv(np.arange(N), t)] = b[t]         # element (iu(n+1,t), iv(n,t)) = offset +2
        # on-site pairing: u block + S tau_1 (couples u1, u2), vt block - S tau_1
        band[1, self.iu(np.arange(N + 1), 0)] = S_u          # element (iu(n,1), iu(n,0))
        band[1, self.iv(np.arange(N), 0)] = -S_v             # element (iv(n,1), iv(n,0))
        # electric potential: - mu Omega tau_3
        if mu_u is not None:
            band[0, 0::4] -= mu_u * self.Om_u; band[0, 1::4] += mu_u * self.Om_u
            band[0, 2::4] -= mu_v * self.Om_v; band[0, 3::4] += mu_v * self.Om_v
        removed = []
        for side, spec in (("L", left), ("R", right)):
            if spec[0] == "regular":
                kap = ku[:, 0] if side == "L" else ku[:, -1]
                spec = ("regular", kap)
            Mt, rem, nat = self.wall_matrix(spec, m, side, s_star, self.h)
            if Mt is not None and np.any(Mt != 0):
                # ghost term in the u-equation at the boundary site: coefficient C = (-1/h + ku/2) [left] or (1/h + ku/2) [right]
                if side == "L":
                    C = np.diag(-1 / h + ku[:, 0] / 2); n = 0
                else:
                    C = np.diag(1 / h + ku[:, -1] / 2); n = N
                T = 0.5 * (C @ Mt + Mt.T @ C.T)
                band[0, self.iu(n, 0)] += T[0, 0]; band[0, self.iu(n, 1)] += T[1, 1]; band[1, self.iu(n, 0)] += T[1, 0]
            for t in rem:
                removed.append(self.iu(0 if side == "L" else N, t))
        for idx in removed:
            band[0, idx] = BIG
            # decouple: zero the sub-diagonal entries touching idx (rows idx+1, idx+2 in offsets 1,2 and the ones above)
            for off in (1, 2):
                if idx + off < M: band[off, idx] = 0.0
                if idx - off >= 0: band[off, idx - off] = 0.0
        return band, self.wgt, removed

    def spectrum(self, m, A_u, A_v, S_u, S_v, left, right, vectors=False, mu_u=None, mu_v=None, s_star=None, emax=None):
        """Eigenvalues (and eigenvectors x with x^T W x = 1).  With emax, returns (E_all, E_win, X_win): all eigenvalues
        and the eigenpairs with |E| < emax, the latter by shift-invert Lanczos (much faster than the full banded solver)."""
        band, w, removed = self.build(m, A_u, A_v, S_u, S_v, left, right, mu_u, mu_v, s_star)
        s = 1 / np.sqrt(w)
        bs = band.copy()
        bs[0] *= s * s
        bs[1, :-1] *= s[:-1] * s[1:]
        bs[2, :-2] *= s[:-2] * s[2:]
        if vectors and emax is not None:
            import scipy.sparse as sp
            from scipy.sparse.linalg import eigsh, splu, LinearOperator
            E_all = eig_banded(bs, lower=True, eigvals_only=True); E_all = E_all[E_all < BIG / 10]
            k = int(np.sum(np.abs(E_all) < emax)); n = bs.shape[1]
            if k == 0:
                return E_all, E_all[:0], np.zeros((n, 0))
            H = sp.diags([bs[2, :n - 2], bs[1, :n - 1], bs[0], bs[1, :n - 1], bs[2, :n - 2]], [-2, -1, 0, 1, 2], format="csc")
            sig = 0.0123
            lu = splu((H - sig * sp.identity(n, format="csc")).tocsc())
            op = LinearOperator((n, n), matvec=lu.solve, dtype=float)
            kk = min(k + 6, n - 2)
            E, Y = eigsh(H, k=kk, sigma=sig, which="LM", OPinv=op, tol=1e-13)
            sel = np.abs(E) < emax; E = E[sel]; Y = Y[:, sel]
            order = np.argsort(E); E = E[order]; Y = Y[:, order]
            return E_all, E, Y * s[:, None]
        if vectors:
            E, Y = eig_banded(bs, lower=True, select="a")
            X = Y * s[:, None]
            keep = E < BIG / 10
            return E[keep], X[:, keep]
        E = eig_banded(bs, lower=True, eigvals_only=True)
        return E[E < BIG / 10]

    def profile_arrays(self, f):
        return f(self.rho_u), f(self.rho_v)


S_STAR = 0.3135855776965633

if __name__ == "__main__":
    import time
    sph = NambuSphere(L=10.0, h=0.02)
    Zu, Zv = sph.profile_arrays(lambda r: 0 * r)
    Hu, Hv = sph.profile_arrays(lambda r: 0.5 + 0 * r)
    Su, Sv = sph.profile_arrays(lambda r: S_STAR + 0 * r)
    # (1) free sphere: A = 0, S = 0: components decouple, kappa_1 = m + 1/2, kappa_2 = m - 1/2: levels +-(|kappa| + 1/2 + k)
    print("free sphere (A = S = 0):")
    for m in (0, 1, -2):
        E = sph.spectrum(m, Zu, Zv, Zu, Zv, ("regular",), ("regular",))
        Ep = np.sort(E[E > 1e-6])[:4]
        print(f"  m={m:+d}: lowest positive {np.round(Ep, 5)}   expected {sorted([abs(m+.5)+.5, abs(m-.5)+.5, abs(m+.5)+1.5, abs(m-.5)+1.5])}")
    # (2) through-going paired line: A = 1/2, S = s*: levels +-(k + 1/2 + M_m), each twice
    print("paired line (A = 1/2, S = s*):")
    for m in (0, 1, 2, -1, -3, 8, -8):
        E = sph.spectrum(m, Hu, Hv, Su, Sv, ("paired",), ("paired",), s_star=S_STAR)
        Ep = np.sort(E[E > 1e-6])[:4]; En = np.sort(-E[E < -1e-6])[:4]; Mm = np.hypot(m, S_STAR)
        print(f"  m={m:+d}: positive {np.round(Ep, 5)}  negative {np.round(En, 5)}  expected {round(.5+Mm,5)} (x2), {round(1.5+Mm,5)} (x2)   zero modes {np.sum(abs(E)<1e-6)}")
    # (3) seed endpoint profile: A = (1 - tanh rho)/4, S = s* (1 - tanh rho)/2; m = 0: one zero mode, towers
    #     E^2 = (j+1)(j + d + 1/2) and (j+1)(j + d + 3/2)
    Au, Av = sph.profile_arrays(lambda r: (1 - np.tanh(r)) / 4)
    Su0, Sv0 = sph.profile_arrays(lambda r: S_STAR * (1 - np.tanh(r)) / 2)
    d = S_STAR
    t0 = time.time()
    E, X = sph.spectrum(0, Au, Av, Su0, Sv0, ("paired",), ("regular",), vectors=True, s_star=S_STAR)
    print(f"seed endpoint m=0 ({time.time()-t0:.1f}s): |E| < 1e-6: {np.sum(abs(E) < 1e-6)}; smallest |E|: {np.round(np.sort(abs(E))[:6], 6)}")
    exp = sorted([np.sqrt((j + 1) * (j + d + .5)) for j in range(3)] + [np.sqrt((j + 1) * (j + d + 1.5)) for j in range(3)])
    print(f"   expected nonzero towers: {np.round(exp, 6)}")
    z = X[:, np.argmin(abs(E))]
    q3 = float(np.sum(sph.wgt * z * z * np.array([1, -1, 1, -1] * 0 + [1, -1] * (sph.M // 2))))   # tau_3 expectation
    print(f"   zero mode: <tau_3> = {q3:.2e}; norm = {float(np.sum(sph.wgt*z*z)):.6f}; components u1,u2,v1,v2 weights: "
          f"{[round(float(np.sum(sph.wgt[k::4]*z[k::4]**2)),4) for k in range(4)]}")
    for m in (1, -1, 2):
        E = sph.spectrum(m, Au, Av, Su0, Sv0, ("paired",), ("regular",), s_star=S_STAR)
        print(f"   seed m={m:+d}: smallest |E| {np.round(np.sort(abs(E))[:4], 5)}")
