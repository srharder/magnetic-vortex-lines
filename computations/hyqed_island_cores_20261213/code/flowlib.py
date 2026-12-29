"""Shared code: the zero- and finite-energy flow of the reflection matrix through an island, in the conventions of
section 7 and appendix C of the paper (reflection matrix R of eq:hyqed-R):
   chi_pm = sqrt(pi r)(f pm g), chih_pm = sqrt(pi r)(p pm q), R = X_out X_in^{-1}, regular centre R = -1,
   dR/dr = A R + R A + K - R K^dag R,  A = i diag(E + A0, E - A0^*),
   K = [[-(nu/r) - i m, i D], [-i D^*, -(nu/r) + i m^*]],  nu = 1/2 - a_phi.
Flavor matrices in the basis of eq:hyqed-L (DNT basis): Yukawa partners psi_j, psi_{N+j}, Y = sigma_x (x) 1_N.
R is 2Nf x 2Nf: upper-left block W (particle -> particle), upper-right block V (antiparticle in -> particle out).
Also the radial Bogoliubov rows, for an independent check of the flow."""
import numpy as np
from scipy.integrate import solve_ivp

s1 = np.array([[0, 1], [1, 0]], complex)
s3 = np.diag([1.0, -1.0]).astype(complex)


def bump(r, a, b):
    # sin^2 bump on (a, b), integral (b - a)/2
    return np.sin(np.pi * (r - a) / (b - a)) ** 2 if a < r < b else 0.0


def ric_rhs(r, y, nf, E, afun, Vfun, Mfun, Dfun):
    # right side of the Riccati flow of R
    R = y.view(complex).reshape(2 * nf, 2 * nf)
    nu = 0.5 - afun(r); V = Vfun(r); M = Mfun(r); D = Dfun(r); I = np.eye(nf); Z = np.zeros((nf, nf))
    A = 1j * np.block([[E * I + V, Z], [Z, E * I - V.conj()]])
    K = np.block([[-(nu / r) * I - 1j * M, 1j * D], [-1j * D.conj(), -(nu / r) * I + 1j * M.conj()]])
    return (A @ R + R @ A + K - R @ K.conj().T @ R).ravel().view(float)


def flow_R(nf, E, afun, Vfun, Mfun, Dfun, r0=1e-6, r1=1.0, breaks=(), rtol=1e-12, atol=1e-14, max_step=0.002,
           record=None):
    # integrate R from the regular centre (R = -1) to r1; optionally return R at the radii in `record`
    y = (-np.eye(2 * nf, dtype=complex)).ravel().view(float).copy()
    pts = sorted(set([r0, r1] + [b for b in breaks if r0 < b < r1]))
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        te = None if record is None else [x for x in record if a < x <= b]
        s = solve_ivp(ric_rhs, [a, b], y, args=(nf, E, afun, Vfun, Mfun, Dfun), method='DOP853', rtol=rtol,
                      atol=atol, max_step=max_step, t_eval=sorted(set(te + [b])) if te else None)
        if te:
            out += [(t, s.y[:, i].copy().view(complex).reshape(2 * nf, 2 * nf)) for i, t in enumerate(s.t) if t in te]
        y = s.y[:, -1].copy()
    R = y.view(complex).reshape(2 * nf, 2 * nf)
    return (R, out) if record is not None else R


def rows_rhs(r, y, nf, E, afun, Vfun, Mfun, Dfun):
    # the radial Bogoliubov rows
    Y = y.view(complex).reshape(4 * nf, -1)
    f, g, p, q = Y[:nf], Y[nf:2 * nf], Y[2 * nf:3 * nf], Y[3 * nf:]
    a = afun(r); V = Vfun(r); M = Mfun(r); D = Dfun(r); I = np.eye(nf)
    df = 1j * (E * I + V + M) @ g + 1j * D @ p + ((a - 1) / r) * f
    dg = 1j * (E * I + V - M) @ f - 1j * D @ q - (a / r) * g
    dq = 1j * (E * I - V.conj() + M.conj()) @ p + 1j * D.conj() @ g - (a / r) * q
    dp = 1j * (E * I - V.conj() - M.conj()) @ q - 1j * D.conj() @ f + ((a - 1) / r) * p
    return np.vstack([df, dg, dp, dq]).ravel().view(float)


def rows_R(nf, E, afun, Vfun, Mfun, Dfun, r0=1e-6, r1=1.0, breaks=()):
    # R from a direct integration of the rows (independent of the Riccati form)
    Y = np.zeros((4 * nf, 2 * nf), complex); Y[nf:2 * nf, :nf] = np.eye(nf); Y[3 * nf:, nf:] = np.eye(nf)
    y = Y.ravel().view(float).copy()
    pts = sorted(set([r0, r1] + [b for b in breaks if r0 < b < r1]))
    for a, b in zip(pts[:-1], pts[1:]):
        s = solve_ivp(rows_rhs, [a, b], y, args=(nf, E, afun, Vfun, Mfun, Dfun), method='DOP853', rtol=1e-12,
                      atol=1e-14, max_step=0.002)
        Yc = s.y[:, -1].view(complex).reshape(4 * nf, -1)
        y = (Yc / np.abs(Yc).max()).ravel().view(float).copy()
    Yc = y.view(complex).reshape(4 * nf, -1)
    f, g, p, q = Yc[:nf], Yc[nf:2 * nf], Yc[2 * nf:3 * nf], Yc[3 * nf:]
    return np.vstack([f + g, p + q]) @ np.linalg.inv(np.vstack([f - g, p - q]))


def blocks(R, nf):
    # normal block W, antiparticle block V
    return R[:nf, :nf], R[:nf, nf:]


def kappa_tilde(R, N, j):
    # q_j-frame matrix W~_j acting on (chi_j, chi*_{N+j}); arg det / 2pi is the q_j charge bound inside r (Friedel)
    nf = 2 * N
    idx = [j, nf + N + j]
    Wt = R[np.ix_(idx, idx)]
    return Wt, np.angle(np.linalg.det(Wt)) / (2 * np.pi)
