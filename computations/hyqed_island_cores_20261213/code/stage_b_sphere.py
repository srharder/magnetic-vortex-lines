"""Stage B: endpoint charges of normal and paired pi-flux lines on the pierced sphere.
Radial quantization: unit sphere around the endpoint, magnetic charge q_M = +1/2 (A = (1 - cos th)/4 dphi, regular at the
north pole, holonomy -1 at the south pole where the line pierces).  Dirac operator on S^2 in the frame (dth, sin th dphi),
psi = e^{i m phi} (sin th)^{-1/2} (u, i w); per m in Z + 1/2 the real system
      w' + kappa w = E u ,   u' - kappa u = -E w ,   kappa = (m - A_phi)/sin th .
Only m = 1/2 has two square-integrable behaviours at the south pole (kappa -> 0 there): the singular channel.
Its boundary condition is chi_+ = e^{i th'} chi_- with chi_pm = u pm i w at th = pi.  The other channels are symmetric
under sigma_3 (E -> -E) and carry no charge.  Per flavor the vacuum charge is Q = -eta/2 of the singular channel.
 B1  F(E) = 2 arg(u + i w)(pi; E) from the regular north pole; eigenvalues for several th'; eta from a smooth cutoff;
     zero modes; lowest levels against the expected values (L[+-pi/2]: 0.3808; paired: zero mode, then 0.7071 in m = 0).
 B2  realization: a smooth cap (the flux tube of the line, radius eps at the south pole) without and with a
     potential A0 in the cap; which th' it gives (L[pi], and th = pi + 2 int A0 of appendix C.1).
 B3  q_j charges and the classes (q_e, q_m) of eq:hyqed-qeqm by enumerating endpoint states (k.py logic inline).
Output: ../data/stage_b_sphere.json"""
import json, os, itertools
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, '..', 'data')
out = {}


def rhs(th, y, E, m, Aphi, A0):
    u, w = y
    k = (m - Aphi(th)) / np.sin(th)
    e = E + A0(th)
    return [k * u - e * w, -k * w + e * u]


def F_point(E, m=0.5, th0=1e-7, A0=lambda t: 0.0):
    # 2 arg(u + i w) at the south pole, continuous in E (integrated phase), regular start at the north pole
    Aphi = lambda t: (1 - np.cos(t)) / 4
    y0 = [th0 ** 0.5, E * th0 ** 1.5 / 2]
    s = solve_ivp(rhs, [th0, np.pi - 1e-9], y0, args=(E, m, Aphi, A0), method='DOP853', rtol=1e-11, atol=1e-13,
                  dense_output=True, max_step=0.01)
    ths = np.linspace(th0, np.pi - 1e-9, 4000)
    u, w = s.sol(ths)
    ph = np.unwrap(np.arctan2(w, u))
    return 2 * ph[-1]


# ---------------- B1 -----------------------------------------------------------------------------------------
Eg = np.linspace(-60.25, 60.25, 2411)
Fg = np.array([F_point(E) for E in Eg])
mono = bool(np.all(np.diff(Fg) > 0))
from scipy.interpolate import CubicSpline
Fs = CubicSpline(Eg, Fg)
# spline accuracy against direct integration at midpoints
spl_err = float(max(abs(Fs(E) - F_point(E)) for E in (0.3712, 1.1111, 7.777, -13.3333, 41.05)))
# asymptotics F(E) - 2 pi E
asym = dict(E=[-60.25, -30.25, 30.25, 60.25], F_minus_2piE=[float(Fg[i] - 2 * np.pi * Eg[i]) for i in (0, 600, 1810, 2410)])


def levels(thp, Emax=60):
    # roots of F(E) = thp + 2 pi n
    res = []
    for n in range(-70, 71):
        tgt = thp + 2 * np.pi * n
        d = Fg - tgt
        idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) <= 0)[0]
        for i in idx:
            if d[i] == 0:
                res.append(Eg[i]); continue
            res.append(brentq(lambda E: Fs(E) - tgt, Eg[i], Eg[i + 1], xtol=1e-13))
    return np.array(sorted(set(np.round(res, 11))))


def eta(lv, deltas=(0.2, 0.1, 0.05)):
    # smooth-cutoff eta with zero modes counted 0, Richardson in delta
    nz = lv[np.abs(lv) > 1e-8]
    vals = [np.sum(np.sign(nz) * np.exp(-d * np.abs(nz))) for d in deltas]
    return vals, float(2 * vals[2] - vals[1]), int(np.sum(np.abs(lv) <= 1e-8))


B1 = dict(F_monotonic=mono, spline_error=spl_err, F0=float(F_point(0.0)), asymptotics=asym, cases={})
for thp in (0.0, np.pi / 4, np.pi / 2, np.pi, 3 * np.pi / 2, 1.9 * np.pi):
    lv = levels(thp)
    vals, et, nzero = eta(lv)
    small = lv[np.argsort(np.abs(lv))][:5]
    B1['cases'][f'{thp:.6f}'] = dict(theta_prime=thp, eta_cutoffs=vals, eta=et, zero_modes=nzero,
                                     eta_expected=(1 - thp / np.pi) if 0 < thp < 2 * np.pi else 0.0,
                                     Q=-et / 2, lowest_levels=small.tolist())
    print('B1', B1['cases'][f'{thp:.6f}'], flush=True)
out['B1_singular_channel'] = B1

# ---------------- B2: smooth cap realization ------------------------------------------------------------------
def spectrum_cap(eps, A0int, Es):
    # full sphere with the line's flux spread over a cap of radius eps at the south pole; regular at both poles.
    # matching function: Wronskian of the solution regular at the north pole and the one regular at the south pole
    def Aphi(t):
        base = (1 - np.cos(t)) / 4
        x = (np.pi - t) / eps
        return base * (np.sin(np.pi * x / 2) ** 2 if x < 1 else 1.0)
    A0 = lambda t: (A0int / (eps / 2)) * np.sin(np.pi * (np.pi - t) / eps) ** 2 if np.pi - t < eps else 0.0
    def W(E):
        th0 = 1e-7; mid = np.pi - 1.5 * eps
        a = solve_ivp(rhs, [th0, mid], [th0 ** 0.5, E * th0 ** 1.5 / 2], args=(E, 0.5, Aphi, A0), method='DOP853',
                      rtol=1e-11, atol=1e-13, max_step=0.01).y[:, -1]
        t1 = np.pi - 1e-7
        # near the south pole kappa -> +1/(2t) with t = pi - th: regular solution w ~ t^{1/2}, u ~ t^{3/2}
        b = solve_ivp(rhs, [t1, mid], [-E * 1e-7 ** 1.5 / 2, 1e-7 ** 0.5], args=(E, 0.5, Aphi, A0), method='DOP853',
                      rtol=1e-11, atol=1e-13, max_step=eps / 20).y[:, -1]
        return a[0] * b[1] - a[1] * b[0]
    Wv = np.array([W(E) for E in Es])
    roots = [brentq(W, Es[i], Es[i + 1], xtol=1e-12) for i in range(len(Es) - 1) if Wv[i] * Wv[i + 1] < 0]
    return np.array(roots)


B2 = {}
Es = np.linspace(-3.02, 3.02, 152)
for eps in (0.05, 0.02):
    for A0int in (0.0, np.pi / 8, np.pi / 4, -np.pi / 4):
        rc = spectrum_cap(eps, A0int, Es)
        # compare with point-bc levels: find th' that best reproduces the lowest cap levels
        best = None
        for thp in np.linspace(0, 2 * np.pi, 721)[:-1]:
            # F(E) at the cap roots should equal th' mod 2 pi
            pass
        Fr = np.array([F_point(E) for E in rc])
        thp_eff = np.angle(np.mean(np.exp(1j * Fr)))
        B2[f'eps={eps},intA0={A0int:.4f}'] = dict(eps=eps, int_A0=A0int, cap_levels=rc.tolist(),
                                                   theta_prime_eff=float(thp_eff), spread=float(np.abs(np.angle(np.exp(1j * (Fr - thp_eff)))).max()),
                                                   expected_if_theta_prime_eq_theta=float(np.angle(np.exp(1j * (np.pi + 2 * A0int)))))
        print('B2', B2[f'eps={eps},intA0={A0int:.4f}'], flush=True)
out['B2_cap_realization'] = B2
json.dump(out, open(os.path.join(DATA, 'stage_b_sphere.json'), 'w'), indent=1)
