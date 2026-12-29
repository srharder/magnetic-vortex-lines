"""C_pi-invariant current-free spectra at half flux, at large N_f:
   fractions P at +pi/2, Q at -pi/2, C in C_pi pairs (theta, pi - theta) (C/2 each), P + Q + C = 1.
   s1 = P - Q + C sin(theta),  s2 = P + Q + C sin^2(theta).
The only deformation invariant under C_pi and the unbroken flavor group is the pair angle theta (current-free).
A line is protected if it is BF-stable and theta is a strict local minimum of f_1 along the family.
Dimension of the pair-angle operator: Delta = 1 + (4 pi / (C N_f)) d^2 f_1 / d theta^2."""
import sys, json, numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
sys.path.insert(0, str(TOPIC / 'new'))
import f1lib as L
from scipy.interpolate import CubicSpline
sg = np.linspace(0, 1, 801)
G = CubicSpline(sg, [L.Gp(s) + L.Gh(s) for s in sg]); dG = G.derivative(); d2G = dG.derivative()
A_, B_, M0, T0 = L.A_, L.B_, L.M0, L.TAIL0
def F_and_grad(s1sq, s2):
    s1sq = np.atleast_1d(s1sq).astype(float); s2 = np.atleast_1d(s2).astype(float)
    out = np.full((4, s1sq.size), np.nan)
    for lo in range(0, s1sq.size, 4000):
        a, b = s1sq[lo:lo+4000], s2[lo:lo+4000]
        X = 1 - b[:, None]*A_[None, :] + a[:, None]*B_[None, :]
        ok = np.all(X > 0, axis=1); Xs = np.where(X > 0, X, 1.0)
        F = 0.5*np.sum(M0*np.log(Xs), axis=1) + T0*a + G(a)
        F1 = 0.5*np.sum(M0*B_/Xs, axis=1) + T0 + dG(a)
        F2 = -0.5*np.sum(M0*A_/Xs, axis=1)
        stab = (b < L.A0 + L.B0*a)
        out[:, lo:lo+4000] = np.where(ok & stab, np.vstack([F, F1, F2, stab.astype(float)]), np.nan)
    return out
th = np.linspace(-np.pi/2, np.pi/2, 1441)[1:-1]
res = []; step = 0.01
for P in np.arange(0, 1 + 1e-9, step):
    for Q in np.arange(0, 1 - P + 1e-9, step):
        C = 1 - P - Q
        if C < 1e-9:
            s1 = P - Q; st = (1 < L.A0 + L.B0*s1*s1)
            if st: res.append(dict(P=P, Q=Q, C=0.0, theta=None, s1=s1, s2=1.0, f1=float(F_and_grad(s1*s1, 1.0)[0][0]), curv=None, kind='rigid'))
            continue
        s1 = P - Q + C*np.sin(th); s2 = P + Q + C*np.sin(th)**2
        F, F1, F2, st = F_and_grad(s1**2, s2)
        h = F1*s1 + F2*np.sin(th)                 # g'(theta) = 2 C cos(theta) h
        for i in range(1, len(th)):
            if np.isfinite(h[i-1]) and np.isfinite(h[i]) and h[i-1] < 0 <= h[i]:
                t0 = th[i-1] - h[i-1]*(th[i] - th[i-1])/(h[i] - h[i-1])
                # refine: local quadratic of F around the crossing
                j = slice(max(i-3, 0), min(i+3, len(th)))
                pf = np.polyfit(th[j], F[j], 2)
                s1s = P - Q + C*np.sin(t0); s2s = P + Q + C*np.sin(t0)**2
                res.append(dict(P=P, Q=Q, C=C, theta=float(t0), s1=float(s1s), s2=float(s2s),
                                f1=float(np.polyval(pf, t0)), curv=float(2*pf[0]), kind='pair'))
json.dump(res, open(DATA / 'protected_Cpi.json', 'w'), indent=1)
rig = [r for r in res if r['kind'] == 'rigid']; pr = [r for r in res if r['kind'] == 'pair']
print('rigid protected:', len(rig), ' pair protected:', len(pr))
print('curvature range:', min(r['curv'] for r in pr), max(r['curv'] for r in pr))
for r in pr[:: max(1, len(pr)//25)]:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
