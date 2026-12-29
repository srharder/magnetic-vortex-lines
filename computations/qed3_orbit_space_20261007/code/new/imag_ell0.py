"""Continuation of the half-flux ell = 0 kernels to imaginary nu = i y, 0 <= y <= 1/2 (lambda = 1/4 - y^2 in [0, 1/4]).
K_std and 1/k_B are fitted by polynomials in x = nu^2 through the points with nu <= NUFIT, constrained to the exact values
K_std(i/2) = 1/(2 pi) and k_B(i/2) = 1/pi.  Then
    K_eff(i y) = K_std - s2/cos(pi y) + s1sq/(pi^2 lambda k_B),
and a zero at y0 in (0, 1/2) is a holonomy defect operator of dimension 1/2 + y0 (relevant)."""
import numpy as np, json
from scipy.optimize import brentq
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
d = np.load(DATA / 'ell0_dense.npz'); nu, K, kB = d['nu'], d['K_std'], d['k_B']
def cfit(x, y, x0, y0, deg):
    # least squares for polynomial in (x - x0) with fixed constant term y0
    A = np.vstack([(x - x0)**k for k in range(1, deg + 1)]).T
    c, *_ = np.linalg.lstsq(A, y - y0, rcond=None)
    return lambda xx: y0 + sum(ck*(xx - x0)**(k + 1) for k, ck in enumerate(c))
fits = {}
for NUFIT in (0.6, 0.8, 1.0):
    for deg in (3, 4, 5):
        m = nu <= NUFIT; x = nu[m]**2
        Kf = cfit(x, K[m], -0.25, 1/(2*np.pi), deg)
        iBf = cfit(x, 1/kB[m], -0.25, np.pi, deg)
        fits[(NUFIT, deg)] = (Kf, iBf)
ys = np.linspace(0, 0.5, 501)[:-1]
def Keff(y, s1sq, s2, f):
    Kf, iBf = f; x = -y**2; lam = 0.25 - y**2
    return Kf(x) - s2/np.cos(np.pi*y) + s1sq*iBf(x)/(np.pi**2*lam)
def Dreg(y, f):
    Kf, iBf = f; x = -y**2; lam = 0.25 - y**2
    return iBf(x)/(np.pi**2*lam) - 1/np.cos(np.pi*y)
# spread of fits
for key in [(0.6, 3), (0.6, 5), (0.8, 4), (1.0, 5)]:
    f = fits[key]
    print(key, 'K_std(i/4)=%.5f  D(0)=%.5f  D(i/4)=%.5f  D(0.499i)=%.5f  K_eff(L) min over y=%.5f' % (
        f[0](-0.0625), Dreg(0.0, f), Dreg(0.25, f), Dreg(0.499, f), np.min(Keff(ys, 1, 1, f))))
f = fits[(0.8, 4)]
def y0(s1sq, s2, f=f):
    """smallest zero of K_eff(i y) on (0, 1/2); 0.0 if K_eff(0) <= 0; None if no zero."""
    if Keff(0.0, s1sq, s2, f) <= 0: return 0.0
    grid = np.concatenate([np.linspace(0, 0.49, 491), 0.5 - np.logspace(-2, -12, 200)])
    v = Keff(grid, s1sq, s2, f)
    idx = np.flatnonzero(v <= 0)
    if len(idx) == 0: return None
    i = idx[0]; return brentq(lambda y: Keff(y, s1sq, s2, f), grid[i-1], grid[i], xtol=1e-14)
out = {'T_family': [], 'majority': [], 'note': 'Delta0 = 1/2 + y0; y0 = 0 means K_eff(0) <= 0 (BF threshold)'}
for th in np.linspace(0.5, 29.0, 58):
    s2 = np.sin(np.radians(th))**2; z = y0(0.0, s2)
    out['T_family'].append([th, s2, None if z is None else 0.5 + z])
for P in np.linspace(0.90, 1.0, 11):
    s1 = 2*P - 1; z = y0(s1**2, 1.0)
    out['majority'].append([P, s1**2, None if z is None else 0.5 + z])
spread = []
for th in (5, 15, 25):
    s2 = np.sin(np.radians(th))**2
    spread.append([th] + [0.5 + y0(0.0, s2, fits[k]) for k in fits])
out['fit_spread_T'] = spread
json.dump(out, open(DATA / 'imag_ell0.json', 'w'), indent=1)
print('T-family Delta0:', [(round(a,1), round(c,4)) for a, b, c in out['T_family'][::8]])
print('majority Delta0:', [(round(a,3), round(b,3), c if c is None else round(c,4)) for a, b, c in out['majority']])
print('fit spread (theta, Delta0 for 9 fits):', [[round(v,4) for v in r] for r in spread])
