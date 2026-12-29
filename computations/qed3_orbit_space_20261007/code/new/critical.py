"""Critical points of f_1 = F(s1^2, s2) on the current-free variety sum cos theta_i = 0 for small N_f, by solving
grad f + Lambda grad C = 0, C = 0 from random starts; Morse index from the Hessian of the Lagrangian on the tangent space."""
import sys, json, numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
sys.path.insert(0, str(TOPIC / 'new'))
import f1lib as L
from scipy.interpolate import CubicSpline
from scipy.optimize import root
sg = np.linspace(0, 1, 401)
G = CubicSpline(sg, [L.Gp(s) + L.Gh(s) for s in sg]); dG = G.derivative(); d2G = dG.derivative()
def Fd(a, b):
    """F and its first and second partial derivatives in (s1sq, s2) (F0 exact on nodes, G spline)."""
    X = 1 - b*L.A_ + a*L.B_
    if np.any(X <= 0): return None
    F = 0.5*np.sum(L.M0*np.log(X)) + L.TAIL0*a + G(a)
    Fa = 0.5*np.sum(L.M0*L.B_/X) + L.TAIL0 + dG(a); Fb = -0.5*np.sum(L.M0*L.A_/X)
    Faa = -0.5*np.sum(L.M0*L.B_**2/X**2) + d2G(a); Fbb = -0.5*np.sum(L.M0*L.A_**2/X**2); Fab = 0.5*np.sum(L.M0*L.A_*L.B_/X**2)
    return F, Fa, Fb, Faa, Fbb, Fab
def eqs(z, N):
    th, lam = z[:N], z[N]
    s1 = np.mean(np.sin(th)); s2 = np.mean(np.sin(th)**2); r = Fd(s1*s1, s2)
    if r is None: return np.full(N+1, 1e3)
    F, Fa, Fb = r[:3]
    g = (2*s1*Fa*np.cos(th) + Fb*np.sin(2*th))/N
    return np.concatenate([g - lam*np.sin(th)/N, [np.mean(np.cos(th))]])
def hessian(th, lam):
    N = len(th); s1 = np.mean(np.sin(th)); s2 = np.mean(np.sin(th)**2)
    F, Fa, Fb, Faa, Fbb, Fab = Fd(s1*s1, s2)
    ds1 = np.cos(th)/N; ds2 = np.sin(2*th)/N; da = 2*s1*ds1
    H = (Faa*np.outer(da, da) + Fbb*np.outer(ds2, ds2) + Fab*(np.outer(da, ds2) + np.outer(ds2, da)) + Fa*2*np.outer(ds1, ds1))
    H += np.diag(Fa*2*s1*(-np.sin(th))/N + Fb*2*np.cos(2*th)/N - lam*np.cos(th)/N)
    n = np.sin(th); n = n/np.linalg.norm(n) if np.linalg.norm(n) > 1e-9 else None
    P = np.eye(N) - (np.outer(n, n) if n is not None else 0)
    w = np.linalg.eigvalsh(P @ H @ P)
    return w
rng = np.random.default_rng(3); out = {}
for N in (4, 6, 8):
    sols = []
    for trial in range(1500):
        th0 = rng.uniform(-np.pi, np.pi, N)
        sol = root(eqs, np.concatenate([th0, [0.0]]), args=(N,), method='hybr', tol=1e-12)
        if not sol.success or np.max(np.abs(eqs(sol.x, N))) > 1e-10: continue
        th = np.mod(sol.x[:N] + np.pi, 2*np.pi) - np.pi; lam = sol.x[N]
        s1 = np.mean(np.sin(th)); s2 = np.mean(np.sin(th)**2)
        if Fd(s1*s1, s2) is None: continue
        key = tuple(np.round(np.sort(th), 5))
        if any(np.allclose(key, k, atol=1e-4) for k, *_ in sols): continue
        w = hessian(th, lam); w = w[np.abs(w) > 1e-10]
        nphase = len(np.unique(np.round(th, 4)))
        sols.append((key, s1*s1, s2, int(np.sum(w < 0)), len(w), nphase, float(Fd(s1*s1, s2)[0])))
    out[N] = sols
    print(f"N={N}: {len(sols)} distinct critical points in the stable region")
    for k, a, b, ind, dim, nph, F in sorted(sols, key=lambda x: x[6]):
        print(f"   phases(deg)={np.round(np.degrees(k), 1)}  s1^2={a:.4f} s2={b:.4f}  index {ind}/{dim}  distinct phases {nph}  f1={F:.5f}")
json.dump({str(k): [[list(s[0])] + list(s[1:]) for s in v] for k, v in out.items()}, open(DATA / "critical_points.json", "w"), indent=1)
