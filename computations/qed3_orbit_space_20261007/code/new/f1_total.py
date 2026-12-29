"""Order-one free energy density f_1(s1sq, s2) - f_1(0, 0) on the current-free variety at half flux, all sectors:
  ell = 0:   (1/2) Int dnu mu log[1 - s2 sech(pi nu)/K_std + s1sq/(pi^2 lam K_std k_B)]
  ell >= 1:  Int dnu mu log(1 + s1sq r_ell)          (principal series, b and chi; +-ell together)
             + (1/4 pi) log(1 + s1sq rho_ell)         (harmonic one-forms D^±, density 1/(2 pi))
mu = nu tanh(pi nu)/(2 pi).  r_ell from data/data/ell_half_M40.npz for ell <= LNUM, asymptotic form beyond:
r_asym = 64/(pi^4 q^4), q^2 = lam + ell^2;  rho_ell = (Rhat_ell/c_ell)^2 with Rhat_ell exact (mpmath)."""
import json, numpy as np, mpmath as mp
from scipy.interpolate import CubicSpline
from scipy.integrate import quad
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
mu = lambda x: x*np.tanh(np.pi*x)/(2*np.pi)
d0 = np.load(DATA / "ell0_dense.npz"); nu0, K0, kB0 = d0["nu"], d0["K_std"], d0["k_B"]
sel0 = nu0 <= 20.0; nu0, K0, kB0 = nu0[sel0], K0[sel0], kB0[sel0]
lam0 = 0.25 + nu0**2
csK = CubicSpline(nu0, K0); cskB = CubicSpline(nu0, kB0)
H = np.load(DATA / "ell_half_M40.npz"); nuL = H["nu"]; LNUM = 24
def Rhat_exact(k):
    k = mp.mpf(k); N = mp.gamma(1+k)**2/(4*mp.pi*mp.gamma(1+2*k))
    If = mp.quad(lambda w: w**k*mp.hyp2f1(k, k, 1+2*k, w), [0, 0.5, 0.9, 0.99, 1])
    return float(4*(N/k)*(mp.gamma(1+2*k)/mp.gamma(1+k)**2 - If))
mp.mp.dps = 20
LH = 60
Rh = np.array([Rhat_exact(l) for l in range(1, LH+1)])
c_num = np.array([np.mean(H["c_contact"][l-1][nuL <= 8]) for l in range(1, LNUM+1)])
# beyond LNUM: c_ell = pi ell/8 + d/ell (fit on ell = 12..24)
ls = np.arange(12, LNUM+1); dfit = np.mean((c_num[11:] - np.pi*ls/8)*ls)
c_all = np.array([c_num[l-1] if l <= LNUM else np.pi*l/8 + dfit/l for l in range(1, LH+1)])
rho = (Rh/c_all)**2
# principal-series correction factors kappa_ell(nu) = r/r_asym on nu <= 15
kap_spl = {}
for l in range(1, LNUM+1):
    q2 = 0.25 + nuL**2 + l*l; ra = 64/(np.pi**4*q2**2); m = nuL <= 15.0
    kap_spl[l] = (CubicSpline(nuL[m], H["r"][l-1][m]/ra[m]), float((H["r"][l-1][m]/ra[m])[-1]))
def kap(l, x):
    if l <= LNUM:
        cs, last = kap_spl[l]
        return cs(x) if x <= 15.0 else last
    return 1 - 1.85/l**2

def F0(s1sq, s2):
    def g(x):
        K = csK(x); kB = cskB(x); lam = 0.25 + x*x
        return 0.5*mu(x)*np.log1p(-s2/(np.cosh(np.pi*x)*K) + s1sq/(np.pi**2*lam*K*kB))
    v = quad(g, 0, 20.0, limit=400, epsabs=1e-12, epsrel=1e-10)[0]
    return v + 16*s1sq/(np.pi**5*800)          # nu > 20 tail: s1sq 64/(pi^4 nu^4) asymptotics

def Fl_principal(l, s1sq):
    g = lambda x: mu(x)*np.log1p(s1sq*kap(l, x)*64/(np.pi**4*(0.25 + x*x + l*l)**2))
    v = quad(g, 0, 15.0, limit=400, epsabs=1e-13, epsrel=1e-10)[0] + quad(g, 15.0, 400.0, limit=400, epsabs=1e-13, epsrel=1e-10)[0]
    return v + s1sq*kap(l, 400.0)*16/(np.pi**5*(400.0**2 + l*l))

def F_nonzero(s1sq, LSUM=400):
    pr = [Fl_principal(l, s1sq) for l in range(1, LSUM+1)]
    # remainder beyond LSUM in the small-r approximation: s1sq 16/(pi^5) Sum 1/(l^2+1/4)
    rem = s1sq*16/np.pi**5*float(mp.nsum(lambda l: 1/(l*l+0.25), [LSUM+1, mp.inf]))
    hm = [np.log1p(s1sq*rho[l-1])/(4*np.pi) for l in range(1, LH+1)]
    hrem = s1sq/(4*np.pi)*64/np.pi**4*float(mp.nsum(lambda l: 1/l**4, [LH+1, mp.inf]))
    return np.array(pr), rem, np.array(hm), hrem

def f1(s1sq, s2, detail=False):
    pr, rem, hm, hrem = F_nonzero(s1sq)
    v0 = F0(s1sq, s2)
    tot = v0 + pr.sum() + rem + hm.sum() + hrem
    if detail: return tot, dict(ell0=v0, principal=pr.sum()+rem, principal_ell1=pr[0], principal_tail=rem, harmonic=hm.sum()+hrem, harmonic_ell1=hm[0])
    return tot

if __name__ == "__main__":
    out = {"rho": rho[:10].tolist(), "Rhat": Rh[:10].tolist(), "c_ell": c_all[:10].tolist(), "dfit": dfit}
    tot, det = f1(1.0, 1.0, detail=True); out["symmetric_minus_balanced"] = det | {"total": tot}
    print("f1(L[pi/2]) - f1(balanced) =", tot, det)
    A0, B0 = 0.23596007274063982, 1.134914142902007
    out["T_threshold"] = f1(0.0, A0*(1-1e-9)); print("T family at threshold:", out["T_threshold"])
    json.dump(out, open(DATA / "f1_summary.json", "w"), indent=1, default=float)
