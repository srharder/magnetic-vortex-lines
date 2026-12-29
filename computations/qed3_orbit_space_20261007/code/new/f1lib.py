"""Vectorized order-one free energy f_1(s1sq, s2) - f_1(0,0) on the current-free variety at half flux (all sectors) and its
gradient.  Same content as f1_total.py, on fixed quadrature nodes."""
import numpy as np, mpmath as mp
from scipy.interpolate import CubicSpline
from pathlib import Path
BASE = str(Path(__file__).resolve().parents[4] / "computations" / "qed3_orbit_space_20261007" / "data" / "data") + "/"   # <repo>/computations/qed3_orbit_space_20261007/code/new/f1lib.py
mu = lambda x: x*np.tanh(np.pi*x)/(2*np.pi)
def gl(a, b, panels, n):
    x, w = np.polynomial.legendre.leggauss(n); X, Wt = [], []
    e = np.linspace(a, b, panels+1)
    for lo, hi in zip(e[:-1], e[1:]):
        X.append(0.5*(hi-lo)*x + 0.5*(hi+lo)); Wt.append(0.5*(hi-lo)*w)
    return np.concatenate(X), np.concatenate(Wt)
# ell = 0 nodes
d0 = np.load(BASE + "ell0_dense.npz"); m0 = d0["nu"] <= 20.0
csK = CubicSpline(d0["nu"][m0], d0["K_std"][m0]); cskB = CubicSpline(d0["nu"][m0], d0["k_B"][m0])
X0, W0 = gl(0, 20, 80, 12)
K0 = csK(X0); kB0 = cskB(X0); lam0 = 0.25 + X0**2; sech0 = 1/np.cosh(np.pi*X0); M0 = W0*mu(X0)
A_ = sech0/K0; B_ = 1/(np.pi**2*lam0*K0*kB0)          # X = 1 - s2 A_ + s1sq B_
TAIL0 = 16/(np.pi**5*800)
# ell >= 1 principal series
H = np.load(BASE + "ell_half_M40.npz"); nuL = H["nu"]; LNUM = 24
Xa, Wa = gl(0, 15, 60, 12)
t, wt = np.polynomial.legendre.leggauss(64); t = 0.5*(t+1); wt = 0.5*wt
Xb = 15/t; Wb = wt*15/t**2
XL = np.concatenate([Xa, Xb]); WL = np.concatenate([Wa, Wb])*mu(np.concatenate([Xa, Xb]))
RL = []
for l in range(1, LNUM+1):
    q2 = 0.25 + nuL**2 + l*l; ra = 64/(np.pi**4*q2**2); m = nuL <= 15.0
    cs = CubicSpline(nuL[m], H["r"][l-1][m]/ra[m]); last = float((H["r"][l-1][m]/ra[m])[-1])
    kap = np.where(XL <= 15.0, cs(np.minimum(XL, 15.0)), last)
    RL.append(kap*64/(np.pi**4*(0.25 + XL**2 + l*l)**2))
RL = np.array(RL)
mp.mp.dps = 20
TAILP = 16/np.pi**5*float(mp.nsum(lambda l: (1 - 1.85/l**2)/(l*l + 0.25), [LNUM+1, mp.inf]))
# harmonic forms
def Rhat_exact(k):
    k = mp.mpf(k); N = mp.gamma(1+k)**2/(4*mp.pi*mp.gamma(1+2*k))
    If = mp.quad(lambda w: w**k*mp.hyp2f1(k, k, 1+2*k, w), [0, 0.5, 0.9, 0.99, 1])
    return float(4*(N/k)*(mp.gamma(1+2*k)/mp.gamma(1+k)**2 - If))
LH = 60
import os
if os.path.exists(BASE + "Rhat.npy"): RH = np.load(BASE + "Rhat.npy")
else:
    RH = np.array([Rhat_exact(l) for l in range(1, LH+1)]); np.save(BASE + "Rhat.npy", RH)
c_num = np.array([np.mean(H["c_contact"][l-1][nuL <= 8]) for l in range(1, LNUM+1)])
ls = np.arange(12, LNUM+1); DFIT = np.mean((c_num[11:] - np.pi*ls/8)*ls)
C_ALL = np.array([c_num[l-1] if l <= LNUM else np.pi*l/8 + DFIT/l for l in range(1, LH+1)])
RHO = (RH/C_ALL)**2
TAILH = 1/(4*np.pi)*64/np.pi**4*float(mp.nsum(lambda l: 1/l**4, [LH+1, mp.inf]))

def F0(s1sq, s2):
    X = 1 - s2*A_ + s1sq*B_
    return 0.5*np.sum(M0*np.log(X)) + TAIL0*s1sq
def dF0(s1sq, s2):
    X = 1 - s2*A_ + s1sq*B_
    return 0.5*np.sum(M0*B_/X) + TAIL0, -0.5*np.sum(M0*A_/X)
def Gp(s):  return float(np.sum(WL*np.log1p(s*RL))) + s*TAILP
def dGp(s): return float(np.sum(WL*RL/(1 + s*RL))) + TAILP
def Gh(s):  return float(np.sum(np.log1p(s*RHO))/(4*np.pi)) + s*TAILH
def dGh(s): return float(np.sum(RHO/(1 + s*RHO))/(4*np.pi)) + TAILH
def f1(s1sq, s2, parts=False):
    a, b, c = F0(s1sq, s2), Gp(s1sq), Gh(s1sq)
    return (a + b + c, (a, b, c)) if parts else a + b + c
def grad(s1sq, s2):
    g1, g2 = dF0(s1sq, s2)
    return g1 + dGp(s1sq) + dGh(s1sq), g2
def stable(s1sq, s2):
    return np.all(1 - s2*A_ + s1sq*B_ > 0)
A0 = float(csK(0.0)); B0 = float(4/(np.pi**2*cskB(0.0)))
