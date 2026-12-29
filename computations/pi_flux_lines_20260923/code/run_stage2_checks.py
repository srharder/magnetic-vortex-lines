#!/usr/bin/env python3
"""Stage 2 checks: Green functions, transform normalization, vacuum kernel, and the half-flux root beta = 0.828."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mpmath import mp, mpf, mpc, pi, sqrt, tan, psi, legenq, cosh, findroot, quad, sinh, exp, re  # noqa: E402
import collective_kernel as CK  # noqa: E402
import homogeneous_saddles as H  # noqa: E402

mp.dps = 15
OUT = H.OUT
rep = {}
t0 = time.time()

# 1. Green function identities
h = mpf("0.7857030476"); mu = h - mpf(1) / 2
u = mpf("1.3")
q_std = legenq(h - 1, 0, cosh(u), type=3) / (2 * pi)
q_alt = legenq(-h, 0, cosh(u), type=3) / (2 * pi)  # Q_{h^- - 1} with h^- = 1 - h  ->  index -h
print(f"G_+ via hyp2f1 {CK.G_std(h,u)}  via legenq {q_std}")
print(f"G_- via identity {CK.G_alt(mu,u)}  via legenq(-h) {q_alt}")
rep["green_identity"] = {"G_plus_hyp": float(CK.G_std(h, u)), "G_plus_legenq": float(re(q_std)), "G_minus_identity": float(CK.G_alt(mu, u)), "G_minus_legenq": float(re(q_alt))}
# coincident difference -> tan(pi mu)/2
u_small = mpf("1e-4")
print(f"G_- - G_+ at u=1e-4: {CK.G_alt(mu,u_small) - CK.G_std(h,u_small)}  expected tan(pi mu)/2 = {tan(pi*mu)/2}")

# 2. transform normalization: hat G_+(p) = 1/(p^2 + nu^2)
for p in (mpf("0.3"), mpf("1.1")):
    tr = CK.transform(lambda uu: CK.G_std(h, uu), p, umax=140)
    print(f"transform of G_+ at p={p}: {tr}  expected {1/(p*p+mu*mu)}")
    rep.setdefault("transform_check", []).append({"p": float(p), "numerical": float(tr), "exact": float(1 / (p * p + mu * mu))})
# zero-momentum bubble: numerical vs psi'(h)/(4 pi nu)
b0 = 2 * pi * quad(lambda uu: sinh(uu) * CK.G_std(h, uu) ** 2, [0, 0.5, 2, 6, 15, 120])
print(f"B(0) numerical {b0}  exact psi'(h)/(4 pi nu) = {CK.bubble0_std(mu)}")
rep["bubble0_check"] = {"numerical": float(b0), "exact": float(CK.bubble0_std(mu))}

# 3. vacuum kernel (alpha=0, sigma=0): K_bb(0) = F_alpha(0,0) = pi/8 and the p-dependence.  (K_ss is IR singular
#    in the vacuum because the m = 0 channel is massless on H^2, so only K_bb is tested here.)
Kv = CK.Kernel(0, 0, m_max=30)
print(f"\nvacuum: F_alpha(0,0) = {Kv.F_alpha0}  (pi/8 = {pi/8})")
vac = []
for p in (mpf("0.25"), mpf("0.5"), mpf("1.0"), mpf("2.0")):
    S0, S1, S2 = Kv.std_sums(p)
    Kbb = Kv.F_alpha0 - 4 * S2
    ratio = Kbb / sqrt(p * p + mpf(1) / 4)
    vac.append({"p": float(p), "Kbb": float(Kbb), "Kbb_over_sqrt": float(ratio)})
    print(f"  p={p}: K_bb = {Kbb}  K_bb/sqrt(p^2+1/4) = {ratio}   (pi/4 = {pi/4})")
rep["vacuum_kernel"] = vac
print(f"({time.time()-t0:.0f}s)")

# 4. half-flux standard line: K_sb = 0 by symmetry, root of K_bb(p) at beta ~ 0.828
s_half = H.sigma_std_root(mpf(1) / 2)
K = CK.Kernel(mpf(1) / 2, s_half, m_max=40)
print(f"\nhalf flux: F_alpha = {K.F_alpha0}  G_alpha = {K.G_alpha0}  G_sigma = {K.G_sigma0}  (mode sum K_ss(0) = {K.std_p0_modesum()})")
scan = []
for p in (mpf(0), mpf("0.3"), mpf("0.6"), mpf("0.8"), mpf("0.83"), mpf("0.9"), mpf("1.2"), mpf("2.0")):
    Kss, Ksb, Kbb, _ = K.K(p)
    kr, _ = K.K_red(p)
    scan.append({"p": float(p), "Kss": float(Kss), "Ksb": float(Ksb), "Kbb": float(Kbb), "Kred": float(kr)})
    print(f"  p={float(p):.2f}: K_ss={float(Kss):+.6f} K_sb={float(Ksb):+.2e} K_bb={float(Kbb):+.6f} K_red={float(kr):+.6f}")
root = findroot(lambda p: K.K_red(p)[0], (mpf("0.8"), mpf("0.86")), solver="anderson", tol=1e-10)
print(f"  root p0 = {root}   (independent value 0.828016; earlier continuum estimate 0.82742-0.82802)")
rep["half_flux"] = {"scan": scan, "root": float(root), "m_max": 40}
# m_max sensitivity
K2 = CK.Kernel(mpf(1) / 2, s_half, m_max=25)
root2 = findroot(lambda p: K2.K_red(p)[0], (mpf("0.8"), mpf("0.86")), solver="anderson", tol=1e-10)
print(f"  root with m_max=25: {root2}")
rep["half_flux"]["root_mmax25"] = float(root2)

rep["seconds"] = time.time() - t0
json.dump(rep, open(OUT / "stage2_checks.json", "w"), indent=2)
print(f"\nwrote stage2_checks.json ({rep['seconds']:.0f}s)")
