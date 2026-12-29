#!/usr/bin/env python3
"""Cutoff scan of a Nambu endpoint profile in the proper-time scheme on two lattice spacings, Richardson extrapolation in
h (artifact ~ h^2), then extrapolation in Lambda with the forms a + (u log L + v)/L [Sep 18], a + b/L + c/L^2, a + b L^-0.84.
usage: nambu_scan2.py [--nomu] <saddle json | sep18> L h1,h2 lambdas [case s_star]
env:   NAMBU_WORKERS (parallel channels, default 1), NAMBU_OUT (output directory), NAMBU_SCAN_NOMU=1 (set the potential to zero)"""
import sys, os, json, time, numpy as np
from scipy.special import erfc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]   # <repo>/computations/<folder>/code/<file>.py
from nambu_sphere import NambuSphere, S_STAR
from nambu_saddle import NambuSaddle, CASES, reflect, ZTOL, get_pool
import nambu_saddle as ns
C18 = [-0.112873562489, -0.0508330608529, -0.0228333780316, -0.00347514301560, 0.00434419751381, 0.0167148691312,
       0.0171707291532, 0.0266162541237, 0.0209235302893, 0.0275845423715, 0.0154647028376, 0.0189337057329]
A18 = [-0.0194066927621, -0.00642403937649, -0.00261561862377, -0.00128086181131, -0.000697386452029, -0.000393947120039,
       -0.000227787085163, -0.000121330604419, -0.0000637771098919, -0.0000204374013393, -0.00000622450691905, 0.00000889732810567]

def _scan_job(args):
    """Proper-time sums of one (m, block) channel: endpoint minus half line minus half vacuum, for each cutoff (runs in a worker)."""
    m, bspec, prof, s_star, lambdas = args
    sph = ns._WORKER_STATE["sph"]; A_u, A_v, S_u, S_v, mu_u, mu_v = prof
    Hu = 0.5 + 0 * sph.rho_u; Hv = 0.5 + 0 * sph.rho_v; Su = s_star + 0 * sph.rho_u; Sv = s_star + 0 * sph.rho_v; Zu = 0 * sph.rho_u; Zv = 0 * sph.rho_v
    left = bspec if m == 0 else ("paired",)
    ep = sph.spectrum(m, A_u, A_v, S_u, S_v, left, ("regular",), mu_u=mu_u, mu_v=mu_v, s_star=s_star)
    li = sph.spectrum(m, Hu, Hv, Su, Sv, left, reflect(left), s_star=s_star)
    va = sph.spectrum(m, Zu, Zv, Zu, Zv, ("regular",), ("regular",))
    tots = []
    for Lam in lambdas:
        tot = 0.0
        for E, c in ((ep, 1.0), (li, -0.5), (va, -0.5)):
            a = np.abs(E); nz = a > ZTOL
            tot += c * (-0.5 * float((a[nz] * erfc(a[nz] / Lam)).sum()) + Lam / (2 * np.sqrt(np.pi)) * float(np.exp(-(a / Lam) ** 2).sum()))
        tots.append(tot)
    return tots

def pt_scan(which, P, PS, mu_P, s_star, x, L, h, lambdas, mu_basis="puncture0", workers=1):
    blocks = CASES[which]; sph = NambuSphere(L=L, h=h)
    sd = NambuSaddle(sph, blocks, Lam=8.0, P=P, PS=PS, mu_P=mu_P, s_star=s_star, workers=1, mu_basis=mu_basis)
    A_u, A_v, S_u, S_v, mu_u, mu_v = sd.profiles(np.asarray(x))
    I = 0.5 * (0.5 * h * float(np.sum(S_u ** 2 + S_u[::-1] ** 2 - s_star ** 2)) + 0.5 * h * float(np.sum(S_v ** 2 + S_v[::-1] ** 2 - s_star ** 2)))
    JMAX = int(3 * max(lambdas)) + 6
    out = {Lam: 0.0 for Lam in lambdas}; wsum = sum(w for _, w, _ in blocks)
    prof = (A_u, A_v, S_u, S_v, mu_u, mu_v)
    jobs = [(int(m), bspec, prof, s_star, list(lambdas)) for m in range(-JMAX, JMAX + 1) for bspec, w, name in blocks]
    wts = [w for m in range(-JMAX, JMAX + 1) for bspec, w, name in blocks]
    if workers > 1:
        results = list(get_pool(L, h, workers).map(_scan_job, jobs, chunksize=1))
    else:
        ns._WORKER_STATE["sph"] = sph; results = [_scan_job(j) for j in jobs]
    for w, tots in zip(wts, results):
        for Lam, t in zip(lambdas, tots):
            out[Lam] += w * t
    area_u = 0.5 * h * 2 * np.pi * sph.Om_u ** 2; area_v = 0.5 * h * 2 * np.pi * sph.Om_v ** 2
    Imu = float((area_u * mu_u ** 2).sum() + (area_v * mu_v ** 2).sum())
    for Lam in lambdas:
        out[Lam] += wsum * Lam / np.sqrt(np.pi) * I - wsum * Lam / (2 * np.pi * np.sqrt(np.pi)) * Imu
    return out

def extrapolate(lams, vals):
    x = np.array(lams, float); y = np.array(vals); res = {}
    for name, sel, cols in (("log, L>=8", x >= 8, lambda x: [1 + 0 * x, np.log(x) / x, 1 / x]),
                            ("log, L>=6", x >= 6, lambda x: [1 + 0 * x, np.log(x) / x, 1 / x]),
                            ("log, L>=4", x >= 4, lambda x: [1 + 0 * x, np.log(x) / x, 1 / x]),
                            ("1/L+1/L^2, L>=8", x >= 8, lambda x: [1 + 0 * x, 1 / x, 1 / x ** 2]),
                            ("1/L+1/L^2, L>=6", x >= 6, lambda x: [1 + 0 * x, 1 / x, 1 / x ** 2]),
                            ("L^-0.84, L>=8", x >= 8, lambda x: [1 + 0 * x, x ** -0.84])):
        if sel.sum() >= len(cols(x[:1])):
            res[name] = float(np.linalg.lstsq(np.array(cols(x[sel])).T, y[sel], rcond=None)[0][0])
    return res

if __name__ == "__main__":
    if sys.argv[1] == "--nomu":                     # same as NAMBU_SCAN_NOMU=1: evaluate the profile with the potential set to zero
        os.environ["NAMBU_SCAN_NOMU"] = "1"; sys.argv.pop(1)
    src = sys.argv[1]; L = float(sys.argv[2]); hs = [float(v) for v in sys.argv[3].split(",")]
    lambdas = [float(v) for v in sys.argv[4].split(",")]
    if src == "sep18":
        which = "symmetric"; P = PS = 12; mu_P = 4; s_star = S_STAR; x = np.concatenate([A18, S_STAR / 2 * np.array(C18), np.zeros(4)]); tag = "sep18"
    else:
        rec = json.load(open(src)); which = rec["which"]; P = rec["P"]; PS = rec["PS"]; mu_P = rec.get("mu_P", 4); s_star = rec["s_star"]; x = rec["x"]
        tag = src.split("/")[-1].replace(".json", "")
    mu_basis = rec.get("mu_basis", "puncture0") if src != "sep18" else "puncture0"
    workers = int(os.environ.get("NAMBU_WORKERS", "1")); OUT = os.environ.get("NAMBU_OUT", str(REPO / "computations" / "hyqed_flux_lines_20260925" / "data"))
    if os.environ.get("NAMBU_SCAN_NOMU", "0") == "1":
        x = list(x[:P + PS]) + [0.0] * (len(x) - P - PS); tag += "_nomu"
    t0 = time.time(); scans = {}
    for h in hs:
        scans[h] = pt_scan(which, P, PS, mu_P, s_star, x, L, h, lambdas, mu_basis=mu_basis, workers=workers)
        print(f"[{tag}] h={h}: " + "  ".join(f"L={Lam:g}: {scans[h][Lam]:.6f}" for Lam in lambdas) + f"   [{time.time()-t0:.0f}s]", flush=True)
    h1, h2 = sorted(hs)[-1], sorted(hs)[-2]          # coarser, finer
    rich = {Lam: (h1 ** 2 * scans[h2][Lam] - h2 ** 2 * scans[h1][Lam]) / (h1 ** 2 - h2 ** 2) for Lam in lambdas}
    print(f"[{tag}] Richardson h->0: " + "  ".join(f"L={Lam:g}: {rich[Lam]:.6f}" for Lam in lambdas), flush=True)
    ex = extrapolate(lambdas, [rich[Lam] for Lam in lambdas]); exf = extrapolate(lambdas, [scans[h2][Lam] for Lam in lambdas])
    print(f"[{tag}] Lambda -> inf (Richardson data): " + ", ".join(f"{k}: {v:.5f}" for k, v in ex.items()) + "   (per N)")
    print(f"[{tag}] Lambda -> inf (finest lattice only): " + ", ".join(f"{k}: {v:.5f}" for k, v in exf.items()))
    json.dump({"source": src, "which": which, "L": L, "hs": hs, "lambdas": lambdas, "scans": {str(h): {str(k): v for k, v in s.items()} for h, s in scans.items()},
               "richardson": {str(k): v for k, v in rich.items()}, "extrap_richardson": ex, "extrap_finest": exf},
              open(f"{OUT}/scan2_{tag}_L{L:g}.json", "w"), indent=1)
