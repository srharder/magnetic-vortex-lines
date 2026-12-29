"""Scalar (amplitude, phase) channels of the symmetric paired line P at all circle momenta.

Stability of the paired half-flux line of the UNGAUGED
Higgs-Yukawa theory (regime H), where the gauge field is a background and only
the pairing field fluctuates.  The bubbles are those of
src/adar_piflux/hyqed_paired_family.py (Sept 22) with the rank-one alternate
corrections removed, i.e. every Majorana sector standard (domain P), at the
conformal amplitude s_0 = 0.3135855777 (root of the gap equation).

Checks: L = 0 reproduces hyqed_paired_20260909 (amplitude 0.12775818, phase
0.03567785 at nu = 0; constant modes 0.11529383 and 0).

Output: data/spectra/paired_scalar_channels.json
"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]   # repository root
DATA = str(REPO / "computations" / "hyqed_defect_rg_20261025" / "data")
sys.path.insert(0, str(REPO / "src"))
import numpy as np
from scipy.special import roots_legendre
from adar_piflux.hyqed_pairing import spinor_coefficients
from adar_piflux.hyqed_gauge import spinor_norm_difference
from adar_piflux.hyqed_flavor_split_paired import signed_spinor, saddle
from adar_piflux import hyqed_paired_family as fam
from adar_piflux.hyqed_paired import gap_function, gap_derivative

OUT = DATA + "/spectra"
t0 = time.time()


def bubbles_P(r, d, max_l, order=256, tail=24.):
    """hyqed_paired_family.bubbles without the alternate-sector corrections (all standard)."""
    mmax = int(np.ceil(tail / r)) + max_l + 3
    ns = np.arange(mmax + 1); mass = np.hypot(ns, d)
    ap, bp, dp = signed_spinor(d, np.array([r]))
    ap, bp, dp = float(ap[0]), float(bp[0]), float(dp[0])
    a, b = spinor_coefficients(mass, r, order=order); D = spinor_norm_difference(mass, r, order=order)
    a[0], b[0], D[0] = ap, bp, dp
    cc = d / mass * b; ee = ns / mass * b
    ar = np.r_[a[:0:-1], a]; cr = np.r_[cc[:0:-1], cc]; er = np.r_[-ee[:0:-1], ee]
    out = np.zeros((max_l + 1, 5, 5), complex)
    for L in range(max_l + 1):
        if L == 0:
            deg = np.r_[1., np.full(mmax, 2.)]
            h = deg @ (D + 2 * ee * ee) / np.pi; eta = deg @ (D + 2 * b * b) / np.pi
            fr = 2 * (deg @ (D + 2 * cc * cc)) / np.pi; ht = 2 * h; ath = 2 * (deg @ D) / np.pi
            ac = 2 * (deg @ (a * cc)); diff_ce = diff_ea = 0.
        else:
            aa = ar[L:] @ ar[:-L]; cprod = cr[L:] @ cr[:-L]; eprod = er[L:] @ er[:-L]
            h = (aa - cprod + eprod) / np.pi; eta = (aa + cprod + eprod) / np.pi
            fr = 2 * (aa + cprod - eprod) / np.pi; ht = 2 * h; ath = 2 * (aa - cprod - eprod) / np.pi
            ac = ar[L:] @ cr[:-L] + cr[L:] @ ar[:-L]
            diff_ce = er[L:] @ cr[:-L] - cr[L:] @ er[:-L]
            diff_ea = er[L:] @ ar[:-L] - ar[L:] @ er[:-L]
        out[L] = np.diag([h, eta, -fr, ht, ath])
        out[L, 1, 2] = np.sqrt(2) * ac / np.pi; out[L, 2, 1] = -out[L, 1, 2]
        out[L, 1, 4] = -1j * np.sqrt(2) * diff_ce / np.pi; out[L, 4, 1] = -out[L, 1, 4]
        out[L, 2, 4] = out[L, 4, 2] = 2j * diff_ea / np.pi
    return out


def calculate_P(d, max_l=16, smin=.003, smax=36., radial_order=200, spinor_order=320, tail=26., nu=(0., .3, 1., 3.)):
    q, w = roots_legendre(radial_order); width = np.log(smax / smin)
    r = smin * np.exp((q + 1) * width / 2); w = w * width * r / 2
    raw = np.array([bubbles_P(s, d, max_l, spinor_order, tail) for s in r])
    data = dict(d=d, r=r, weights=w, bubbles=raw, smin=smin, smax=smax)
    data.update(fam.transform(data, np.asarray(nu)))
    return data


def uniform_bounds_P(d, smin=.0015, radial_order=240, spinor_order=448, smax=48., tail=30.):
    """Copy of hyqed_paired_family.uniform_angular_bounds for domain P (no alternate term)."""
    q, w = roots_legendre(radial_order)
    width = np.log(smax / smin); r = smin * np.exp((q + 1) * width / 2); w = w * width * r / 2
    integrands = []
    for distance in r:
        ns = np.arange(int(np.ceil(tail / distance)) + 3); mass = np.hypot(ns, d)
        ap, bp, _ = signed_spinor(d, np.array([distance])); ap, bp = ap[0], bp[0]
        a, b = spinor_coefficients(mass, distance, spinor_order); a[0] = ap; b[0] = bp
        ah, bh = spinor_coefficients(ns + .5, distance, spinor_order)
        av = np.r_[ah[0], (ah[1:] + ah[:-1]) / 2]
        ev = np.r_[0., (bh[1:] + bh[:-1]) / 2]
        grad_a = 2 * np.sum(np.diff(ah) ** 2)
        grad_e = 4 * bh[0] ** 2 + 2 * np.sum(np.diff(bh) ** 2)
        norm = lambda x: np.sqrt(2 * np.dot(x, x))
        da = norm(a[1:] - av[1:]); e = ns / mass * b
        de = norm(e[1:] - ev[1:])
        error_e = de * (norm(e[1:]) + norm(ev[1:])) + .25 * grad_e
        norm_c_squared = bp * bp + 2 * np.sum((d / mass[1:] * b[1:]) ** 2)
        error_a = (da * (norm(a[1:]) + norm(av[1:])) + 2 * (abs(ap - av[0]) * av[1] + ap * da) + .25 * grad_a)
        integrands.append([2 * np.sinh(distance) * (error_a + norm_c_squared + error_e),
                           8 * np.tanh(distance / 2) * (norm_c_squared + error_e)])
    integrands = np.asarray(integrands)
    values = w @ integrands + smin * integrands[0]
    return dict(scalar=float(values[0]), harmonic=float(values[1]))


s0 = saddle(0.0)
res = {"script": "computations/hyqed_defect_rg_20261025/code/spectra/paired_scalar_channels.py", "s0": s0,
       "gap_residual": float(gap_function(s0)),
       "constant_phase_exact": float(gap_function(s0) / (2 * np.pi)),
       "constant_amplitude_exact": float((gap_function(s0) + s0 * gap_derivative(s0)) / (2 * np.pi))}
runs = []
for cfg in [dict(smin=.003, smax=36., radial_order=160, spinor_order=256, tail=24.),
            dict(smin=.0015, smax=40., radial_order=220, spinor_order=320, tail=26.)]:
    t1 = time.time()
    data = calculate_P(s0, max_l=16, nu=(0., .3, 1., 3.), **cfg)
    kh = np.real(data["amplitude"])            # (L, nu)
    ke = np.real(data["kernel"][:, :, 0, 0])  # phase-phase entry (gauge mixings dropped)
    const = np.real(data["constant_scalar"])   # (L, 2): Casimir-zero values of h, eta
    run = dict(config=cfg, nu=[0., .3, 1., 3.], amplitude=kh.tolist(), phase=ke.tolist(), constant=const.tolist(),
               min_amplitude=float(kh.min()), min_phase=float(ke.min()),
               min_constant_amplitude=float(const[:, 0].min()), min_constant_phase_L_ge_1=float(const[1:, 1].min()),
               seconds=time.time() - t1)
    runs.append(run)
    print(json.dumps({k: run[k] for k in ("config", "min_amplitude", "min_phase", "min_constant_amplitude",
                                            "min_constant_phase_L_ge_1", "seconds")}))
    print(" L=0..4 amplitude nu=0:", kh[:5, 0], " phase nu=0:", ke[:5, 0])
    print(" constant (h, eta) L=0..4:", const[:5])
res["runs"] = runs
t1 = time.time()
res["uniform_bound_P"] = uniform_bounds_P(s0)
res["uniform_bound_seconds"] = time.time() - t1
print("uniform bound:", res["uniform_bound_P"])
res["seconds"] = time.time() - t0
with open(OUT + "/paired_scalar_channels.json", "w") as f:
    json.dump(res, f, indent=1, default=float)
print("done %.1f s" % res["seconds"])
