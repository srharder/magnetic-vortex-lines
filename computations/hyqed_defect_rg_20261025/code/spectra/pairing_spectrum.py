"""Pairing-channel spectrum of the unpaired half-flux lines of large-N HY / HYQED.

Uses only stored H2 x S1 radial data (no new fermion sums except the direct
check of the cos(theta) term):
  - data/inputs/hyqed_unpaired_full_stability_20260920/fine.npz : qbar = 1 scan with
    <cos theta> = 0 (the kernel of L[+-pi/2]), L = 0..64, pairing_difference;
  - data/inputs/hyqed_pairing_20260909/{finer,fine}_standard.npz : zero_image = -1
    (all flavors at theta = pi), L = 0..24;
  - data/inputs/hyqed_pairing_20260909/refined.npz : zero_image = 0, L = 0..12.

Kernel structure:
  K_0(nu; qbar)   = K_0(nu; 1) - (1 - qbar) sech(pi nu)/(4 pi)     (L = 0)
  K_L(nu; zeta)   = K_L(nu; 0) + 2 zeta T_L(nu),  K_{-L}(nu; zeta) = K_L(nu; -zeta)
with zeta = <cos theta> and T_L the transform of b0 b_L / pi.
Continuation to a real dimension: nu = -i (Delta - 1/2), sech(pi nu) -> 1/sin(pi Delta).

Outputs: data/spectra/pairing_spectrum.json
"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]   # repository root
DATA = str(REPO / "computations" / "hyqed_defect_rg_20261025" / "data")
sys.path.insert(0, str(REPO / "src"))
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import simpson
from adar_piflux.hyqed_pairing import (dimension_kernel, principal_harmonics,
                                       vacuum_kernel, spinor_coefficients)

OUT = DATA + "/spectra"
t0 = time.time()


def load_scan(path, key="difference"):
    d = np.load(path)
    return dict(s=d["s"], weights=d["weights"], difference=d[key],
                nu=d["nu"], kernels=d["pairing_kernels"] if "pairing_kernels" in d.files else d["kernels"])


full = load_scan(DATA + "/inputs/hyqed_unpaired_full_stability_20260920/fine.npz", "pairing_difference")
finer = load_scan(DATA + "/inputs/hyqed_pairing_20260909/finer_standard.npz")
fine = load_scan(DATA + "/inputs/hyqed_pairing_20260909/fine_standard.npz")
refined = load_scan(DATA + "/inputs/hyqed_pairing_20260909/refined.npz")
scans = {"full_q1_smax%g" % full["s"][-1]: full, "finer_m1_smax%g" % finer["s"][-1]: finer,
         "fine_m1_smax%g" % fine["s"][-1]: fine, "refined_z0_smax%g" % refined["s"][-1]: refined}


from scipy.special import gamma as Gamma
from adar_piflux.hyqed_pairing import _harmonics_with_eigenvalue

_cacheP = {}


def harmonics(scan, key, lam):
    """P with Laplacian eigenvalue lam on the scan's radial grid, cached."""
    k = (id(scan), key)
    if k not in _cacheP:
        _cacheP[k] = _harmonics_with_eigenvalue(scan["s"], lam)   # shape (n_s, n_lam)
    return _cacheP[k]


def kernel_nu(scan, nu, L, key=None):
    """K_L on the principal series, re-transformed from the stored radial difference."""
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    P = harmonics(scan, key, 0.25 + nu ** 2) if key else principal_harmonics(scan["s"], nu)
    meas = 2 * np.pi * scan["weights"] * np.sinh(scan["s"])
    return vacuum_kernel(nu, L) - (scan["difference"][:, L] * meas) @ P


def vac_dim(D, L):
    """Continuation of (1/4)|Gamma((L+3/2+i nu)/2)/Gamma((L+1/2+i nu)/2)|^2 to i nu = Delta - 1/2."""
    D = np.asarray(D, dtype=float)
    return 0.25 * Gamma((L + D + 1) / 2) * Gamma((L + 2 - D) / 2) / (Gamma((L + D) / 2) * Gamma((L + 1 - D) / 2))


def kernel_dim_grid(scan, Dgrid, L, key):
    """Continued K_L(Delta) on a grid of real Delta (one vectorized ODE solve per scan and grid)."""
    Dgrid = np.asarray(Dgrid, dtype=float)
    P = harmonics(scan, key, Dgrid * (1 - Dgrid))
    meas = 2 * np.pi * scan["weights"] * np.sinh(scan["s"])
    return vac_dim(Dgrid, L) - (scan["difference"][:, L] * meas) @ P


def kernel_dim(scan, Delta, L):
    return float(dimension_kernel(scan, Delta, L))



res = {"script": "computations/hyqed_defect_rg_20261025/code/spectra/pairing_spectrum.py",
       "inputs": {k: {"smin": float(v["s"][0]), "smax": float(v["s"][-1]), "n_radial": int(len(v["s"]))}
                  for k, v in scans.items()}}
main = full
from scipy.interpolate import CubicSpline

# ---- 1. consistency: re-transform and continuation reproduce the stored kernels at nu = 0 ----
chk = {}
for name, sc in scans.items():
    chk[name] = dict(K0_nu0_retransformed=float(kernel_nu(sc, [0.0], 0)[0]),
                     K0_nu0_stored=float(sc["kernels"][0, 0]),
                     K0_at_Delta_half_module=kernel_dim(sc, 0.5, 0),
                     K0_at_Delta_1p2_module=kernel_dim(sc, 1.2, 0),
                     K0_at_Delta_1p2_grid=float(kernel_dim_grid(sc, [1.2], 0, "chk")[0]))
res["check_retransform"] = chk
print("retransform check:", json.dumps(chk, indent=1))

# ---- 2. L = 0, qbar = 1: continued kernel and its root (pairing defect operator) ----
Dgrid = np.linspace(0.5, 1.96, 1461)
K0D = {}
roots_q1 = {}
for name, sc in scans.items():
    vals = kernel_dim_grid(sc, Dgrid, 0, "D")
    K0D[name] = vals
    i = np.where(np.diff(np.sign(vals)) != 0)[0]
    rts = [brentq(lambda D: kernel_dim(sc, D, 0), Dgrid[j], Dgrid[j + 1], xtol=1e-12) for j in i]
    roots_q1[name] = rts
print("L=0 qbar=1 roots by data set:", roots_q1)
res["L0_qbar1_roots"] = roots_q1
mainname = [k for k in roots_q1 if k.startswith("full")][0]
Dp1 = roots_q1[mainname][0]
res["Delta_pair_qbar1"] = Dp1
res["K0_at_Delta1_qbar1"] = kernel_dim(main, 1.0, 0)
res["shadow_check"] = {str(D): [kernel_dim(main, D, 0), kernel_dim(main, 1 - D, 0)] for D in (0.6, 0.75, 0.9)}
K0spl = CubicSpline(Dgrid, K0D[mainname])
K0half = kernel_dim(main, 0.5, 0)
qc = 1 - 4 * np.pi * K0half
res["K0_at_Delta_half"] = K0half
res["qbar_threshold"] = qc
print("K0(1/2) =", K0half, " qbar_c =", qc, " K0(1) =", res["K0_at_Delta1_qbar1"])


def K0q(D, q, exact=False):
    base = kernel_dim(main, D, 0) if exact else float(K0spl(D))
    return base - (1 - q) / (4 * np.pi * np.sin(np.pi * D))


# ---- 3. roots versus qbar: Delta_- in (1/2, 1), Delta_+ in (1, 2); complex for qbar < qbar_c ----
qlist = [1.0, 0.999, 0.99, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.13, 0.12, round(qc + 2e-4, 6)]
table = []
for q in qlist:
    row = {"qbar": q}
    if q < 1:
        g = np.linspace(0.5 + 1e-9, 1 - 1e-9, 20001)
        v = np.array([K0q(x, q) for x in g])
        i = np.where(np.diff(np.sign(v)) != 0)[0]
        if len(i) and v[0] > 0:
            r = brentq(lambda x: K0q(x, q), g[i[0]], g[i[0] + 1], xtol=1e-13)
            row["Delta_minus"] = brentq(lambda x: K0q(x, q, True), max(0.5, r - 1e-3), min(1 - 1e-12, r + 1e-3), xtol=1e-12) \
                if K0q(max(0.5, r - 1e-3), q, True) * K0q(min(1 - 1e-12, r + 1e-3), q, True) < 0 else r
        g = np.linspace(1 + 1e-7, 1.95, 20001)
        v = np.array([K0q(x, q) for x in g])
        idx = np.where(np.diff(np.sign(v)) != 0)[0]
        row["Delta_plus"] = brentq(lambda x: K0q(x, q, True), g[idx[0]], g[idx[0] + 1], xtol=1e-11) if len(idx) else None
        row["Delta_minus_pole_estimate"] = 1 - (1 - q) / (4 * np.pi ** 2 * res["K0_at_Delta1_qbar1"])
    else:
        row["Delta_minus"] = None
        row["Delta_plus"] = Dp1
    table.append(row)
    print(row)
res["roots_vs_qbar"] = table

# complex dimensions below threshold: zero of K on the principal series
nus = np.linspace(0, 3, 601)
K0nu = kernel_nu(main, nus, 0, "nus")
cplx = []
for q in [0.1, 0.0, -0.5, -1.0]:
    v = K0nu - (1 - q) / (4 * np.pi * np.cosh(np.pi * nus))
    idx = np.where(np.diff(np.sign(v)) != 0)[0]
    if len(idx):
        cs = CubicSpline(nus, v)
        n0 = brentq(cs, nus[idx[0]], nus[idx[0] + 1])
        cplx.append({"qbar": q, "K_nu0": float(v[0]), "nu0": float(n0)})
print("complex:", cplx)
res["complex_below_threshold"] = cplx

# ---- 4. channels L = +-1, +-2 for L[e^{i theta} 1] (zeta = cos theta): lowest roots ----
chan = {}
for L in (1, 2):
    k0g = kernel_dim_grid(main, Dgrid, L, "D")
    kmg = kernel_dim_grid(finer, Dgrid, L, "D")
    for zeta in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for sgnL in (+1, -1):
            z = zeta * sgnL      # K_{-L}(zeta) = K_L(-zeta)
            v = k0g + z * (k0g - kmg)
            idx = np.where(np.diff(np.sign(v)) != 0)[0]
            r = None
            if len(idx):
                f = lambda D: kernel_dim(main, D, L) + z * (kernel_dim(main, D, L) - kernel_dim(finer, D, L))
                r = brentq(f, Dgrid[idx[0]], Dgrid[idx[0] + 1], xtol=1e-11)
            mask = Dgrid <= Dp1
            chan["L=%+d,zeta=%+.1f" % (sgnL * L, zeta)] = dict(root=r, K_at_half=float(v[0]),
                                                              min_on_half_to_Dpair=float(v[mask].min()))
print("L=+-1,+-2:", json.dumps(chan, indent=0)[:3000])
res["channels_L12"] = chan

# ---- 5. positivity of all channels for every zeta in [-1, 1] (current-carrying L[e^{i theta} 1] in H) ----
nu_common = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
Lmax = 24
Kz0 = np.array([kernel_nu(main, nu_common, L, "nuc") for L in range(Lmax + 1)])
Km1 = np.array([kernel_nu(finer, nu_common, L, "nuc") for L in range(Lmax + 1)])
Kp1 = 2 * Kz0 - Km1           # zeta = +1 in channel L  (= zeta = -1 in channel -L)
res["positivity_all_zeta"] = dict(min_zeta0=float(Kz0.min()), min_zeta_m1=float(Km1.min()), min_zeta_p1=float(Kp1.min()),
                                  argmin_zeta_m1_L_nu=[int(x) for x in np.unravel_index(Km1.argmin(), Km1.shape)],
                                  L0_zeta_independence=float(np.max(np.abs(Kz0[0] - Km1[0]))),
                                  nu_values=nu_common.tolist(), Lmax=Lmax)
print("positivity:", res["positivity_all_zeta"])

# ---- 6. order-N^0 potential from the phi determinant: f1_phi = sum_L int dnu mu(nu) log K_L ----
mu = lambda n: n * np.tanh(np.pi * n) / (2 * np.pi)
nuf = np.linspace(0, 8, 801)
K0f = kernel_nu(main, nuf, 0, "nuf")
Cphi = simpson(mu(nuf) * (1 / np.cosh(np.pi * nuf)) / (2 * np.pi * K0f), x=nuf)
res["C_phi_adjoint"] = float(Cphi)
K0f_b = kernel_nu(finer, nuf, 0, "nuf")
res["C_phi_adjoint_finer_set"] = float(simpson(mu(nuf) * (1 / np.cosh(np.pi * nuf)) / (2 * np.pi * K0f_b), x=nuf))
nuf2 = np.linspace(0, 8, 401)
K0f2 = kernel_nu(main, nuf2, 0, "nuf2")
res["C_phi_adjoint_half_grid"] = float(simpson(mu(nuf2) * (1 / np.cosh(np.pi * nuf2)) / (2 * np.pi * K0f2), x=nuf2))
print("C_phi =", Cphi, res["C_phi_adjoint_finer_set"], res["C_phi_adjoint_half_grid"])

# T_L directly: T_L(nu) = 2 int ds sinh(s) b0(s) b_L(s) P_nu(cosh s)
from scipy.special import roots_legendre
xg, wg = roots_legendre(400)
lo, hi = np.log(1e-4), np.log(40.0)
sg = np.exp((xg + 1) * (hi - lo) / 2 + lo); wgs = wg * (hi - lo) / 2 * sg
nuT = np.linspace(0, 8, 321)
PT = principal_harmonics(sg, nuT)
b0 = 1 / (4 * np.pi * np.cosh(sg / 2))
TL, KL0 = {}, {}
for L in range(1, 25):
    bL = np.array([spinor_coefficients([L], x, order=512)[1][0] for x in sg])
    TL[L] = 2 * (wgs * np.sinh(sg) * b0 * bL) @ PT
    KL0[L] = kernel_nu(main, nuT, L, "nuT")
Tcheck = {}
for L in (1, 2, 3, 5, 10):
    Tcheck[L] = dict(T_direct_nu0=float(TL[L][0]),
                     T_from_zeta_difference_nu0=float((kernel_nu(main, [0.], L)[0] - kernel_nu(finer, [0.], L)[0]) / 2),
                     T_direct_nu1=float(TL[L][40]),
                     T_from_zeta_difference_nu1=float((kernel_nu(main, [1.], L)[0] - kernel_nu(finer, [1.], L)[0]) / 2))
res["T_L_check"] = Tcheck
print("T_L check:", Tcheck)
per_L = {L: float(simpson(mu(nuT) * (TL[L] / KL0[L]) ** 2, x=nuT)) for L in TL}
S_sing = sum(per_L.values())
res["singlet_curvature_per_L"] = per_L
res["singlet_sum_L_ge_1"] = S_sing
res["eps_singlet_H_coefficient"] = 32 * np.pi * S_sing      # Delta = 1 - coef / N_f
res["eps_adjoint_phi_coefficient"] = 8 * np.pi * Cphi        # Delta = 1 - coef / N_f
print("singlet: sum =", S_sing, " eps_s*N_f =", 32 * np.pi * S_sing, " adjoint phi part eps*N_f =", 8 * np.pi * Cphi)
prof = []
for th in np.linspace(0, np.pi / 2, 10):
    z = np.cos(th)
    val = sum(simpson(mu(nuT) * np.log(1 - 4 * z * z * TL[L] ** 2 / KL0[L] ** 2), x=nuT) for L in TL)
    prof.append({"theta_deg": float(np.degrees(th)), "f1phi_minus_f1phi_halfpi": float(val)})
res["f1phi_profile_theta"] = prof
print("profile:", prof)

# curvatures at the current-carrying extremes L[0], L[pi] (zeta = +-1) in regime H
Sp = sum(simpson(mu(nuT) * TL[L] ** 2 / (KL0[L] ** 2 - 4 * TL[L] ** 2), x=nuT) for L in TL)
res["Sprime_theta0"] = float(Sp)
res["Delta_at_theta0"] = dict(singlet_coefficient=float(+32 * np.pi * Sp),        # Delta = 1 + coef/N_f
                             symmetric_traceless_coefficient=float(+32 * np.pi * Sp),
                             so2N_adjoint_coefficient=float(-8 * np.pi * (Cphi - 4 * Sp)))
print("L[0]: S' =", Sp, res["Delta_at_theta0"])
# convergence of the L sum
res["singlet_sum_partial"] = {str(Lc): float(sum(per_L[L] for L in per_L if L <= Lc)) for Lc in (1, 2, 4, 8, 16, 24)}
res["Sprime_partial"] = {str(Lc): float(sum(simpson(mu(nuT) * TL[L] ** 2 / (KL0[L] ** 2 - 4 * TL[L] ** 2), x=nuT)
                                            for L in TL if L <= Lc)) for Lc in (1, 2, 4, 8, 16, 24)}
print("partial sums:", res["singlet_sum_partial"], res["Sprime_partial"])
# large-L tails of the two curvature sums: per-L terms fall as a power of L; fit on L >= 12, sum to L = 20000
per_Lp = {L: float(simpson(mu(nuT) * TL[L] ** 2 / (KL0[L] ** 2 - 4 * TL[L] ** 2), x=nuT)) for L in TL}
res["Sprime_per_L"] = per_Lp


def tail_fit(per):
    Ls = np.array(sorted(per)); ys = np.array([per[L] for L in Ls]); m = Ls >= 12
    slope, logA = np.polyfit(np.log(Ls[m]), np.log(ys[m]), 1)
    tail = float(sum(np.exp(logA) * L ** slope for L in range(int(Ls[-1]) + 1, 20001)))
    return dict(power=float(-slope), tail=tail, total=float(ys.sum() + tail))


tS, tSp = tail_fit(per_L), tail_fit(per_Lp)
res["singlet_tail_fit"] = tS
res["Sprime_tail_fit"] = tSp
res["eps_singlet_H_coefficient_with_tail"] = float(32 * np.pi * tS["total"])           # Delta = 1 - coef/N_f at L[+-pi/2]
res["Delta_at_theta0_with_tail"] = dict(singlet_and_symmetric_traceless_coefficient=float(32 * np.pi * tSp["total"]),  # 1 + coef/N_f
                                        so2N_adjoint_coefficient=float(-8 * np.pi * (Cphi - 4 * tSp["total"])))        # 1 + coef/N_f
print("tails:", tS, tSp, res["eps_singlet_H_coefficient_with_tail"], res["Delta_at_theta0_with_tail"])
# cos(theta) at which the L = -+1 pairing operator crosses the L = 0 one (Delta = Delta_pair)
k0 = kernel_dim(main, Dp1, 1); km = kernel_dim(finer, Dp1, 1)
zstar = -k0 / (k0 - km)          # root of K_1(Dp1; zeta) = k0 + zeta (k0 - km)
res["zeta_star_L1_crosses_L0"] = float(abs(zstar))
res["theta_star_deg"] = float(np.degrees(np.arccos(abs(zstar))))
print("|cos theta*| =", abs(zstar), " theta* (deg, from 0 or pi) =", res["theta_star_deg"])

res["seconds"] = time.time() - t0
with open(OUT + "/pairing_spectrum.json", "w") as f:
    json.dump(res, f, indent=1, default=float)
print("done in %.1f s" % res["seconds"])
