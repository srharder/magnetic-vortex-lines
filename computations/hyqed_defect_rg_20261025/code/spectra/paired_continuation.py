"""Continuation of the stored circle-momentum-0 kernels of the symmetric paired line P to real Delta.

Data: data/inputs/hyqed_paired_20260909/ladder_3.npz (finest September ladder: smin 3.125e-4,
smax 40; columns amplitude h, phase eta, azimuthal photon).  The continuation
K(Delta) = K_vac(Delta) - int 2 pi sinh(s) (B - B_vac) P_{Delta-1}(cosh s) + uv
converges only below the first two-fermion threshold 2 (1/2 + s_0) = 1.627, because the
exceptional BdG fermions have dimension 1/2 + s_0 = 0.8136.  Purpose: check that the
amplitude channel has no defect operator below that threshold (consistent with the
quoted amplitude mode at 1.909, which lies above it) and that the phase channel vanishes
exactly at Delta = 1 (the U(1) tilt of regime H).

Output: data/spectra/paired_continuation.json
"""
import os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]   # repository root
DATA = str(REPO / "computations" / "hyqed_defect_rg_20261025" / "data")
sys.path.insert(0, str(REPO / "src"))
import numpy as np
from scipy.special import gamma as Gamma
from scipy.optimize import brentq
from adar_piflux.hyqed_pairing import _harmonics_with_eigenvalue

d = np.load(DATA + "/inputs/hyqed_paired_20260909/ladder_3.npz")
s, w, diff, uv = d["s"], d["weights"], d["difference"], d["uv_correction"]
s0 = 0.3135855776965633
thr = 2 * (0.5 + s0)


def vac_dim(D, L):
    D = np.asarray(D, dtype=float)
    return 0.25 * Gamma((L + D + 1) / 2) * Gamma((L + 2 - D) / 2) / (Gamma((L + D) / 2) * Gamma((L + 1 - D) / 2))


D = np.linspace(0.5, 1.60, 1101)
P = _harmonics_with_eigenvalue(s, D * (1 - D))
meas = 2 * np.pi * w * np.sinh(s)
Kh = vac_dim(D, 0) - (diff[:, 0] * meas) @ P + uv[0]
Ke = vac_dim(D, 0) - (diff[:, 1] * meas) @ P + uv[1]
# convergence indicator: integrand at the largest radius relative to the total
tail_h = np.abs(diff[-1, 0] * meas[-1] * P[-1]) / np.maximum(1e-300, np.abs(Kh))
ie = np.where(np.diff(np.sign(Ke)) != 0)[0]
eta_roots = [brentq(lambda x: float(vac_dim(x, 0) - (diff[:, 1] * meas) @ _harmonics_with_eigenvalue(s, [x * (1 - x)])[:, 0] + uv[1]),
                    D[i], D[i + 1], xtol=1e-12) for i in ie]
res = dict(script="computations/hyqed_defect_rg_20261025/code/spectra/paired_continuation.py", two_fermion_threshold=thr,
           stored_nu0_kernels=d["kernels"][:, 0].tolist(), stored_constant_kernels=d["constant_kernels"].tolist(),
           amplitude_at={str(x): float(np.interp(x, D, Kh)) for x in (0.5, 0.75, 1.0, 1.25, 1.5, 1.6)},
           amplitude_min_on_window=float(Kh.min()), amplitude_argmin=float(D[Kh.argmin()]),
           amplitude_roots_below_1p60=[float(D[i]) for i in np.where(np.diff(np.sign(Kh)) != 0)[0]],
           phase_at={str(x): float(np.interp(x, D, Ke)) for x in (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.6)},
           phase_roots=eta_roots, tail_fraction_amplitude_at_1p6=float(tail_h[-1]))
print(json.dumps(res, indent=1))
json.dump(res, open(DATA + "/spectra/paired_continuation.json", "w"), indent=1)

# ---- amplitude channel beyond 1.6 ----
# The amplitude difference B - B_vac decays as exp(-2 s): beyond smax it is -B_vac, the vacuum
# subtraction, because the line bubble itself decays as exp(-(2 + 2 s0) s) (the exceptional BdG
# pair enters through a^2 - b^2, whose leading terms cancel).  The finite-smax continuation
# therefore misses int_{smax}^inf 2 pi sinh(s) B_vac P_{Delta-1}, which diverges as Delta -> 2.
# We add this vacuum tail exactly (mpmath), B_vac = cosh(s) / (16 pi sinh(s)^3).
import mpmath as mp


def vac_tail(D, smax):
    f = lambda t: mp.cosh(t) / mp.sinh(t) ** 2 * mp.legenp(D - 1, 0, mp.cosh(t), type=3) / 8
    return float(mp.quad(f, [smax, smax + 10, smax + 40, mp.inf]))


ladders = []
for k in range(4):
    dk = np.load(DATA + "/inputs/hyqed_paired_20260909/ladder_%d.npz" % k)
    sk, wk, dfk, uvk, bk = dk["s"], dk["weights"], dk["difference"], dk["uv_correction"], dk["bubbles"]
    big = sk > 0.6 * sk[-1]
    rate_line = -np.polyfit(sk[big], np.log(np.abs(bk[big, 0]) + 1e-300), 1)[0]
    rate_diff = -np.polyfit(sk[big], np.log(np.abs(dfk[big, 0]) + 1e-300), 1)[0]
    mk = 2 * np.pi * wk * np.sinh(sk)

    def Kfull(x, sk=sk, mk=mk, dfk=dfk, uvk=uvk):
        Pk = _harmonics_with_eigenvalue(sk, [x * (1 - x)])[:, 0]
        return float(vac_dim(x, 0) - (dfk[:, 0] * mk) @ Pk + uvk[0] + vac_tail(x, sk[-1]))

    grid = np.linspace(1.70, 1.99, 30)
    vals = [Kfull(x) for x in grid]
    ii = [j for j in range(len(grid) - 1) if np.sign(vals[j]) != np.sign(vals[j + 1])]
    root = brentq(Kfull, grid[ii[0]], grid[ii[0] + 1], xtol=1e-10) if ii else None
    ladders.append(dict(ladder=k, smin=float(sk[0]), smax=float(sk[-1]), line_bubble_decay_rate=float(rate_line),
                        difference_decay_rate=float(rate_diff), amplitude_root=root,
                        K_at_1p7=vals[0], K_at_1p99=vals[-1]))
    print(ladders[-1])
res["amplitude_mode_with_vacuum_tail"] = ladders
res["amplitude_mode_best"] = ladders[-1]["amplitude_root"]
res["expected_line_decay_rate_2_plus_2s0"] = 2 + 2 * s0
json.dump(res, open(DATA + "/spectra/paired_continuation.json", "w"), indent=1)

# for comparison: the same continuation WITHOUT the vacuum tail (root drifts with smax)
D3 = np.linspace(1.60, 1.99, 391)
no_tail = []
for k in range(4):
    dk = np.load(DATA + "/inputs/hyqed_paired_20260909/ladder_%d.npz" % k)
    sk, wk, dfk, uvk = dk["s"], dk["weights"], dk["difference"], dk["uv_correction"]
    Pk = _harmonics_with_eigenvalue(sk, D3 * (1 - D3))
    Kk = vac_dim(D3, 0) - (dfk[:, 0] * 2 * np.pi * wk * np.sinh(sk)) @ Pk + uvk[0]
    idx = np.where(np.diff(np.sign(Kk)) != 0)[0]
    no_tail.append(dict(smax=float(sk[-1]), first_sign_change=float(D3[idx[0]]) if len(idx) else None))
res["amplitude_root_without_vacuum_tail"] = no_tail
print(no_tail)
json.dump(res, open(DATA + "/spectra/paired_continuation.json", "w"), indent=1)
