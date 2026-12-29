r"""
run_sideB_leading_order.py  --  Side B (|q_M| = 3/2) leading-order checks
==========================================================================================
Verification script.  Calls only code/common/hyqed_endpoint_solver.py and sideB_solver_ext.py.

  1. Improved energy at Lambda = 24, settings (24,128), of the stored Newton saddle (data/sideB_profile.json,
     FluxProfile w = 3, P = 8), SouthBC.smooth(-1), protected zero modes {0: 1, 1: 1} (m = 0 and m = +-1).
  2. Fixed-profile raw sequence D(Lambda), Lambda = 4..32, with the (32,192) "draft" settings (one spectral solve),
     compared with the stored scan, and the improved values at Lambda = 16, 24, 32.
  3. The expected-power fits D(L) = F + a/L + b L^-p_c [+ c/L^2] [+ d log(L)/L] [+ e L] on the stored raw sequences of
     all three bases (42 fits in sideB_profile.json) and on the fresh (32,192) sequence.
     Model codes (inferred from the stored fit values, reproduced here exactly): '1+p' = {1, L^-1, L^-p_c},
     '+2' adds L^-2, '+l' adds L^-1 log L, '+L' adds L (an unphysical linear term).
  4. Zero modes: Galerkin |E| and chirality Gamma = sigma3 tau3 in sectors m = -2..2 (nb = 128), and the
     triple zero of H at the south pole (H / z^3 as z -> 0).

Usage (from the folder hyqed_mirror_endpoint_20261009):  python code/02_sideB_LO/run_sideB_leading_order.py [--workers 0] [--skip-scan]   (0 = serial)
"""
import os
import sys
import json
import math
import time
import argparse
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_v] = '1'   # single-threaded BLAS, as in the production runs (Side B LO
                                     # energies move by ~3e-7 with multithreaded BLAS because of the ill-conditioned Gram matrices)
HERE = Path(__file__).resolve().parent
PKG = HERE.parents[3]                      # repository root
TOPIC = HERE.parent                         # code/
OUT = PKG / 'computations' / 'hyqed_mirror_endpoint_20261009' / 'data'
sys.path.insert(0, str(TOPIC / 'common'))
import numpy as np
import hyqed_endpoint_solver as hs
import sideB_solver_ext as sx

MODELS = {'1+p': ('p',), '1+p+2': ('p', '2'), '1+p+l': ('p', 'l'), '1+p+L': ('p', 'L'), '1+p+2+l': ('p', '2', 'l')}


def fit(Ls, D, model, Lmin, p=hs.P_C):
    Ls = np.asarray(Ls, float); D = np.asarray(D, float)
    s = Ls >= Lmin - 1e-9
    L = Ls[s]
    cols = [np.ones_like(L), 1.0 / L]
    for t in MODELS[model]:
        cols.append({'p': L ** (-p), '2': L ** -2.0, 'l': np.log(L) / L, 'L': L}[t])
    X = np.stack(cols, 1)
    cf = np.linalg.lstsq(X, D[s], rcond=None)[0]
    return float(cf[0]), float(np.max(np.abs(X @ cf - D[s]))), int(s.sum())


class _Serial(hs.EndpointEnergy):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def make_ev(lam_max, nb_max, south, zm, workers):
    if workers and workers > 1:
        return sx.ParallelFluxEnergy(lam_max, nb_max, south=south, zero_modes=zm, n_workers=workers)
    return _Serial(lam_max, nb_max, south=south, zero_modes=zm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=0,
                    help='0/1: serial EndpointEnergy; >1: ParallelFluxEnergy (needs multiprocessing named pipes)')
    ap.add_argument('--skip-scan', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    sb = json.load(open(OUT / 'sideB_profile.json'))
    prof = sx.FluxProfile(int(sb['P']), np.concatenate([sb['a'], sb['b']]), w=3, sigma=sb['sigma_star'], pc=sb['p_c'])
    south = hs.SouthBC.smooth(-1)
    zm = {0: 1, 1: 1}
    out = {}
    with make_ev(24, 128, south, zm, a.workers) as ev:
        r = ev.improved(prof, 24)
        out['F32_improved_L24_settings_24_128'] = float(r['improved'])
        out['deltaI'] = float(r['deltaI'])
        out['zero_mode_raw_absE'] = {int(k): [float(x) for x in v] for k, v in ev.last_zero_mode_raw.items()}
    out['t_L24_s'] = time.time() - t0
    Lseq = [4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0]
    scans = sb['energies']['final_saddle_fixed_profile_scans']
    if not a.skip_scan:
        t1 = time.time()
        with make_ev(32, 192, south, zm, a.workers) as ev:
            r = ev.evaluate(prof, Lseq)
        w, rr = hs.improvement_weights()
        raw = {L: float(r['raw'][L]) for L in Lseq}
        out['scan_32_192'] = dict(raw=raw, improved={L: float(sum(wi * raw[L * ri] for wi, ri in zip(w, rr))) for L in (16.0, 24.0, 32.0)},
                                  stored_raw={float(k): v for k, v in scans['(32,192)']['raw'].items()},
                                  stored_improved={float(k): v for k, v in scans['(32,192)']['improved'].items()})
        out['scan_32_192']['max_abs_diff_raw'] = max(abs(raw[L] - out['scan_32_192']['stored_raw'][L]) for L in Lseq)
        out['t_scan_s'] = time.time() - t1
    # fits on stored sequences (reproduce the 42 stored fits) and on the fresh one
    nmatch, maxd, Fs = 0, 0.0, []
    for f in sb['energies']['raw_sequence_fits']:
        seq = scans[f['basis']]['raw']
        Ls = sorted(float(k) for k in seq)
        F, res, npts = fit(Ls, [seq[str(L) if str(L) in seq else repr(L)] for L in Ls], f['model'], f['Lmin'])
        d = abs(F - f['F'])
        maxd = max(maxd, d); nmatch += d < 1e-12; Fs.append(F)
    out['stored_fits'] = dict(n=len(Fs), n_reproduced_1e12=int(nmatch), max_abs_diff=maxd, F_min=min(Fs), F_max=max(Fs))
    if 'scan_32_192' in out:
        raw = out['scan_32_192']['raw']
        out['fresh_fits_32_192'] = {f'{m}|Lmin{lm:g}': fit(Lseq, [raw[L] for L in Lseq], m, lm)[0]
                                    for m in MODELS for lm in ((4, 6) if m == '1+p+2+l' else (4, 6, 8))}
    # zero modes and chirality, nb = 128
    zrows = {}
    for m in (-2, -1, 0, 1, 2):
        bas = hs.SectorBasis(m, 128, 384, south, hs.SIGMA_STAR)
        rs = sx.solve_sector_signed(bas, prof.values(bas.theta))
        o = np.argsort(rs['absE'])
        zrows[m] = dict(lowest_absE=[float(x) for x in rs['absE'][o[:3]]], gamma_lowest=float(rs['gamma'][o[0]]),
                        n_below_1em4=int(np.sum(rs['absE'] < 1e-4)))
    out['zero_modes_nb128'] = zrows
    z = np.array([1e-2, 3e-3, 1e-3])
    out['H_over_z3_south'] = (prof.Hfun(math.pi - z) / z ** 3).tolist()
    out['stored_H_over_z3_south'] = sb['near_pole_coefficients']['H_over_z3_south']
    out['stored'] = dict(F32_improved_L24=sb['energies']['final_saddle_Newton_improved_L24_settings_24_128'], deltaI=sb['deltaI'],
                         F_3half=sb['F_3half_extrapolated'], F_3half_unc=sb['F_3half_uncertainty'])
    out['wall_s'] = time.time() - t0
    print(json.dumps(out, indent=1, default=float))
    print('improved(24) = %.9f  (stored %.9f);  fits on stored sequences: %d/%d reproduced, range %.5f-%.5f; quoted F_3/2 = 0.46165(15)'
          % (out['F32_improved_L24_settings_24_128'], out['stored']['F32_improved_L24'], nmatch, len(Fs), min(Fs), max(Fs)))
    print('zero modes |E| < 1e-4 per sector m=-2..2:', [zrows[m]['n_below_1em4'] for m in (-2, -1, 0, 1, 2)])


if __name__ == '__main__':
    main()
