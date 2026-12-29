r"""
run_leading_order.py  --  leading-order checks for the q_M = 1/2 pi-line endpoint
====================================================================================================
Verification script.  Calls only code/common/hyqed_endpoint_solver.py.

  1. sigma* and V''(sigma*) from the line gap equation (mpmath, 30 digits): solve_line_gap().
  2. Improved endpoint energy per flavor F_{1/2} = w0 D(Lam/4) + w1 D(Lam/2) + w2 D(Lam) at Lam = 24 with the
     draft spectral settings (Lambda_max, nb_max) = (24, 128), evaluated
       (a) on the Newton-converged P = 8 saddle stored in data/hyqed_final_profile.json, and
       (b) on the draft's 8-digit table coefficients (stored in the same JSON, draft_table_coefficients_check).
  3. deltaI (folded core integral) of the stored saddle, and the raw Delta_Lambda at Lambda = 6, 12, 24.
Optional --lam16: also the cheaper Lambda = 16 improved energy with (16,128) settings.

Usage (from the folder hyqed_mirror_endpoint_20261009):  python code/00_leading_order/run_leading_order.py [--workers 0]   (0 = serial, ~1-2 min)
"""
import os
import sys
import json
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


class _Serial(hs.EndpointEnergy):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def make_ev(lam_max, nb_max, workers):
    if workers and workers > 1:
        return hs.ParallelEndpointEnergy(lam_max, nb_max, n_workers=workers)
    return _Serial(lam_max, nb_max)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=0,
                    help='0/1: serial EndpointEnergy; >1: ParallelEndpointEnergy (needs multiprocessing named pipes)')
    ap.add_argument('--lam16', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    out = {}
    s, vpp = hs.solve_line_gap()
    out['sigma_star'] = s
    out['Vpp_sigma_star'] = vpp
    out['t_gap_s'] = time.time() - t0
    pj = json.load(open(OUT / 'hyqed_final_profile.json'))
    prof = hs.DraftAnsatz(int(pj['P']), np.concatenate([pj['a'], pj['b']]), pj['sigma_star'], pj['p_c'])
    dr = pj['draft_table_coefficients_check']
    prof_draft = hs.DraftAnsatz(8, np.concatenate([dr['a'], dr['b']]), pj['sigma_star'], pj['p_c'])
    t1 = time.time()
    with make_ev(24, 128, a.workers) as ev:
        r = ev.improved(prof, 24, extra_Lams=(6.0, 12.0, 24.0))
        out['F_half_improved_L24_stored_saddle'] = float(r['improved'])
        out['raw_L6_L12_L24'] = [float(r['raw'][L]) for L in (6.0, 12.0, 24.0)]
        out['deltaI'] = float(r['deltaI'])
        out['zero_mode_raw_absE_m0'] = float(ev.last_zero_mode_raw[0][0])
        r2 = ev.improved(prof_draft, 24)
        out['F_half_improved_L24_draft_coeffs'] = float(r2['improved'])
    out['t_L24_s'] = time.time() - t1
    if a.lam16:
        with make_ev(16, 128, a.workers) as ev:
            out['F_half_improved_L16_stored_saddle'] = float(ev.improved(prof, 16)['improved'])
    out['improvement_weights'] = hs.improvement_weights()[0].tolist()
    out['stored'] = dict(F_half_improved_L24=pj['energy_improved']['Lambda=24,nb_max=128'], deltaI=pj['deltaI'],
                         draft_coeffs_improved=dr['energy_improved_24_128'], sigma_star=pj['sigma_star'])
    out['targets'] = dict(F_half='0.1218759858', sigma_star='0.3135855777')
    out['wall_s'] = time.time() - t0
    print(json.dumps(out, indent=1))
    print('F_1/2 (stored saddle)  = %.10f   target 0.1218759858' % out['F_half_improved_L24_stored_saddle'])
    print('F_1/2 (draft coeffs)   = %.10f   target 0.1218759858' % out['F_half_improved_L24_draft_coeffs'])
    print('sigma*                 = %.10f   target 0.3135855777' % out['sigma_star'])


if __name__ == '__main__':
    main()
