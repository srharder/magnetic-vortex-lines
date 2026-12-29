r"""
run_sideA_quasiparticles.py  --  Side A leading order: lowest q_f = +1 quasiparticle eps(j')
==============================================================================================================
Verification script.  Calls only code/common/hyqed_endpoint_solver.py.

Sector operators H_m on the stored q_M = 1/2 saddle (data/hyqed_final_profile.json), SouthBC.smooth(0),
SectorBasis(m, nb, nq = max(3 nb, 120)), spectrum by SVD of X = H F with signs from the Galerkin H inside
|E| clusters (hyqed_endpoint_solver.solve_sector(signed=True, svd=True), as in EndpointEnergy.spectrum).
Map: E > 0 in sector m = q_f = +1 quasiparticle with j' = +m, energy E.
The protected zero mode (m = 0, smallest |E|) is excluded.

Usage (from the folder hyqed_mirror_endpoint_20261009):  python code/01_sideA_LO/run_sideA_quasiparticles.py [--nb 128 192]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nb', type=int, nargs='+', default=[128, 192])
    ap.add_argument('--ms', type=int, nargs='+', default=[-2, -1, 0, 1, 2])
    a = ap.parse_args()
    t0 = time.time()
    pj = json.load(open(OUT / 'hyqed_final_profile.json'))
    prof = hs.DraftAnsatz(int(pj['P']), np.concatenate([pj['a'], pj['b']]), pj['sigma_star'], pj['p_c'])
    qp = json.load(open(OUT / 'sideA_quasiparticles.json'))['eps_by_jprime']
    out = {}
    for nb in a.nb:
        row = {}
        for m in a.ms:
            bas = hs.SectorBasis(m, nb, max(3 * nb, 120), hs.SouthBC.smooth(0), hs.SIGMA_STAR)
            r = hs.solve_sector(bas, prof.values(bas.theta), signed=True, svd=True)
            E = r['E'].copy()
            zm = None
            if m == 0:
                i0 = int(np.argmin(np.abs(E)))
                zm = float(abs(E[i0]))
                E = np.delete(E, i0)
            Ep = np.sort(E[E > 0])
            En = np.sort(-E[E < 0])
            row[m] = dict(eps_qf_plus=float(Ep[0]), second_level=float(Ep[1]), eps_qf_minus_at_jprime_minus_m=float(En[0]),
                          zero_mode_raw_absE=zm)
        out[nb] = row
    print(json.dumps(out, indent=1))
    for nb in a.nb:
        print('nb=%d: eps(j\'=0) = %.7f  eps(+1) = %.7f  eps(-1) = %.7f  eps(+-2) = %.7f   [targets 0.90314, 1.21492]'
              % (nb, out[nb][0]['eps_qf_plus'], out[nb][1]['eps_qf_plus'], out[nb][-1]['eps_qf_plus'], out[nb][2]['eps_qf_plus']))
    print('stored (sideA_quasiparticles.json): eps(0) = %.13f, eps(+1) = %.13f' % (qp['0']['eps'], qp['1']['eps']))
    print('wall %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
