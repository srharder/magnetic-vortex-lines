r"""c05_gen_data.py -- fermion eigen-data for the O(N^0) kernels at an energy cutoff other than 100.

COPY of ../../hyqed_mirror_endpoint_20261009/code/04_sideB_ONO/gen_data.py (October), changed in three places, all marked [changed]:
  1. the D1A branch of 05_sideA_ONO/gen_data.py is added (DraftAnsatz, SouthBC.smooth(0), one zero mode in m = 0);
  2. the Galerkin basis size of the D1 saddles scales with Emax:  nb = Emax + 20 for |m| <= 5, else max(24, Emax + 18 - |m|)
     (October: 120 and 118 - |m|, the same numbers at Emax = 100);
  3. the common folder is looked up next to this file (job folder: ./oct/common) or in the October package.
Everything else is verbatim.  Usage: python c05_gen_data.py D1A|D1B|DD <nth> <Emax> <out.npz> <profile.json|-> [mlo mhi]
"""
import sys, os, json, time, math
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = os.environ.get('GEN_BLAS_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_h = os.path.dirname(os.path.abspath(__file__))                                                    # [changed] 3
for _c in (os.path.join(_h, 'oct', 'common'), os.path.join(_h, '..', '..', 'hyqed_mirror_endpoint_20261009', 'code', 'common')):
    if os.path.isdir(_c):
        sys.path.insert(0, _c); break
if not os.path.isdir(os.path.join(_h, 'oct', 'common')):  # repository layout: the QR copy of the solver, as in the job folders of r3q-r7
    sys.path.insert(0, os.path.join(_h, 'runs'))
import numpy as np
import hyqed_endpoint_solver as hs, sideB_solver_ext as sx, hyqed_determinant as hd, sideB_det as sd


def profile_D1B(fn):
    pj = json.load(open(fn))
    assert int(pj['w_south']) == 3 and int(pj['a_S']) == -1
    return sx.FluxProfile(int(pj['P']), np.concatenate([pj['a'], pj['b']]), w=3, sigma=pj['sigma_star'], pc=pj['p_c'])


if __name__ == '__main__':
    which, nth, Emax, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    mlo = int(sys.argv[6]) if len(sys.argv) > 6 else None
    mhi = int(sys.argv[7]) if len(sys.argv) > 7 else None
    th, wq = hd.mapped_theta_grid(nth, 2)
    if which == 'D1B':
        prof = profile_D1B(sys.argv[5])
        south = hs.SouthBC.smooth(-1)
        zm = {0: 1, 1: 1}          # one protected zero mode in each of m = 0, +1, -1
    elif which == 'D1A':                                                                               # [changed] 1
        pj = json.load(open(sys.argv[5]))
        prof = hs.DraftAnsatz(int(pj['P']), np.concatenate([pj['a'], pj['b']]), pj['sigma_star'], pj['p_c'])
        south = hs.SouthBC.smooth(0)
        zm = {0: 1}
    elif which == 'DD':
        prof = hs.LineProfile(hs.SIGMA_STAR)
        south = hs.SouthBC.puncture()
        zm = {}
    else:
        raise ValueError(which)
    mmax = int(Emax) + 2
    secs = {}; diag = {}
    t0 = time.time()
    mr = range(-mmax if mlo is None else mlo, (mmax if mhi is None else mhi) + 1)
    for m in mr:
        nb = int(Emax) + 20 if abs(m) <= 5 else max(24, int(Emax + 18 - abs(m)))                        # [changed] 2
        if which == 'DD':
            nb = max(24, int(Emax + 16 - abs(m)))
        bas = hs.SectorBasis(m, nb, max(3 * nb, 120), south, hs.SIGMA_STAR)
        pv = prof.values(bas.theta)
        r = sx.solve_sector_signed(bas, pv)
        E = r['E'].copy()
        nz = zm.get(abs(m), 0)
        Ezero_raw = None
        if nz:
            idx = np.argsort(np.abs(E))[:nz]
            Ezero_raw = [float(v) for v in E[idx]]
            E[idx] = 0.0
        keep = np.abs(E) <= Emax
        if not keep.any():
            continue
        Phi = sx.basis_eval(bas, th)
        U = np.einsum('xcn,na->axc', Phi, r['V'][:, keep])
        nrm = np.einsum('x,axc->a', wq, np.abs(U) ** 2)
        Ek = E[keep]
        nzero_small = int(np.sum((np.abs(Ek) < 1e-3) & (Ek != 0)))
        diag[m] = dict(nb=nb, nkeep=int(keep.sum()), norm_err=float(np.max(np.abs(nrm - 1))), Emin=float(np.min(np.abs(Ek))),
                       Emin_nonzero=float(np.min(np.abs(Ek[Ek != 0]))) if np.any(Ek != 0) else None,
                       n_exact_zero=int(np.sum(Ek == 0)), n_small_nonprotected=nzero_small, Ezero_raw=Ezero_raw,
                       norm_err_E50=float(np.max(np.abs(nrm[np.abs(Ek) <= 50] - 1))) if np.any(np.abs(Ek) <= 50) else None,
                       max_imag_U=float(np.max(np.abs(U.imag))))
        occ = np.where(Ek == 0, 0.5, np.nan)
        secs[m] = (Ek, np.ascontiguousarray(U.real), occ)
        if m % 10 == 0:
            print(m, nb, keep.sum(), diag[m]['norm_err'], time.time() - t0, flush=True)
    sd.Sectors(th, wq, secs, dict(which=which)).save(out)
    json.dump(diag, open(out + '.diag.json', 'w'))
    print('ALLDONE', time.time() - t0, flush=True)
