
import sys, os, json, time, math
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[v]='2'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'common'))
import numpy as np
import hyqed_endpoint_solver as hs, sideB_solver_ext as sx, hyqed_determinant as hd, sideB_det as sd
# Side-B gen_data.py, verbatim except the Side-A (q_M=1/2) D1 branch:
#   DraftAnsatz(P=8) from hyqed_final_profile.json, SouthBC.smooth(0), one protected zero mode in m=0.
if __name__ == '__main__':
    which, nth, Emax, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    mlo = int(sys.argv[6]) if len(sys.argv) > 6 else None
    mhi = int(sys.argv[7]) if len(sys.argv) > 7 else None
    th, wq = hd.mapped_theta_grid(nth, 2)
    if which == 'D1A':
        pj = json.load(open(sys.argv[5]))
        prof = hs.DraftAnsatz(int(pj['P']), np.concatenate([pj['a'], pj['b']]), pj['sigma_star'], pj['p_c'])
        south = hs.SouthBC.smooth(0)
        zm = {0: 1}
    else:
        prof = hs.LineProfile(hs.SIGMA_STAR)
        south = hs.SouthBC.puncture()
        zm = {}
    mmax = int(Emax) + 2
    secs = {}; diag = {}
    t0 = time.time()
    mr = range(-mmax if mlo is None else mlo, (mmax if mhi is None else mhi) + 1)
    for m in mr:
        nb = 120 if abs(m) <= 5 else max(24, int(118 - abs(m)))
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
                       norm_err_E50=float(np.max(np.abs(nrm[np.abs(Ek) <= 50] - 1))) if np.any(np.abs(Ek) <= 50) else None)
        occ = np.where(Ek == 0, 0.5, np.nan)
        secs[m] = (Ek, np.ascontiguousarray(U.real), occ)
        if m % 10 == 0:
            print(m, nb, keep.sum(), diag[m]['norm_err'], time.time() - t0, flush=True)
    sd.Sectors(th, wq, secs, dict(which=which)).save(out)
    json.dump(diag, open(out + '.diag.json', 'w'))
    print('ALLDONE', time.time() - t0, flush=True)
