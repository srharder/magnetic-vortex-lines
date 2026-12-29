"""c01_cluster_job.py -- Stage B kernel run (one configuration per job, on a cluster node).

For one configuration (vac, DD, D1A, D1B) it generates the Nambu eigen-data with the October generators (into the job's
temporary directory, which is not fetched) and then the raw kernels K^Lambda(w) of every requested M with the October
engine in exact-frequency mode (ward_ext.worker_full_part).  Output: out/k_<prefix>_<conf>_M<M>.pkl (same format as
b01_m0_run.py, read by b02_common.load) and out/grid_<prefix>.json (frequency nodes and weights).

Content per M (October convention): M = 0 carries all fields (a_tau l>=0, E, B, s, t); M != 0 the Coulomb fields
(a_tau, B, s, t).  The vacuum is run with all fields.  Side B uses (A0, Api) = (1/2, -1) and the zero-mode fillings
n(0) = 0, n(+-1) = 1 of the October rebuild (sideB_cov_driver.OCC_B).

The October code is found in ./oct (job folder: copies of code/common, the two gen_data.py and the two profile files)
or, when run inside the repository, in ../../hyqed_mirror_endpoint_20261009.
Usage: python c01_cluster_job.py --conf D1A --Ms=-1,0-16 --lmax 20 --nproc 32 --prefix r2
       run r3: ... --emax 140 --nth 700 --gen scaled --lams 12,14,16,20,24,30,36 --prefix r3   (generator c05_gen_data.py)
       run r4: ... --emax 280 --nth 1400 --gen scaled --lams 16,20,24,30,36,42,48,56 --lmax 28 --prefix r4
               (job folder with the QR-patched copy of hyqed_endpoint_solver.py; generator in parallel chunks of m)
"""
import argparse, json, os, pickle, subprocess, sys, time
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(HERE, 'oct')):
    OCT_CODE, OCT_DATA = os.path.join(HERE, 'oct'), os.path.join(HERE, 'oct', 'data')
else:
    _o = os.path.abspath(os.path.join(HERE, '..', '..', 'hyqed_mirror_endpoint_20261009'))
    OCT_CODE, OCT_DATA = os.path.join(_o, 'code'), os.path.join(_o, 'data')
sys.path.insert(0, os.path.join(OCT_CODE, 'common'))
if not os.path.isdir(os.path.join(HERE, 'oct')):  # repository layout: the QR copy of the solver, as in the job folders of r3q-r7
    sys.path.insert(0, os.path.join(HERE, 'runs'))
import numpy as np

CONF = {'DD': dict(A0=0.5, Api=0.5), 'D1A': dict(A0=0.5, Api=0.0), 'vac': dict(A0=0.0, Api=0.0),
        'D1B': dict(A0=0.5, Api=-1.0, occ_override=[[0, 0.0], [1, 1.0], [-1, 1.0]])}
BREAKS = (0.0, 0.08, 0.35) + tuple(float(i) for i in range(1, 18))                 # 19 panels x 5 nodes = 95 nodes, w < 17
NG = 5    # taper quadrature error of this grid: 3.5e-5 on an O(4) test integrand for L = 6..16 (66 nodes: 1.6e-3)
ALLF, COUL = ('tau', 'E', 'B', 's', 't'), ('tau', 'B', 's', 't')


def parse_ms(s):
    """'-1,0-3,7' -> [-1, 0, 1, 2, 3, 7]."""
    out = []
    for p in s.split(','):
        if '-' in p[1:]:
            i = p.index('-', 1); out += list(range(int(p[:i]), int(p[i + 1:]) + 1))
        else:
            out.append(int(p))
    return out


def make_eig(work, conf, nth, emax, scaled=False, nproc=1):
    """Eigen-data of one configuration (mmap directory); single-threaded BLAS.  With scaled=True the generator
    c05_gen_data.py is run on chunks of 12 values of m, nproc chunks at a time (run r4), and the chunks are
    written into one directory; otherwise the October generator is run once (runs r2, r3)."""
    import hyqed_determinant as hd, sideB_det as sd
    out = os.path.join(work, f'{conf}_J{int(emax)}_n{nth}')
    if os.path.isdir(out):
        return out
    if conf == 'vac':
        th, wq = hd.mapped_theta_grid(nth, 2)
        sd.save_mmap(sd.from_hd(hd.monopole_sector_data(0, int(emax), th, wq), 0.5), out)
        return out
    sub, prof = ('04_sideB_ONO', 'sideB_profile.json') if conf == 'D1B' else ('05_sideA_ONO', 'hyqed_final_profile.json')
    env = dict(os.environ, GEN_BLAS_THREADS='1')
    if not scaled:
        tmp = out + '.npz'
        subprocess.run([sys.executable, os.path.join(OCT_CODE, sub, 'gen_data.py'), conf, str(nth), str(emax), tmp,
                        os.path.join(OCT_DATA, prof)], check=True, env=env, stdout=open(out + '.gen.log', 'w'))
        sd.save_mmap(sd.Sectors.load(tmp), out)
        os.remove(tmp)
        return out
    gen = os.path.join(HERE, 'c05_gen_data.py'); part = out + '.part'; os.makedirs(part, exist_ok=True)
    mmax = int(emax) + 2; ms_all = list(range(-mmax, mmax + 1)); step = 12
    pending = [(ms_all[i], ms_all[min(i + step, len(ms_all)) - 1]) for i in range(0, len(ms_all), step)]
    running = []; ms_done = []; worst = dict(norm_err=0.0, nb=0)
    while pending or running:
        while pending and len(running) < max(1, nproc):
            lo, hi = pending.pop(0); tmp = os.path.join(part, f'chunk_{lo}_{hi}.npz')
            p = subprocess.Popen([sys.executable, gen, conf, str(nth), str(emax), tmp, os.path.join(OCT_DATA, prof), str(lo), str(hi)],
                                 env=env, stdout=open(tmp + '.log', 'w'))
            running.append((p, tmp))
        for p, tmp in list(running):
            if p.poll() is None:
                continue
            if p.returncode != 0:
                raise RuntimeError(f'generator failed for {tmp}')
            running.remove((p, tmp))
            S = sd.Sectors.load(tmp); sd.save_mmap(S, part); ms_done += sorted(S.sectors)
            for m, d in json.load(open(tmp + '.diag.json')).items():
                worst['norm_err'] = max(worst['norm_err'], d['norm_err']); worst['nb'] = max(worst['nb'], d['nb'])
            del S; os.remove(tmp)
        time.sleep(0.5)
    np.save(os.path.join(part, 'ms.npy'), np.array(sorted(ms_done)))
    os.rename(part, out)
    print(f'generator: {len(ms_done)} sectors, largest basis nb = {worst["nb"]}, largest normalisation error {worst["norm_err"]:.1e}', flush=True)
    return out


def _work(task):
    """Pool worker: one fermion-sector partition of one kernel group."""
    import ward_ext as we
    return we.worker_full_part(task)


def main():
    """Command line entry: eigen-data, then kernels M by M."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--conf', required=True); ap.add_argument('--Ms', default='0')
    ap.add_argument('--lmax', type=int, default=18); ap.add_argument('--nproc', type=int, default=2)
    ap.add_argument('--emax', type=float, default=100); ap.add_argument('--nth', type=int, default=500)
    ap.add_argument('--lams', default='10,12,14,16,20,24,30'); ap.add_argument('--prefix', default='r2')
    ap.add_argument('--gen', default='october', choices=('october', 'scaled'))
    ap.add_argument('--omegas', default=None, help='comma list for tests; default: the 95-node grid')
    a = ap.parse_args()
    import sideB_det as sd, sideA_cov_det_ext as ex
    from multiprocessing import Pool
    t00 = time.time()
    work = os.path.join(os.environ.get('TMPDIR', os.path.join(HERE, 'tmp')), 'eig'); os.makedirs(work, exist_ok=True)
    outd = os.path.join(HERE, 'out'); os.makedirs(outd, exist_ok=True)
    if a.omegas:
        om = np.array([float(x) for x in a.omegas.split(',')]); ow = np.zeros_like(om)
    else:
        om, ow = sd.omega_grid(breaks=BREAKS, ng=NG, ntail=0)
    json.dump(dict(breaks=BREAKS, nodes=om.tolist(), weights=ow.tolist()), open(os.path.join(outd, f'grid_{a.prefix}.json'), 'w'))
    fn = make_eig(work, a.conf, a.nth, a.emax, scaled=(a.gen == 'scaled'), nproc=a.nproc)
    S = sd.load_mmap(fn)
    cnt = {m: int(E.size) for m, (E, U, o) in S.sectors.items()}
    print(f'eigen-data {fn}: {len(cnt)} sectors, {sum(cnt.values())} states, {time.time()-t00:.0f} s', flush=True)
    lams = [float(x) for x in a.lams.split(',')]
    with Pool(a.nproc) as pool:
        for M in parse_ms(a.Ms):
            t0 = time.time()
            full = (M == 0) or a.conf == 'vac'
            base = dict(fn_X=fn, M=M, lmax=a.lmax, fields=ALLF if full else COUL, tau0=(M == 0), Lams=lams, omegas=list(om),
                        emax=a.emax, mode='exact', tag=f'{a.prefix}_{a.conf}', **CONF[a.conf])
            tasks = [dict(base, mlist=ml) for ml in ex.partition_m(cnt, M, max(1, 2 * a.nproc))]
            r = None
            for part in pool.imap_unordered(_work, tasks, chunksize=1):
                r = part if r is None else ex.merge_parts([r, part])
            r.update(wall=time.time() - t0, conf=a.conf, nth=a.nth, emax=a.emax, weights=ow, breaks=BREAKS)
            pickle.dump([r], open(os.path.join(outd, f'k_{a.prefix}_{a.conf}_M{M}.pkl'), 'wb'), protocol=4)
            print(f'M={M:3d} nb={len(r["labels"])} K{r["K"].shape} wall {r["wall"]:.0f} s  total {time.time()-t00:.0f} s', flush=True)
    if a.gen == 'scaled' and os.environ.get('KEEP_EIG') != '1':
        import shutil                 # the job's own temporary eigen-data (tens of GB on scratch, regenerated by this script)
        shutil.rmtree(fn, ignore_errors=True)
    print('ALLDONE', flush=True)


if __name__ == '__main__':
    main()
