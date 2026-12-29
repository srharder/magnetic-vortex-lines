"""b02_common.py -- loading and assembling the M-sector kernels of b01 (shared by the analysis scripts).

assemble(raw, tag, conf, tags_vac, rich) returns the Richardson-extrapolated kernels
K = P + Rich_{Lambda_b}[K^Lam - P^Lam] of the October scheme (ward_ana.assembled), with labels,
the reference P, the covariant-Laplacian eigen-data of the pairing fields and the theta grid.
"""
import json, os, pickle, sys
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(v, '1')
HERE = os.path.dirname(os.path.abspath(__file__))
OCT = os.path.abspath(os.path.join(HERE, '..', '..', 'hyqed_mirror_endpoint_20261009'))
sys.path.insert(0, os.path.join(OCT, 'code', 'common'))
import numpy as np
import scipy.special as sps
import hyqed_determinant as hd, hyqed_endpoint_solver as hs, sideB_det as sd, ward_ana as wa, ana

AAP = {'DD': (0.5, 0.5), 'D1A': (0.5, 0.0), 'D1B': (0.5, -1.0), 'vac': (0.0, 0.0)}      # D1B: October rebuild (A0_B, API_B)


def load(raw, tag):
    """Load one raw kernel group written by b01_m0_run.py."""
    return pickle.load(open(os.path.join(raw, f'k_{tag}.pkl'), 'rb'))[0]


def profile_funcs(conf):
    """(gfun, Afun) of the covariant Laplacian for a configuration (None for the straight line)."""
    if conf == 'D1A':
        pj = json.load(open(os.path.join(OCT, 'data', 'hyqed_final_profile.json')))
        prof = hs.DraftAnsatz(int(pj['P']), np.concatenate([pj['a'], pj['b']]), pj['sigma_star'], pj['p_c'])
        g = lambda t: prof.a @ np.array([sps.eval_legendre(j, np.cos(t)) for j in range(prof.P)])
        return g, (lambda t: prof.A(t))
    if conf == 'D1B':                                  # as 04_sideB_ONO/sideB_cov_driver.py (gB, AB)
        import sideB_solver_ext as sx
        pj = json.load(open(os.path.join(OCT, 'data', 'sideB_profile.json')))
        prof = sx.FluxProfile(int(pj['P']), np.concatenate([pj['a'], pj['b']]), w=3, sigma=pj['sigma_star'], pc=pj['p_c'])
        g = lambda t: prof.a @ np.array([sps.eval_legendre(j, np.cos(t)) for j in range(prof.P)])
        return g, (lambda t: prof.A(t))
    return None, None


def assemble(raw, tag, conf, tags_vac, rich, lcut=None):
    """October-scheme kernels of one group; rich = {key: (list of Lambda_b, number of terms)}."""
    r = load(raw, tag)
    vr = wa.VacRef([load(raw, t) for t in tags_vac])
    wa.RICH.update(rich)
    th = np.load(os.path.join(r['fn_X'] if 'fn_X' in r else raw, 'theta.npy')) if False else None
    d = [x for x in os.listdir(raw) if x.startswith(conf + '_J') and os.path.isdir(os.path.join(raw, x)) and x.endswith('_n%d' % r['nth'])][0]
    th = np.load(os.path.join(raw, d, 'theta.npy')); wq = np.load(os.path.join(raw, d, 'wq.npy'))
    A0, Api = AAP[conf]
    gfun, Afun = profile_funcs(conf)
    aa = wa.assembled(r, vr, A0, Api, th, wq, gfun, Afun, keys=tuple(rich), lcut=lcut)
    aa['theta'], aa['wq'], aa['vr_chk'] = th, wq, vr.chk
    return aa


def idx_sets(labels, lg=None, ltau=None):
    """Index of a_tau(00), of E_10, and the list of Coulomb fields with l <= lg (a_tau: 1 <= l <= ltau)."""
    def inb(f, l):
        if lg is None:
            return True
        return l <= lg + (0.5 if f in ('s', 't') else 0.0) + 1e-9
    i0 = labels.index(('tau', 0)); iE1 = labels.index(('E', 1)) if ('E', 1) in labels else None
    C = []
    for i, (f, l) in enumerate(labels):
        if f in ('B', 's', 't') and inb(f, l):
            C.append(i)
        if f == 'tau' and l >= 1 and inb(f, l) and (ltau is None or l <= ltau):
            C.append(i)
    return i0, iE1, C


def swave(K, labels, conf, lg=None, ltau=None):
    """X = inverse effective kernels: D1 -> X_1 = 1/K00eff; DD -> (X_e, X_o) with X_o = (3 w^2/2)/K_E10eff (w multiplied by caller)."""
    i0, iE1, C = idx_sets(labels, lg, ltau)
    if conf == 'DD':
        S = wa.schur(K, [i0, iE1], C)
        Si = np.linalg.inv(S)
        return float(Si[0, 0].real), float(Si[1, 1].real), float(abs(S[0, 1]))
    return float(1.0 / wa.schur(K, [i0], C)[0, 0].real)
