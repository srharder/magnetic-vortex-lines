
"""extrapolation_audit.py -- helpers of the outer-L extrapolation of the O(N^0) monopole terms.

Used as a library by monopole_charge4_20261217/code/analyse.py: fitform (least-squares fit forms), qed_L (tapered gauge
sum), pairrel_L (relative part of the charge-two pairing sum), mono_ref (reference part).  The __main__ block only
prints the Richardson weights and the taper integrals I1.
Usage:  python extrapolation_audit.py <folder hyqed_mirror_endpoint_20261009> <workdir>  -> writes audit_numbers_partial.json
"""
import os, sys, json, math
import numpy as np

def setup(pkg):
    for p in (os.path.join(pkg, 'code', 'common'), os.path.join(pkg, 'code', '05_sideA_ONO'), os.path.dirname(os.path.abspath(__file__))):
        if p not in sys.path: sys.path.insert(0, p)

# ------------------------------------------------------------------ fit helpers
def fitform(Ls, v, form, Lmin, Lmax=1e9, cfix=None):
    Ls = np.asarray(Ls, float); s = (Ls >= Lmin) & (Ls <= Lmax); L = Ls[s]; y = np.asarray(v, float)[s].copy()
    cols = {'1/L': [1 / L], '1/L+1/L2': [1 / L, 1 / L ** 2], 'lnL/L+1/L': [np.log(L) / L, 1 / L],
            'lnL/L+1/L+1/L2': [np.log(L) / L, 1 / L, 1 / L ** 2], 'cfix+1/L': [1 / L], 'cfix+1/L+1/L2': [1 / L, 1 / L ** 2]}[form]
    if form.startswith('cfix'): y = y - cfix * np.log(L) / L
    X = np.stack([np.ones(L.size)] + cols, 1)
    return np.linalg.lstsq(X, y, rcond=None)[0]

def I1(x0):
    """int_0^inf W'(t^2) dt for the production taper."""
    from scipy.integrate import quad
    import refpart
    eps = 1e-7
    Wp = lambda s: (refpart.taper(s + eps, x0) - refpart.taper(s - eps, x0)) / (2 * eps)
    return quad(lambda s: Wp(s) / (2 * np.sqrt(s)), max(x0, 1e-9), 1, limit=400)[0]

def mono_ref(q, Ls, x0s, ng=32, quad='adapt', om=None, omw=None):
    """S=0 charge-q monopole reference part: sum_{l>=q}(2l+1)F(l(l+1)-q^2) - sum_{l>=0}(2l+1)F(l(l+1))."""
    import refpart
    out = np.zeros((len(x0s), len(Ls)))
    for iL, L in enumerate(Ls):
        lq = np.arange(q, L + 3); lam = lq * (lq + 1.0) - q * q; mq = 2 * lq + 1.0
        l0 = np.arange(0, L + 3); lam0 = l0 * (l0 + 1.0); m0 = 2 * l0 + 1.0
        sb = lam < L * L; s0 = lam0 < L * L
        for ix, x0 in enumerate(x0s):
            if quad == 'adapt':
                a = refpart.F_adapt(lam[sb], L, x0, ng); b = refpart.F_adapt(lam0[s0], L, x0, ng)
            else:
                a = refpart.F_fixed(lam[sb], L, x0, om, omw); b = refpart.F_fixed(lam0[s0], L, x0, om, omw)
            out[ix, iL] = math.fsum(np.concatenate([mq[sb] * a, -(m0[s0] * b)]))
    return out

def ref_fit_family(Ls, series_by_x0, cth_by_x0, windows=(48, 64, 96, 128), Lmax=200):
    Ls = np.asarray(Ls, float); out = {}
    for x0, v in series_by_x0.items():
        v = np.asarray(v); cth = cth_by_x0[x0]
        for Lmin in windows:
            s = (Ls >= Lmin) & (Ls <= Lmax); L = Ls[s]; y = v[s]
            def lsq(cols, yy):
                X = np.stack([np.ones(L.size)] + cols, 1); cf = np.linalg.lstsq(X, yy, rcond=None)[0]
                return cf[0], float(np.sqrt(np.mean((yy - X @ cf) ** 2)))
            out[(x0, 'cth+1/L', Lmin)] = lsq([1 / L], y - cth * np.log(L) / L)
            out[(x0, 'cth+1/L+1/L2', Lmin)] = lsq([1 / L, 1 / L ** 2], y - cth * np.log(L) / L)
            out[(x0, 'c+1/L', Lmin)] = lsq([np.log(L) / L, 1 / L], y)
            out[(x0, '1/L only', Lmin)] = lsq([1 / L], y)
            out[(x0, '1/L+1/L2 only', Lmin)] = lsq([1 / L, 1 / L ** 2], y)
    return out

def stable_select(fam, forms=('cth+1/L', 'cth+1/L+1/L2', 'c+1/L'), windows=(48, 64, 96, 128), tol=3e-5):
    """Convergence criterion: keep (x0, form, Lmin) if its estimate moves by <= tol when Lmin -> next window."""
    kept = {}
    for x0 in sorted(set(k[0] for k in fam)):
        for form in forms:
            for a, b in zip(windows[:-1], windows[1:]):
                if abs(fam[(x0, form, a)][0] - fam[(x0, form, b)][0]) <= tol:
                    kept[(x0, form, a)] = fam[(x0, form, a)][0]
    return kept

def spectral_moment(bg, vac, Lb, cap):
    """S[u^2](Lb) = 1/2 [sum (lam+1/4) exp(-(lam+1/4)/Lb^2) - vacuum]; S[u^2] = lim Lb->inf."""
    a = bg[bg < cap] + 0.25; b = vac[vac < cap] + 0.25
    return 0.5 * (math.fsum(a * np.exp(-a / Lb ** 2)) - math.fsum(b * np.exp(-b / Lb ** 2)))

# ------------------------------------------------------------------ SO(3) partial sums
def qed_L(store, L, x0):
    import hyqed_determinant as hd
    return (hd.tapered_sum(store, lambda l: l * (l + 1), lambda l: 0.5 * (2 * l + 1), L, 'logKE', hd.vac_KE, x0) +
            hd.tapered_sum(store, lambda l: l * (l + 1), lambda l: 0.5 * (2 * l + 1), L, 'logKB', hd.vac_KB, x0))

def pairrel_L(store, q, L, x0):
    """sum_{l>=q} (2l+1)(1/pi) int dw W(lam+w^2) [log P_q,l - log P0(lam)], lam = l(l+1)-q^2 (covariant reference)."""
    import hyqed_determinant as hd, refpart
    tot = 0.0
    for l, d in store.items():
        l = int(l); lam = l * (l + 1) - q * q
        w = np.asarray(d['w']); wt = np.asarray(d['wt'])
        f = np.asarray(d['logK']) - refpart.logP0_l(refpart.leff(lam), w)
        tot += (2 * l + 1) * np.dot(wt, hd.taper((lam + w ** 2) / L ** 2, x0) * f) / math.pi
    return tot

# ------------------------------------------------------------------ Richardson weights
def rweights(Lsel, powers):
    X = np.stack([np.asarray(Lsel, float) ** (-p) for p in powers], 1)
    return np.linalg.pinv(X)[0]

SCHEMES = {'A': ((10, 12, 14, 16, 20), [0, 1, 2, 3]), 'F': ((12, 14, 16, 20), [0, 1, 2, 3]),
           'H': ((10, 12, 14, 16, 20), [0, 1, 2, 3, 4]), 'B': ((8, 10, 12, 14, 16, 20), [0, 1, 2, 3, 4]),
           'A_p0.909': ((10, 12, 14, 16, 20), [0, 0.909, 1.909, 2.909]), 'A_p0.8': ((10, 12, 14, 16, 20), [0, 0.8, 1.8, 2.8]),
           'B_p0.909+int': ((8, 10, 12, 14, 16, 20), [0, 0.909, 1, 2, 3]), 'B_p0.909,1,2': ((8, 10, 12, 14, 16, 20), [0, 0.909, 1, 2]),
           'B_p0.8,1,2': ((8, 10, 12, 14, 16, 20), [0, 0.8, 1, 2])}

if __name__ == '__main__':
    pkg, wd = sys.argv[1], sys.argv[2]
    setup(pkg)
    import pooling
    out = {}
    out['richardson_weights'] = {k: dict(Lams=list(Ls), powers=pw, sum_abs=float(np.abs(rweights(Ls, pw)).sum()),
                                         l2=float(np.linalg.norm(rweights(Ls, pw)))) for k, (Ls, pw) in SCHEMES.items()}
    out['I1'] = {x0: I1(x0) for x0 in (0.0, 0.1, 0.3, 0.5)}
    json.dump(out, open(os.path.join(wd, 'audit_numbers_partial.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
