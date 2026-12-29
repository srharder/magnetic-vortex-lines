
"""pooling.py -- re-implementation of the production L -> infinity pooling (the seven fit forms and their pooled
interval) plus alternative interval conventions."""
import numpy as np

def bq(q):
    return 0.0335 * q * q

def fits(Ls, C, bpri, Lmax=8):
    """The seven production forms. Ls must contain 4..8."""
    Ls = np.asarray(Ls, float); C = np.asarray(C, float); out = {}
    m = Ls <= Lmax
    Ls, C = Ls[m], C[m]
    for lo in (4, 5, 6):
        s = Ls >= lo
        X = np.stack([np.ones(s.sum()), 1 / Ls[s]], 1)
        out["a+b/L [%d,8]" % lo] = np.linalg.lstsq(X, C[s], rcond=None)[0][0]
    s = Ls >= 4
    X = np.stack([np.ones(s.sum()), 1 / Ls[s], 1 / Ls[s] ** 2], 1)
    out["a+b/L+c/L2 [4,8]"] = np.linalg.lstsq(X, C[s], rcond=None)[0][0]
    for ib, b in enumerate(bpri):
        s = Ls >= 6
        out["b%d=%.5g fixed" % (ib, b)] = np.mean(C[s] - b / Ls[s])
    return out

def pool_values(series, bpri):
    """series: dict (richset, x0) -> (Ls, C).  Returns flat array of fit values and per-key dict."""
    vals, per = [], {}
    for k, (Ls, C) in series.items():
        f = fits(Ls, C, bpri)
        per[k] = f
        vals += list(f.values())
    return np.array(vals, float), per

def intervals(vals):
    v = np.asarray(vals, float)
    mean = v.mean(); lo = v.min(); hi = v.max(); mid = 0.5 * (lo + hi)
    return dict(n=int(v.size), mean=float(mean), halfrange=float(0.5 * (hi - lo)), lo=float(lo), hi=float(hi),
                midrange=float(mid), maxdist=float(np.max(np.abs(v - mean))), median=float(np.median(v)),
                std=float(v.std(ddof=1)) if v.size > 1 else 0.0)
