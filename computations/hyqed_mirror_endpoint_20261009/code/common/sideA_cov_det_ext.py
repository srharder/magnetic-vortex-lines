
"""sideA_cov_det_ext: helpers for the Side-A (q_M = 1/2) covariant-scheme run.
worker_raw_part(task) = sideB_det.worker_raw restricted to a subset of fermion sectors m (task['mlist']);
the kernel is a sum over sector pairs (m, m+M), so summing the parts over a partition of m reproduces
worker_raw exactly (logrange / ncheb are computed from ALL sectors, as in the unsplit call)."""
import os, sys, time, math, pickle
import numpy as np
import sideB_det as sd


class _SubDict(dict):
    def __init__(self, full, sel):
        super().__init__(full)
        self._sel = set(sel)

    def items(self):
        return [(m, v) for m, v in super().items() if m in self._sel]


def worker_raw_part(task):
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    t0 = time.time()
    X = sd._load(task['fn_X'])
    if task.get('mlist') is not None:
        X = sd.Sectors(X.theta, X.wq, _SubDict(X.sectors, task['mlist']))
    M = task['M']
    basis = sd.make_basis_nat(M, task['lmax'], X.theta, task['A0'], task['Api'], with_E=task.get('with_E', False))
    rf = sd.basis_real_form(basis, X.wq)
    npk = len(basis) * (len(basis) + 1) // 2
    oo = task.get('occ_override')
    oo = {int(m): float(o) for m, o in oo} if oo else None
    KR, KI, st = sd.bubble4(X, M, rf, task['omegas'], task['Lams'], emax=task.get('emax'), chunk=sd._chunk_for(npk),
                            zero_filter=task.get('zero_filter'), occ_override=oo)
    K = sd.assemble(KR, KI, rf)
    return dict(M=M, tag=task.get('tag'), labels=[(b[0], b[1]) for b in basis], K=K, stats=st,
                Lams=list(task['Lams']), omegas=np.asarray(task['omegas']), lmax=task['lmax'],
                A0=task['A0'], Api=task['Api'], zero_filter=task.get('zero_filter'), occ_override=task.get('occ_override'),
                mlist=task.get('mlist'), with_E=task.get('with_E', False), time=time.time() - t0)


def merge_parts(parts):
    """Sum partial kernels (same labels, Lams, omegas) into one worker_raw-format dict."""
    r0 = dict(parts[0])
    for r in parts[1:]:
        assert r['labels'] == r0['labels'] and list(r['Lams']) == list(r0['Lams'])
        assert np.allclose(r['omegas'], r0['omegas'])
    r0['K'] = sum(r['K'] for r in parts)
    st = {}
    for r in parts:
        for k, v in r['stats'].items():
            st[k] = st.get(k, 0) + v
    r0['stats'] = st
    r0['time'] = float(sum(r['time'] for r in parts))
    r0['nparts'] = len(parts)
    r0['mlist'] = None
    return r0


def partition_m(sec_counts, M, nparts):
    """LPT partition of fermion sectors m by estimated cost n_m * n_{m+M}."""
    cost = {m: n * sec_counts.get(m + M, 0) for m, n in sec_counts.items() if sec_counts.get(m + M, 0) > 0}
    bins = [[0.0, []] for _ in range(nparts)]
    for m, c in sorted(cost.items(), key=lambda x: -x[1]):
        b = min(bins, key=lambda x: x[0])
        b[0] += c
        b[1].append(int(m))
    return [sorted(b[1]) for b in bins if b[1]]
