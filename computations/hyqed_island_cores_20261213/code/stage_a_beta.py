"""Stage A4 (reference values: phases pi + 2 beta, pi - 2 beta after the split, so kappa_j = +2 beta/pi; exact
norm_W = [1 + sin^2(2 beta) sinh^2(2 I)]^{-1/2} (transfer matrix); kappa_j(edge) = 1/2 - arctan(cot(2 beta) sech(2 I))/pi (closed form)).
Stage A4: split islands with a split angle beta = int A_s != pi/4 (one pair; the U(N)-symmetric island is N
copies).  Residual normal block at E = 0 and the q_j level seen by the singular modes, kappa_j(r) = arg det W~_j / 2pi
(by the Friedel sum rule, the q_j charge inside r; that reading is not computed here), after the split (r = 0.4) and at the edge (r = 1).  Output ../data/stage_a_beta.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from flowlib import *
DATA = os.path.join(HERE, '..', 'data')
half = lambda r: 0.5
z = lambda r: np.zeros((2, 2), complex)
res = []
for L in (3.0, 5.0):
    for beta in (0.0, 0.05, 0.1, 0.2, np.pi / 8, 0.5, 0.7, np.pi / 4):
        Vf = lambda r, beta=beta: (beta / 0.1) * bump(r, 0.2, 0.4) * s3
        Df = lambda r, L=L: (L / 0.3) * bump(r, 0.4, 1.0) * s1
        R, rec = flow_R(2, 0.0, half, Vf, z, Df, breaks=(0.2, 0.4), record=[0.4, 0.55, 0.7, 1.0])
        kap = {f'{t:.2f}': float(kappa_tilde(Rt, 1, 0)[1]) for t, Rt in rec}
        W, V = blocks(R, 2)
        res.append(dict(int_Delta=L, beta=float(beta), norm_W=float(np.linalg.norm(W, 2)),
                        norm_W_times_e2L=float(np.linalg.norm(W, 2) * np.exp(2 * L)), kappa_j=kap,
                        kappa_after_split_expected=float(2 * beta / np.pi),
                        norm_W_exact=float((1 + np.sin(2 * beta) ** 2 * np.sinh(2 * L) ** 2) ** -0.5),
                        kappa_edge_closed_form=float(0.5 - np.arctan(1 / np.tan(2 * beta) / np.cosh(2 * L)) / np.pi) if beta > 0 else 0.0))
        print(res[-1], flush=True)
json.dump(res, open(os.path.join(DATA, 'stage_a_beta.json'), 'w'), indent=1)
