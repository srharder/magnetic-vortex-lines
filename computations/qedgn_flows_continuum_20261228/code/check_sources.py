"""Checks of flows.py: constant fields against the exact sums, and a stored profile against the old lattice solver refined in its substep."""
import numpy as np, os, sys
import flows as f
from improved import Fine
x = np.arange(-8, 6.1, 0.25)
print("uniform(1/2, 0.3135856) =", f.uniform(0.5, 0.3135856), "(G must vanish)")
d = np.load(os.path.join(f.OLD, "data", "slow_refined_0.npz")); x, Y = d["x"], d["Y"]
s = f.Sources(x, [(1., 1.)], 12); s(Y); i = [int(np.argmin(abs(x - v))) for v in (0, 4, 7, 8, 10)]
print("own K=12     \n", s.raw[2][i].T)
for sub in (2, 4, 8):
    print("old K=12 sub", sub, "\n", Fine([(1., 1.)], lam=.01, xmin=x[0], xmax=x[-1], h=.25, K=12, high=8, pad=9, sub=sub).source(Y)[:, i], flush=True)
