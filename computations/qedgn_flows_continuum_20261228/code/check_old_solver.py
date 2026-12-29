"""Old lattice solver on the condensate branch with all three fields free (a, Sigma, U): K modes, sub substeps, h = 1/4."""
import sys, time
import numpy as np, os
import flows as f
from improved import Fine
K, sub = int(sys.argv[1]), int(sys.argv[2])
d = np.load(os.path.join(f.OLD, "data", "slow_refined_0.npz")); x, Y = d["x"], d["Y"]
opts = dict(lam=.01, xmin=x[0], xmax=x[-1], h=.25)
g = Fine([(1., 1.)], K=K, high=8, pad=9, sub=sub, **opts)
T, hist, _ = g.newton(Y, J=f.Grid([(1., 1.)], K=5, **opts).jac(Y), tol=2e-6, maxit=12)
print("old K", K, "sub", sub, "|R| %.1e" % hist[-1], f.summary(x, T, .01))
