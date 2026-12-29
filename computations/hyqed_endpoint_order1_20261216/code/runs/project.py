"""Retain two matched cubic matrix intercepts, before any logarithm.

The vacuum reference is affine in its input kernels. The intercept
weights sum to one, so the same projection applies to both terms of
the subtraction. Keep the actual cutoffs and weights in each record.
"""
import numpy as np

SETS=((24,30,36,42,48),(30,36,42,48,56))


# Match the October pseudoinverse and indexing to full double precision.
def project(r,sets=SETS):
    grid=list(r['Lams'])
    weights=[]
    kernels=[]
    for group in sets:
        ids=[grid.index(l) for l in group]
        x=1/np.array(group,dtype=float)
        w=np.linalg.pinv(np.column_stack([x**k for k in range(4)]))[0]
        np.testing.assert_allclose([w@(x**k) for k in range(4)],[1,0,0,0],atol=1.e-12)
        weights.append(w.tolist())
        kernels.append(np.tensordot(w,r['K'][ids],axes=1))
    return dict(r,Lams=[s[-1] for s in sets],K=np.stack(kernels),input_cutoffs=grid,
                projected_sets=sets,intercept_weights=weights)
