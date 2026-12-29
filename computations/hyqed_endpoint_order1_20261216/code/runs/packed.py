"""Lossless triangular storage of complex raw kernels for r5.

The two real pair products are symmetric. After multiplication by the
basis phases the transpose is plus or minus the original entry. Determine
the signs from the data, save any exceptions verbatim, and check each job.
"""
import numpy as np


# Preserve both triangles without assuming Hermiticity of the B kernel.
def pack(r):
    d=dict(r)
    k=d.pop('K')
    i,j=np.triu_indices(k.shape[-1])
    up=k[...,i,j]
    lo=k[...,j,i]
    same=np.all(lo==up,axis=(0,1))
    opposite=np.all(lo==-up,axis=(0,1))
    extra=~(same|opposite)
    d.update(upper=up,negative=~same&opposite,exception=extra,lower=lo[...,extra])
    assert np.array_equal(unpack(d)['K'],k)
    return d


# Restore the usual October in-memory representation.
def unpack(d):
    r=dict(d)
    up=r.pop('upper')
    n=len(r['labels'])
    i,j=np.triu_indices(n)
    k=np.empty(up.shape[:-1]+(n,n),dtype=up.dtype)
    k[...,i,j]=up
    k[...,j,i]=up*np.where(r.pop('negative'),-1.,1.)
    mask=r.pop('exception')
    k[...,j[mask],i[mask]]=r.pop('lower')
    r['K']=k
    return r
