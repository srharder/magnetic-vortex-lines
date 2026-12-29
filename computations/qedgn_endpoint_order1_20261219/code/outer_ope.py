"""Apply the three reduced outer tests and joint conditioning diagnostic of OUTER_OPE.md."""
from functools import lru_cache
from scipy.integrate import quad
import numpy as np
from gn import hy
from traces import LS,SHOULDERS

# Complete radial log moment with analytic integral from one to infinity.
@lru_cache(None)
def log_moment(x):
    lower=max(.0001,np.sqrt(x))
    return 1.+quad(lambda u:(1-hy.taper(u*u,x))*np.log(u)/u**2,
                   lower,1.,epsabs=1.e-12)[0]

# Normalize each design column before computing its support and intercept weights.
def estimate(matrix,keep,y):
    X=matrix[keep]
    norm=np.linalg.norm(X,axis=0)
    a,d,b=np.linalg.svd(X/norm,full_matrices=False)
    rank=int(np.sum(d>d[0]*np.finfo(float).eps*max(X.shape)))
    if rank!=X.shape[1]:
        raise ArithmeticError(('outer rank',rank,len(d)))
    W=(b.T/d)@a.T/norm[:,None]
    residual=y-matrix@(W@y[keep])
    fit=dict(rank=rank,condition=float(d[0]/d[-1]),weight_sum=float(abs(W[0]).sum()),
             center=float(W[0]@y[keep]))
    return fit,residual

# Use exactly the same masks, rows and equal weights as the original primary projection.
def tests(y,mask,score,moment):
    m1=np.array([moment(x,1.) for x in SHOULDERS])[:,None]/LS
    B=m1*np.log(LS)+np.array([log_moment(x) for x in SHOULDERS])[:,None]/LS
    f=np.array([moment(x,.909) for x in SHOULDERS])[:,None]/LS**.909
    m3=np.array([moment(x,3.) for x in SHOULDERS])[:,None]/LS**3
    result={}
    for code,cols in [('primary',[m1,m3]),('M1_B',[m1,B]),('M909_B',[f,B]),
                      ('M909_M1',[f,m1]),('joint',[f,m1,B])]:
        matrix=np.stack([np.ones_like(m1),*cols],axis=-1)
        row,err=estimate(matrix,mask(),y)
        train,pred=estimate(matrix,mask(8,14),y)
        row['residual']=score(err)
        row['prediction']=score(pred,mask(14.25,16))
        row['hold_weights']=train['weight_sum']
        result[code]=row
        row['shift']=row['center']-result['primary']['center']
    return result
