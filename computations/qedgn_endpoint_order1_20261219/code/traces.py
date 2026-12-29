"""Full matrix logs on the Coulomb slice with the two placements of the taper."""
import numpy as np
from scipy.linalg import eig,logm
from gn import hy
from core import coefficient
from fast import FIELDS
from straight import intercept
LS=np.arange(4.,16.01,.25)
SHOULDERS=np.array([0.,.15,.30,.50])

# Principal logarithm, computed without assuming Hermiticity of the density mixing.
def logdiag(H):
    val,R=eig(H,check_finite=False)
    if min(val.real)<=0:
        raise ArithmeticError(('log branch',min(val.real)))
    inv=np.linalg.inv(R)
    if np.linalg.norm(inv,ord=np.inf)>2.e6:
        return np.diag(logm(H))
    return ((R*np.log(val))*inv.T).sum(1)

# Test the Hermitian part of both the temporal and physical quadratic forms on the chosen contour.
def schur(H,nt):
    T=H[:nt,:nt]
    F=H[nt:,nt:]
    if nt:
        F=F-H[nt:,:nt]@np.linalg.solve(T,H[:nt,nt:])
    return [np.linalg.eigvalsh((X+X.conj().T)*.5)[0] if len(X) else np.inf for X in (T,F)]

# Return both exact placements of the matrix logarithm before radial integration.
def radial(K,P,layers,nt):
    diag=np.empty((2,len(K),len(layers)),complex)
    lower=np.array([np.inf,np.inf])
    for i,(A,Q) in enumerate(zip(K,P)):
        ref=Q.diagonal().real
        if min(ref)<=0:
            raise ValueError('nonpositive vacuum')
        norm=np.sqrt(ref)
        H=A/norm[:,None]/norm
        lower=np.minimum(lower,schur(H,nt))
        diag[0,i]=logdiag(H)
        diag[1,i]=logdiag(A)-np.log(ref)
    return diag,lower

# Pair M and -M by conjugation. A single M=0 trace must itself be real after summing.
def weighted(diag,om,wt,layers,M):
    ell=np.unique(layers)
    z=np.stack([diag[:,:,layers==l].sum(-1) for l in ell],axis=-1)
    r=(om[:,None]**2+ell*(ell+1)).ravel()
    y=(z*wt[None,:,None]).reshape(2,-1)
    W=hy.taper(r[None,None,:]/LS[None,:,None]**2,SHOULDERS[:,None,None])
    a=y@W.reshape(-1,len(r)).T
    a=a.reshape(2,len(SHOULDERS),len(LS))
    return a if M==0 else 2*a.real

# Combine only equal-resolution kernels. For M=0 the constant multiplier has already been removed.
def curves(tag,M,lg,basis,v,om,wt,K,P,ceilings,all_single=True,upper=False):
    modes=[(f,l) for f,l,_ in basis]
    C=coefficient(tag,M,lg,FIELDS)
    if M==0:
        C=C[1:,1:]
    assert C.shape==K.shape[-2:]
    rows={}
    for scheme in (['raw','core'] if abs(M)<=1 else ['both']):
        H=K if scheme!='core' else K-(np.log(v)/v)[:,None,None,None]*C
        for i,b in enumerate(v):
            sets=[]
            if all_single:
                sets.append(('v%d'%b,H[i]))
            if i>=4:
                weights=intercept(v[i-4:i+1])
                sets.append(('R%d'%b,np.tensordot(weights,H[i-4:i+1],axes=1)))
            for name,A in sets:
                for g in ceilings:
                    if g==36 and name!='R36':
                        continue
                    if g==12 and name!='R36':
                        continue
                    if name.startswith('v') and g not in (24,28):
                        continue
                    if upper and g not in (20,24,28):
                        continue
                    take=[j for j,(f,l) in enumerate(modes) if l<=g]
                    if not take:
                        continue
                    layers=np.array([modes[j][1] for j in take])
                    nt=sum(modes[j][0]=='tau' for j in take)
                    key='%s_%s_g%d'%(scheme,name,g)
                    try:
                        diag,bounds=radial(A[:,take][:,:,take],P[:,take][:,:,take],layers,nt)
                        val=weighted(diag,om,wt,layers,M)
                        if g in [12,36]:
                            val[:,:,LS>(12 if g==12 else 14)]=0
                        rows[key]=val
                        rows[key+'_test']=np.r_[bounds,np.max(abs(val.imag))]
                    except ArithmeticError as err:
                        rows[key+'_failure']=np.array([str(err)])
    return rows
