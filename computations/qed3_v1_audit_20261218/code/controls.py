"""Check the vacuum offset with smooth weights and compare the full orbit mesh of qed3_orbit_space_20261007."""
import json
import numpy as np
from assess import data,old
from bubbles import panels,kernels,pi

# Use a quadratic taper on the common spectral radius, including the harmonic trace.
def smooth(p,w,B,E,h):
    ell=np.arange(len(h))
    q2=p[:,None]**2+ell**2
    base=np.log(B*E/((pi/8)**2*(p[:,None]**2+.25)))
    base[:,0]*=.5
    harm=np.log(h[1:]/(pi*ell[1:]/8))/(2*pi)
    rows=[]
    for R in range(12,len(h),2):
        pr=w@np.sum(base*np.maximum(1-q2/R**2,0)**2,axis=1)
        discrete=harm@np.maximum(1-ell[1:]**2/R**2,0)**2
        rows.append([R,pr+discrete])
    R,Y=np.array(rows).T
    # The taper introduces R^-2 log R from a sharp R^-2 correction.
    limits=[]
    for edge in [16,24,32]:
        for deg in [3,4]:
            sel=R>=edge
            cols=[np.ones_like(R),np.log(R)/R**2]+[R**(-k) for k in range(2,deg+1)]
            limits.append(np.linalg.lstsq(np.array(cols).T[sel],Y[sel],rcond=None)[0][0])
    return dict(trace=rows,limits=limits)

# Compute every stable grid point with finer low-p sampling than the main quadrature.
def surface(n,L):
    p,w=panels(np.r_[0,.04,.2,np.arange(1,L+1)],n)
    w*=p*np.tanh(pi*p)/(2*pi)
    B,E,M,h,g,_,_=kernels(np.r_[0.,p],L,J=24,D=18,n=14,step=.14,umax=65,tol=1e-12)
    bound=B[0,0]
    slope=4/(pi*pi*E[0,0])
    B,E,M=B[1:],E[1:],M[1:]
    v=smooth(p,w,B,E,h)
    a=M*M/(B*E*(p[:,None]**2+.25))
    b=-1/(B[:,0]*np.cosh(pi*p))
    odd=(g[1:]/h[1:])**2
    dom=p[:,None]**2+np.arange(1,L+1)**2<L**2
    # The last panel of the sharp trace has a spin-dependent upper bound.
    wt=np.broadcast_to(w[:,None],dom.shape).copy()
    wt[~dom]=0
    from integrate import weights
    # Low-p panels are complete for 1 <= ell < L, the final spin has zero support.
    for ell in range(1,L):
        pp,ww=panels(np.arange(L+1),n)
        ww=weights(pp,ww,n,L,L,ell)*pp*np.tanh(pi*pp)/(2*pi)
        wt[3*n:,ell-1]=ww[n:]
    t=32/(pi**5*L)
    x=np.linspace(0,1,101)
    F=np.full((3,101,101),np.nan)
    for i,u in enumerate(x):
        mask=(x>=u)&(x<bound+slope*u)
        z=1+u*a[:,0,None]+b[:,None]*x[mask]
        assert np.min(z)>0
        log=np.sum(wt*np.log1p(u*a[:,1:]))+np.log1p(u*odd).sum()/(4*pi)+t*u
        dx=np.sum(wt*a[:,1:]/(1+u*a[:,1:]))+(odd/(1+u*odd)).sum()/(4*pi)+t
        F[0,i,mask]=log+.5*w@np.log(z)
        F[1,i,mask]=dx+.5*w@(a[:,0,None]/z)
        F[2,i,mask]=.5*w@(b[:,None]/z)
    return F,v

# Store the computed mesh separately from the legacy comparison.
def audit():
    F,check=surface(14,72)
    alt,_=surface(18,48)
    previous=np.load(old/'f1_surface.npz')
    oldmesh=np.array([previous[k] for k in ['F','G1','G2']])
    valid=np.isfinite(F[0])
    assert np.array_equal(np.isfinite(alt[0]),valid)
    assert np.array_equal(previous['stable'].astype(bool),valid)
    check.update(points=int(valid.sum()),max_grid_change=np.nanmax(abs(alt-F),axis=(1,2)).tolist(),
                 max_october_shift=np.nanmax(abs(oldmesh-F),axis=(1,2)).tolist(),
                 grad_min=np.nanmin(F[1:],axis=(1,2)).tolist(),grad_max=np.nanmax(F[1:],axis=(1,2)).tolist())
    (data/'controls.json').write_text(json.dumps(check,indent=2)+'\n')
    np.savez_compressed(data/'triangle.npz',axis=np.linspace(0,1,101),f=F[0],fx=F[1],fy=F[2])
    print({k:v for k,v in check.items() if k!='trace'})

if __name__=='__main__':
    audit()
