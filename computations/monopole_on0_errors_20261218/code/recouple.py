"""Independent SO(3) calculation for Table 5. Form the angular traces
directly from spin-weight Wigner 3j symbols by downward recurrence. No
sector sampling, d functions or angular quadrature. See README for signs.
"""
import numpy as np
from scipy.special import zeta,loggamma
import json,time,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1]

# Return (b l a; -m-n m n) for b=a+l,...,|a-l|, padded with zeros.
def wigner(a,l,m,n):
    h=-m-n
    b=a+l
    floor=np.maximum(abs(a-l),abs(h))
    f=np.zeros((2*l+2,len(a)))
    f[0]=(-1.)**np.rint(l-a-h)
    ap=0
    for i in range(2*l):
        ok=(b>floor)&(a>=abs(n))
        A=np.sqrt(np.maximum((b*b-(l-a)**2)*((l+a+1)**2-b*b)*(b*b-h*h),0))
        B=-(2*b+1)*((l*(l+1)-a*(a+1))*h-b*(b+1)*(n-m))
        f[i+1]=np.where(ok,-(B*f[i]+b*ap*f[i-1])/np.where(ok,(b+1)*A,1),0)
        ap=A
        b=b-1
    b=a+l-np.arange(2*l+1)[:,None]
    # The padded zero-energy index a=-1/2 at Q=0 has no representation.
    valid=a>=abs(n)
    norm=np.sqrt(np.where(valid,np.sum((2*b+1)*f[:-1]**2,axis=0),1.))
    return (f[:-1]/norm)*valid

# Sum both energy orientations with half filling for a single zero mode.
def angular(q,l,J):
    a=q-.5+np.arange(J+1)
    b=a+l-np.arange(2*l+1)[:,None]
    E=np.sqrt((a+.5)**2-q*q)+np.sqrt(np.maximum((b+.5)**2-q*q,0))
    weight=np.where((b>=q-.5)&(b>=abs(a-l)),(2*a+1)*(2*b+1)*E/(8*np.pi),0.)
    top=wigner(a,l,0,-q-.5)
    bot=wigner(a,l,0,-q+.5)
    vals={'D':-weight*(top-bot)**2}
    if l:
        vals['T']=weight*(top+bot)**2
        vals['B']=-weight*(wigner(a,l,-1,-q+.5)-wigner(a,l,1,-q-.5))**2
    if l>=2*q:
        vals['P']=-weight*(wigner(a,l,-2*q,q-.5)-wigner(a,l,-2*q,q+.5))**2
    return E,vals

# Fit the last shells in unshifted even inverse powers and sum with Hurwitz zeta.
def kernels(Q,l,w,J):
    q=Q/2
    E,vals=angular(q,l,J)
    r=q+np.arange(1,J+1)
    start=J//2
    powers=np.arange(2,14,2)
    X=(r[-1]/r[start:,None])**powers
    tail=(r[-1]**powers*zeta(powers,r[-1]+1))@np.linalg.pinv(X)
    row=np.ones(J+1)
    row[start+1:]+=tail
    out={k:np.empty_like(w,dtype=float) for k in vals}
    for i in range(0,len(w),32):
        sl=slice(i,i+32)
        den=1/(w[sl,None,None]**2+E**2)
        for k,g in vals.items():
            alpha={'T':0.,'B':-1.,'D':-2.,'P':-2.}[k]/(4*np.pi)
            S=np.einsum('ijk,jk->ik',den,g)
            S[:,1:]-=alpha
            out[k][sl]=S@row-alpha*(q+.5)
    if l:
        out['E']=out.pop('T')*(1+w*w/(l*(l+1)))
    return out

# Integrate all waves on a shared positive frequency grid.
def series(Q,J,Lmax,ng):
    from scipy.special import expit
    x,u=np.polynomial.legendre.leggauss(ng)
    edges=np.unique(np.r_[0,.5,1,2,4,np.arange(6,Lmax,2),Lmax])
    w=(edges[:-1,None]+np.diff(edges)[:,None]*(x+1)/2).ravel()
    wt=(np.diff(edges)[:,None]*u/(2*np.pi)).ravel()
    L=np.arange(16,Lmax+1,2)
    out={'L':L.tolist()}
    for k in ('gn','pair','gauge'):
        out[k]={str(t):np.zeros(len(L)) for t in (.3,.5)}
    for l in range(Lmax):
        K=kernels(Q,l,w,J)
        p2=l*(l+1)+w*w
        for k,Y in K.items():
            if k=='B':
                continue
            name={'P':'pair','E':'gauge','D':'gn'}[k]
            shift=Q*Q if k=='P' else 0
            if k=='E':
                f=np.log(256*Y*K['B']/p2)/2
            else:
                z=(np.sqrt((l+.5)**2-shift)-.5+1j*w)/2
                f=(np.log(4*Y)+2*(loggamma(z+.5)-loggamma(z+1)).real)/(2 if k=='D' else 1)
            for x0 in (.3,.5):
                t=np.clip((1-(p2-shift)/L[:,None]**2)/(1-x0),1.e-12,1-1.e-12)
                W=expit(1/(1-t)-1/t)
                out[name][str(x0)]+=(2*l+1)*(W@(wt*f))
    return out

if __name__=='__main__':
    J,Lmax,ng=map(int,sys.argv[1:4])
    tic=time.monotonic()
    for Q in map(int,sys.argv[4:]):
        output=series(Q,J,Lmax,ng)
        print(Q,round(time.monotonic()-tic,2),*[output[k]['0.3'][-1] for k in ('gauge','gn','pair')],flush=True)
        (base/f'data/direct_{J}_{Lmax}_{ng}_{Q}.json').write_text(json.dumps(output,indent=1,default=list,allow_nan=False)+'\n')
