"""Trace the independently computed photon determinant with a joint Laplacian cutoff."""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
from bubbles import kernels,panels,pi,vacuum,bubbles,spherical

# Weights for 0 < p < sqrt(R²-ell²) on the same panel grid for every spin.
def weights(p,w,n,L,R,ell):
    top=np.sqrt(max(0.,R**2-ell**2))
    idx=int(top)*n
    v=w.copy()
    v[idx:]=0.
    r=top-int(top)
    if r>0 and idx<len(p):
        from numpy.polynomial.legendre import legvander,legval
        x=p[:n]*2-1
        vals=legvander(2*r-1,n).ravel()
        ints=np.r_[r,(vals[2:]-vals[:-2])/2]
        v[idx:idx+n]=w[:n]*(legvander(x,n-1)@ints)
    return v

# Stable logarithms and analytic derivatives in x=s1² and y=s2.
def trace(p,w,n,R,blocks):
    B,C,mix,h,odd,sig,ward=blocks
    L=len(h)-1
    pp=p[1:]
    lam=pp**2+.25
    xy=[(0.,0.),(1.,1.),(0.,B[0,0])]
    data=np.zeros((3,3,3))
    cutoff=min(int(R),L)
    for ell in range(cutoff+1):
        wt=weights(pp,w,n,L,R,ell)*pp*np.tanh(pi*pp)/(2*pi)
        wt*=1 if ell else .5
        b=B[1:,ell]
        c=C[1:,ell]
        base=np.log(b*c/(lam*(pi/8)**2))
        ax=mix[1:,ell]**2/(b*lam*c)
        ay=-1/(np.cosh(pi*pp)*b) if ell==0 else np.zeros_like(b)
        for k,(x,y) in enumerate(xy):
            z=ax*x+ay*y
            assert min(1+z)>0
            data[k, int(ell>0)] += [wt@np.log1p(z),wt@(ax/(1+z)),wt@(ay/(1+z))]
            if ell:
                v=(odd[ell]/h[ell])**2
                data[k,2,:2]+=np.array([np.log1p(x*v),v/(1+x*v)])/(4*pi)
        # Absolute value from the balanced split relative to the trivial line.
        if ell==0:
            vac=np.zeros(3)
        vac[int(ell>0)]+=wt@base
        if ell:
            vac[2]+=np.log(h[ell]/(pi*ell/8))/(2*pi)
        if ell==1:
            first=data[1,1:,0].copy()
    return dict(R=R,vac=vac.tolist(),parts=data.tolist(),first=first.tolist())

# Test the constant mode separately. Integrate the long-range w term by parts before taking the limit.
def checks(J,D,n,step,umax):
    edges=np.r_[0,1.e-4,.001,.01,.05,.15,np.arange(.3,umax,step),umax]
    u,wt=panels(edges,n)
    du,dw,_,_=np.array([bubbles(v,0,J,D) for v in u])[:,:,0].T
    w=1/np.cosh(u/2)**2
    meas=2*pi*wt*np.sinh(u)
    tail=w/(4*pi*pi)
    B=pi/8-meas@(du-dw)
    E=(meas*w/2)@(-2*dw+tail)+(wt*w)@np.tanh(u/2)/(2*pi)
    S=meas@(-du-dw+tail)
    # Compare direct harmonic integration against the closed spherical transform at a=1,2.
    p=np.array([0.,.5,1.])
    P,_=spherical(p,u,2.e-12)
    mf=(P*meas)@np.array([w,w*w]).T
    exact=4*pi*pi/np.cosh(pi*p[:,None])*np.column_stack((np.ones(3),p*p+.25))
    return dict(constant=[B,E,S],mf_error=np.max(abs(mf-exact)))

# Save a compact run including kernel samples and cutoff sequences.
def run(args):
    start=monotonic()
    L,J,D,n=args.L,args.J,args.D,args.n
    pp,wt=panels(np.arange(L+1),n)
    p=np.r_[0.,pp]
    opts=dict(J=J,D=D,n=args.radial,step=args.step,umax=args.umax)
    result=checks(**opts)
    blocks=kernels(p,L,tol=args.tol,project=not args.direct,**opts)
    B,C,M,h,g,S,R=blocks
    result.update(settings=vars(args),ward_max=np.max(abs(R)),zero=[B[0,0],C[0,0],S[0]],
                  angle=np.degrees(np.arcsin(np.sqrt(B[0,0]))),slope=4/(pi*pi*C[0,0]),
                  spin1=[B[0,1],C[0,1],M[0,1],h[1],g[1]])
    result['sample']=[]
    real=kernels(np.array([.5]),0,**opts)
    result['wrong_real_half']=[real[0][0,0],real[1][0,0],real[5][0]]
    result['ward_relative']=np.max(abs(R)/(1+(np.arange(L+1)**2)*B/(.25+p[:,None]**2)))
    result['tail_test']=[]
    for k in range(8,L+1,8):
        i=np.argmin(abs(p-k))
        lam=p[i]**2+.25
        for ell in [0,k]:
            q=np.sqrt(lam+ell**2)
            a=M[i,ell]**2/(B[i,ell]*C[i,ell]*lam)
            vc=np.log(B[i,ell]*C[i,ell]/(lam*(pi/8)**2))
            result['tail_test'].append([p[i],ell,a*q**4*pi**4/64,vc*q**3/(1-3*(ell/q)**2)])
    for t in (0,.5,1,2,4,8,16,32,48,64):
        if t>L: continue
        i=abs(p-t).argmin()
        q=np.hypot(.5,p[i])
        result['sample'].append([p[i],B[i,0],C[i,0],S[i],B[i,0]*8/(pi*q),C[i,0]*8/(pi*q),S[i]*4/(pi*q)])
    result['sequence']=[trace(p,wt,n,float(r)+args.offset,blocks) for r in range(6,L+1,2)]
    result['seconds']=monotonic()-start
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
    print(args.out,result['seconds'],result['constant'],result['mf_error'],result['ward_max'])
    for row in result['sequence'][-4:]:
        vals=np.array(row['parts']).sum(axis=1)
        print(row['R'],sum(row['vac']),vals.ravel(),8*pi*np.array([sum(vals[1,1:]),-vals[0,2],sum(vals[0,1:])]))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out')
    for k,v in dict(L=48,J=18,D=16,n=10,radial=12,step=.22,umax=54.,tol=3.e-12,offset=0.).items():
        parser.add_argument('--'+k,type=type(v),default=v)
    parser.add_argument('--direct',action='store_true')
    run(parser.parse_args())
