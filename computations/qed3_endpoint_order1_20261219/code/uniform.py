"""Axial monopole test. Sum signed M=0 transitions over every fermion m.
SO(3) is used only to multiply the resulting diagonal entries by 2l+1.
No recoupling or tail completion. Run with --workers 1 locally.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse, time, json
from multiprocessing import Pool
from pathlib import Path
from axial import np, hd, roots_legendre, harmonics, smooth, vertices, rich, loop

# Reproduce the task 57 outer panels, including the unused final panel.
def panels(n=5):
    x,w=roots_legendre(n)
    cuts=np.r_[0.,.08,.35,np.arange(1,18)]
    return tuple(np.concatenate(a) for a in zip(*[(l+(u-l)*(1+x)/2,(u-l)*w/2)
                 for l,u in zip(cuts,cuts[1:])]))

# Sum equal-energy contributions once, retaining both orientations.
def blocks(job):
    Q,emax,g,offset,step=job
    x,w=roots_legendre(emax+g+8)
    t=np.arccos(x)
    basis=harmonics(0,g,t,w/np.sin(t),False)
    # For fixed flux, energy squared is n(n+Q), n=0,1,... .
    accum=np.zeros((emax+1,emax+1,g*2))
    for m in range(-emax-2+offset,emax+3,step):
        bundle=smooth(m,Q,t,emax)
        if not bundle:
            continue
        E,N,U=bundle
        idx=np.rint(np.sqrt(E*E+(Q/2)**2)-Q/2).astype(int)
        b,a=np.nonzero(N[:,None]!=N[None,:])
        de,dn,sq,G=vertices(bundle,bundle,basis[-1])
        np.add.at(accum,(idx[b],idx[a]),(G*G)*(dn*np.sign(de))[:,None])
    return Q,accum

# Apply the same pair regulator and real-frequency weights as axial.loop.
def bubble(Q,accum,om,lam):
    a,b=np.nonzero(np.max(abs(accum),axis=2)>1e-25)
    ea,eb=np.sqrt(a*(a+Q)),np.sqrt(b*(b+Q))
    de=ea+eb
    reg=np.exp(-.5*(ea**2+eb**2)/np.array(lam)[:,None]**2)
    weight=de/(de**2+om[:,None]**2)
    ans=np.stack([(weight*r)@accum[a,b] for r in reg])
    ans[:,:,:ans.shape[2]//2]*=-1
    return ans

# Compare the aggregated diagonal against the unsymmetrized axial path.
def test():
    e,g,lam,om=16,3,[3.,4.],np.array([.5,1.])
    x,w=roots_legendre(e+g+8)
    t=np.arccos(x)
    basis=harmonics(0,g,t,w/np.sin(t),False)
    for Q in (0,1,2):
        store={}
        for m in range(-e-2,e+3):
            row=smooth(m,Q,t,e)
            if row:
                store[m]=[(None,1.,row)]
        K=loop(store,0,basis,om,lam)[0]
        A=bubble(Q,blocks((Q,e,g,0,1))[1],om,lam)
        err=abs(K.diagonal(axis1=-1,axis2=-2)-A).max()
        print('diagonal check',Q,err,flush=True)
        assert err<1e-11

# Weighted derivatives of the shoulders give the relativistic cutoff moments.
def moment(x,n):
    u,w=roots_legendre(256)
    y=(u+1)/2
    t=x+(1-x)*y
    W=hd.taper(t,x)
    return w@(W*(1-W)*(y**-2+(1-y)**-2)*t**(-n/2))/2

# Fit only smooth uniform controls.
def check(Q,K,ref,g,om,wt,lam):
    ell=np.arange(1,g+1)
    rows=[]
    for end in range(5,len(lam)+1):
        v=lam[end-5:end]
        kr=rich(K[end-5:end],v)
        logk=np.log(kr/ref)
        term=(logk[:,:g]+logk[:,g:])*(2*ell+1)*wt[:,None]/(2*np.pi)
        p2=ell*(ell+1)+om[:,None]**2
        X=[];Y=[]
        for x,low in zip((0,.15,.30,.50),(8,8,9.5,14)):
            a,b=moment(x,1),moment(x,3)
            for L in np.arange(low,16.01,.25):
                X.append([1.,a/L,b/L**3])
                Y.append(float(np.sum(term*hd.taper(p2/L**2,x))))
        coeff=np.linalg.lstsq(X,Y,rcond=None)[0]
        rows.append(dict(v=v,intercept=coeff[0],rms=np.std(Y-X@coeff),
                         cutoff16=Y[-1],sectors=np.sum(term*hd.taper(p2/256,.5),axis=0).tolist()))
    return rows

# Write only the reduced, reproducible uniform controls.
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--emax',type=int,default=280)
    p.add_argument('--g',type=int,default=16)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:
        return test()
    start=time.monotonic()
    lam=[16,20,24,30,36,42,48,56]
    om,wt=panels()
    ell=np.arange(1,a.g+1)
    ref=np.array([.5*l*(l+1)*hd.calD(l,om) for l in ell]+[hd.vac_KB(l,om) for l in ell]).T
    steps=max(1,a.workers//3)
    jobs=[(q,a.emax,a.g,i,steps) for q in (0,1,2) for i in range(steps)]
    summed={}
    result=dict(angular=a.g,emax=a.emax,workers=a.workers,omega=om.tolist(),Lambda=lam)
    with Pool(a.workers) as pool:
        for q,mat in pool.imap(blocks,jobs):
            if q not in summed:
                summed[q]=np.zeros_like(mat)
            summed[q]+=mat
            Path('progress.txt').write_text(f'flux {q}, {time.monotonic()-start:.2f} seconds\n')
    zero=bubble(0,summed[0],om,lam)
    for q in (1,2):
        K=ref+bubble(q,summed[q],om,lam)-zero
        result[str(q)]=check(q,K,ref,a.g,om,wt,lam)
        np.savez_compressed(f'axial{q}.npz',K=K,analytic=ref,omega=om,weights=wt,Lams=lam)
        result['seconds']=time.monotonic()-start
        Path('uniform.json').write_text(json.dumps(result,indent=1)+'\n')
        print(q,[row['intercept'] for row in result[str(q)]],result['seconds'],flush=True)

if __name__=='__main__':
    main()
