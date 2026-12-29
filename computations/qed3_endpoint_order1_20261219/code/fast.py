"""Multi-frequency Gaussian bubbles using a low-rank Cauchy expansion.
The exact direct implementation for comparisons is axial.loop. No interpolation
of saddle energies, occupation numbers or entries of the final kernel.
"""
from axial import np, pairs, vertices
from scipy.linalg import qr

# Select real and imaginary columns spanning the frequency dependence.
def compression(om,emax,minimum=.2,tol=3.e-14):
    x=np.geomspace(minimum,2*emax,600)
    # A real gap can have either sign. Use one expansion on each orientation.
    F=1/(x[:,None]-1j*np.asarray(om)[None])
    samples=np.hstack((F.real,F.imag))
    Q,R,p=qr(samples,mode='economic',pivoting=True)
    rank=np.sum(abs(R.diagonal())>tol*abs(R[0,0]))
    coeff=np.linalg.solve(R[:rank,:rank],R[:rank,np.argsort(p)])
    approx=samples[:,p[:rank]]@coeff
    assert abs(approx-samples).max()<1.e-11
    return p[:rank],coeff[:,:len(om)]+1j*coeff[:,len(om):]

# Accumulate triangular real products for all selected columns with blocked BLAS.
def fast_loop(store,M,basis,om,lam,emax,threshold=1e-13):
    b,names,phase,op=basis
    piv,coef=compression(om,emax)
    ix,jx=np.triu_indices(len(names))
    w=om[piv%len(om)]
    accum=np.zeros((2,len(lam),len(piv),len(ix)))
    count=0
    used=0
    for wt,A,B in pairs(store,M):
        batch=vertices(A,B,op)
        if batch is None:
            continue
        de,dn,sq,G=batch
        count+=len(de)
        take=abs(G).max(axis=1)>threshold
        for orient,mask in enumerate((de>0,de<0)):
            select=np.flatnonzero(take&mask)
            used+=len(select)
            for z in range(0,len(select),1536):
                idx=select[z:z+1536]
                g=G[idx]
                gap=abs(de[idx])
                if min(gap)<.2:
                    raise ValueError('gap outside Cauchy interpolation')
                freq=np.where(piv[:,None]<len(om),gap,w[:,None])/(gap**2+w[:,None]**2)
                reg=np.exp(-.5*sq[idx][None,:]/np.asarray(lam)[:,None]**2)
                weights=(freq*dn[idx]*wt*(1-2*orient))[None,:,:]*reg[:,None,:]
                tri=g[:,ix]*g[:,jx]
                accum[orient].reshape(-1,len(ix))[:]+=weights.reshape(-1,len(idx))@tri
    value=coef.T@accum[0]+coef.conj().T@accum[1]
    K=np.zeros((len(lam),len(om),len(b),len(b)),complex)
    K[:,:,ix,jx]=K[:,:,jx,ix]=value
    eta=np.array([-1. if f=='tau' else 1. for f,l in names])
    return K*(eta*phase.conj())[:,None]*phase[None,:],(count,used,len(piv))

# Check all matrix elements, including complex phases and nonzero azimuth.
def test():
    import time
    from axial import grid, loop, modes, harmonics, DATA, json
    from uniform import panels
    spec=json.loads((DATA/'saddles.json').read_text())['C90_P14']
    t,w=grid(168)
    lam=[4,5,6]
    om=panels()[0]
    st=modes('D1',spec,t,28.25,40)
    for m in (0,1,-1):
        b=harmonics(m,5,t,w,False)
        start=time.monotonic()
        K,stats=fast_loop(st,m,b,om,lam,28.25)
        elapsed=time.monotonic()-start
        direct=loop(st,m,b,om[::8],lam)[0]
        error=abs(K[:,::8]-direct).max()
        print(m,elapsed,stats,error,flush=True)
        assert error<1.e-10

if __name__=='__main__':
    test()
