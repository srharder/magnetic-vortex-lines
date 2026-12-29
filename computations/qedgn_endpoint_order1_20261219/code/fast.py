"""Real matrix products and uniformly convergent frequency moments of the gn.py bubble."""
import numpy as np
from gn import grid,vertices,channel,transitions,vacuum
# All frequencies are positive and below this endpoint.
WMAX=17.
BANDS=((0.,10.,0),(10.,32.,31),(32.,np.inf,13))
FIELDS=('tau','B','gn')

# Build all physical vertices, keeping the constant singlet but omitting constant a_t.
def modes(M,lg,t,w):
    basis,V=vertices(M,lg,t,w,FIELDS)
    take=[j for j,(f,l,r) in enumerate(basis) if (f,l)!=('tau',0)]
    return [basis[j] for j in take],V[take]

# Split a real energy denominator into an exact low-gap piece and two Chebyshev series.
def coeffs(d,n,om):
    if n==0:
        y=np.real_if_close(1/(d[None,:]**2+om[:,None]**2))
        assert np.isrealobj(y)
    else:
        z=np.hypot(d,WMAX)
        q=-(WMAX/(z+abs(d)))**2
        y=np.empty((n,len(d)))
        y[0]=1/(abs(d)*z)
        for j in range(1,n):
            y[j]=q*y[j-1]
        y[1:]*=2.
    return y

# Contract an ordered pair only once per pole moment. The phase is reinserted after summation.
def moments(X,d,dn,F,v,om,n):
    C=coeffs(d,n,om)
    S=np.zeros((len(v),2,len(C),X.shape[1],X.shape[1]))
    for k,b in enumerate(v):
        weight=dn*np.exp(-F/b**2)
        for j,c in enumerate(C):
            z=weight*c
            S[k,0,j]=(X.T*(d*z))@X
            S[k,1,j]=(X.T*z)@X
    return S

# Zero arrays are allocated separately so that workers can checkpoint without serializing eigenvectors.
def empty(v,om,size):
    return [np.zeros((len(v),2,n or len(om),size,size)) for _,_,n in BANDS]

# Iterate one subset of incoming sectors. Real spinors make tau imaginary and B,gn real.
def accumulate(tag,M,emax,basis,V,t,v,om,ms,pad=18):
    sums=empty(v,om,len(V))
    phase=np.array([1j if not vi.real.any() else 1. for vi in V])
    cache={}
    for m in ms:
        for j in (m,m+M):
            if j not in cache:
                cache[j]=channel(tag,j,t,emax,pad)
        A,B=cache[m],cache[m+M]
        del cache[min(m,m+M)]
        if A is None or B is None:
            continue
        G,d,dn,F=transitions(A,B,V)
        X=(G/phase).real.copy()
        if not np.all(np.isfinite(X)):
            raise ValueError((tag,M,m,'nonfinite spinor'))
        for j,(lo,hi,n) in enumerate(BANDS):
            take=np.flatnonzero((abs(d)>lo)&(abs(d)<=hi))
            for off in range(0,len(take),12000):
                q=take[off:off+12000]
                sums[j]+=moments(X[q],d[q],dn[q],F[q],v,om,n)
    return sums

# Restore all frequencies in a band, then restore Euclidean phases and eta on the left leg.
def restore(sums,om,basis,V):
    assert max(abs(om))<=WMAX
    phase=np.array([1j if not vi.real.any() else 1. for vi in V])
    eta=np.array([-1 if f=='tau' else 1 for f,l,r in basis])
    K=sums[0][:,0]+1j*om[None,:,None,None]*sums[0][:,1]
    for (_,_,n),A in zip(BANDS[1:],sums[1:]):
        T=np.polynomial.chebyshev.chebvander(2*(om/WMAX)**2-1,n-1)
        for i in range(len(A)):
            K[i]+=np.tensordot(T,A[i,0],axes=1)
            K[i]+=1j*om[:,None,None]*np.tensordot(T,A[i,1],axes=1)
    return K*((eta*phase.conj())[:,None]*phase)

# Compare the accelerated contraction and both signs of M to explicit ordered transitions.
def verify():
    from gn import kernel,ROOT
    import json
    v=np.array([5.,9.])
    om=np.array([.001,.7,3.,8.,14.,16.99])
    emax=44.25
    lg=3
    t,w=grid(emax,lg)
    out=[]
    for M in (1,-1,0):
        b,V=modes(M,lg,t,w)
        row=dict(M=M)
        for tag in ('11','DD','D1'):
            sums=accumulate(tag,M,emax,b,V,t,v,om,range(-48,49),14)
            K=restore(sums,om,b,V)
            if tag=='11':
                base=K
                continue
            lab,A,P=kernel(tag,M,om,v,lg,emax,fields=FIELDS)
            ix=[j for j,x in enumerate(lab) if x!=('tau',0)]
            direct=(A-P)[:,:,ix][:,:,:,ix]
            row[tag]=np.max(abs(direct-(K-base)))
            if tag=='D1':
                if M==1:
                    pos=K-base
                elif M==-1:
                    eta=np.array([-1 if f=='tau' else 1 for f,l,r in b])
                    row['fold']=np.max(abs(pos.conj()*eta[:,None]*eta-(K-base)))
        out.append(row)
        print(row,flush=True)
    (ROOT/'data/fast.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    verify()
