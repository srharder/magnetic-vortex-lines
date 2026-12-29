"""Regression for the signed-sector fold, the g=12 mask, and both full matrix logarithms."""
from gn import *
from fast import modes
from traces import *
from scipy.linalg import logm

# Noncommuting complex matrices with a positive real part exercise both weighted logs.
def check():
    out={}
    for M in (0,1):
        t,w=grid(24,12)
        basis,_=modes(M,12,t,w)
        om=np.array([.5,2.,8.])
        wt=np.array([.2,.3,.5])
        P=vacuum(basis,om)
        V=np.array([16.,20.,24.,30.,36.])
        H=np.array([F+np.eye(len(F))*.04+(.0006j if M else .0006) for F in P])
        K=np.broadcast_to(H,(len(V),*H.shape))
        result=curves('11',M,12,basis,V,om,wt,K,P,[12],False)
        r=result['raw_R36_g12']
        assert r.shape==(2,4,49)
        assert np.max(abs(r[:,:,LS>12]))==0.
        direct=np.zeros_like(r,dtype=complex)
        ell=np.array([l for f,l,x in basis])
        for F,B,y,z in zip(H,P,om,wt):
            norm=np.sqrt(B.diagonal())
            ref=[logm(F/norm[:,None]/norm),logm(F)-logm(B)]
            for j,A in enumerate(ref):
                W=hy.taper((ell*(ell+1)+y*y)/LS[:,None]**2,SHOULDERS[:,None,None])
                direct[j]+=z*(W@A.diagonal())
        direct[:,:,LS>12]=0
        error=np.max(abs(r-(direct if M==0 else 2*direct.real)))
        assert error<1.e-9
        out[M]=dict(shape=r.shape,error=error)
    (ROOT/'data/check_trace.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    check()
