"""Project independent H2 amplitudes on sphere probes, with a separate cloud check."""
from gn import *
from pilot import gauges
sys.path.insert(0,str(ROOT.parent/'qed3_v1_audit_20261218/code'))
try:
    import bubbles
except ImportError:
    bubbles=None

# Spectral projection on even eigenstates of -d_x^2 + sech^2(x)/4 at zero frequency.
def hyper(R,N):
    x,w=roots_legendre(4*N)
    x=(x+1)*R/2
    w*=R
    s=1/np.cosh(x)
    k=(np.arange(N)+.5)*pi/R
    P=np.cos(np.outer(k,x))/np.sqrt(R)
    p2,U=eigh(np.diag(k*k)+(P*(w*s*s/4))@P.T)
    p=np.sqrt(p2)
    vals=bubbles.kernels(np.r_[0,p],1,J=18,D=16,n=12)
    v,T,mix,_,_,sig,_=vals
    K0=[v[0,0],T[0,0],sig[0]]
    B=v[1:,0]-1/np.cosh(pi*p)
    C=mix[1:,0]
    T=T[1:,0]
    lam=p2+.25
    Y=-np.sqrt(3/(4*pi))*s
    # The fields are b=sin(theta) B_phi and e=sin(theta)^2 d_theta a_t.
    b,e,h=((U.T@P)@(np.array([Y*np.sqrt(s/2),Y*s**1.5,np.sqrt(s/(4*pi))])*w).T).T
    from numpy.polynomial.legendre import legder,legval
    probes=[]
    for l in (1,3,5,7):
        deriv=legval(-np.tanh(x),legder(np.eye(l+1)[-1]))
        probes.append((U.T@P)@(-np.sqrt((2*l+1)/(4*pi))*s**2.5*deriv*w))
    el=np.array(probes)
    finite=[]
    for j in range(1,len(el)+1):
        Q=(el[:j]*(T/lam))@el[:j].T
        hmix=el[:j]@(C*b/lam)
        finite.append(B@b**2+hmix@np.linalg.solve(Q,hmix))
    return dict(projected=finite,K0=K0,bb=B@b**2,tt=(T/lam)@e**2,tb=(C/lam)@(b*e),hh=sig[1:]@h**2,
                schur=(B+C**2/(T*lam))@b**2)

# Invert the temporal block for the B10 probe and keep the scalar as an independent entry.
def diagnostic(labels,H):
    keep=[i for i,(f,l) in enumerate(labels) if f=='tau' and l>0]
    b=labels.index(('B',1))
    t=labels.index(('tau',1))
    h=labels.index(('gn',0))
    sch=H[b,b]-H[b,keep]@np.linalg.solve(H[np.ix_(keep,keep)],H[keep,b])
    return dict(bb=H[b,b].real,tt=H[t,t].real,tb=H[t,b].imag,hh=H[h,h].real,schur=sch.real)

# Five successive Gaussian widths per cubic kernel intercept.
def intercept(v):
    return np.linalg.pinv(np.vander(max(v)/np.array(v),4,increasing=True))[0]

# Project the vacuum-subtracted kernels, keeping the gauges in the diagnostic runs.
def run():
    out={'hyper':[hyper(24,96),hyper(32,144)],'dd':[]}
    print(out['hyper'],flush=True)
    v=np.array([6.,8.,10.,12.,16.,20.,24.])
    for tag in ('DD0','DD'):
        L,H,V=kernel(tag,0,[0.],v,7,120.25,fields=('tau','B','gn'))
        for i in (5,6,7):
            K=np.tensordot(intercept(v[i-5:i]),H[i-5:i,0],axes=1)
            row=dict(tag=tag,v=v[i-1],**diagnostic(L,K))
            print(row,flush=True)
            out['dd'].append(row)
    (ROOT/'data/straight.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    run()
