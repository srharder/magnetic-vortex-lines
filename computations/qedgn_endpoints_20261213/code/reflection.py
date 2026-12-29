"""Finite-cutoff test for a reflection-breaking deformation of the defect saddle.
Runs on one core. The last physical coordinate at unit flux moves
occupation from j=-1/2 to j=1/2, so its derivative is the level splitting.
"""
import sys,json
import numpy as np
from pathlib import Path
from numpy.polynomial.legendre import legvander
import sphere

def test(rec,m=2,L=12.):
    a=rec['settings']
    q,P,c=a['q'],a['P'],a['c']
    y=rec['result']['y']
    base=sphere.profiles
    def odd(theta,c,q,P,kind):
        # Keep the old solution fixed. Add the complementary Legendre parities.
        A,M,U=base(theta,c,q,P,kind)
        x=np.cos(theta)
        s2=np.sin(theta)**2
        ell=legvander(x,2*m).T
        matrices=np.zeros((3,1+3*m,len(theta)))
        matrices[:,0]=[np.r_[1.,y]@mat for mat in (A,M,U)]
        matrices[0,1:m+1]=s2*ell[:2*m:2]
        matrices[1,m+1:2*m+1]=s2*ell[1:2*m:2]
        matrices[2,2*m+1:]=ell[1:2*m:2]
        return matrices
    try:
        sphere.profiles=odd
        p=sphere.Problem('def',c,q,P,[L])
        p.build()
    finally:
        sphere.profiles=base
    initial=p.channels
    def gradient(v):
        p.channels=[(j,w,f+(v[-1]*2*j if q==-1 and abs(j)==.5 else 0.),H) for j,w,f,H in initial]
        E,Q,G,u=p.run(v[:3*m])
        g=G[0,0]
        if q==-1:
            g=np.r_[g,sum(2*r[0]*r[4] for r in u if abs(r[0])==.5)]
        return g
    n=3*m+int(q==-1)
    h=.0001
    vals=gradient(np.zeros(n))
    D=np.array([(gradient(t)-gradient(-t))/(2*h) for t in h*np.eye(n)])
    sym=np.max(abs(D-D.T))
    D=(D+D.T)/2
    phys=np.r_[np.arange(2*m),np.arange(3*m,n)]
    U=D[2*m:3*m,2*m:3*m]
    B=D[phys,2*m:3*m]
    S=D[np.ix_(phys,phys)]-B@np.linalg.solve(U,B.T)
    return dict(L=L,m=m,max_first=float(max(abs(vals))),symmetry_error=float(sym),
                electric=np.linalg.eigvalsh(U).tolist(),constrained=np.linalg.eigvalsh(S).tolist())

if __name__=='__main__':
    out={}
    for name in sys.argv[1:]:
        rec=json.loads(Path(name).read_text())
        out[Path(name).stem]=test(rec)
    print(json.dumps(out,indent=2))
