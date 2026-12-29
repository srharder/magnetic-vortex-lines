"""Finite-cutoff curvature in a few broad profile directions, after Gauss's law.
This tests the sign of the saddle only in the indicated subspace.
"""
from scan import np, json, Path, Problem
import sys

def curvature(rec,m=3,L=12.):
    a=rec['settings']
    p=Problem(a['kind'],a['c'],a['q'],a['P'],[L],a['f'])
    y=np.array(rec['result']['y'])
    ids=np.arange(len(y)).reshape(3,-1)[:,:m].ravel()
    def grad(v):
        return p.run(v)[2][0,0,ids]
    h=1.e-4
    H=np.array([(grad(y+u)-grad(y-u))/(2*h) for u in h*np.eye(len(y))[ids]])
    err=np.max(abs(H-H.T))
    H=(H+H.T)/2
    V=H[2*m:,2*m:]
    T=H[:2*m,2*m:]
    S=H[:2*m,:2*m]-T@np.linalg.solve(V,T.T)
    return dict(m=m,L=L,symmetry_error=err,electric=np.linalg.eigvalsh(V).tolist(),
                constrained=np.linalg.eigvalsh(S).tolist())

if __name__=='__main__':
    out={}
    for arg in sys.argv[1:]:
        f=Path(arg)
        out[f.stem]=curvature(json.loads(f.read_text()))
    print(json.dumps(out,indent=2,default=float))
