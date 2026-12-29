"""Fixed-cutoff check of Gauss's equation against localized potential variations.
The electric potential vanishes on the punctures. Its perturbation peaks one cap
scale away. Only assign a quadratic energy response if the curvature is negative.
"""
from scan import np, json, Path
import sphere, sys

def caps(rec,L=16.):
    a=rec['settings']
    kind,c,q,P,f=a['kind'],a['c'],a['q'],a['P'],a['f']
    x=np.r_[1.,rec['result']['y']]
    widths=np.array([.2,.4,.8])
    base=sphere.profiles
    def probe(theta,c,q,P,kind):
        mats=base(theta,c,q,P,kind)
        H=np.zeros((3,len(widths)+1,len(theta)))
        H[:,0]=[x@mat for mat in mats]
        t=np.sin(theta/2)**2 if kind=='end' else .25*np.sin(theta)**2
        z=t[None,:]/(widths[:,None]/2)**2
        H[2,1:]=4*z/(1+z)**2
        return H
    try:
        sphere.profiles=probe
        p=sphere.Problem(kind,c,q,P,[L],f=f)
        p.build()
    finally:
        sphere.profiles=base
    def grad(y):
        g=p.run(y)[2][:,0]
        return 2*g[0]-g[1]
    g=grad(np.zeros(len(widths)))
    h=1.e-4
    H=np.array([(grad(y)-grad(-y))/(2*h) for y in h*np.eye(len(widths))])
    vals=np.linalg.eigvalsh(H)
    return dict(L=L,widths_rad=widths.tolist(),slopes=g.tolist(),curvatures=vals.tolist(),
          quadratic_gain=-.5*g@np.linalg.solve(H,g) if max(vals)<0 else None)

if __name__=='__main__':
    out={}
    for arg in sys.argv[1:]:
        path=Path(arg)
        out[path.stem]=caps(json.loads(path.read_text()))
    print(json.dumps(out,indent=2,default=float))
