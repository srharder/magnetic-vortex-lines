"""Re-evaluate the scalar Schur curvature at lambda/y^2=0.01 using extrapolated tangents."""
from modes import *
from pathlib import Path
import sys
data=Path(__file__).resolve().parents[1]/'data'
def run(K,lam=.01):
    z=np.load(data/'profiles'/('hi_screen_%s_0.0_0.5_0.0_0.npz'%lam))
    x=z['x']
    g=Fine(z['ph'],lam=lam,xmin=x[0],xmax=x[-1],h=.25,K=K,high=8,pad=9)
    eps=1.e-5
    # CT makes the off-sector derivatives odd in either perturbation.
    # The signed one-sided difference equals the central derivative here.
    J=Grid.jac(g,z['Y'],ids=[1,2],eps=eps)
    ee=g.n+np.arange(g.n-1)
    rows=[]
    for margin in (2,4,7):
        kk=np.arange(1,g.n-4*margin-1)
        A=J[np.ix_(kk,kk)]-J[np.ix_(kk,ee)]@solve(J[np.ix_(ee,ee)],J[np.ix_(ee,kk)])
        u=x[kk]
        A*=np.exp((u[None,:]-u[:,None])/2)
        v,w=np.linalg.eigh((A+A.T)*.5)
        rows.append([margin,*v[:3],float(u[np.argmax(abs(w[:,0]))])])
    print(K,rows,flush=True)
    json.dump(rows,open(data/('slow_screen_%d.json'%K if lam==.01 else 'screen_%d_%s.json'%(K,lam)),'w'),indent=2)
if __name__=='__main__':run(int(sys.argv[1]),float(sys.argv[2]) if len(sys.argv)>2 else .01)
