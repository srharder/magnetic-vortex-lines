"""Refine the slow screened cloud and measure its Gauss-projected curvature."""
from branch_screen import *
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
def measure(q):
    z=np.load(data/('slow_branch_%d.npz'%q))
    x=z['x']
    def make(K):return Fine([(1.,1.)],lam=.01,quart=q,xmin=x[0],xmax=x[-1],h=.25,K=K,high=8,pad=9)
    def radius(Y):return .01*np.exp(brentq(CubicSpline(x,Y[0]-.25),0,14))
    g=make(12)
    Y=z['Y']
    T,h,_=g.newton(Y,J=Grid.jac(make(5),Y),tol=4e-7)
    mirror=np.array([T[0],-T[1],-T[2]])
    reflected=np.array([1-T[0],T[1],-T[2]])
    gm=Fine([(0.,1.)],lam=.01,quart=q,xmin=x[0],xmax=x[-1],h=.25,K=12,high=8,pad=9)
    rec=dict(x=x,Y=T,phase=g.phases_at(T),src=g.source(T),err=h[-1],K=12,quart=q,
             mirror_err=np.max(abs(g.residual(mirror))),reflected_err=np.max(abs(gm.residual(reflected))),
             rs=[radius(Y),radius(T)],peak=[max(abs(Y[1])),max(abs(T[1]))])
    print(q,h[-1],rec['rs'],rec['peak'],T[:,-1],rec['mirror_err'],rec['reflected_err'],flush=True)
    path=data/('slow_refined_%d.npz'%q)
    np.savez_compressed(path,**rec)
    g=make(7)
    J=Grid.jac(g,T,eps=1e-5)
    ee=2*g.n+np.arange(g.n-1)
    rows=[]
    for cut in (2,4,7):
        kk=np.arange(1,g.n-4*cut-1)
        kk=np.r_[kk,g.n+kk]
        A=J[np.ix_(kk,kk)]-J[np.ix_(kk,ee)]@solve(J[np.ix_(ee,ee)],J[np.ix_(ee,kk)])
        u=x[kk%g.n]
        A*=np.exp((u[None,:]-u[:,None])/2)
        rows.append([cut,*np.linalg.eigvalsh((A+A.T)/2)[:3]])
    print(q,rows,flush=True)
    np.savez_compressed(path,**rec,eig7=rows)
if __name__=='__main__':measure(int(sys.argv[1]))
