"""Release the negative scalar mode on the slow screening branch."""
from modes import *
from pathlib import Path
import sys
data=Path(__file__).resolve().parents[1]/'data'
def seed(K=7):
    z=np.load(data/'profiles'/'hi_screen_0.01_0.0_0.5_0.0_0.npz')
    x=z['x']
    g=Fine(z['ph'],lam=.01,xmin=x[0],xmax=x[-1],h=.25,K=K,high=8,pad=9)
    J=Grid.jac(g,z['Y'],ids=[1,2],eps=1e-5)
    ee=g.n+np.arange(g.n-1)
    kk=np.arange(1,g.n-17)
    B=-solve(J[np.ix_(ee,ee)],J[np.ix_(ee,kk)])
    A=J[np.ix_(kk,kk)]+J[np.ix_(kk,ee)]@B
    u=x[kk]
    A*=np.exp((u[None,:]-u[:,None])/2)
    v,w=np.linalg.eigh((A+A.T)*.5)
    Y=z['Y'].copy()
    S=w[:,0]*np.exp(u/2)
    S/=max(abs(S))
    Y[1,kk]=S
    Y[2,:-1]=B@S
    print('eigenvalue',v[0],np.round(np.c_[x,Y[1],Y[2]][::10],4),flush=True)
    np.savez_compressed(data/'slow_seed.npz',x=x,Y=Y,eigenvalue=v[0])
def release(q,K=5):
    z=np.load(data/'slow_seed.npz')
    x=z['x']
    g=Fine([(1.,1.)],lam=.01,quart=q,xmin=x[0],xmax=x[-1],h=.25,K=K,high=8,pad=9)
    for amp in [.25,.12,.4]:
        T=z['Y'].copy()
        T[1:]*=amp
        T,h,_=g.newton(T,J=Grid.jac(g,T),tol=4e-7,maxit=28)
        print('branch',q,amp,len(h),h[-1],T[1].min(),T[1].max(),T[:,-1],flush=True)
        if h[-1]<1e-5 and np.max(abs(T[1]))>.005:
            np.savez_compressed(data/('slow_branch_%d.npz'%q),x=x,Y=T,phase=g.phases_at(T),src=g.source(T),err=h[-1],K=K,quart=q)
            break
if __name__=='__main__':
    if sys.argv[1]=='seed':seed()
    else:release(int(sys.argv[1]))
