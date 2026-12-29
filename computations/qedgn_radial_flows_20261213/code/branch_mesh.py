"""Repeat the light-scalar screened solution at finer field spacing and reversed sign."""
from branch_check import *
q=int(sys.argv[1])
z=np.load(data/('slow_refined_%d.npz'%q))
g=Fine([(1.,1.)],lam=.01,quart=q,xmin=-8,xmax=24.6,h=.2,K=9,high=8,pad=9,sub=2)
pre=Fine([(1.,1.)],lam=.01,quart=q,xmin=-8,xmax=24.6,h=.2,K=4,high=8,pad=9)
Y=CubicSpline(z['x'],z['Y'],axis=1)(g.x)
Y[1:]*=-1
T,h,_=g.newton(Y,J=Grid.jac(pre,Y),tol=5e-7)
rs=.01*np.exp(brentq(CubicSpline(g.x,T[0]-.25),0,14))
print(q,h[-1],rs,np.max(abs(T[1])),T[:,-1],flush=True)
np.savez_compressed(data/('slow_mesh_%d.npz'%q),x=g.x,Y=T,phase=g.phases_at(T),src=g.source(T),err=h[-1],K=9,quart=q,rs=rs)
