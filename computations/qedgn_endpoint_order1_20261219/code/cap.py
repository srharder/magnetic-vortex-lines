"""Subtract a zero continuum DD first derivative on a matched northern cap from the D1 gradient."""
from gn import *
from scipy.special import erfc

# Use the exact rotated DD pairs and their two Gaussian-integrated level prescriptions.
def local(L,c,nodes=640):
    L=np.asarray(L,dtype=float)
    t,w=grid(0,0,nodes)
    top=int(5.5*max(L))+2
    density=np.zeros((2,len(L),len(t)))
    for k in range(top):
        a=np.hypot(c,k)
        n=top-k
        u=sphere.jac(t,a,a+1,n)
        v=sphere.jac(t,a+1,a,n)
        z=(np.arange(n)+a+.5)[:,None]/L
        f=erfc(z)
        b=2*z*np.exp(-z*z)/np.sqrt(pi)
        weight=(2 if k else 1)*(-c/a)
        density[0]+=weight*(f.T@(u*v))
        density[1]+=weight*((f-b).T@(u*v))
    density[0]+=c*L[:,None]/np.sqrt(pi)
    return t,w,density

# The cap weight vanishes to at least second order at the unused DD pole.
def reference(P,L,c,power,nodes=640):
    t,w,density=local(L,c,nodes)
    _,M,_=sphere.profiles(t,c,-.5,P,'end')
    probe=M[1:]/np.sin(t)*np.cos(t/2)**(2*power)
    return (density*w)@probe.T
