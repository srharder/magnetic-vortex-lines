"""Independent H² photon kernels, in the 2π normalization of eq:app-Stheta."""
import numpy as np
from scipy.special import ellipkm1, ellipe, loggamma
from scipy.integrate import solve_ivp

pi = np.pi

# Composite Gaussian quadrature on the given panel boundaries.
def panels(edges,n):
    x,w=np.polynomial.legendre.leggauss(n)
    h=np.diff(edges)[:,None]/2
    return (np.asarray(edges[:-1])[:,None]+(1+x)*h).ravel(),(h*w).ravel()

# Return 4π sinh(u/2) A_m and 4π cosh(u/2) B_m for twice mass 2m=0,...,2M.
def dirac(u,M):
    u=np.longdouble(u)
    X=np.cosh(u)
    z=np.exp(-2*float(u))
    K=ellipkm1(-np.expm1(-2*float(u)))
    a,b=np.zeros((2,2*M+1),np.longdouble)
    a[0]=1
    for shift in [0,.5]:
        # Start at ν=0 or -1/2 and use the minimal solution of the Q recurrence.
        base=np.log(1/np.tanh(u/2)) if shift==0 else 2*np.exp(-u/2)*K
        if (M+1)*u<3:
            q=[base, X*base-1 if shift==0 else 2*np.exp(u/2)*(K-ellipe(z))]
            for k in range(1,M):
                v=k-shift
                q.append(((2*v+1)*X*q[-1]-v*q[-2])/(v+1))
            q=np.array(q)
        else:
            n=M+int(21/u)+3
            q=np.empty(n+2,np.longdouble)
            q[n:n+2]=1,1
            r=np.exp(-u)
            for k in range(n,0,-1):
                v=k-shift
                q[k-1]=((2*v+1)*(X*r)*q[k]-(v+1)*r*r*q[k+1])/v
            q=q[:M+1]*(base/q[0])*np.exp(-u*np.arange(M+1))
        m=np.arange(1,M+1)-shift
        idx=(2*m).astype(int)
        a[idx]=m*(q[:-1]-q[1:])
        if (M+1)*u<3:
            # Recur directly for m(Q_{m-1}-Q_m) to avoid subtracting adjacent Q near u=0.
            dx=2*np.sinh(u/2)**2
            a[idx[0]]=1-dx*base if shift==0 else np.exp(u/2)*(ellipe(z)+np.expm1(-u)*K)
            a[idx[1:]]=a[idx[0]]-dx*np.cumsum((2*m[:-1]+1)*q[1:-1])
        b[idx]=m*(q[:-1]+q[1:])
    return a,b

# Difference of the integer and half-odd convolutions. Euler-complete both outer wings.
def convolution(f,L,J,D,odd):
    wt=np.ones(2*J+D,np.longdouble)
    # Average D consecutive truncation increments with binomial weights.
    import math
    wt[2*J:]=np.cumsum([math.comb(D,k)/2**D for k in range(D,0,-1)])[::-1]
    wt[1::2]*=-1
    wt[0]=.5
    wing=2*np.lib.stride_tricks.sliding_window_view(f,len(wt))[:2*L+1:2]@(wt*f[:len(wt)])
    wing[1:]+=f[0]*f[2:2*L+1:2]
    g=f[:2*L+1].copy()
    g[0]=0
    g[1::2]*=-1
    inner=np.convolve(g,f[:2*L+1])[::2][:L+1]
    inner-=g[::2]*f[0]
    return wing+(-inner if odd else inner)

# Off-diagonal tensor differences R=U-W and T=-U-W, plus the single-channel mixing.
def bubbles(u,L,J,D):
    a,b=dirac(u,L+J+D//2+2)
    du=convolution(a,L,J,D,False)/np.sinh(u/2)**2
    dw=convolution(b,L,J,D,True)
    dw[0]+=1
    dw/=np.cosh(u/2)**2
    return np.array([du,dw,a[:2*L+1:2],b[:2*L+1:2]],float)/(8*pi*pi)

# Radial Legendre function and its derivative, solving the ODE for the transform in eq:app-MF.
def spherical(p,u,tol):
    lam=p*p+.25
    h=1.e-7
    init=np.r_[1-lam*h*h/4,-h*lam/2]
    # Propagate the regular zonal solution rather than a connection formula at p=0.
    def rhs(x,y):
        F,G=y.reshape(2,-1)
        return np.r_[G,-lam*F-G/np.tanh(x)]
    sol=solve_ivp(rhs,(h,u[-1]),init,t_eval=u,method='DOP853',rtol=tol,atol=tol*.05)
    assert sol.success
    return sol.y.reshape(2,len(p),-1)

# Trivial-line coexact kernel from the flat |∂| acting on static powers of the radius.
def vacuum(p,ell):
    z=(ell+.5+1j*p)/2
    return pi/4*np.exp(2*(loggamma(z+.5)-loggamma(z)).real)

# Hodge projections, in the order bb, coexact, bξ/i, harmonic, odd harmonic, sigma, Ward residual.
def kernels(p,L,J=18,D=16,n=12,tol=2.e-12,umax=36,step=.4,project=True):
    edges=np.r_[0,1e-4,1e-3,1e-2,.05,.15,np.arange(.3,umax,step),umax]
    u,wt=panels(edges,n)
    du,dw,a,b=np.array([bubbles(x,L,J,D) for x in u]).transpose(1,0,2)
    a,b=a*8*pi*pi,b*8*pi*pi
    s=np.sinh(u)
    w=1/np.cosh(u/2)**2
    meas=2*pi*s*wt
    P,G=spherical(p,u,tol)
    lam=p[:,None]**2+.25
    ell=np.arange(L+1)
    C=vacuum(p[:,None],ell)
    B=(pi/8)**2*lam/C
    dR=du-dw
    dT=-du-dw
    # L and E kernels per unit-norm gradient or rotated gradient.
    X=-G/(lam*s)
    Y=P+G/(lam*np.tanh(u))
    dB=-(P*meas)@dR
    dE=(X*meas)@dR+(Y*meas)@dT
    dL=(Y*meas)@dR+(X*meas)@dT
    h=pi*ell/8-(meas*w)@dw
    odd=(wt*np.tanh(u/2)*w)@b/pi
    mix=-(G*wt)@a/pi
    mix[:,0]=1/pi
    sig=2*C[:,0]+(P*meas)@(dT[:,0]+w/(4*pi**2))
    # Use the better-conditioned projection when the Ward factor is large.
    residual=dL-dB*ell**2/lam
    if project:
        dB=np.where(ell**2>lam,dL*lam/np.maximum(ell**2,1),dB)
    return B+dB,C+dE,mix,h,odd,sig,residual
