"""Log-radius Dirac resolvent, conformal subtraction and static GN equations.
All lengths are in units of 1/y^2. The last field U=r A0 is real.
"""
import numpy as np
from scipy.special import digamma, polygamma
from scipy.interpolate import CubicSpline
from scipy.linalg import solve
from functools import lru_cache
from numpy import pi

def step(b,t,h):
    """Coefficients of the transfer through h at the midpoint; no growing exponent."""
    q=np.sqrt(t*t+abs(b)**2)
    u=h*np.where(abs(q*h)<1e-7,1.,np.tanh(h*q)/np.where(q==0,1,h*q))
    return (1-t*u)/(1+t*u), b*u/(1+t*u), np.conj(b)*u/(1+t*u)

def advance(z,a,b,c):
    return (b+a*z)/(1+c*z)

def D(q):
    return (digamma(1+q)-.5/q)/pi

def uniform(a,S,sign=1,J=120):
    """Standard (+) or alternate (-) singular channel. Return dV/da,dV/dS."""
    d=.5-np.asarray(a)
    v=np.hypot(d,S)
    g=np.where(v==0,0,D(sign*np.where(v==0,.1,v)))
    F=-d*(g+(.5+np.euler_gamma)/pi)
    G=S*(g+(1+np.euler_gamma)/pi)
    for j in range(1,J+1):
        p,m=j+d,j-d
        dp,dm=D(np.hypot(p,S)),D(np.hypot(m,S))
        F+=m*dm-p*dp+2*d*(D(j)+j*(polygamma(1,j)-.5/j**2)/pi)
        G+=S*(dp+dm-2*D(j))
    # Pair expansion to order j^-2
    F+=polygamma(1,J+1)*d*(d*d/3+S*S)/pi
    G+=polygamma(1,J+1)*S*(S*S-d*d)/pi
    return F,G

@lru_cache(None)
def calibration(h,K,low,high):
    """Finite part from matching every constant standard mode to H^2."""
    q=np.linspace(0,K+2,80*(K+2)+1)[:,None]
    w=np.exp(h*np.arange(-low,high+1))
    # Semi-infinite constant mass, growing mode on the left.
    z=np.ones_like(q)
    for f in w:
        z=advance(z,*step(q,f*np.exp(-h/2),h))
        if f==w[0]: zs=[z]
        else: zs.append(z.copy())
    p=0*q
    val=0*q
    for f,z in zip(w[::-1],zs[::-1]):
        p=advance(p,*step(-q,f*np.exp(h/2),h))
        val-=h/pi*f*(z-p)/(1-z*p)
    # Smooth difference after removal of the common cusp.
    adj=((q*digamma(1+q)-.5)/pi-val).ravel()
    adj[0]=0.
    return CubicSpline(q.ravel(),adj)

class Grid:
    def __init__(self,phases,alpha=.5,lam=1.,quart=0.,M=0.,xmin=-8.,xmax=20.,
                 h=.25,K=5,pad=8.,low=23.,high=5.,sub=1):
        self.x=np.arange(xmin,xmax+h/2,h)
        self.r=np.exp(self.x)
        self.n=len(self.x)
        self.h=h
        self.K=K
        self.lam,self.quart,self.M,self.alpha=lam,quart,M,alpha
        self.phases=phases
        self.pad=round(pad/h)
        self.sub=sub
        t=h/sub
        lo,hi=round(low/t),round(high/t)
        self.adj=calibration(t,K,lo,hi)
        self.w=np.exp(t*np.arange(-lo,hi+1))
        self.j=np.r_[np.zeros(len(phases)),np.arange(1,K+1),-np.arange(1,K+1)][:,None]
        self.weights=np.r_[[wt for th,wt in phases],np.ones(2*K)][:,None]
        self.z0=np.r_[np.exp(1j*pi*(np.array([th for th,wt in phases])-1)),
                      np.ones(K),-np.ones(K)][:,None]
        self.z0.real[abs(self.z0.real)<1e-14]=0
        self.z0.imag[abs(self.z0.imag)<1e-14]=0
        k=np.arange(1,K+1,dtype=float)
        self.fc=(2*np.sum(D(k)+k*(polygamma(1,k)-.5/k**2)/pi)-(.5+np.euler_gamma)/pi)
        self.gc=-2*np.sum(D(k))+(1+np.euler_gamma)/pi
        self.tail=polygamma(1,K+1)/pi

    def source(self,Y):
        """Inputs (a,Sigma,U) rows, outputs F,G,r^2 times variation w.r.t. U."""
        t=self.h/self.sub
        n=self.pad
        X=np.pad(Y,((0,0),(n,n)),mode='edge')
        X[1,:n]=0.
        X[2,:n]=Y[2,0]*np.exp(self.h*np.arange(-n,0))
        if self.sub>1:
            xx=np.arange(X.shape[1])
            X=CubicSpline(xx,X,axis=1)(np.arange((len(xx)-1)*self.sub+1)/self.sub)
        n*=self.sub
        a,s,e=X
        mid=(X[:,1:]+X[:,:-1])*.5
        mid[2]*=np.tanh(t/2)/(t/2)
        b=self.j+.5-mid[0]+1j*mid[1]
        w=self.w
        z=np.broadcast_to(self.z0,(len(self.j),len(w))).copy()
        zs=[]
        for i in range(len(a)-1):
            z[:,1:]=z[:,:-1]
            z[:,0]=self.z0[:,0] if i<n else z[:,0]
            z=advance(z,*step(b[:,i,None],w*np.exp(-t/2)+1j*mid[2,i],t))
            if n<=i+1<len(a)-n and (i+1-n)%self.sub==0:
                zs.append(z.copy())
        p=np.zeros_like(z)
        out=[]
        for i in range(len(a)-2,-1,-1):
            p[:,:-1]=p[:,1:]
            p[:,-1]=0
            p=advance(p,*step(-b[:,i,None].conj(),w*np.exp(t/2)+1j*mid[2,i],t))
            if not(n<=i<len(a)-n and (i-n)%self.sub==0): continue
            z=zs.pop()
            fac=(w*t/pi*self.weights)/(1-z*p)
            F=((z-p)*fac).real.sum()
            G=-((z+p)*fac).imag.sum()
            Q=2*fac.imag.sum()-(2*self.K+1)*e[i]/pi
            d=.5-a[i]
            k=self.j+d
            v=np.hypot(k,s[i])
            corr=self.weights*self.adj(v)/np.maximum(v,1e-12)
            F+=self.fc*d-(k*corr).sum()+self.tail*d*(d*d/3+s[i]**2)
            G+=s[i]*(self.gc+corr.sum()+self.tail*(s[i]**2-d*d))
            out.append([F,G,Q])
        return np.array(out[::-1]).T

    def phases_at(self,Y):
        """Integrate the real-energy zero mode. Each input phase is in units of pi."""
        out=[]
        for (theta,_),z in zip(self.phases,self.z0[:,0]):
            v=[z]
            for a,s,u in ((Y[:,1:]+Y[:,:-1])/2).T:
                z=advance(z,*step(.5-a+1j*s,1j*u,self.h))
                z=z/abs(z)
                v.append(z)
            out.append(np.unwrap(np.angle(v))+pi)
        return np.array(out)

    def residual(self,Y,src=None):
        a,s,u=Y
        r,h=self.r,self.h
        F,G,Q=self.source(Y) if src is None else src
        # Exponential differences preserve a constant flat mass or voltage.
        lap=lambda f:(np.exp(-h)*f[2:]+np.exp(h)*f[:-2]-2*f[1:-1])/h**2
        R=np.empty_like(Y)
        R[0,1:-1]=F[1:-1]-2*pi/(self.lam*r[1:-1])*(lap(a)-a[1:-1]*2*(np.cosh(h)-1)/h**2)
        R[1,1:-1]=G[1:-1]+2*pi*((-lap(s)+2*self.quart*s[1:-1]**3)/r[1:-1]+self.M*r[1:-1]*s[1:-1])
        R[2,1:-1]=Q[1:-1]+2*pi*lap(u)/(self.lam*r[1:-1])
        R[:,0]=[a[0]-self.alpha,s[0],(u[1]*np.exp(-h)-u[0])*2*pi/(h*self.lam*r[0])+h*Q[0]/2]
        R[:,-1]=Y[:,-1]-Y[:,-2]
        return R

    def jac(self,Y,ids=(0,1,2),eps=1e-6):
        idx=np.array(ids)
        base=self.residual(Y)[idx].ravel()
        J=np.empty((len(base),len(base)))
        for i in range(len(base)):
            T=Y.copy()
            T[ids[i//self.n],i%self.n]+=eps
            J[:,i]=(self.residual(T)[idx].ravel()-base)/eps
        return J

    def newton(self,Y,ids=(0,1,2),J=None,tol=1e-7,maxit=30,verbose=False):
        """Newton with rank-one Broyden updates. Return last iterate and history."""
        idx=np.array(ids)
        Y=Y.copy()
        R=self.residual(Y)[idx].ravel()
        hist=[float(np.max(abs(R)))]
        if J is None: J=self.jac(Y,ids)
        for i in range(maxit):
            if hist[-1]<tol: break
            dy=solve(J,-R)
            t=min(1.,.4/max(abs(dy)))
            for _ in range(9):
                T=Y.copy()
                T[idx]+=t*dy.reshape(len(ids),-1)
                v=self.residual(T)[idx].ravel()
                if np.linalg.norm(v)<np.linalg.norm(R): break
                t/=2
            else: break
            J=J+np.outer(v-R-t*(J@dy),dy)/(t*(dy@dy))
            Y,R=T,v
            hist.append(float(np.max(abs(R))))
            if verbose: print(i,t,hist[-1],Y[:,-1],flush=True)
        return Y,hist,J
