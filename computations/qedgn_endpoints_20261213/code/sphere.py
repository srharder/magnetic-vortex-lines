"""Pierced unit sphere, real Dirac operator in the endpoint basis.
The Jacobi basis diagonalizes a two-wall comparison operator exactly.
Run scan.py to solve and extrapolate. All quantities are per two-component flavor.
"""
import numpy as np
from scipy.special import roots_jacobi, gammaln, erfc
from scipy.linalg import eigh
from numpy.polynomial.legendre import legvander

pi = np.pi

def jac(theta,a,b,n):
    # orthonormal sin(theta/2)^a cos(theta/2)^b P_i^(a-1/2,b-1/2)
    t=np.arange(n)
    p,q=a-.5,b-.5
    s=p+q
    ln=gammaln(t+p+1)+gammaln(t+q+1)-gammaln(t+1)-gammaln(t+s+1)-np.log(2*t+s+1)
    x=np.cos(theta)
    y=np.empty((n,len(x)))
    y[0]=np.exp(a*np.log(np.sin(theta/2))+b*np.log(np.cos(theta/2)))
    if n>1: y[1]=y[0]*((2+s)*x+p-q)/2
    for k in range(2,n):
        f=2*k+s
        y[k]=((f-1)*(f*(f-2)*x+p*p-q*q)*y[k-1]-2*(k+p-1)*(k+q-1)*f*y[k-2])/(2*k*(k+s)*(f-2))
    return y*np.exp(-ln[:,None]/2)

def profiles(theta,c,q,P,kind):
    # rows: constant part, then variations in A, M=sin(theta)*Sigma, mu
    x=np.cos(theta)
    s=np.sin(theta)
    t=np.sin(theta/2)**2
    z=np.cos(theta/2)
    l=legvander(x,2*P+1).T
    if kind=='end':
        B=s*s*l[:P]
        M=s*np.sin(theta/2)*l[:P] if c else l[:0]
        U=l[1:P+1]-1
        base=c*z
    elif kind=='def':
        B=x*s*s*l[:2*P:2]
        # even M and mu under interchange of the two poles
        M=s*s*l[:2*P:2]
        U=l[2:2*P+2:2]-1
        base=c+0*x
    elif kind=='balanced':
        B=s*s*l[:P]
        M=U=l[:0]
        base=0*x
    elif kind=='line':
        B=U=l[:0]
        M=s[None,:]**4
        base=c+0*x
    elif kind=='bulk':
        B=U=l[:0]
        M=s[None,:]
        base=0*x
    n=1+len(B)+len(M)+len(U)
    A,D,V=np.zeros((3,n,len(x)))
    A[0]=(.5 if kind!='bulk' else 0)+q*t
    D[0]=base
    i=1+len(B)
    A[1:i]=B
    D[i:i+len(M)]=M
    V[i+len(M):]=U
    return A,D,V

def wall(k,c,alternate,phase):
    if k==0 and c==0:
        return 0.,phase
    a=np.hypot(k,c)
    b=np.arctan2(c if c else -0.,k)
    if alternate and k==0:
        return -a,b+pi
    return a,b

def matrices(args):
    j,c,q,P,kind,n,alt,phase=args
    k=j-(0 if kind=='bulk' else .5)
    a,l=wall(k,c,alt,phase)
    b,r=wall(k-q,c if kind in ('def','line') else 0.,alt,phase)
    # linear spin rotation removes both pole singularities, including alternate walls
    al=min(0.,2*a)
    be=min(0.,2*b)
    y,w=roots_jacobi(2*n+40,be,al)
    theta=(1+y)*pi/2
    w=w*(pi/2)/(1+y)**al/(1-y)**be
    u=jac(theta,a,b+1,n)
    v=jac(theta,a+1,b,n)
    beta=l+(r-l)*theta/pi
    A,M,V=profiles(theta,c,q,P,kind)
    K=-A
    K[0]+=j
    X=K*np.cos(beta)+M*np.sin(beta)
    X[0]-=a*np.cos(theta/2)**2+b*np.sin(theta/2)**2
    X/=np.sin(theta)
    Z=(M*np.cos(beta)-K*np.sin(beta))/np.sin(theta)
    V[0]+=(r-l)/(2*pi)
    H=np.empty((len(A),2*n,2*n))
    H[:,:n,:n]=((Z-V)[:,None,:]*w*u)@u.T
    H[:,n:,n:]=((-Z-V)[:,None,:]*w*v)@v.T
    H[:,:n,n:]=(X[:,None,:]*w*u)@v.T
    H[:,n:,:n]=H[:,:n,n:].transpose(0,2,1)
    i=np.arange(n)
    H[0,i,n+i]+=np.sqrt((i+a+.5)*(i+b+.5))
    H[0,n+i,i]+=np.sqrt((i+a+.5)*(i+b+.5))
    return H

def channel(item):
    args,weight,occ=item
    return (args[0],weight,occ,matrices(args))

def evaluate(item):
    (j,wt,occ,H),x,L,grad=item
    h=(x@H.reshape(len(H),-1)).reshape(H.shape[1:])
    n=len(h)//2
    if grad:
        E,Y=eigh(h,driver='evd',check_finite=False)
    else:
        E=eigh(h,eigvals_only=True,check_finite=False)
    z=np.abs(E[:,None])/L
    g=erfc(z)
    b=np.exp(-z*z)/np.sqrt(pi)
    # signed continuation of the central branches through Fermi crossings
    sign=np.sign(np.arange(2*n)-n+.5)
    occs=np.zeros(2*n)
    occs[n]=occ
    change=occs+.5*(np.sign(E)-sign)
    val=-.5*(np.abs(E)@g)
    val2=val+.5*L*b.sum(axis=0)
    Q=-.5*np.sign(E)@g+change.sum()
    energy=np.array([val2,val])+E@change
    G=None
    if grad:
        G=[]
        for row in np.vstack((g.T,(g-2*z*b).T)):
            D=(Y*(-.5*np.sign(E)*row+change))@Y.T
            G.append(H[1:].reshape(len(H)-1,-1)@D.ravel())
        G=np.array(G).reshape(2,len(L),-1)*wt
    return wt*energy,wt*Q,G,[j,wt,*E[n-2:n+2].tolist(),occ]

def free(L,alpha,c,f):
    # fully paired vacuum or through-going line, both cutoff prescriptions
    k=np.arange(-int(7*max(L)),int(7*max(L))+1)+(.5-alpha)
    a=np.hypot(k,c)
    weights=np.ones(len(a))
    if f and alpha==.5:
        weights[k==0]=1-f
        a=np.r_[a,-abs(c)]
        weights=np.r_[weights,f]
    E=(a[:,None]+.5+np.arange(int(7*max(L)))).ravel()
    z=E[:,None]/L
    w=np.repeat(weights,int(7*max(L)))
    v=-(w*E)@erfc(z)
    return np.array([v+L/np.sqrt(pi)*(w@np.exp(-z*z)),v])

class Problem:
    def __init__(self,kind,c,q,P,L,f=0.,scale=5.3,extra=12,pool=None):
        if not (0. <= f < .5) or not (-.5 < c <= 0.):
            raise ValueError('Use the representative branch c<=0, 0<=f<1/2.')
        if (kind in ('end','balanced') and q != -.5 or
            kind=='bulk' and (q not in (0,-1,-2) or c) or
            kind=='line' and (q or f) or
            kind=='def' and (q not in (-1,-2) or not c or f) or
            kind=='balanced' and (c or f) or
            kind not in ('end','balanced','bulk','line','def')):
            raise ValueError('No filling implemented for this sector.')
        self.L=L=np.atleast_1d(L).astype(float)
        self.kind,self.c,self.q,self.P,self.f=kind,c,q,P,f
        self.pool=pool
        self.ref=free(L,.5,c,f)
        if kind in ('end','balanced'):
            self.ref=(self.ref+free(L,0.,0.,0.))/2
        if kind=='bulk': self.ref=free(L,0.,0.,0.)
        t,w=roots_jacobi(200,0.,0.)
        theta=pi*(1+t)/2
        A,M,U=profiles(theta,c,q,P,kind)
        s=np.sin(theta)
        self.n=len(A)-1
        # paired north/south subtraction for the endpoint with base c*cos(theta/2)
        self.charge_ct=np.sqrt(pi)/2*(U@(w*s))
        self.ct=(M*(w/s))@M.T-(U*(s*w))@U.T
        self.ct[0,0]=0.
        self.ct*=pi/(4*np.sqrt(pi))
        self.items=[]
        jmax=int(np.ceil(scale*max(L)))+3
        for j in np.arange(-jmax+.5,jmax+1):
            n=max(8,int(np.ceil(scale*max(L)-abs(j)))+extra)
            occ=0.
            phases=[(-pi/2,False,1.)]
            if kind=='balanced' and j==.5: phases=[(0.,False,.5),(-pi,False,.5)]
            if kind=='end' and j==.5:
                occ=(.25-.5*f)/(1-f)
                if f: phases=[(-pi/2,False,1-f),(pi/2,True,f)]
            if kind=='def' and .5+q<=j<=.5:
                occ=.25 if q==-1 else float(j==-.5)
            if kind=='bulk' and q<j<0: occ=.5
            for phase,alt,wt in phases:
                if kind=="balanced" and phase==-pi: occ=.5
                self.items.append(((j,c,q,P,kind,n,alt,phase),wt,0. if alt else occ))
        self.channels=None

    def build(self):
        self.channels=list((self.pool.map if self.pool else map)(channel,self.items))

    def run(self,y,grad=True):
        if self.channels is None: self.build()
        x=np.r_[1.,y]
        a=[(ch,x,self.L,grad) for ch in self.channels]
        res=list(map(evaluate,a)) if not self.pool else list(self.pool.map(evaluate,a))
        E=np.sum([r[0] for r in res],axis=0)-self.ref
        Q=np.sum([r[1] for r in res],axis=0)
        Q+=self.L*(x@self.charge_ct)
        E[0]+=(x@self.ct@x)*self.L
        G=None
        if grad:
            G=np.sum([r[2] for r in res],axis=0)
            G[0]+=2*self.L[:,None]*(self.ct@x)[None,1:]
        return E,Q,G,[r[3] for r in res if abs(r[3][0])<3]
