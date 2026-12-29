"""One-puncture HYQED sphere in a fixed massive-standard defect sector.

Leading order per N, with 2N original Dirac fermions.  The doubled-looking
four-component Hamiltonian represents one original flavor pair, not another
copy of it.  A chiral reduction removes duplicate nonzero eigenvalues.  The
unpaired exact zero eigenvalue is counted separately in the heat regulator.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_jacobi, gammaln, roots_jacobi, roots_legendre, erfc
from numpy.polynomial.legendre import legval, legder

D_STAR = 0.31358557769656330328
MX = np.array([[0., 1.], [1., 0.]])
MZ = np.diag([1., -1.])


def heat_energy(e, cutoff):
    """Proper-time regulated |e|, including its local power divergence."""
    e = np.asarray(e)
    return e * erfc(e / cutoff) - cutoff / np.sqrt(np.pi) * np.exp(-(e / cutoff)**2)


def polynomials(x, degree):
    p = np.array([legval(x, np.eye(degree)[k]) for k in range(degree)])
    dp = np.array([legval(x, legder(np.eye(degree)[k])) for k in range(degree)])
    return p, dp


def profiles(x, coefficients, degree, d=D_STAR):
    """s, b=(1/2-A)/sin(theta), and theta derivatives and parameter tangents.

    s = d/2 cot(theta/2) + d/2 sin(theta) sum c_k P_k(cos theta)
    A = (1+cos theta)/4 + sin(theta)^2 sum a_k P_k(cos theta).
    """
    x = np.asarray(x)
    t = np.sqrt(1-x*x)
    p, dp = polynomials(x, degree)
    ds = d/2*t*p
    dsp = d/2*(x*p-(1-x*x)*dp)
    db = -t*p
    dbp = -x*p+(1-x*x)*dp
    c, a = np.split(np.asarray(coefficients), 2)
    s = d/2*np.sqrt((1+x)/(1-x)) + c@ds
    sp = -d/(2*(1-x)) + c@dsp
    b = .25*np.sqrt((1-x)/(1+x)) + a@db
    bp = .25/(1+x) + a@dbp
    z = np.zeros_like(ds)
    return s, b, sp, bp, np.concatenate((ds,z)), np.concatenate((z,db)), np.concatenate((dsp,z)), np.concatenate((z,dbp))


def potential(x, n, chirality, s, b, sp, bp):
    t = np.sqrt(1-x*x)
    v0 = n*n/(1-x*x)+b*b+s*s+chirality*bp
    vz = 2*chirality*n*b/t-n*x/(1-x*x)
    vx = -2*chirality*b*s-sp
    return v0, vz, vx


def jacobi_basis(x, size, p, q, pmin):
    alpha, beta = p-.5, q-.5
    j = np.arange(size)
    logh = ((alpha+beta+1)*np.log(2)-np.log(2*j+alpha+beta+1)
            +gammaln(j+alpha+1)+gammaln(j+beta+1)
            -gammaln(j+1)-gammaln(j+alpha+beta+1))
    poly = np.stack([eval_jacobi(k,alpha,beta,x) for k in j], axis=1)
    return poly*np.exp(-.5*logh)[None,:]*(1-x[:,None])**((p-pmin)/2)


@dataclass
class AngularChannel:
    n: int
    size: int
    order: int
    d: float = D_STAR

    def __post_init__(self):
        # kappa=+ has no zero eigenvalue at n=0; kappa=- is simpler otherwise.
        self.kappa = 1 if self.n == 0 else -1
        m = np.hypot(self.n,self.d)
        self.p = np.array([m,m+1])
        self.q = 1.5 if self.n == 0 else self.n+.5
        self.x,self.w = roots_jacobi(self.order,m-.5,self.q-.5)
        val,vec = eigh(self.n*MZ-self.d*MX)
        self.rotation = vec[:,::-1]
        self.zrot = self.rotation.T@MZ@self.rotation
        self.xrot = self.rotation.T@MX@self.rotation
        self.basis = [jacobi_basis(self.x,self.size,p,self.q,m) for p in self.p]
        self.reference = [p*(p-1)/(2*(1-self.x))+self.q*(self.q-1)/(2*(1+self.x)) for p in self.p]
        self.levels = [ (np.arange(self.size)+(p+self.q)/2)**2 for p in self.p ]

    def matrix(self, coefficients, degree, derivatives=False):
        x=self.x
        s,b,sp,bp,ds,db,dsp,dbp=profiles(x,coefficients,degree,self.d)
        v0,vz,vx=potential(x,self.n,self.kappa,s,b,sp,bp)
        size=self.size
        h=np.empty((2*size,2*size))
        for i in range(2):
            for j in range(i,2):
                v=vz*self.zrot[i,j]+vx*self.xrot[i,j]
                if i==j:
                    v=v+v0-self.reference[i]
                block=self.basis[i].T@((self.w*v)[:,None]*self.basis[j])
                if i==j:
                    block=block+np.diag(self.levels[i])
                h[i*size:(i+1)*size,j*size:(j+1)*size]=block
                h[j*size:(j+1)*size,i*size:(i+1)*size]=block.T
        if not derivatives:
            return h
        dv0=2*b*db+2*s*ds+self.kappa*dbp
        dvz=2*self.kappa*self.n*db/np.sqrt(1-x*x)
        dvx=-2*self.kappa*(s*db+b*ds)-dsp
        return h,(dv0,dvz,dvx)

    def energy_gradient(self, coefficients, degree, cutoff):
        h,(dv0,dvz,dvx)=self.matrix(coefficients,degree,True)
        values,vectors=eigh(h,check_finite=False)
        if values[0]<=0:
            raise ArithmeticError(f'nonpositive nonzero-sector eigenvalue n={self.n}: {values[0]}')
        e=np.sqrt(values)
        energy=-np.sum(heat_energy(e,cutoff))
        weights=-erfc(e/cutoff)/(2*e)
        wave=[self.basis[i]@vectors[i*self.size:(i+1)*self.size] for i in range(2)]
        rho0=sum((u*u)@weights for u in wave)
        rhoz=np.zeros_like(rho0);rhox=np.zeros_like(rho0)
        for i in range(2):
            for j in range(2):
                rho=(wave[i]*wave[j])@weights
                rhoz+=self.zrot[i,j]*rho
                rhox+=self.xrot[i,j]*rho
        gradient=(dv0*(self.w*rho0)+dvz*(self.w*rhoz)+dvx*(self.w*rhox)).sum(axis=1)
        return energy,gradient,float(e[0])


class EndpointFunctional:
    def __init__(self, cutoff=4., degree=3, size=None, nmax=None, order=None,d=D_STAR,adaptive=True):
        self.cutoff=float(cutoff); self.degree=degree; self.d=d
        self.size=size or int(np.ceil(5*cutoff))+12
        self.nmax=nmax if nmax is not None else int(np.ceil(5*cutoff))+6
        self.order=order or max(128,2*self.size+40)
        self.adaptive=adaptive
        self.channels=[AngularChannel(n,max(12,self.size-n) if adaptive else self.size,
                                      max(96,2*max(12,self.size-n)+40) if adaptive and order is None else self.order,d)
                       for n in range(self.nmax+1)]
        self.ct_x,self.ct_w=roots_legendre(max(64,2*degree+8))
        self.reference=self.reference_energy()
        self.calls=0

    def reference_energy(self):
        line=0.;vacuum=0.
        for n in range(self.nmax+1):
            k=np.arange(self.channels[n].size)
            g=1 if n==0 else 2
            line+=g*(-2*np.sum(heat_energy(k+np.hypot(n,self.d)+.5,self.cutoff)))
            if n==0:
                vacuum+=-2*np.sum(heat_energy(k+1,self.cutoff))
            else:
                vacuum+=g*(-np.sum(heat_energy(k+n,self.cutoff)+heat_energy(k+n+1,self.cutoff)))
        return .5*(line+vacuum)

    def counterterm(self, coefficients):
        x=self.ct_x
        s,b,sp,bp,ds,db,dsp,dbp=profiles(x,coefficients,self.degree,self.d)
        s0=self.d/2*np.sqrt((1+x)/(1-x))
        delta=s-s0
        integral=-self.d*self.d/2+self.ct_w@(2*s0*delta+delta*delta)
        gradient=(2*s*ds)@self.ct_w
        factor=self.cutoff/np.sqrt(np.pi)
        return factor*integral,factor*gradient

    def evaluate(self, coefficients, details=False):
        energy=0.;gradient=np.zeros(2*self.degree); lowest=[]
        for channel in self.channels:
            g=1 if channel.n==0 else 2
            e,de,gap=channel.energy_gradient(coefficients,self.degree,self.cutoff)
            energy+=g*e;gradient+=g*de;lowest.append(gap)
        # One exact zero eigenvalue in the FULL four-component n=0 operator.
        # Nonzero chiral partners have already been counted exactly once.
        zero_correction=-.5*float(heat_energy(0.,self.cutoff))
        ct,dct=self.counterterm(coefficients)
        result=energy+zero_correction-self.reference+ct
        self.calls+=1
        if details:
            return dict(energy=float(result),gradient=(gradient+dct).tolist(),loop=float(energy),
                        zero_correction=zero_correction,reference=float(self.reference),
                        counterterm=float(ct),lowest_nonzero_by_n=lowest,
                        cutoff=self.cutoff,degree=self.degree,size=self.size,
                        nmax=self.nmax,order=self.order,adaptive=self.adaptive,
                        coefficients=np.asarray(coefficients).tolist())
        return result,gradient+dct
