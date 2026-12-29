"""Radial scalar determinant and saddles for Fig. 8, in units lambda=1.

The grid, matter boundary conditions and local Maxwell and quartic terms
follow ../uv_vortex_line_20261022/code/uv_lattice.py (and its base
../pi_flux_lines_20260923/code/radial_lattice_general.py). This is an independent resolvent implementation, with a massive bulk
subtraction and standard boundary conditions only. No external data are read.
"""
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.linalg import eigh


# Integrate the first two derivatives of log(det) using a tridiagonal inverse.
@njit(cache=True)
def kernel(h, n, r, first, size, w, dw, m, s, a, pair, order):
    end = len(r)
    h2, dp = h*h, 2*np.pi/n
    v, p, b, left = np.empty(end), np.empty(end), np.empty(end), np.empty(end)
    gradient = np.zeros((2, size))
    hess = np.zeros((3, size, size))
    for j in range(1, (n//2 if pair else n)+1):
        for i in range(end):
            x = dp*(j-a[i])
            v[i] = 2 + h2*((2*np.sin(x/2)/dp)**2 + s[i])
            p[i] = -2*np.sin(x)/dp
            b[i] = 2*np.cos(x)
        # The regular solution continues to rho=-infinity through the inner wall.
        t0 = np.exp(-2*np.arcsinh(h*np.sqrt(v[0]-2+h2*(m*r[0])**2)/(2*h)))
        for k in range(-1, len(w)):
            # The zero-frequency pivots test positivity before integration.
            q = h2*(m*m + (w[k]**2 if k>=0 else 0.))
            prev = t0
            for i in range(end):
                pivot = v[i] + q*r[i]*r[i] - prev
                if pivot <= 0:
                    raise ValueError("matter operator not positive")
                prev = left[i] = 1/pivot
            if k<0:
                continue
            weight = dw[k]*(2 if pair else 1)
            g = 0.
            for i in range(end-1, first-1, -1):
                g = left[i]*(h2 + left[i]*g)
                ii = min(i-first, size-1)
                gradient[0, ii] += weight*g
                gradient[1, ii] += weight*g*p[i]
                if order==0:
                    continue
                if order==2:
                    hess[2, ii, ii] += weight*g*b[i]
                z = weight*g*g
                for t in range(i, first-1, -1):
                    tt = min(t-first, size-1)
                    f = z*(2 if ii==tt and i!=t else 1)
                    hess[0, ii, tt] -= f
                    if order==2:
                        hess[2, ii, tt] -= f*p[i]*p[t]
                        if not pair:
                            hess[1, ii, tt] -= f*p[t]
                            if tt!=ii:
                                hess[1, tt, ii] -= f*p[i]
                    if t==first:
                        break
                    z *= left[t-1]**2
                    if z < 1.e-25:
                        break
    if pair:
        gradient[1] *= 0
    for u in (0, 2):
        for i in range(size):
            for j in range(i):
                hess[u, j, i] = hess[u, i, j]
    return gradient, hess


# Cache the no-flux counterterm at the same gap on the same matter grid.
@lru_cache(maxsize=128)
def vacuum(h, n, core, outer, pad, step, mass):
    grid = Grid(h, n, core, outer, pad, step)
    z = np.zeros(len(grid.r))
    return grid.matter(mass, z, z, False, 0)[0][0, :-1]


class Grid:
    # Align field and matter nodes, including the last free holonomy node.
    def __init__(self, h=.2, n=24, core=-4, outer=14, pad=5, step=.30):
        self.args = h, n, core, outer, pad, step
        self.h, self.n = h, n
        self.size, self.first = round((outer-core)/h), round(pad/h)
        assert n%2==0 and abs(self.size*h-(outer-core))+abs(self.first*h-pad)<1e-9
        self.rho = core + h*np.arange(1, self.size+1)
        self.r = np.exp(core+h*np.arange(1-self.first, self.size+self.first))
        self.w = np.exp(step*np.arange(-np.ceil((outer+23)/step), np.ceil((23-core)/step)+1))
        self.dw = self.w*step/np.pi
        self.sweight = h*np.exp(-self.rho[:-1])
        self.aweight = h*np.exp(-self.rho)
        self.aweight[-1] /= -np.expm1(-h)
        edges = np.pi/h**2*np.exp(-2*self.rho)*np.expm1(2*h)
        self.maxwell = np.diag(edges+np.r_[edges[1:],0])-np.diag(edges[1:],1)-np.diag(edges[1:],-1)
        self.quartic = -np.pi*h*np.exp(-2*self.rho[:-1])

    # Evaluate matter derivatives for full padded profiles.
    def matter(self, m, s, a, pair, order):
        return kernel(self.h, self.n, self.r, self.first, self.size, self.w, self.dw, m, s, a, pair, order)

    # Assemble variations in Sigma and a-1/2, deleting the frozen Sigma at lambda4=0.
    def system(self, ratio, mass, x, symmetric=False, order=2):
        ns = 0 if np.isinf(ratio) else self.size-1
        s = np.zeros(len(self.r))
        s[self.first:self.first+ns] = x[:ns]
        a = np.full_like(s, .5)
        a[self.first:self.first+self.size] += x[ns:]
        a[self.first+self.size:] += x[-1]
        g, H = self.matter(mass, s, a, symmetric, order)
        ga = g[1]+self.maxwell@x[ns:]
        aa = H[2]+self.maxwell
        if ns==0:
            return ga, aa
        q = self.quartic*ratio
        gs = g[0,:ns]-vacuum(*self.args, mass)+q*x[:ns]
        ss = H[0,:ns,:ns]+np.diag(q)
        sa = H[1,:ns]
        return np.r_[gs,ga], np.block([[ss,sa],[sa.T,aa]])

    # Initialize a symmetric solution or a lower screened branch with a smooth step.
    def initial(self, ratio, center=None):
        xa = np.zeros(self.size) if center is None else -.25*(1+np.tanh(self.rho-center))
        return xa if np.isinf(ratio) else np.r_[np.zeros(self.size-1),xa]

    # Newton solve with residual damping and a positive-matter-domain check.
    def solve(self, ratio, mass, x, symmetric=False, tol=2.e-10):
        ns = len(x)-self.size
        weights = np.r_[self.sweight[:ns], self.aweight]
        sl = slice(0,ns) if symmetric else slice(None)
        if symmetric and np.any(x[ns:]!=0):
            raise ValueError('symmetric iteration requires a=1/2')
        for it in range(45):
            g,H = self.system(ratio,mass,x,symmetric,1 if symmetric and ns else 2)
            norm = np.max(abs(g/weights))
            if norm<tol:
                if symmetric and ns:
                    _,H = self.system(ratio,mass,x,True)
                return x,H,norm,it
            step = np.zeros_like(x)
            step[sl] = np.linalg.solve(H[sl,sl],-g[sl])
            for alpha in 2.**(-np.arange(14)):
                y = x+alpha*step
                try:
                    trial = self.system(ratio,mass,y,symmetric,0)[0]
                except ValueError:
                    continue
                if np.max(abs(trial/weights)) < (1-.02*alpha)*norm:
                    x=y
                    break
            else:
                raise ArithmeticError(('stalled', it, norm))
        raise ArithmeticError(('iteration cap', norm))

    # Eliminate the auxiliary field; the symmetric mixed block is identically zero.
    def stability(self, H):
        ns = len(H)-self.size
        red = H[ns:,ns:].copy()
        if ns and np.any(H[:ns,ns:]):
            red -= H[:ns,ns:].T@np.linalg.solve(H[:ns,:ns],H[:ns,ns:])
        scale = 1/np.sqrt(self.aweight)
        vals, vecs = eigh(scale[:,None]*red*scale, driver='evd')
        return vals, scale*vecs[:,0]

    # Interpolate the first quarter-flux crossing in log radius (eq:sqed-rs).
    def radius(self,x):
        a = x[-self.size:]+.5
        i = np.where(a<.25)[0][0]
        return np.exp(self.rho[i]-self.h*(.25-a[i])/(a[i-1]-a[i]))

    # Scale the symmetric Hessian by the Maxwell energy to avoid tiny IR eigenvalues.
    def spectrum(self,H):
        aa = H[-self.size:,-self.size:]
        return eigh(aa,self.maxwell,driver='gvd')
