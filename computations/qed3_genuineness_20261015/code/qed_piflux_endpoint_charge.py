"""Endpoint gauge charge of QED3 pi-flux lines (m=0 channel), and endability table.
H_0 = -i s2 d_theta + s1 (1/2 - a(theta))/sin(theta) on the once-punctured sphere,
a(0)=1/2, a(pi)=0 (q_M=-1/2); core condition n_eta u = u, n_eta = cos(eta) s3 + sin(eta) s1.
Channels m != 0 are paired by s3 (both domains are s3-invariant), so the sea charge per flavor is
q(eta) = -1/2 [eta_spec(H_0) + N_0].  Expected: q = eta/2pi - sgn(eta)/2 for eta in (-pi, pi).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
def make_W(defo=0.0):
    # m=0 channel: W = (1/2 - a)/sin(theta), a = (1+cos)/4 + defo*sin^2(theta)*(1+cos)/2  (keeps a(0)=1/2, a(pi)=0)
    def W(th):
        a = (1+np.cos(th))/4 + defo*np.sin(th)**2*(1+np.cos(th))/2
        return (0.5 - a)/np.sin(th)
    def W_small(th):  # series-safe near 0
        return W(np.maximum(th,1e-12))
    return W_small

def rhs_factory(W, E):
    def rhs(th, y):
        u1, u2 = y[:len(E)], y[len(E):]
        w = W(th)
        return np.concatenate([E*u2 - w*u1, -E*u1 + w*u2])
    return rhs

def D_of_E(E, eta, defo=0.0, thm=np.pi/2, eps=1e-7):
    W = make_W(defo)
    rhs = rhs_factory(W, E)
    # left: theta=eps, u = (cos eta/2, sin eta/2) (+O(eps))
    yL0 = np.concatenate([np.full_like(E, np.cos(eta/2)), np.full_like(E, np.sin(eta/2))])
    sL = solve_ivp(rhs, (eps, thm), yL0, method="DOP853", rtol=1e-11, atol=1e-13)
    # right: z=pi-theta=eps, u1 = z^1/2, u2 = E z^{3/2}/2
    z = 1e-8
    yR0 = np.concatenate([np.full_like(E, np.sqrt(z)), E*z**1.5/2])
    sR = solve_ivp(rhs, (np.pi - z, thm), yR0, method="DOP853", rtol=1e-11, atol=1e-15)
    n=len(E); uL=sL.y[:,-1]; uR=sR.y[:,-1]
    return uL[:n]*uR[n:] - uL[n:]*uR[:n]

def levels(eta, defo=0.0, Emax=60.0, dE=0.01):
    E = np.arange(-Emax, Emax+dE/2, dE)
    D = D_of_E(E, eta, defo)
    cs = CubicSpline(E, D)
    roots = [r for r in cs.roots(extrapolate=False) if -Emax < r < Emax]
    return np.array(sorted(roots))

def qsea(lev, Lams=(8.0, 12.0)):
    out=[]
    for L in Lams:
        out.append(-0.5*np.sum(np.sign(lev)*np.exp(-(lev/L)**2)))
    # Richardson in 1/L^2
    (a,b)=out; L1,L2=Lams
    rich = (b*L2**2 - a*L1**2)/(L2**2 - L1**2)
    return out[-1], rich


if __name__ == "__main__":
    for eta, defo in [(0.3,0),(np.pi/2,0),(2.0,0),(2.8,0),(-1.0,0),(np.pi/2,0.3),(2.0,0.3),(2.0,-0.2)]:
        lev = levels(eta, defo)
        print(eta, defo, qsea(lev), eta/(2*np.pi) - 0.5*np.sign(eta))
