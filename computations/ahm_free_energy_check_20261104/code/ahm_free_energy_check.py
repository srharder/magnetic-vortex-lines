"""Leading-order defect free energy of the AHM pi-flux line at the critical point.

F(alpha,Sigma) per flavor and per unit volume of H^2 is reconstructed from its derivatives
  dF/dalpha = F(alpha,Sigma)  (Ampere source)
  dF/dSigma = G(alpha,Sigma)  (gap source; its '-1' is the 1/g_c tuning)
along the path (0,0) -> (1/2,0) -> (1/2,Sigma_*), which keeps every nu_m^2 = (m-alpha)^2+Sigma > 0.
log g / N_f = -Vol(H^2) * Delta F with Vol(H^2) = -2 pi.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

def G_int(alpha, Sig, pmax=80.0):
    def integrand(p):
        s = p*p + Sig
        if s >= 0:
            r = np.sqrt(s); x = 2*np.pi*r
            if r == 0: ratio = 2*np.pi/(1 - np.cos(2*np.pi*alpha))
            elif x < 700: ratio = (np.sinh(x)/r)/(np.cosh(x) - np.cos(2*np.pi*alpha))
            else: ratio = 1.0/r
        else:
            r = np.sqrt(-s); x = 2*np.pi*r
            ratio = (np.sin(x)/r)/(np.cos(x) - np.cos(2*np.pi*alpha))
        return p*np.tanh(np.pi*p)*ratio - 1.0
    pts = [np.sqrt(-Sig)] if Sig < 0 else None
    val = quad(integrand, 0, pmax, points=pts, limit=500, epsabs=1e-13, epsrel=1e-12)[0]
    return 0.5*(val - Sig/(2*pmax))          # tail of -Sig/(2p^2)

F_alpha0 = lambda a: (1 - 2*a)**2*np.tan(np.pi*a)/8   # closed form at Sigma = 0

Sstar = brentq(lambda S: G_int(0.5, S), -0.24, -0.05, xtol=1e-15)
leg_alpha = quad(F_alpha0, 0, 0.5, limit=200, epsabs=1e-13)[0]
leg_sigma = quad(lambda S: G_int(0.5, S), 0, Sstar, limit=200, epsabs=1e-13)[0]
dF = leg_alpha + leg_sigma
print(f"G(0.3,0) = {G_int(0.3,0):.12f}   closed form {-(1-0.6)*np.tan(0.3*np.pi)/4:.12f}")
print(f"Sigma_*  = {Sstar:.10f}   (gap root: -0.1683737686)")
print(f"Delta F: alpha leg {leg_alpha:.6f}, Sigma leg {leg_sigma:.6f}, total {dF:.6f}")
print(f"log g_*/N_f = 2 pi Delta F = {2*np.pi*dF:.5f}   (paper: 0.1617)")
print(f"tricritical pi-flux line (Sigma = 0): log g/N_f = {2*np.pi*leg_alpha:.5f}")
