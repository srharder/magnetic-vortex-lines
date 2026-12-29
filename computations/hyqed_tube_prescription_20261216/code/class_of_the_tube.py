"""Which tube is L_e and which is L_m?  Conventions of appendix A of the paper: S = int i psibar (gamma^mu D_mu + M) psi, D = d - i a, (gamma^tau,gamma^1,gamma^2) =
(s3,s1,s2), so H = gamma^tau gamma^k D_k + gamma^tau M, flux +pi, Phi = |Phi| e^{i phi}, M = +m3 for psi_j and -m3 for psi_{N+j}.

Nambu spinor (psi_j, psi^dagger_{N+j}); both entries carry q_j = 1, so q_j = -1/2 sum sign(E).  Components: A = (F, Z) have gamma^tau = +1, B = (G, W) have -1:
   G-row: -(d - nu) F + i|Phi| Z,   W-row: (d + mu) Z + i|Phi| F,   H = [[M, D^T*],[D, -M]],   nu = (k+1/2-a)/sin, mu = (k-1/2+a)/sin on the sphere.
1. Sphere around an endpoint: the tube enters at the south pole (flux pi, zero of Phi, mass m3), the flux leaves through the rest, where Phi has a second zero (north).
   Total flux 0, so Gauss's law requires the total q_j of all pairs to be even.
2. The boundary condition at the wall, including phases, against the closed formula.
3. Phase theta of a single flavour with a mass M in the core, with chi_+ the outgoing wave, and the charge of the core."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import iv

OUT = Path(__file__).resolve().parents[1] / "data"


# Nambu Hamiltonian on the sphere in one channel k; staggered grid, the regular solution selected at each pole
def sphere_hamiltonian(k, n, m3, phi0, width):
    pos = (np.arange(2*n) + 0.5) * np.pi / (2*n); h = np.pi / n
    tube = 0.5 * (1 + np.tanh((pos - (np.pi - width)) / (0.12*width)))              # 1 inside the tube
    a = 0.5 * np.sin(np.minimum(pos, np.pi - width)/2)**2 / np.sin((np.pi - width)/2)**2
    a = np.where(pos > np.pi - width, 0.5 * (1 - ((pos - np.pi + width)/width)**2), a)   # flux pi spread outside, minus pi through the tube
    dist_n, dist_s = pos, np.pi - pos
    phi = phi0 * np.tanh(3*dist_n) * np.tanh(dist_s/(0.35*width)); mass = m3 * tube
    nu, mu = (k + 0.5 - a)/np.sin(pos), (k - 0.5 + a)/np.sin(pos)
    even, odd = np.arange(0, 2*n, 2), np.arange(1, 2*n, 2)
    fA, fB = (even, odd) if k >= 0 else (odd, even); zA, zB = (even, odd) if k <= 0 else (odd, even)

    # derivative and average from sites 'src' to sites 'dst'
    def hop(src, dst):
        index = {s: i for i, s in enumerate(src)}; d = np.zeros((n, n)); av = np.zeros((n, n))
        for r, s in enumerate(dst):
            for side in (-1, 1):
                if s + side in index:
                    d[r, index[s + side]] = side / h; av[r, index[s + side]] = 0.5
        return d, av
    dF, aF = hop(fA, fB); dZ, aZ = hop(zA, zB)
    D = np.zeros((2*n, 2*n), complex)
    D[:n, :n] = -(dF - nu[fB][:, None]*aF); D[n:, n:] = dZ + mu[zB][:, None]*aZ
    if k == 0:
        D[:n, n:] = 1j*phi[fB][:, None]*aZ; D[n:, :n] = 1j*phi[zB][:, None]*aF
    else:
        D[:n, n:] = np.diag(1j*phi[fB]); D[n:, :n] = np.diag(1j*phi[zB])
    MA, MB = np.concatenate([mass[fA], mass[zA]]), np.concatenate([mass[fB], mass[zB]])
    H = np.block([[np.diag(MA).astype(complex), D.conj().T], [D, np.diag(-MB).astype(complex)]])
    where = np.concatenate([pos[fA], pos[zA], pos[fB], pos[zB]])
    return H, where


# q_j of the ground state with the outer zero mode empty
def total_charge(m3, n=160, phi0=8.0, width=0.6, kmax=70, cutoffs=(8., 12., 16.)):
    sums = np.zeros(len(cutoffs)); low = None
    for k in range(-kmax, kmax + 1):
        E, U = np.linalg.eigh(sphere_hamiltonian(k, n, m3, phi0, width)[0]) if k == 0 else (np.linalg.eigvalsh(sphere_hamiltonian(k, n, m3, phi0, width)[0]), None)
        if k == 0:
            where = sphere_hamiltonian(k, n, m3, phi0, width)[1]; near = np.argsort(abs(E))[:2]
            low = [(float(E[i]), float(np.sum(abs(U[:, i])**2 * where))) for i in near]
            outer = min(near, key=lambda i: np.sum(abs(U[:, i])**2 * where)); E = np.delete(E, outer)
        sums += [np.sum(np.sign(E)*np.exp(-(E/L)**2)) for L in cutoffs]
    return low, (-0.5*sums - 0.5).tolist()


# Boundary condition at the wall r = 1 from the radial equations at zero energy: chi_{j,+} = W chi_{j,-} + V chi*_{N+j,-}
def wall(m, I, r1=0.5):
    d = I / (1 - r1)
    def rhs(r, y):
        F, Z, G, Wc = y; a = 0.5*(r > r1); p = d*(r > r1); M = m*(r < r1); nu, mu = (0.5 - a)/r, (-0.5 + a)/r
        return [nu*F + 1j*p*Z - M*G, -mu*Z - 1j*p*F + M*Wc, -nu*G - M*F + 1j*p*Wc, mu*Wc + M*Z - 1j*p*G]
    cols = []
    for start in ([1e-3, 0, 0, 0], [0, 1e-3, 0, 0]):
        y = np.array(start, complex)
        for lo, hi in ((1e-6, r1), (r1, 1.0)):
            y = solve_ivp(rhs, (lo + 1e-13, hi - 1e-13), y, rtol=1e-12, atol=1e-16, method="DOP853").y[:, -1]
        cols.append(y)
    F, Z, G, Wc = np.array(cols).T
    return F, Z, G, Wc


result = {}
print("1. sphere around an endpoint: the two lowest levels of the channel k = 0 (energy, mean polar angle; north = 0, tube at pi), and q_j with the outer mode empty")
for m3 in (4.0, -4.0, 12.0, -12.0):
    low, q = total_charge(m3)
    result[f"m3={m3}"] = dict(low=low, q=q); print(f"   m3={m3:+.0f}: levels {[(round(e,4), round(t,3)) for e, t in low]}   total q_j (cutoffs 8,12,16) = {np.round(q,4)}", flush=True)

print("3. one flavour, mass M in the core (r<1), flux pi at r=1: outgoing/incoming = (F+iG)/(F-iG), theta = pi at M = 0")
for M in (-30., -1., 0., 1., 30.):
    F, G = iv(0, M), -iv(1, M); th = np.pi + np.angle((F + 1j*G)/(F - 1j*G))
    print(f"   M={M:+.0f}: theta/pi = {th/np.pi:.4f}, pi+2arctan(I1/I0) = {1+2*np.arctan(iv(1,M)/iv(0,M))/np.pi:.4f}, charge (theta-pi)/2pi = {(th-np.pi)/2/np.pi:+.4f}")
(OUT / "class_of_the_tube.json").write_text(json.dumps(result, indent=1))

print("2. wall: |W|, |V| and phases against W = e^{i theta_j}/(cosh^2 I - e^{i delta} sinh^2 I), V = sinh I cosh I (1 - e^{i delta})/(same)")
worst = 0
for m in (0.0, 0.7, 4.0, -4.0, 40.0):
    for I in (0.4, 1.0, 2.0):
        F, Z, G, Wc = wall(m, I)
        # psi_j: outgoing F+iG, incoming F-iG; psi^dagger_{N+j} (hole), charge -1: outgoing Z - iW, incoming Z + iW (from its own free equation)
        out, inc = np.array([F + 1j*G, Z - 1j*Wc]), np.array([F - 1j*G, Z + 1j*Wc])
        S = out @ np.linalg.inv(inc)
        thj = -2*np.arctan(iv(1, m/2)/iv(0, m/2)) + np.pi; thn = 2*np.pi - thj; de = thj - thn
        den = np.cosh(I)**2 - np.exp(1j*de)*np.sinh(I)**2; Wf, Vf = np.exp(1j*thj)/den, np.sinh(I)*np.cosh(I)*(1 - np.exp(1j*de))/den
        phaseW = S[0, 0]/(Wf*(-1)) ; worst = max(worst, abs(abs(S[0, 0]) - abs(Wf)), abs(abs(S[0, 1]) - abs(Vf)), abs(phaseW - 1))
        print(f"   m r1={m/2:+5.2f} I={I}: |W|={abs(S[0,0]):.6f} ({abs(Wf):.6f}) |V|={abs(S[0,1]):.6f} ({abs(Vf):.6f})  W/(-W_formula)={phaseW:.6f}  V/V_formula={S[0,1]/Vf if abs(Vf)>1e-9 else np.nan:.6f}  unitary {np.abs(S.conj().T@S-np.eye(2)).max():.0e}")
print("   largest deviation:", worst)
