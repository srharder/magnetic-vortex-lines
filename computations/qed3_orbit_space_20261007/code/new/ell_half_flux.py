"""Half-flux kernels at circle momentum ell != 0 on the current-free variety (September machinery, ell_kernels.py),
with the channel window centred on kappa = -ell/2 and symmetric channel tails.

In the gauge lambda = 0 the physical fields are the holonomy b, the coexact potential chi (principal series) and the
harmonic one-forms (discrete series D^±).  On the variety <cos theta> = 0:
    principal series:  det = K_bb K_chichi + s1^2 c_mix^2,   r_ell = c_mix^2/(K_bb K_chichi),
    harmonic forms:    eigenvalues c_ell ± i s1 Rhat_ell,  c_ell = Delta/lambda (Ward contact term) = k_B(nu = i/2),
                       Rhat_ell = 4 Int_0^1 g_ell(w) dw.
Outputs data/data/ell_half_M<M>.npz."""
import sys, time, json, numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]        # <repo>/computations/qed3_orbit_space_20261007/code/new/<file>.py
TOPIC = REPO / "computations" / "qed3_orbit_space_20261007" / "code"
DATA = REPO / "computations" / "qed3_orbit_space_20261007" / "data" / "data"
sys.path.insert(0, str(TOPIC / 'old'))
import ell_kernels as ek
from scipy.special import zeta as hurwitz
LMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 40
M = int(sys.argv[2]) if len(sys.argv) > 2 else 30
ek.K_MAX = M + LMAX // 2 + 2
NU = np.array(sorted(set([round(0.1*i, 4) for i in range(21)] + [2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0])))
U = ek.U
t0 = time.time(); ch = ek.Channels(); P = ek.conical_table(list(NU)); print(f"tables {time.time()-t0:.0f}s", flush=True)
CH, SH = ek.CH, ek.SH
chat = 1/(4*np.pi*CH)

def window(ell):
    lo = int(np.ceil(-ell/2 - M)); hi = int(np.floor(-ell/2 + M))
    return [k for k in range(lo, hi+1) if abs(k) <= ek.K_MAX and abs(k+ell) <= ek.K_MAX]

def total(vals, ks, ell, nfit=14):
    s = sum(vals[k] for k in ks); n = np.array([k + ell/2 for k in ks])
    tail = 0.0
    for side in (+1, -1):
        sel = [k for k, x in zip(ks, n) if side*x >= (M - nfit)]
        x = np.array([side*(k + ell/2) for k in sel]); v = np.array([vals[k] for k in sel])
        A = np.vstack([x**-2, x**-4]).T; c = np.linalg.lstsq(A, v, rcond=None)[0]
        start = x.max() + 1
        tail += c[0]*hurwitz(2, start) + c[1]*hurwitz(4, start)
    return s + tail

def blocks(ell):
    ks = window(ell)
    per = {k: ek.pair_structures(ch, k, k+ell) for k in ks}
    pots = {k: ek.phi12_from_PQ(per[k][0], per[k][1]) for k in ks}
    a_l = ch.f[abs(ell)]/SH
    Psi2 = ek.tail_integral(4*chat*a_l)
    Rhat = 4*np.pi*ek.integrate(np.tanh(U/2)*(ch.g[abs(ell)]/CH)/(np.pi*CH))
    rows = []
    for p in NU:
        Pp = P[p]; lam = 0.25 + p*p
        vA = {k: -ek.transform(per[k][2]*(Pp-1), np.ones_like(U)) for k in ks}
        vL = {k: -lam*lam*ek.transform(pots[k][0], Pp) for k in ks}
        vC = {k: -lam*lam*ek.transform(pots[k][1], Pp) for k in ks}
        Kbb = total(vA, ks, ell); KLL = total(vL, ks, ell); KCC = total(vC, ks, ell)
        Delta = ell*ell*Kbb - KLL; Kcc = KCC + Delta
        cmix = -lam*ek.transform(Psi2, Pp)
        rows.append([p, Kbb, Kcc/lam, Delta/lam, cmix, cmix**2/(Kbb*Kcc)])
    return np.array(rows), Rhat, len(ks)

if __name__ == "__main__":
    out = {}
    for ell in range(1, LMAX+1):
        t1 = time.time(); R, Rhat, nk = blocks(ell)
        out[ell] = (R, Rhat)
        c_ell = float(np.mean(R[:, 3])); spread = float(np.ptp(R[:, 3]))
        q = np.sqrt(0.25 + NU**2 + ell*ell)
        print(f"ell={ell:2d} pairs={nk} ({time.time()-t1:.1f}s): c_ell={c_ell:.6f} (spread {spread:.1e}, flat pi ell/8={np.pi*ell/8:.4f})"
              f"  min K_bb/flat={np.min(R[:,1]/(np.pi/8*(0.25+NU**2)/q)):.4f}  min k_B/flat={np.min(R[:,2]/(np.pi/8*q)):.4f}"
              f"  r(0)={R[0,5]:.3e}  Rhat={Rhat:.5f}  rho={(Rhat/c_ell)**2:.3e}", flush=True)
    np.savez(DATA / ("ell_half_M%d.npz" % M), nu=NU, ells=np.arange(1, LMAX+1),
             K_bb=np.array([out[l][0][:, 1] for l in out]), k_B=np.array([out[l][0][:, 2] for l in out]),
             c_contact=np.array([out[l][0][:, 3] for l in out]), c_mix=np.array([out[l][0][:, 4] for l in out]),
             r=np.array([out[l][0][:, 5] for l in out]), Rhat=np.array([out[l][1] for l in out]))
    print("done", time.time()-t0)
