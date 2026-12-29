"""Halon ED driver.  One (size, impurity coupling h, bulk field h0) point -> JSON.
Usage: python run_halon_ed2.py S2 H H0 OUTDIR
Extends an earlier driver: adds the bulk levels J (L=1), S, t, the Q=2 line operator, more
two-pole levels with C parity, and takes the bulk field h0 as an argument.  All energies are stored raw so
that any calibration (bulk T, bulk J, displacement) can be applied afterwards."""
import gc, json, os, sys, time
import numpy as np
from scipy.sparse.linalg import eigsh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halon_ed as he

s2, h, h0, outdir = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
os.makedirs(outdir, exist_ok=True)
out_path = os.path.join(outdir, f"halon2_s2_{s2}_h_{h:g}_h0_{h0:g}.json")
res = dict(s2=s2, N_orb=s2 + 1, h=h, couplings=dict(density=1.0, u_order=0.270, h0=h0))
t0 = time.time()

def log(msg):
    print(f"[{time.time() - t0:8.1f}s] {msg}", flush=True)

def dump():
    json.dump(res, open(out_path + ".tmp", "w"), indent=1)
    os.replace(out_path + ".tmp", out_path)

def levels(H, k):
    return [float(x) for x in he.lowest(H, k)]

def eig_with_C(H, k, M2):
    if H.shape[0] <= 1500:
        w, V = np.linalg.eigh(H.toarray()); w, V = w[:k], V[:, :k]
    else:
        w, V = eigsh(H, k=k, which="SA", tol=1e-11, ncv=max(2 * k + 1, 40))
        o = np.argsort(w); w, V = w[o], V[:, o]
    return w, V, he.c_parity_two_pole(C, M2, V)

C = he.Cache(s2, h0=h0)
# ---- bulk, raw energies
b00 = levels(C.H(0, 0), 3)
res["E_bulk_Q0_M0"] = b00
E00 = b00[0]
res["E_bulk_Q0_M2"] = levels(C.H(0, 4), 2)          # Lz = 2: stress tensor
res["E_bulk_Q0_M1"] = levels(C.H(0, 2), 2)          # Lz = 1: current J
C._H.pop((0, 4), None); gc.collect()
res["E_bulk_Q1_M0"] = levels(C.H(1, 0), 2)          # phi
res["E_bulk_Q2_M0"] = levels(C.H(2, 0), 1)          # t
res["dim_bulk00"] = int(C.H(0, 0).shape[0])
vT = (res["E_bulk_Q0_M2"][0] - E00) / 3.0
vJ = (res["E_bulk_Q0_M1"][0] - E00) / 2.0
res.update(E00=E00, vT=vT, vJ=vJ)
dump(); log(f"bulk done dim={res['dim_bulk00']} vT={vT:.6f} vJ={vJ:.6f}")

# ---- two-pole Q = 0, M = 0 with C parity
w, V, par = eig_with_C(he.two_pole_H(C, 0, 0, h), 6, 0)
Epp = float(w[0]); res["Epp"] = Epp
res["E_pp_Q0_M0"] = [dict(E=float(x), C=p) for x, p in zip(w, par)]
vpp = V[:, 0].copy(); del V; gc.collect(); dump(); log("two-pole Q0 M0 done")

# ---- g = (<p0|00>/<p0|pp>)^2
_, v00 = he.ground(C.H(0, 0))
Ep0, vp0 = he.ground(he.one_pole_H(C, -1, 0, h, "N"))
na, n0 = C.H(-1, 0).shape[0], C.H(0, 0).shape[0]
a, b = vp0[:na], vp0[na:]
ov_p000 = float(b @ v00)
ov_p0pp = float(a @ vpp[:na] + b @ vpp[na + n0:na + 2 * n0])
res["g"] = dict(g=(ov_p000 / ov_p0pp) ** 2, ov_p000=ov_p000, ov_p0pp=ov_p0pp, E_p0_Qm_half=float(Ep0))
del vpp, v00, vp0; gc.collect(); dump(); log(f"g = {res['g']['g']:.6f}")

# ---- two-pole Q = 1 and Q = 2
res["E_pp_Q1_M0"] = levels(he.two_pole_H(C, 1, 0, h), 2); dump(); log("two-pole Q1 done")
res["E_pp_Q2_M0"] = levels(he.two_pole_H(C, 2, 0, h), 1); dump(); log("two-pole Q2 done")
C._H.pop((3, 0), None); gc.collect()

# ---- one pole: Q_tot = 1/2 and 3/2
res["E_p0_Q_half"] = levels(he.one_pole_H(C, 0, 0, h), 2)
res["E_p0_Q_3half"] = levels(he.one_pole_H(C, 1, 0, h), 1)
dump(); log("endpoints done")

# ---- transverse spin 1 (displacement)
C._H.clear(); C.model._basis.clear(); gc.collect()
w, V, par = eig_with_C(he.two_pole_H(C, 0, 2, h), 4, 2)
res["E_pp_Q0_M1"] = [dict(E=float(x), C=p) for x, p in zip(w, par)]
res["seconds"] = time.time() - t0
dump(); log("done")
