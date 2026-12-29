"""Second, independent solution of the gap equation with the tube: staggered lattice of bdg_split.py (no code in common with the Riccati solver).
Holonomy frozen at 1/2; both codes use Phi = 0 at r1 here, since the lattice basis requires it."""
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import tube_flow  # puts the solvers of ../../hyqed_split_flows_20261213/code on the path
import bdg_split as bs
from tube_flow import TubeGrid

OUT = Path(__file__).resolve().parents[1] / "data"


# The Riccati solver with Phi = 0 at r1
class TubeGridZero(TubeGrid):
    def residual(self, Y, src=None, **kw):
        R = super().residual(Y, src=src, **kw)
        R[1, 0] = Y[1, 0]
        return R


# The lattice problem with the same well
class LatticeTube(bs.Problem):
    def tree_site_gradient(self, m):
        x = self.lat.rho
        well = self.V0 * np.exp(2 * (x - self.log_eps)) / (1 + np.exp((x - self.log_eps) / 0.1)) * (x > self.log_eps - 2)
        return super().tree_site_gradient(m) - 4 * np.pi * self.lat.delta * well * np.exp(-2 * x) * m


# Solve one case with both codes and compare the profiles
def compare(job):
    dth, V0, h = job
    t = time.time(); le = -4.0
    d = np.deg2rad(dth)
    g = TubeGridZero(d, le, le - 2, V0, centre=(np.pi - d/2, np.pi + d/2), quart=1.0, xmax=12.0, h=0.125, K=12, pad=8.0)
    Y, _ = g.local_start(); Y[1, 0] = 0
    Y, res = g.solve(Y)
    lat = bs.Lattice(le - 2 - 6.0, 12.0 + 8.0, h)
    fg = bs.FieldGrid(lat, le - 2, 12.0, 0.25, free_ir=True, basis="phi")
    C, s_lat = bs.conformal_lattice_data(h)
    prob = LatticeTube(lat, bs.un_family_spec(dth), C, M=0.0, y2=1.0, lam4=1.0, field=fg)
    prob.V0, prob.log_eps = V0, le
    c0 = np.interp(np.append(fg.nodes[1:-1], fg.nodes[-1]), g.x, Y[1])
    sol = prob.newton(c0, tol=1e-9, maxit=40, verbose=False)
    s2 = np.interp(g.x, lat.rho, sol["m"])
    sel = (g.x > le - 1.5) & (g.x < 11)
    out = dict(dtheta=dth, V0=V0, h=h, res_riccati=res, res_lattice=sol["hist"][-1], s_lattice_root=s_lat, max_difference=float(np.abs(s2 - Y[1])[sel].max()),
               s_eps=[float(np.interp(le, g.x, Y[1])), float(np.interp(le, g.x, s2))], s_11=[float(np.interp(11, g.x, Y[1])), float(np.interp(11, g.x, s2))])
    print(out, f"{time.time()-t:.0f}s", flush=True)
    return out


# The SO(2N)-symmetric tube in a longer box, with the holonomy frozen and free
def symmetric(job):
    V0, quart, lam = job
    g = TubeGrid(0.0, -4.0, -6.0, V0, centre=(np.pi, np.pi), quart=quart, lam=lam or 1.0, xmax=30.0, h=0.25, K=14, pad=8.0)
    Y, _ = g.local_start(); Y, res = g.solve(Y)
    if lam:
        Y, res = g.solve(Y, ids=(0, 1), tol=1e-8, maxit=80)
    out = dict(V0=V0, quart=quart, lam=lam, res=res, x=g.x.tolist(), s=Y[1].tolist(), a=Y[0].tolist(), W_end=float(g.boundary_condition(Y)[0][-1]))
    print("symmetric tube", V0, quart, lam, f"res={res:.1e} s at x=5,10,20,30:", np.round(np.interp([5, 10, 20, 30], g.x, Y[1]), 5), "a:", np.round(np.interp([5, 10, 20, 30], g.x, Y[0]), 4), flush=True)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        a = [pool.submit(compare, j) for j in ((180., 15., 0.1), (180., 15., 0.05), (45., 15., 0.1), (45., 15., 0.05))]
        b = [pool.submit(symmetric, j) for j in ((2., 10., None), (6., 1., None), (6., 1., 1.0))]
        (OUT / "check_lattice.json").write_text(json.dumps(dict(compare=[f.result() for f in a], symmetric=[f.result() for f in b])))
