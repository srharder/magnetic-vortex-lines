"""Where the two codes differ, and how the difference changes with the grid; clean run of the SO(2N)-symmetric tube with the holonomy free."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import tube_flow  # puts the solvers of ../../hyqed_split_flows_20261213/code on the path
import bdg_split as bs
from check_lattice import TubeGridZero, LatticeTube
from tube_flow import TubeGrid

OUT = Path(__file__).resolve().parents[1] / "data"


# Both codes with grid spacing H for the field
def compare(H):
    le = -4.0
    g = TubeGridZero(np.pi, le, le - 2, 15.0, centre=(np.pi/2, 3*np.pi/2), quart=1.0, xmax=12.0, h=H, K=12, pad=8.0)
    Y, _ = g.local_start(); Y[1, 0] = 0
    Y, res = g.solve(Y)
    lat = bs.Lattice(le - 8.0, 20.0, 0.05)
    fg = bs.FieldGrid(lat, le - 2, 12.0, H, free_ir=True, basis="phi")
    C, _ = bs.conformal_lattice_data(0.05)
    prob = LatticeTube(lat, bs.un_family_spec(180.), C, M=0.0, y2=1.0, lam4=1.0, field=fg); prob.V0, prob.log_eps = 15.0, le
    sol = prob.newton(np.interp(np.append(fg.nodes[1:-1], fg.nodes[-1]), g.x, Y[1]), tol=1e-9, maxit=40, verbose=False)
    nodes = np.arange(le - 1.5, 11.01, 0.5)
    a, b = np.interp(nodes, g.x, Y[1]), np.interp(nodes, lat.rho, sol["m"])
    print(f"H={H}: res {res:.1e} {sol['hist'][-1]:.1e}; differences at log(y^2 r) = -5.5, -5, ...:", np.round(b - a, 4), flush=True)
    return dict(H=H, x=nodes.tolist(), riccati=a.tolist(), lattice=b.tolist())


# Symmetric tube (equal phases at the centre), holonomy free
def symmetric(job):
    V0, quart, lam, xmax = job
    g = TubeGrid(0.0, -4.0, -6.0, V0, centre=(np.pi, np.pi), quart=quart, lam=lam, xmax=xmax, h=0.25, K=14, pad=8.0)
    Y, _ = g.local_start(); Y, _ = g.solve(Y)
    Y, res = g.solve(Y, ids=(0, 1), tol=1e-8, maxit=100)
    p = [0, 4, 8, 12, 16, 20]
    print(f"symmetric tube V0={V0} quart={quart} lam={lam} xmax={xmax}: res={res:.1e} s:", np.round(np.interp(p, g.x, Y[1]), 5), "a:", np.round(np.interp(p, g.x, Y[0]), 4), flush=True)
    return dict(V0=V0, quart=quart, lam=lam, xmax=xmax, res=res, x=g.x.tolist(), s=Y[1].tolist(), a=Y[0].tolist())


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        a = [pool.submit(compare, H) for H in (0.25, 0.125, 0.0625)]
        b = [pool.submit(symmetric, j) for j in ((2., 10., 1.0, 20.0), (2., 10., 10.0, 20.0))]
        (OUT / "check_lattice_refined.json").write_text(json.dumps(dict(compare=[f.result() for f in a], symmetric=[f.result() for f in b])))
