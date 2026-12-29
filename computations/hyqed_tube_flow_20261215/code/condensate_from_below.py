"""The other side of condensate_size.py: start from the line without condensate, whose holonomy screens to the trivial line, and raise the size A = s(eps)
of the condensate from 10^-5.  Shows where small condensates end in the infrared."""
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from tube_flow import TubeGrid
from condensate_size import solve

OUT = Path(__file__).resolve().parents[1] / "data"


# One family, A raised step by step
def rise(job):
    dth, lam, log_eps = job; t0 = time.time(); d = np.deg2rad(dth)
    g = TubeGrid(d, log_eps, log_eps - 2, 2.0, centre=(np.pi - d/2, np.pi + d/2), quart=1.0, lam=lam, xmax=20.0, h=0.25, K=12, pad=8.0)
    g.shape = g.well / 2.0; g.well = 0 * g.well; x = g.x
    say = f"dtheta={dth} lam={lam} log_eps={log_eps}"
    Y = np.zeros((3, g.n)); Y[0] = 0.5 / (1 + np.exp(1.0 * (x - 1.0)))       # no condensate, holonomy screened
    Y, res = g.solve(Y, ids=(0,), tol=1e-8, maxit=80)
    say += f"\n   no condensate: residual {res:.0e}, a at log r = 0, 5, 10, 19: " + str(np.round(np.interp([0, 5, 10, 19], x, Y[0]), 4))
    A, V0, J, rows, factor = 1e-5, 0.35, None, [], 2.0
    Y[1] = A * np.exp(np.minimum(x - log_eps, 0.5 * (0 - log_eps)) - 0.6 * np.maximum(x - 2, 0))
    while A < 0.5 and len(rows) < 40 and time.time() - t0 < 1300:
        Y1, V1, err, J1 = solve(g, Y, V0, A, True, J)
        if err > 1e-6:
            if factor < 1.03 or not rows:
                say += f"\n   stopped at A={A:.2e}, error {err:.0e}"; break
            A /= factor; factor = factor ** 0.5; A *= factor; J = None; continue
        Y, V0, J = Y1, V1, J1; W, _ = g.boundary_condition(Y); p = lambda q, at: float(np.interp(at, x, q))
        rows.append(dict(dtheta=dth, lam=lam, log_eps=log_eps, A=A, V0=V0, err=err, s_max=float(Y[1].max()), s_end=p(Y[1], 19), a_end=p(Y[0], 19), W_end=p(W, 19), x=x.tolist(), s=Y[1].tolist(), a=Y[0].tolist()))
        say += "\n   A={A:.2e} V0={V0:+.4f}: smax={s_max:.2e} s(e^19)={s_end:.2e} a={a_end:.5f} |W|={W_end:.4f} err={err:.0e}".format(**rows[-1])
        A *= factor
    print(say + f"\n   [{time.time()-t0:.0f}s]", flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        (OUT / "condensate_from_below.json").write_text(json.dumps(list(pool.map(rise, [(120., 1.0, -4.0), (90., 1.0, -4.0), (45., 1.0, -4.0)]))))
