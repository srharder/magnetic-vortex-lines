"""How small can the condensate in the tube be?  The size A = s(eps) of the condensate at the wall is prescribed and the depth V0 of the well that
supports it is solved for, together with the profile.  This follows the solutions down to arbitrarily small condensates, also through turning points.
The unknown is log s, and every equation is divided by s, so that a small condensate is solved with the same relative accuracy as a large one."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from tube_flow import TubeGrid

OUT = Path(__file__).resolve().parents[1] / "data"


# Residuals divided by s (gap equation) and the condition s(eps) = A
def equations(g, Y, V0, A, free, src=None):
    g.V0 = V0; g.well = V0 * g.shape
    R = g.residual(Y, src=src)
    rows = [R[1] / np.maximum(Y[1], 1e-300)]
    if free:
        rows.append(R[0])
    return np.concatenate(rows + [[np.log(np.interp(g.log_eps, g.x, Y[1]) / A)]])


# Jacobian with respect to (log s, a, V0)
def jacobian(g, Y, V0, A, free, d=1e-6):
    import nambu_riccati_split as nr
    src = lambda T: nr.NambuGrid.source(g, T)
    n = g.n; base = equations(g, Y, V0, A, free, src(Y)); J = np.empty((len(base), len(base)))
    for i in range(n):
        T = Y.copy(); T[1, i] *= np.exp(d); J[:, i] = (equations(g, T, V0, A, free, src(T)) - base) / d
        if free:
            T = Y.copy(); T[0, i] += d; J[:, n + i] = (equations(g, T, V0, A, free, src(T)) - base) / d
    s = src(Y); J[:, -1] = (equations(g, Y, V0 + 1e-5, A, free, s) - base) / 1e-5
    return J


# Newton iteration; returns profile, V0, relative residual
def solve(g, Y, V0, A, free, J=None, tol=1e-8, maxit=40, refresh=5):
    Y = Y.copy(); n = g.n; F = equations(g, Y, V0, A, free); J = jacobian(g, Y, V0, A, free) if J is None else J
    for it in range(maxit):
        row = np.abs(J).max(1); err = np.max(np.abs(F) / row)
        if err < tol:
            break
        dz = np.linalg.solve(J / row[:, None], -F / row); t = min(1.0, 0.7 / np.max(np.abs(dz)))
        for _ in range(8):
            T = Y.copy(); T[1] *= np.exp(t * dz[:n]); V = V0 + t * dz[-1]
            if free:
                T[0] += t * dz[n:2*n]
            G = equations(g, T, V, A, free)
            if np.all(np.isfinite(G)) and np.linalg.norm(G / row) < np.linalg.norm(F / row):
                break
            t /= 2
        else:
            break
        J = J + np.outer(G - F - t * (J @ dz), dz) / (t * (dz @ dz)); Y, V0, F = T, V, G
        if (it + 1) % refresh == 0:
            J = jacobian(g, Y, V0, A, free)
    return Y, V0, float(np.max(np.abs(F) / np.abs(J).max(1))), J


# One family: A lowered step by step
def follow(job):
    dth, lam, log_eps, quart = job; t0 = time.time()
    d = np.deg2rad(dth); free = lam is not None
    g = TubeGrid(d, log_eps, log_eps - 2, 2.0, centre=(np.pi - d/2, np.pi + d/2), quart=quart, lam=lam or 1.0, xmax=20.0, h=0.25, K=12, pad=8.0)
    g.shape = g.well / 2.0
    Y, _ = g.local_start(); Y, _ = g.solve(Y)
    if free:
        Y, _ = g.solve(Y, ids=(0, 1), tol=1e-7, maxit=60)
    V0, J, rows = 2.0, None, []; A = float(np.interp(log_eps, g.x, Y[1]))
    say = f"dtheta={dth} lam={lam} log_eps={log_eps} quart={quart}"
    factor = 0.7
    while A > 1e-5 and len(rows) < 45 and time.time() - t0 < 1500:
        Y1, V1, err, J1 = solve(g, Y, V0, A, free, J)
        if err > 1e-6:                      # step too large: go back and take a smaller one
            if factor > 0.97 or not rows:
                say += f"\n   stopped at A={A:.2e}, error {err:.0e}"; break
            A /= factor; factor = factor ** 0.5; A *= factor; J = None; continue
        Y, V0, J = Y1, V1, J1
        W, _ = g.boundary_condition(Y); p = lambda q, at: float(np.interp(at, g.x, q))
        rows.append(dict(dtheta=dth, lam=lam, log_eps=log_eps, quart=quart, A=A, V0=V0, err=err, s_end=p(Y[1], 19), a_end=p(Y[0], 19), W_end=p(W, 19),
                         slope=p(np.log(Y[1]), 18) - p(np.log(Y[1]), 17), x=g.x.tolist(), s=Y[1].tolist(), a=Y[0].tolist()))
        say += "\n   A={A:.2e} V0={V0:+.4f}: s(e^19)={s_end:.4e} slope={slope:+.3f} a={a_end:.4f} |W|={W_end:.1e} err={err:.0e}".format(**rows[-1])
        A *= factor
    print(say + f"\n   [{time.time()-t0:.0f}s]", flush=True)
    return rows


if __name__ == "__main__":
    sets = dict(frozen=[(a, None, -4.0, 1.0) for a in (180., 90., 75., 45., 15.)] + [(45., None, -8.0, 1.0)],
                free=[(180., 1.0, -4.0, 1.0), (120., 1.0, -4.0, 1.0), (90., 1.0, -4.0, 1.0), (45., 1.0, -4.0, 1.0), (170., 1.0, -4.0, 1.0), (45., 1.0, -8.0, 1.0)])
    name = sys.argv[1]
    with ProcessPoolExecutor(6) as pool:
        (OUT / f"condensate_size_{name}.json").write_text(json.dumps(list(pool.map(follow, sets[name]))))
