"""Production runs.  centre: m_3 r1 large -> dtheta = pi; finite mass -> phases pi -+ dtheta/2, for which the electric potential vanishes by CT."""
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from tube_flow import TubeGrid, S0

OUT = Path(__file__).resolve().parents[1] / "data"


# One run; frozen solution first, then (lam given) the holonomy is released
def run(job):
    t = time.time()
    d = np.deg2rad(job["dtheta"])
    kw = dict(quart=job["quart"], xmax=job.get("xmax", 14.0), h=job.get("h", 0.25), K=job.get("K", 16), pad=8.0)
    g = TubeGrid(d, job["log_eps"], job["log_eps"] - 2, job["V0"], centre=(np.pi - d/2, np.pi + d/2), lam=job["lam"] or 1.0, **kw)
    Y, _ = g.local_start()
    Y, res = g.solve(Y, ids=(1,))
    frozen_end = float(Y[1, -1])
    if job["lam"]:
        Y, res = g.solve(Y, ids=(0, 1), tol=1e-8, maxit=80)
    W, V = g.boundary_condition(Y)
    i = int(np.argmin(abs(g.x - job["log_eps"])))
    out = dict(job, res=res, s_eps=float(Y[1, i]), s_max=float(Y[1].max()), s_end=float(Y[1, -1]), s_end_frozen=frozen_end, a_end=float(Y[0, -1]),
               a_dev=float(np.abs(Y[0] - .5).max()), W_eps=float(W[i]), W_end=float(W[-1]), seconds=time.time() - t,
               x=g.x.tolist(), s=Y[1].tolist(), a=Y[0].tolist(), W=W.tolist())
    print("dth={dtheta:5.1f} lam={lam} quart={quart} log_eps={log_eps} V0={V0}: res={res:.1e} s(eps)={s_eps:.3f} smax={s_max:.3f} s(end)={s_end:.5f} [frozen {s_end_frozen:.5f}] "
          "a(end)={a_end:.5f} max|a-1/2|={a_dev:.4f} |W|(eps)={W_eps:.1e} |W|(end)={W_end:.1e} {seconds:.0f}s".format(**out), flush=True)
    return out


if __name__ == "__main__":
    base = dict(dtheta=180., lam=None, quart=1.0, log_eps=-4.0, V0=6.0)
    jobs = [dict(base, **c) for c in (
        {}, dict(V0=2.), dict(V0=15.), dict(quart=10., V0=15.), dict(quart=0.2, K=24), dict(log_eps=-8.0), dict(log_eps=-12.0), dict(h=0.125),
        dict(dtheta=90.), dict(dtheta=45.), dict(dtheta=15.), dict(dtheta=5.), dict(dtheta=15., V0=2.), dict(dtheta=0.), dict(dtheta=0., V0=2.),
        dict(dtheta=0., V0=2., quart=10.), dict(dtheta=15., V0=2., quart=10.),
        *[dict(dtheta=a, lam=l) for a in (90., 45., 15.) for l in (0.1, 1., 10., 100.)],
        *[dict(dtheta=0., lam=l) for l in (0.1, 1., 10.)])]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(run, jobs))
    (OUT / "production.json").write_text(json.dumps(results))
