"""Compute critical masses, symmetric profiles and massless screening radii."""
import time
from scipy.optimize import brentq
import numpy as np
from radial import Grid

RATIOS = [0,.01,.1,1,10,100,1000,10000,np.inf]


# Locate a zero from the stable side, tracking the lowest eigenvalue.
def threshold(grid, ratio):
    x = grid.initial(ratio)
    history = []
    # Solve the gap equation at each trial mass before testing the gauge block.
    def lowest(logm):
        nonlocal x
        mass = np.exp(logm)
        x,H,norm,it = grid.solve(ratio,mass,x,True)
        ev,_ = grid.spectrum(H)
        history.append([mass,ev[0],ev[1],norm,it])
        return ev[0]
    root = brentq(lowest, np.log(3e-5), np.log(.006), xtol=1.e-9)
    lowest(root)
    return np.exp(root), x, history


# Identify the two limits explicitly in the CSV.
def label(ratio):
    return f"{ratio:g}"


# Assemble the fixed-aspect sequences and independent numerical checks.
def cases():
    for ratio in RATIOS:
        if ratio in (0,np.inf):
            sizes = [24,32,40,48,64,72,96,192]
        elif ratio in (1,100):
            sizes = [24,48,96,192]
        else:
            sizes = [24,48,72,96]
        for n in sizes:
            yield 'series',ratio,Grid(4.8/n,n,pad=6 if n in (32,40,64) else 5)
        yield 'box',ratio,Grid(outer=22)
        if ratio in (0,1,100,np.inf):
            yield 'pad',ratio,Grid(pad=8)
            yield 'quad',ratio,Grid(step=.2)
            yield 'tube',ratio,Grid(core=-6)
        if ratio in (0,np.inf):
            for h,n in [(.2,36),(.2,48),(.1,24),(.1,72),(.05,144)]:
                yield 'spacing',ratio,Grid(h,n)
            yield 'finebox',ratio,Grid(.05,96,outer=18)


# Save the massless screened solution and the symmetric saddle at the threshold.
def compute(grid, ratio, tag):
    import time
    t=time.monotonic()
    mass,x,hist=threshold(grid,ratio)
    _,H=grid.system(ratio,mass,x,True)
    ev,modes=grid.spectrum(H)
    vec=modes[:,0].copy()
    vec /= vec[-1]
    checks=[]
    for frac in [.99999,1.00001]:
        _,H1,norm,_=grid.solve(ratio,mass*frac,x,True)
        checks.append(grid.spectrum(H1)[0][0])
    assert checks[0]<0<checks[1] and ev[1]>0 and abs(ev[0])<1.e-6
    center=4.65+.3*np.log1p(min(ratio,1200))
    y,Hs,err,it=grid.solve(ratio,0,grid.initial(ratio,center))
    rs=grid.radius(y)
    evs=grid.stability(Hs)[0][0]
    assert evs>0 and abs(y[-1]+.5)<.01
    key=f"{tag}_{label(ratio)}_{grid.n}_{grid.h:.5g}"
    row=[key,tag,label(ratio),*grid.args,mass,rs,mass*rs,*checks,ev[0],ev[1],hist[-1][3],err,evs]
    data={key+'_rho':grid.rho,key+'_sigma_c':x[:-grid.size],key+'_soft':vec,
          key+'_sigma_0':y[:-grid.size],key+'_a_0':.5+y[-grid.size:],key+'_search':np.array(hist)}
    print(key, 'mc/λ=%.9g λrs=%.8g mc rs=%.6g elapsed=%.1fs'%(mass,rs,mass*rs,time.monotonic()-t),flush=True)
    return row,data


# Checkpoint each case and merge in canonical order, allowing interrupted runs to resume.
def run(out, select):
    import csv
    out.mkdir(exist_ok=True,parents=True)
    tmp=out/'cache'
    tmp.mkdir(exist_ok=True)
    files=[]
    for tag,ratio,grid in cases():
        if select and label(ratio) not in select:
            continue
        cache=tmp/f"{tag}_{label(ratio)}_{grid.n}_{grid.h:.5g}.npz"
        if not cache.exists():
            row,data=compute(grid,ratio,tag)
            np.savez_compressed(tmp/'last.npz',row=np.array(row),**data)
            (tmp/'last.npz').replace(cache)
        files.append(cache)
    profiles={}
    with (out/'thresholds.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('key tag ratio h n core outer pad step mc rs product below above zero next gap_res rs_res rs_eig'.split())
        for file in files:
            with np.load(file) as d:
                writer.writerow(d['row'])
                profiles.update({name:d[name] for name in d.files if name!='row'})
    np.savez_compressed(out/'profiles.npz',**profiles)


if __name__=='__main__':
    import sys
    from pathlib import Path
    run(Path(sys.argv[1]),sys.argv[2:])
