"""Continue stable lower-holonomy solutions from zero mass through the Coulomb phase."""
import csv
from pathlib import Path
import sys
import numpy as np
from scan import Grid, RATIOS, threshold

FRACTIONS = [0,.0007,.001,.002,.004,.007,.01,.015,.023,.035,.05,.075,.1,.15,.2,.25,
             .3,.4,.5,.6,.7,.8,.875,.925,.95,.975,.99,.995,.999]


# Step toward the pitchfork from the broken side and check the reduced Hessian.
def branch(ratio,outer):
    grid=Grid(outer=outer)
    mc,_,_=threshold(grid,ratio)
    x=grid.initial(ratio,4.65+.3*np.log1p(min(ratio,1200)))
    profiles=[]
    rows=[]
    for f in FRACTIONS:
        x,H,norm,it=grid.solve(ratio,f*mc,x,tol=2.e-11)
        val=grid.stability(H)[0][0]
        alpha=.5+x[-1]
        assert val>0 and alpha<.499 and alpha>-.001
        profiles.append(x)
        rows.append([ratio,outer,mc,f,f*mc,alpha,(.5-alpha)/np.sqrt(1-f),norm,val])
    return np.array(rows),np.array(profiles)


# Sample the main strip every quarter decade and compare two outer boundaries.
def run(out):
    out.mkdir(exist_ok=True,parents=True)
    tmp=out/'branches_cache'
    tmp.mkdir(exist_ok=True)
    profiles={}
    ratios=[0.,*np.logspace(-2.75,4.75,31),np.inf]
    with (out/'branches.csv').open('w') as handle:
        writer=csv.writer(handle,lineterminator='\n')
        writer.writerow('ratio outer mc fraction m alpha amplitude residual lowest'.split())
        for outer in [22,18]:
            for i,ratio in enumerate(ratios):
                if outer==18 and ratio not in RATIOS:
                    continue
                key=f"L{outer}_i{i}"
                file=tmp/(key+'.npz')
                if not file.exists():
                    rows,x=branch(ratio,outer)
                    np.savez_compressed(tmp/'last.npz',rows=rows,x=x)
                    (tmp/'last.npz').replace(file)
                with np.load(file) as d:
                    writer.writerows(d['rows'])
                    profiles[key]=d['x']
                    print(key,ratio,d['rows'][-1,5:7],flush=True)
    np.savez_compressed(out/'broken.npz',**profiles)


if __name__=='__main__':
    run(Path(sys.argv[1]))
