"""Check the plotted contours by solving again at their interpolated masses."""
from pathlib import Path
import csv
import sys
import numpy as np
from radial import Grid
from make_figure import field, ordinate, LEVELS


# Evaluate the full system a second time with finer frequency quadrature.
def solve_level(rows,states,grid,ratio,mass):
    nearest=np.argmin(np.abs(rows['m']-mass))
    x,H,res,_=grid.solve(ratio,mass,states[nearest],tol=2e-11)
    # Charge conjugation negates a-1/2 and leaves the auxiliary field unchanged.
    partner=x.copy()
    partner[-grid.size:]*=-1
    grad=grid.system(ratio,mass,partner,order=0)[0]
    w=np.r_[grid.sweight[:len(x)-grid.size],grid.aweight]
    partner_res=max(abs(grad/w))
    # Compare the analytic mixed Hessian to a directional derivative in the interior.
    idx=np.arange(len(x))
    delta=np.sin(.42*idx)+np.cos(.13*idx)
    delta[-grid.size:]*=np.exp(-.1*(grid.rho-5)**2)
    eps=2.e-6
    plus=grid.system(ratio,mass,x+eps*delta,order=0)[0]
    minus=grid.system(ratio,mass,x-eps*delta,order=0)[0]
    pred=H@delta
    err=np.linalg.norm(((plus-minus)/(2*eps)-pred)/w)/np.linalg.norm(pred/w)
    return .5+x[-1],res,partner_res,err


# Check all three contours and the near-threshold scaling on each marked row.
def run(folder):
    data=np.genfromtxt(folder/'branches.csv',delimiter=',',names=True)
    full=data[data['outer']==22]
    checks=data[data['outer']==18]
    grid=Grid(outer=22,step=.2)
    with np.load(folder/'broken.npz') as archive,(folder/'audit.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('ratio level m alpha delta residual partner_res hessian_error'.split())
        for i,u in enumerate(np.unique(full['ratio'])):
            if u not in checks['ratio']:
                continue
            rows=full[full['ratio']==u]
            states=archive[f'L22_i{i}']
            assert np.max(abs(.5+states[:,-1]-rows['alpha']))<1.e-12
            _,_,paths,_=field(full,np.array([ordinate(u)]))
            for level,m in zip(LEVELS,10**paths[0]):
                alpha,res,partner,err=solve_level(rows,states,grid,u,m)
                out.writerow([u,level,m,alpha,alpha-level,res,partner,err])
            change=abs(rows['amplitude'][-1]/rows['amplitude'][-2]-1)
            other=checks[checks['ratio']==u]
            diff=abs(rows['alpha']-other['alpha'])
            print('%g amplitude drift %.3g box drift %.3g positive mass %.3g'%(u,change,max(diff),max(diff[1:])))


if __name__=='__main__':
    run(Path(sys.argv[1]))
