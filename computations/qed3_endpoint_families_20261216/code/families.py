"""Endpoint dimensions of the pi-flux lines of QED3 with two boundary phases.

Extends sphere.py of qedgn_endpoints_20261213 (Jacobi basis on the pierced sphere) to lines on which
half of the flavors have the boundary phase b1 and half b2 at the puncture:
  C-family at angle t:  (t, pi-t)      T-family at angle t:  (-t, pi-t)   (in the solver, minus these phases)
t = 90 degrees in the C-family is L[pi/2]; t = 0 is L[(0)^{N_f/2},(pi)^{N_f/2}].
Run: python families.py C 45 7        (family, angle in degrees, number of profile functions P)
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import sys, json, time, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.optimize import root
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'qedgn_endpoints_20261213'/'code'))
import sphere
from sphere import Problem, pi
from extrapolate import joint


def phases_and_filling(family,angle):
    """Boundary phases (solver convention) with weights and fillings of the central level of j=1/2."""
    t=np.radians(angle)
    first=-t if family=='C' else t
    second=-(pi-t)
    total=-(first+second)/2/(2*pi)      # charge per flavor that Gauss's law asks to be filled in
    return [(first,.5,0.),(second,.5,2*total)]


class FamilyProblem(Problem):
    """Once-pierced sphere with zero mass and two groups of flavors."""
    def __init__(self,family,angle,P,L,scale=5.3,extra=12,pool=None):
        super().__init__('end',0.,-.5,P,L,0.,scale,extra,pool)
        items=[]
        for args,weight,occupation in self.items:
            if args[0]!=.5:
                items.append((args,weight,occupation))
                continue
            for phase,group_weight,filling in phases_and_filling(family,angle):
                items.append((args[:7]+(phase,),group_weight,filling))
        self.items=items


def fit(L,values,degree=2):
    """Constant term of a polynomial fit in 1/Lambda."""
    return np.polynomial.polynomial.polyfit(1/np.asarray(L,float),values,degree)[0]


def solve(family,angle,P,L,pool,seed=None):
    """Find the profile at which the cutoff-extrapolated gradient vanishes."""
    problem=FamilyProblem(family,angle,P,L,scale=5.1,extra=18,pool=pool)
    start=np.zeros(problem.n)
    if seed is not None:
        old=np.asarray(seed).reshape(2,-1)
        start.reshape(2,P)[:,:old.shape[1]]=old
    equations=lambda y: fit(L,problem.run(y)[2][0])
    result=root(equations,start,method='hybr',options=dict(eps=1e-10,xtol=2e-6))
    return result.x,float(np.max(np.abs(result.fun))),int(result.nfev)


def measure(family,angle,P,L,y,pool):
    """Energies, charge and levels at the solved profile for a range of cutoffs."""
    problem=FamilyProblem(family,angle,P,L,scale=5.3,extra=24,pool=pool)
    E,Q,G,levels=problem.run(y)
    value,residual=joint(L,E,logs=False)
    return dict(L=list(L),E=E.tolist(),charge=Q.tolist(),joint=float(value),joint_residual=float(residual),
                joint_log=float(joint(L,E)[0]),primitive=float(fit(L,E[0])),multiplicative=float(fit(L,E[1])),
                primitive_skip=float(fit(L[1:],E[0,1:])),charge_limit=float(fit(L,Q)),
                gradient=float(np.max(np.abs(fit(L,G[0])))),levels=[r for r in levels if r[0]==.5])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('family'); parser.add_argument('angle',type=float); parser.add_argument('P',type=int)
    parser.add_argument('--jobs',type=int,default=6); parser.add_argument('--seed'); parser.add_argument('--out',default='.')
    parser.add_argument('--solve',type=int,nargs='+',default=[8,10,12,14,16])
    parser.add_argument('--measure',type=int,nargs='+',default=[12,16,20,24,28,32])
    a=parser.parse_args()
    begin=time.time()
    with ThreadPoolExecutor(a.jobs) as pool:
        seed=json.load(open(a.seed))['y'] if a.seed else None
        y,residual,calls=solve(a.family,a.angle,a.P,a.solve,pool,seed)
        record=dict(settings=vars(a),y=y.tolist(),residual=residual,calls=calls,
                    phases=phases_and_filling(a.family,a.angle),**measure(a.family,a.angle,a.P,a.measure,y,pool))
    record['seconds']=time.time()-begin
    name=f'{a.family}{a.angle:g}_P{a.P}'
    Path(a.out,name+'.json').write_text(json.dumps(record,indent=1,default=float))
    print(name,'E/N_f %.6f (log fit %.6f, primitive %.6f, multiplicative %.6f)'%(record['joint'],record['joint_log'],record['primitive'],record['multiplicative']),
          'charge %.1e'%record['charge_limit'],'residual %.1e'%residual,'levels',[[round(v,4) for v in r[2:6]] for r in record['levels']],'%.0f s'%record['seconds'],flush=True)
