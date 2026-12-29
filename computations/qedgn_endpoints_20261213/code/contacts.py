"""Recompute the mass and electric contact integrals separately in polar angle.
Simpson quadrature is independent of the Gauss quadrature used in the solver.
"""
import numpy as np
from scipy.integrate import simpson
import json
from pathlib import Path
from sphere import profiles

def split(rec,n):
    args=rec['settings']
    c=args['c']
    theta=np.linspace(0.,np.pi,n+1)
    _,M,U=profiles(theta,c,args['q'],args['P'],args['kind'])
    y=np.r_[1.,rec['result']['y']]
    m=y@M
    u=y@U
    z=np.zeros_like(m)
    z[1:-1]=((m-M[0])*(m+M[0]))[1:-1]/np.sin(theta[1:-1])
    # Delta mass is finite after folding the two endpoint caps.
    return 2*np.pi*np.array([simpson(z,x=theta),simpson(u**2*np.sin(theta),x=theta)])

if __name__=='__main__':
    base=Path(__file__).resolve().parents[1]/'data'
    result={}
    for stage in ['B','C']:
        for path in (base/stage).glob('*.json'):
            rec=json.loads(path.read_text())
            coarse=split(rec,1024)
            m,u=split(rec,2048)
            err=abs((m-u)/(2*np.pi)-rec['result']['ct_integral'])
            assert err<1.e-6
            result[path.stem]=dict(delta_mass=m,electric=u,
                refinement_change=max(abs(coarse-[m,u])),difference_error=err)
    print(json.dumps(result,sort_keys=True,indent=2,default=float))
