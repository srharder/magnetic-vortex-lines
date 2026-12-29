"""Rebuild Appendix C.3 kernels from the Nambu spinor sum, without stored kernels."""
import sys
import json
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE.parents[1]/'src'))
from adar_piflux.hyqed_paired import scan

# At each resolution check the constant phase and amplitude against the gap equation.
def compute(smin,smax,radial,spinor,tail):
    x = scan(smin=smin,smax=smax,radial_order=radial,spinor_order=spinor,tail=tail,nu=[0.])
    return dict(smin=smin,smax=smax,radial=radial,spinor=spinor,tail=tail,
                saddle=x['d'],amplitude=x['kernels'][0,0],photon=x['kernels'][2,0],
                amplitude_error=x['constant_kernels'][0]-x['constant_amplitude_exact'],
                phase_error=x['constant_kernels'][1]-x['constant_phase_exact'])

if __name__=='__main__':
    rows=[]
    for args in [(.005,20,96,256,18),(.0025,24,144,384,22),(.00125,32,200,512,24),
                 (.000625,40,240,640,26)]:
        rows.append(compute(*args))
        print(rows[-1],flush=True)
        (BASE/'data/paired.json').write_text(json.dumps(rows,indent=2)+'\n')
