"""Independent heat-kernel prediction for the logarithmic cutoff term.
Compare unconstrained fits with a fit at fixed local coefficient.
"""
import numpy as np
from pathlib import Path
import sys,json
from extrapolate import joint

def prediction(rec):
    a=rec['settings']
    u=rec['result']
    c=a['c']
    z=sum(u['y'][a['P']:2*a['P']])
    d=z/2-c/8 if a['kind']=='end' else 2*z
    predicted=c*(1-2*c*c)*d/(2*np.sqrt(np.pi))
    x=1/np.asarray(u['L'])
    E=np.asarray(u['E'])
    term=-np.array([x*np.log(x),x*(2*np.log(x)+1)])
    design=np.array([np.r_[x**k,(k+1)*x**k] for k in range(4)]+[term.ravel()]).T
    b=np.linalg.lstsq(design,E.ravel(),rcond=None)[0]
    adjusted=E-predicted*term
    value,err=joint(u['L'],adjusted,logs=False)
    return dict(local=predicted,fitted=b[-1],fixed_value=value,free_value=b[0],
                delta=value-b[0],fixed_residual=err)

if __name__=='__main__':
    out={}
    for file in sorted(Path(sys.argv[1]).glob('*.json')):
        rec=json.loads(file.read_text())
        if 'settings' in rec and rec['settings']['c'] and rec['settings']['kind'] in ('end','def'):
            out[file.stem]=prediction(rec)
    print(json.dumps(out,indent=2,default=float))
