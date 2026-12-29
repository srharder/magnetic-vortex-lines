"""Test local Gauss moments at the measurement cutoffs and report convergence.
At zero total charge, variations P_l - 1 measure the P_l moments directly.
"""
import json
from pathlib import Path
import numpy as np
from extrapolate import joint,summarize

def evaluate(rec):
    result=rec['result']
    a=rec['settings']
    P=a['P']
    ell=np.arange(1,P+1)*(2 if a['kind']=='def' else 1)
    g=-joint(result['L'],result['G'])[0][-P:]
    # At exact total filling the monopole harmonic is zero. The separate
    # charge estimate below tracks truncation effects in that assertion.
    coeff=np.zeros(ell[-1]+1)
    coeff[ell]=g*(2*ell+1)/(4*np.pi)
    rho=np.polynomial.legendre.legval(np.linspace(-1.,1.,2001),coeff)
    fit=summarize(rec)
    return dict(P=P,ell=ell.tolist(),charge_fit=fit['charge'],
                max_moment=float(max(abs(g))),moments=g.tolist(),
                rms_resolved=float(np.sqrt(np.sum(g**2*(2*ell+1)))/(4*np.pi)),
                max_resolved_sampled=float(max(abs(rho))),
                held_out=rec['extra_moments'][-1],
                max_held=float(max(abs(x) for x in rec['extra_moments'][-1])),
                intercept=fit['value'])

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'data'
    out={}
    for stage in ('B','C'):
        for file in sorted((root/stage).glob('*.json')):
            out[file.stem]=evaluate(json.loads(file.read_text()))
    print(json.dumps(out,indent=2))
