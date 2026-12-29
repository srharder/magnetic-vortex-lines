"""Test profile truncation for the QED3 endpoint (eq:app-sphere-A).
This tests fit sensitivity only. No asymptotic exponent is assumed to be exact.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
BASE = Path(__file__).resolve().parents[1]

# Fit a constant plus one power on a selected P window.
def estimate(P,E,power):
    X = np.column_stack([np.ones_like(P),P**(-power)])
    beta = np.linalg.lstsq(X,E,rcond=None)[0]
    return dict(pmin=int(P[0]),power=power,limit=beta[0],residual=max(abs(X@beta-E)))

if __name__=='__main__':
    rows = [r for r in json.loads((BASE/'data/endpoint.json').read_text()) if r['alpha']==.3]
    P,E = np.array([(r['P'],r['cubic']) for r in rows]).T
    assert P[-1]==18 and max(abs(v) for r in rows for v in r['charge'])<1e-8
    tests = []
    for k in [0,2,3]:
        p = minimize_scalar(lambda t:estimate(P[k:],E[k:],t)['residual'],
                            bounds=(.3,3.),method='bounded').x
        for exponent in [1.,1.4,2.,p]:
            tests.append(estimate(P[k:],E[k:],exponent))
    out = dict(fits=tests,order_change=max(abs(r['quad']-r['cubic']) for r in rows),
               skip_change=max(abs(r['skip']-r['cubic']) for r in rows))
    (BASE/'data/profile_limit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(min(r['limit'] for r in tests),max(r['limit'] for r in tests),
          out['order_change'],out['skip_change'],tests[-1])
