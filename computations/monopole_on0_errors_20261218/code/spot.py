"""Test transverse projection, zero-flux normalization and low partial
waves at distinct frequencies with a modest local shell cutoff.
"""
import sys,json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base.parent/'hyqed_mirror_endpoint_20261009/code/common'))
import hyqed_determinant as hd

# Evaluate diagonal logs at positive frequencies and the Ward identity before taking logs.
def sample(q,l,w,J):
    result={}
    for k in ('gn','pair','gauge'):
        engine=hd.SO3Kernels(q,J,12,k)
        _,K=engine.kernel(l,w,alpha=hd.ALPHA_EXACT)
        if k=='gauge':
            t,e,b=[K[s,s] for s in ('tau','E','B')]
            result['E']=(t+e).real.tolist()
            result['B']=b.real.tolist()
            result['ward']=float(np.max(abs(t*w**2-e*l*(l+1))/abs((t+e)*(w**2+l*(l+1)))))
            result['det']=float(np.max(abs(t*e-K['tau','E']*K['E','tau'])/abs(t+e)**2))
        else:
            s='D' if k=='gn' else 'P'
            result[s]=K[s,s].real.tolist()
    if q==0:
        result['vac_error']=max(float(np.max(abs(result[k]/f(l,w)-1)))
                                for k,f in zip('EBDP',(hd.vac_KE,hd.vac_KB,hd.vac_D,hd.vac_D)))
    return result

if __name__=='__main__':
    w=np.array([.125,1.,3.5])
    results={'omega':w.tolist()}
    for q in range(5):
        l=max(1,q)
        row=results[f'{q}_{l}']={J:sample(q,l,w,J) for J in (80,120)}
        row['max_change']=max(float(np.max(abs(np.array(row[80][k])/row[120][k]-1))) for k in 'EBDP')
        print(q,row[120]['ward'],row[120]['det'],row[120].get('vac_error'),row['max_change'],flush=True)
    (base/'data/spot.json').write_text(json.dumps(results,indent=1)+'\n')
