"""Reassemble the regulated trace before extrapolating. The fit uses
neither the analytic reference intercept nor a split extrapolation.
Use the broader taper x0=.3 to suppress sharp edge oscillations.
"""
from reference import mono_ref,base
from results import load
from extrapolation_audit import I1
import json
import numpy as np

# Form the original charged log determinant minus its vacuum at identical L.
def combined(Q,run,starts,numerical_vacuum=False):
    d=load(f'direct_{run}_{Q}.json')
    p=load('results.json')[str(Q)]['P']['value']
    L=np.array(d['L'])
    take=L>=min(starts)
    L=L[take]
    R=mono_ref(Q,L,[.3],ng=48)[0]
    V=np.array(d['pair']['0.3'])[take]+R
    if numerical_vacuum:
        # At Q=0 the relative scalar determinant should vanish. Its residual
        # measures common shell truncation error in the large-L experiment.
        V-=np.array(load(f'direct_{run}_0.json')['pair']['0.3'])[take]
    c_log=Q**2*I1(.3)/(6*np.pi)
    fits=[]
    for lo in starts:
        sel=L>=lo
        u=lo/L[sel]
        y=V[sel]
        for powers in ((1,),(1,2),(1,3)):
            X=np.stack([np.ones(len(u)),u*np.log(u),*[u**k for k in powers]],axis=1)
            c=np.linalg.lstsq(X,y,rcond=None)[0]
            fits.append(dict(lo=lo,powers=powers,value=c[0],shift=c[0]-p,residual=max(abs(y-X@c)),
                             fitted_log=-lo*c[1]))
        X=np.stack([np.ones(len(u)),u],axis=1)
        corrected=y-c_log*np.log(L[sel])/L[sel]
        c=np.linalg.lstsq(X,corrected,rcond=None)[0]
        fits.append(dict(lo=lo,powers=[1],value=c[0],shift=c[0]-p,residual=max(abs(corrected-X@c)),
                         fixed_log=c_log))
    return dict(L=L.tolist(),reference=R.tolist(),combined=V.tolist(),fits=fits)

if __name__=='__main__':
    d={}
    for run,starts in [('800_120_12',(48,60,72,84)),('1100_208_8',(96,112,128,144))]:
        d[run]={}
        for Q in range(1,5):
            r=d[run][Q]=combined(Q,run,starts)
            print(run,Q,*['%.1f'%(f['shift']*1.e6) for f in r['fits']])
    control=d['numerical_vacuum']={}
    for Q in range(1,5):
        r=control[Q]=combined(Q,'1100_208_8',(96,112,128,144),True)
        print('matched',Q,*['%.1f'%(f['shift']*1.e6) for f in r['fits']])
    (base/'data/combined.json').write_text(json.dumps(d,indent=1)+'\n')
