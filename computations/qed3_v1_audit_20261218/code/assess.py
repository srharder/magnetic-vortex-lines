"""Extrapolate the traces and compare only finished predictions to the stored tables of qed3_orbit_space_20261007."""
import json
import numpy as np
from pathlib import Path
from bubbles import kernels,pi

data=Path(__file__).resolve().parents[1]/'data'
old=data.parents[1]/'qed3_orbit_space_20261007/data/data'

# Matrix columns are observables and rows are cutoffs.
def extract(name):
    a=json.loads((data/(name+'.json')).read_text())
    rows=a['sequence']
    R=np.array([r['R'] for r in rows])
    v=np.array([sum(r['vac']) for r in rows])
    parts=np.array([r['parts'] for r in rows])
    f=parts.sum(axis=2)
    coeff=8*pi*np.array([f[:,1,1:].sum(axis=1),-f[:,0,2],f[:,0,1:].sum(axis=1)]).T
    obs=np.column_stack((v,f.reshape(len(R),9),coeff,parts[:,1,:,0],[r['first'] for r in rows]))
    return R,obs

# Extrapolate in 1/R with either free leading term or the short-distance analytic coefficient.
def fit(name,start,degree,fixed=False):
    R,obs=extract(name)
    t=R>=start
    A=(32/pi**5)*np.array([0,0,1,0,1,1,0,0,1,0,8*pi,0,8*pi,0,1,0,0,0])
    powers=[0]+list(range(2 if fixed else 1,degree+1))
    X=np.column_stack([(40/R)**k for k in powers])
    if fixed:
        obs+=A[None,:]/R[:,None]
    c=np.linalg.lstsq(X[t],obs[t],rcond=None)[0]
    return c[0]

# Compare nonzero-spin elements on the support used by qed3_orbit_space_20261007.
def compare():
    z=np.load(old/'ell_half_M40.npz')
    idx=z['nu']<=15
    p=z['nu'][idx]
    B,E,M,h,g,S,_=kernels(p,24,J=28,D=20,n=14,step=.17,umax=68.,tol=1e-12)
    parts=dict(K_bb=B[:,1:],k_B=E[:,1:],c_mix=M[:,1:],c_contact=h[None,1:],
               r=M[:,1:]**2/(B[:,1:]*E[:,1:]*(.25+p[:,None]**2)))
    out={}
    for k,v in parts.items():
        prev=abs(z[k][:24,idx].T)
        shift=abs(prev-v)
        i,l=np.unravel_index(shift.argmax(),shift.shape)
        out[k]=dict(max_abs=shift.max(),ell=int(l+1),p=p[i],max_rel=(shift/v).max(),
                    old_first=prev[0,0],new_first=v[0,0])
    zero=np.load(old/'ell0_dense.npz')
    idx=zero['nu']<=20
    b,e,*_=kernels(zero['nu'][idx],0,J=28,D=20,n=14,step=.17,umax=68.,tol=1e-12)
    out['K_std0']=np.max(abs(b[:,0]-zero['K_std'][idx]))
    out['K_E0']=np.max(abs(e[:,0]-zero['k_B'][idx]))
    out['zero_argmax_p']=[zero['nu'][idx][np.argmax(abs(q[:,0]-zero[k][idx]))]
                          for q,k in [(b,'K_std'),(e,'k_B')]]
    out['odd10']=np.max(abs(g[1:11]-json.loads((old/'f1_summary.json').read_text())['Rhat']))
    return out

# Keep the error estimates as sensitivity envelopes, with explicit floors for roundoff.
def report():
    labels='absolute_bal f_bal fx_bal fy_bal f_uni fx_uni fy_uni f_edge fx_edge fy_edge adj block C ell0 principal harmonic p1 h1'.split()
    central=fit('joint',24,4,True)
    variants={name:fit(name,24,4,True) for name in ['grid','fine','channel','offset']}
    tail=[fit(name,cut,k,fixed) for name in ['joint','offset'] for cut in (16,24,32,40)
          for k in (3,4) for fixed in (True,False)]
    spread={k:abs(v-central) for k,v in variants.items()}
    spread['tail']=np.max(abs(np.array(tail)-central),axis=0)
    prev=json.loads((old/'f1_results.json').read_text())
    oldobs=np.array([0.,*prev['grad_balanced'],prev['f1_sym'],*prev['grad_sym'],
                     prev['f1_T_threshold'],*prev['grad_T_threshold']])
    result=dict(values=dict(zip(labels,central)),sensitivities={k:dict(zip(labels,v)) for k,v in spread.items()},
                old=dict(zip(labels[1:10],oldobs)),shifts=dict(zip(labels[1:10],central[1:10]-oldobs)),
                absolute=(central[0]+central[[1,4,7]]).tolist(),matrix=compare())
    (data/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    for i,label in enumerate(labels):
        print('%14s %.10f'% (label,central[i]),*(f'{v[i]:.1e}' for v in spread.values()))
    print(result['absolute'],result['matrix'])

if __name__=='__main__':
    report()
