"""Independent audit of the joint scalar extrapolation of the eight single cutoffs.

Use ordinary least squares on the total, not the total divided by L.
Project out one offset and one free linear slope per L using separate
orthonormal pairs. A single shared regression then determines 12 higher
coefficients for each side and taper. The pilot uses only r3q.
"""
import numpy as np
import pandas as pd
from c24_score import DATA,forecast

INDEX=['lg','side','x0','L']


# Solve a 49 by n_v grid. No model for the L dependence of its limit enters here.
def solve(values,predictions):
    L=values.index.to_numpy(dtype=float)
    np.testing.assert_array_equal(L,np.arange(4,16.01,.25))
    v=values.columns.to_numpy(dtype=float)
    assert v.size>=6 and np.isfinite(values).all().all()
    u=np.log(L/8)
    def design(v):
        t=L[:,None]/(v[None,:]+L[:,None]/4.)
        slope=L[:,None]*t
        A=np.stack([np.ones(t.shape),slope],axis=-1)
        B=np.stack([(L*u**j)[:,None]*t**k for k in (2,3,4) for j in range(4)],axis=-1)
        return A,B
    A,B=design(v)
    q,r=np.linalg.qr(A,mode='reduced')
    target=values.to_numpy()[:,:,None]
    def project(z):
        return z-q@(q.transpose(0,2,1)@z)
    y=project(target).ravel()
    z=project(B).reshape((-1,12))
    norm=np.linalg.norm(z,axis=0)
    b,_,rank,_=np.linalg.lstsq(z/norm,y,rcond=None)
    assert rank==12
    b=b/norm
    a=np.linalg.solve(r,q.transpose(0,2,1)@(target-B@b[:,None]))
    aout,bout=design(np.asarray(predictions))
    return a[:,0,0],(aout@a+bout@b[:,None])[:,:,0]


# Subtract at matching cutoffs before solving for the difference.
def long_input(t):
    t=t[t.key.str.startswith('S')].copy()
    t['Lambda_b']=t.key.str[1:].astype(int)
    if 'B-A' not in t.side.unique():
        idx=['lg','x0','L','Lambda_b']
        y=t.set_index(idx+['side']).full_b_ref
        g=(y.xs('B',level='side')-y.xs('A',level='side')).rename('full_b_ref')
        t=pd.concat([t,g.reset_index().assign(side='B-A')])
    return t.pivot(index=INDEX,columns='Lambda_b',values='full_b_ref')


# Predict the omitted highest cutoff before refitting on the entire grid.
def audit(t):
    y=long_input(t)
    assert list(y.columns)==[16,20,24,30,36,42,48,56]
    results=[]
    for (g,side,x),block in y.groupby(level=['lg','side','x0']):
        v=block.droplevel(['lg','side','x0'])
        _,pred=solve(v.drop(columns=56),[56.])
        estimate,_=solve(v,[56.])
        results.append(pd.DataFrame(dict(lg=g,side=side,x0=x,L=v.index,joint=estimate,
                    heldout56=v[56].to_numpy()-pred[:,0])))
    return pd.concat(results,ignore_index=True).set_index(INDEX).sort_index()


# Check all 72 predictions of the independent check from the seven older cutoffs.
def pilot():
    t=pd.read_csv(DATA/'c17_totals_r3q_lg20.csv')
    y=long_input(t)
    ref=forecast()
    errors=[]
    for (g,side,x),block in y.groupby(level=['lg','side','x0']):
        if side=='B-A':
            continue
        v=block.droplevel(['lg','side','x0'])
        _,pred=solve(v,[42.,48.,56.])
        q=pd.DataFrame(pred,index=v.index,columns=[42,48,56])
        r=ref.xs((side,x),level=('side','x0')).full_b_ref.unstack('Lambda_b')
        errors.extend(abs(q.loc[r.index]-r).to_numpy().ravel())
    print('frozen predictions',len(errors),'worst absolute difference',max(errors))
    assert len(errors)==72 and max(errors)<1.e-6


if __name__=='__main__':
    pilot()
