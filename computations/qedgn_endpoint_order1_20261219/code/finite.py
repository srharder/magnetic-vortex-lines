"""Tabulate signed finite-cutoff curves, final increments and broad numerical checks."""
import json,sys
from pathlib import Path
import numpy as np
from limits import series,angular_limit,outer,score,mask
from traces import LS,SHOULDERS

# Report finite traces and angular predictions in separate groups, keeping shoulders explicit.
def rows(Y,p,upper):
    out=[]
    cases=[('base',g,est) for g in (20,24,28) for est in ('R36','R42','R48','R56','X')]
    cases+=[('base',None,'X'),('angular',36,'R36')]
    if upper:
        cases.extend(('E360',g,'R%d'%i) for g in (24,28,None) for i in (48,56,64,72))
    for name,g,code in cases:
        U=Y(g,code,name=name) if g else angular_limit(Y,p,code,name=name)
        chosen=[8.,10.,12.,14.] if g==36 else [8.,10.,12.,14.,15.,16.]
        for t,y in enumerate(U):
            for i,x in enumerate(SHOULDERS):
                v=y[i,np.isin(LS,chosen)]
                out.append(dict(grid=name,g=g,estimator=code,trace='AB'[t],shoulder=x,
                                values=dict(zip(map(str,chosen),v)),last=float(v[-1]-v[-2])))
    return out

# Assess angular increments independently of the assumed fit and of the reserved 36 prediction.
def increments(Y):
    out={}
    for a,b,code in [(20,24,'X'),(24,28,'X'),(20,24,'R36'),(24,28,'R36'),(28,36,'R36')]:
        hi=14 if b==36 else 16
        out['%d_%d_%s'%(a,b,code)]=[
            dict(**score(x,mask(8,hi)),project=outer(x,8,hi)[0]) for x in Y(b,code)-Y(a,code)]
    return out

# Inspect all available signature-checked traces including omitted high azimuths at low degree.
def audit(source):
    test=[]
    with np.load(source/'tables.npz') as a:
        for k in a.files:
            if k.startswith('test:'):
                z=a[k]
                test.extend(z[np.isfinite(z).all(axis=1)])
    t=np.asarray(test)
    return dict(rows=len(test),temporal=t[:,0].min(),schur=t[:,1].min(),imaginary=t[:,2].max())

# Save direct last values from the signed archive before rendering the Markdown table.
def run(folder):
    params=json.loads((folder/'limits.json').read_text())
    Y,_,_=series(folder)
    out=dict(checks=audit(folder),angular=increments(Y),
             rows=rows(Y,params['angular_power'],'upper' in params))
    (folder/'finite.json').write_text(json.dumps(out,indent=1)+'\n')
    print(out['checks'])
    for case in out['rows']:
        if case['g']==28 and case['shoulder']==0 and case['trace']=='A':
            print(case['grid'],case['estimator'],np.round(list(case['values'].values()),7))
if __name__=='__main__':
    run(Path(sys.argv[1]))
