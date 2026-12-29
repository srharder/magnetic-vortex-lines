"""Select converged branches and write figure data and residuals for all cases."""
import csv,sys
from pathlib import Path
import numpy as np
from scan import cases
out=Path(__file__).resolve().parents[1]/'data'

def row(case,path):
    kind,lam,q,a,k,fine=case
    tag='_'.join(map(str,case))
    if fine==2:tag="hi_"+tag[:-1]+"0"
    if kind=="probe":a=.49
    ret=dict(tag=tag,kind=kind,lam=lam,q=q,alpha=a,k=k,fine=fine,status='missing')
    if path is None:return ret
    z=np.load(path)
    x=z['x']; A,S,U=z['Y']; ph=z['phase']/np.pi
    err=float(z['error'])
    ret['res']=err
    ret['status']='ok' if err<1.e-5 else 'failed'
    if err<1.e-5:
        (out/'profiles').mkdir(exist_ok=True)
        np.savez_compressed(out/'profiles'/(tag+'.npz'),**dict(z))
    i=np.argmin(abs(x-x[-1]+3))
    ret['netQ']=float((x[1]-x[0])*(z['src'][2,0]/2+sum(z['src'][2,1:-1])))
    ret.update(a=A[i],S=S[i],U=U[i],a_last=A[-1],S_last=S[-1],U_last=U[-1],peak=max(abs(S)),Q=max(abs(z['src'][2])),
               th0=ph[0,i]%2,th1=ph[-1,i]%2,level_drift=np.ptp(np.average(ph,weights=z['ph'][:,1],axis=0))/2,
               nodes=np.count_nonzero(np.diff(np.sign(S[abs(S)>.001]))))
    if 'eig' in z:ret['eig']=z['eig'][0]
    if kind in ['screen','turn']:
        from scipy.interpolate import CubicSpline
        from scipy.optimize import brentq
        if A[-1]<.25:ret['lambda_rs']=lam*np.exp(brentq(CubicSpline(x,A-.25),x[0],x[-1]))
    if kind in ['cloud','split','one','quarter','mix','broken','free']:
        target=abs(S[i])/2
        ix=np.where(abs(S)>=target)[0]
        if len(ix) and ix[0]>0:
            j=ix[0]
            ret['half']=np.exp(np.interp(target,abs(S[j-1:j+1]),x[j-1:j+1]))
    if kind=='tail':
        ret['tail']=-np.exp(x[-2])*k*S[-2]
        j=np.argmin(S)
        if S[j]<=-.31358558/2:ret['Mr_half']=k*np.exp(np.interp(-.31358558/2,S[j:],x[j:]))
    return ret

if __name__=='__main__':
    paths={}
    for d in sys.argv[1:]:
        for p in Path(d).rglob('*.npz'):
            if p.stem in paths:
                current=np.load(paths[p.stem])
                new=np.load(p)
                if 'error' not in new or current['error']<1e-5 or current['error']<new['error']:continue
            paths[p.stem]=p
    rows=[row(c,paths.get('_'.join(map(str,c)))) for c in cases()]
    for c in cases():
        if c[-1]!=0: continue
        tag='hi_'+'_'.join(map(str,c))
        if tag in paths:rows.append(row((*c[:-1],2),paths[tag]))
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(out/'flows.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator=chr(10))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(Counter(r['status'] for r in rows))
    print([r['tag'] for r in rows if r['status']=='failed'])
