"""Export the fixed saddle in sphere.py coordinates and check its paired-cap integrals."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legval

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'qedgn_endpoints_20261213'

# Evaluate the exact polynomial profiles away from the poles, in the north gauge.
def profiles(z,t):
    x=np.cos(t)
    r=np.sin(t/2)
    s=np.sin(t)
    A=z['A0']+z['q']*r*r
    mass=z['c']/s
    mu=np.zeros_like(x)
    if z['kind']=='end':
        a,b,u=np.split(np.array(z['coeff']),[z['P'],2*z['P']])
        A+=s*s*legval(x,a)
        mass=mass*np.cos(t/2)+r*legval(x,b)
        mu=legval(x,np.r_[-u.sum(),u])
        if 'fractional' in z:
            fa,fb,fu=z['fractional']
            ds,dg=z['dimensions']
            A+=s*s*fa*r**(dg-2)
            mass+=fb*r**(ds-1)
            mu+=fu*r**(dg-1)
    return A,mass,mu

# Compare against sphere.py itself and integrate the difference before removing equal caps.
def export():
    import sys
    sys.path.insert(0,str(SOURCE/'code'))
    import sphere
    dst=ROOT/'data'
    out={}
    for tag,file in [('D1','C/pure10.json'),('P7','B/pure7.json')]:
        src=SOURCE/'data'/file
        rec=json.loads(src.read_text())
        v=rec['settings']
        z=dict(kind='end',A0=.5,c=v['c'],q=v['q'],P=v['P'],coeff=rec['solution'],
               jfill=.5,fill=.25,source=file,sha256=hashlib.sha256(src.read_bytes()).hexdigest())
        out[tag]=z
        for n in (64,128,256):
            x,w=roots_legendre(n)
            t=np.arccos(x)
            a,b,u=profiles(z,t)
            A,M,U=sphere.profiles(t,z['c'],z['q'],z['P'],'end')
            y=np.r_[1.,z['coeff']]
            assert np.max(abs(np.array([a-y@A,b*np.sin(t)-y@M,u-y@U])))<1e-12
            z['I'+str(n)]=2*np.pi*w@(b*b-(z['c']/(2*np.sin(t/2)))**2)
            z['U'+str(n)]=2*np.pi*w@(u*u)
    for tag,c in [('DD',out['D1']['c']),('DD0',0.)]:
        out[tag]=dict(kind='line',A0=.5,c=c,q=0,P=0,coeff=[0],jfill=None,fill=0.)
    for Q in [0,1,2]:
        out['Q'+str(Q) if Q else '11']=dict(kind='bulk',A0=0,c=0.,q=-Q,P=0,coeff=[0],jfill=None,fill=.5 if Q else 0.)
    y=json.loads((ROOT.parent/'qed3_endpoint_families_20261216/data/C90_P14.json').read_text())['y']
    assert len(y)==28
    out['C90']=dict(kind='end',A0=.5,c=0.,q=-.5,P=14,coeff=y[:14]+[0.]*14+y[14:],jfill=.5,fill=.25)
    (dst/'saddles.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:out['D1'][k] for k in ['sha256','I128','I256','U256']})
if __name__=='__main__':
    export()
