"""Fit of the pure line L[+-pi/2] with a (log L)/L tail of fixed coefficient.
Requires two independent pole results. No read or write of the original fit files
except for comparison with the sensitivity budget of limits.py.
"""
from limits import (np,DATA,json,argparse,roots_legendre,hd,L,X0,mask,load,
                    central,angular,extend,matrices,intercept,outer,moment,T)

# B is minus the derivative of m_k/L^k at k=1; the analytic upper integral is one.
def logarithmic_moment():
    x,w=roots_legendre(320)
    u=(1+x)/2
    n=np.array([1+w@((1-hd.taper(u*u,x0))*np.log(u)*u**-2)/2 for x0 in X0])
    return (moment(1.)[:,None]*np.log(L)+n[:,None])/L

# This fit uses column normalization and a singular value decomposition.
def scaled_fit(curve,columns,select=None):
    sel=mask() if select is None else select
    X=np.column_stack([c[sel] for c in columns])
    scale=np.linalg.norm(X,axis=0)
    U,s,V=np.linalg.svd(X/scale,full_matrices=False)
    rank=int((s>s[0]*np.finfo(float).eps*max(X.shape)).sum())
    assert rank==len(columns)
    P=(V.T/s)@U.T/scale[:,None]
    c=curve[:,sel]@P.T
    resid=curve[:,sel]-c@X.T
    return dict(coeff=c,rank=rank,condition=s[0]/s[-1],projection_norm=abs(P[0]).sum(),
                rms=np.sqrt((resid**2).mean(axis=1)))

# Preserve failures from the original analysis when testing the fixed subtraction.
def analyze(b2,ub2):
    lead=json.loads((DATA/'pole_limit.json').read_text())
    b1=lead['s540']['2']['windows'][0]['b']
    u1=lead['variations']
    b=(b1+b2)/2
    ub=max(abs(b1-b2),abs(u1['s420']),u1['interval'],u1['regulator'],ub2)
    B=logarithmic_moment()
    PB=intercept(np.array([B]))[0]
    assert abs(PB-.08133446)<1e-7
    assert abs(PB)*ub<=.0005
    S=load('pri',90)
    S.update(load('ang',90))
    X=central(S)
    p=angular(S,X)['p']
    curve=extend(X,p)
    previous=json.loads((DATA/'fit90.json').read_text())
    assert np.max(abs(intercept(curve)-previous['outer']['fit']))<1e-10
    M1,M3=[moment(k)[:,None]/L**k for k in (1.,3.)]
    ones=np.ones_like(B)
    free=[scaled_fit(curve,terms) for terms in ([ones,M1,B],[ones,M1,B,M3])]
    corrected=curve-b*B
    fixed=scaled_fit(corrected,[ones,M1,M3])
    base=fixed['coeff'][:,0]
    z=outer(corrected)
    assert np.max(abs(z['fit']-base))<1e-10
    signs={}
    for key,mult in (('positive',1.),('null',0.),('negative',-1.)):
        target=mult*b
        signs[key]=dict(intercept=intercept(curve-target*B),
                        discrepancy=np.array([PB*(f['coeff'][:,2]-target) for f in free]))
    bcheck=abs(signs['positive']['discrepancy']).max()
    fcheck=max(abs(f['coeff'][:,0]-base).max() for f in free)
    shifts={k:intercept(extend(central(load(k,90)),p)-b*B)-base
            for k in ('p10','e252','e320','gl6','gl8','res','c252','c280') if (DATA/(k+'.npz')).exists()}
    changes={k:np.asarray(s)-np.asarray(previous['grid']['shifts'][k])
             for k,s in shifts.items() if k in previous['grid']['shifts']}
    assert max(abs(s).max() for s in changes.values())<1e-10
    budget=dict(previous['budget'])
    budget['outer']=max(.0005,bcheck,fcheck,abs(PB)*ub,z['sensitivity'])
    budget['saddle']=max(budget['saddle'],abs(PB*u1['s420p10']),abs(shifts['p10']-PB*u1['s420p10']).max())
    gates=dict(leading=abs(PB)*ub<=.0005,coefficient=bcheck<=.00175,free=fcheck<=.00175,
               reversed=abs(signs['negative']['discrepancy']).min()>.00175,
               fit=max(z['scores']['16.0']['rms'])<=.0005,forecast=max(z['scores']['14.0']['rms'])<=.001,
               outer=z['sensitivity']<=.00175,plateau=z['plateau'])
    return dict(b1=b1,b2=b2,u2=ub2,b=b,ub=ub,PB=PB,leading_shift=abs(PB)*ub,free=free,
                fixed=fixed,controls=signs,fit_tests=z,grid_shifts=shifts,budget=budget,gates=gates,
                total=sum(budget.values()),last={l:corrected[:,:,L==int(l)][:,:,0] for l in ['14','15','16']})

# Require explicit independent inputs to prevent accidentally fitting an assumed value.
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--independent',type=float,required=True)
    p.add_argument('--sensitivity',type=float,required=True)
    a=p.parse_args()
    report=analyze(a.independent,a.sensitivity)
    (DATA/'ope_diagnostic.json').write_text(json.dumps(report,indent=1,allow_nan=False,
                                           default=lambda x:x.tolist())+'\n')
    print('coefficient',report['b'],report['ub'],report['PB'])
    print('fixed',report['fixed']['coeff'][:,0],report['gates'])
    print('tests',report['fit_tests']['tests'])
    print('budget',report['budget'],report['total'])

if __name__=='__main__':
    main()
