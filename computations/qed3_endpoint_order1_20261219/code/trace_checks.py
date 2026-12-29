"""Negative-frequency symmetry, Coulomb projection and compression error checks."""
from axial import DATA,np,json,grid,modes,kernels,orbit,harmonics,loop,rich
from fast import fast_loop,compression
from traces import omega_grid,logs
from scipy.linalg import null_space

# The selected Cauchy columns must interpolate gaps away from the training points.
def cauchy(order,emax):
    om,_=omega_grid(order)
    piv,A=compression(om,emax)
    x=np.geomspace(.200001,2*emax-.01,8000)
    D=1/(x[:,None]-1j*om[None,:])
    err=abs(np.column_stack([D.real,D.imag])[:,piv]@A-D)
    return dict(order=order,emax=emax,rank=len(piv),maximum=err.max(),
                row_relative=(err.max(axis=1)/abs(D).max(axis=1)).max())

# Compare gauge-fixed and Coulomb log ratios before and after removing residuals.
def quotient(K,K0,names,om):
    R=orbit(names,om)
    V=null_space(R.conj().T)
    P=V@V.conj().T
    C=np.eye(len(names))[:,[i for i,(f,l) in enumerate(names) if f!='E' and l]]
    ld=lambda h,U: np.linalg.slogdet(U.conj().T@h@U)[1]-np.linalg.slogdet(U.conj().T@K0@U)[1]
    return [abs(ld(K,C)-ld(K,V)),abs(ld(P@K@P,C)-ld(K,V))]

# The imaginary part at M=0 vanishes; the sign-reflected sectors pair by conjugation.
def main():
    r=dict(cauchy=[cauchy(k,e) for k,e in [(5,280),(6,280),(8,280),(5,400)]])
    s=json.loads((DATA/'saddles.json').read_text())['C90_P14']
    t,w=grid(196)
    st={h:modes(h,s,t,36.25,48) for h in ('11','D1','DD')}
    ws=np.array([.5,.7,2.,8.])
    vs=[3,4,5,6,7]
    matrices={}
    checks={}
    for m in (1,-1):
        names,k=kernels(st,m,4,t,w,ws,vs)
        b=harmonics(m,4,t,w,False)
        ix=[i for i,(f,l) in enumerate(names) if f!='E']
        for geo in ('D1','DD','11'):
            key=geo+str(m)
            full=k[geo][0]
            matrices[m,geo]=full
            projected=rich(full,vs)
            gauges=[quotient(K,K0,names,om) for K,K0,om in zip(projected,k['11'][0][0],ws)]
            raw,stats=fast_loop(st[geo],m,b,ws,vs,36.25)
            direct=loop(st[geo],m,b,ws,vs)[0]
            checks[key]=dict(raw_difference=abs(raw-direct).max(),gauge=np.max(gauges,axis=0).tolist())
            if m<0:
                eta=np.array([-1 if f=='tau' else 1 for f,l in names])
                checks[key]['conjugation']=abs(full-eta[:,None]*matrices[1,geo].conj()*eta).max()
                A=projected[:,ix][:,:,ix]
                vac=k['11'][0][0][:,ix][:,:,ix].diagonal(axis1=1,axis2=2).real
                diag,_=logs(A,vac)
                J=rich(matrices[1,geo],vs)[:,ix][:,:,ix]
                diag2,_=logs(J,vac)
                checks[key]['log_pair']=abs(diag-diag2.conj()).max()
    r['pilots']=checks
    print('Cauchy',max(x['maximum'] for x in r['cauchy']))
    print('loop',max(v['raw_difference'] for v in checks.values()))
    print('gauge',np.max([v['gauge'] for v in checks.values()],axis=0))
    print('K, log pair',*[max(v.get(key,0) for v in checks.values()) for key in ('conjugation','log_pair')])
    (DATA/'trace_checks.json').write_text(json.dumps(r,indent=1)+'\n')

if __name__=='__main__':
    main()
