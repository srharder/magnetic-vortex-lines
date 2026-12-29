"""Tests of the unprojected gauge orbit, DD Weyl transform and zero-mode weights."""
from axial import (np, json, DATA, grid, modes, kernels, rich, diagnostics,
                   orbit, harmonics, loop)
from pathlib import Path

# Integrate the reflected propagator squared over the time separation.
def reflected(n):
    t,w=grid(n)
    z=np.pi-t[:,None]-t[None,:]
    u=-np.sqrt(3/(8*np.pi))*np.sin(t)*w
    return u@(1/np.sinc(z/np.pi))@u/np.pi**2

# Remove longitudinal harmonics with an orthonormal quotient and vary gauge fixing.
def gauge(K,names,om):
    R=orbit(names,om)
    P=np.eye(len(K))-R@R.conj().T
    raw=[]
    for mat in (K,P@K@P):
        fixed=[np.linalg.slogdet(mat+(R@R.conj().T)/a)[1]+len(R.T)*np.log(a)
               for a in (.1,1.,10.)]
        raw.append(float(np.ptp(fixed)))
    info=diagnostics(K,names,om)
    info.update(alpha_spread=raw[0],projected_spread=raw[1],
                projected_ward=np.linalg.norm(P@K@P@R)/np.linalg.norm(K))
    return info

# Test the two analytic DD differences separately, then test the Schur sign.
def dd(K,other,names):
    it=[i for i,(f,l) in enumerate(names) if f=='tau' and l]
    ib=[i for i,(f,l) in enumerate(names) if f=='B']
    A=K[np.ix_(it,it)]
    U=K[np.ix_(it,ib)]
    V=K[np.ix_(ib,it)]
    B=K[np.ix_(ib,ib)]
    S=B-V@np.linalg.solve(A,U)
    return dict(contact=U[0,0].imag,contact_target=3/(2*np.sqrt(2)*np.pi**2),
           refl=(other[ib[0],ib[0]]-B[0,0]).real,refl_target=reflected(240),
           refl_grid=abs(reflected(240)-reflected(160)),
           tau_min=np.linalg.eigvalsh(A)[0],imag_sym=abs(U-V.T).max(),
           raw_min=np.linalg.eigvalsh(B)[0],positive_min=np.linalg.eigvalsh(S)[0],
           raw_sign=np.linalg.slogdet(B)[0].real,det_sign=np.linalg.slogdet(S)[0].real,
           dropped_mixing=np.linalg.slogdet(.5*(K+K.conj().T)[np.ix_(it+ib,it+ib)])[0].real)

# Fractional filling must be a convex average, with no singular zero-to-zero term.
def filling():
    t,w=grid(136)
    res={}
    for m in (0,1):
        b=harmonics(m,3,t,w)
        k=[]
        for n0 in (0,.5,1):
            st=modes('Q1',None,t,24.25,fill=n0)
            k.append(loop(st,m,b,[0.,.7,2.],[4.,5.])[0])
        res[str(m)]=dict(linearity=abs((k[0]+k[2])/2-k[1]).max(),
                         half_to_empty=abs(k[1]-k[0]).max(),
                         finite=bool(np.isfinite(k).all()))
    return res

# Compare each shared complex entry against the run of the Gross-Neveu-QED3 code.
def compare(path):
    rows=json.loads(path.read_text())
    p=json.loads((DATA/'pilots.json').read_text())
    out={}
    for tag,a in [('C90','D190'),('DD0','DD90'),('11','11')]:
        err=[]
        for r in rows:
            if r['tag']!=tag or r['Emax']!=24.25 or r['Lambda']!=5:
                continue
            b=p['200_'+str(r['M'])]
            for i,k in enumerate(('tau1_tau1','B1_B1','tau1_B2','tau2_B1')):
                c=[b[a][u][-1][b['omega'].index(r['w'])][i] for u in ('real','imag')]
                err.append(abs(complex(*c)-complex(*r[k])))
        out[tag]=dict(count=len(err),max=max(err))
    return out

# Use increasing inner windows on matched fermion, boson and frequency grids.
def main():
    spec=json.loads((DATA/'saddles.json').read_text())
    check=dict(zero=filling())
    gn=Path(__file__).resolve().parents[2]/'qedgn_endpoint_order1_20261219/data/pilot.json'
    if gn.exists():
        check['GN']=compare(gn)
    t,w=grid(272)
    st={'11':modes('11',None,t,86.25)}
    for a in (90,0):
        for geo in ('D1','DD'):
            st[geo+str(a)]=modes(geo,spec[f'C{a}_P14'],t,86.25,56)
    lam=[4,5,6,8,10,12,14,16]
    for m in (0,1,-1):
        names,ks=kernels(st,m,4,t,w,[0.,.7,2.],lam)
        res={}
        for geo,(K,e) in ks.items():
            rows=[]
            for end in (5,6,7,8):
                z=rich(K[end-5:end],lam[end-5:end])
                info=gauge(z[1],names,.7)
                info.update(cut=lam[end-1],single=diagnostics(K[end-1,1],names,.7)['ward'])
                if m==0 and geo=='DD90':
                    info['dd']=dd(z[0],rich(ks['DD0'][0][end-5:end],lam[end-5:end])[0],names)
                rows.append(info)
            res[geo]=dict(comm=e,windows=rows)
            print(m,geo,'comm %.3g ward %.3g spread %.3g'%(e,info['ward'],info['alpha_spread']),flush=True)
        check[str(m)]=res
        (DATA/'controls.json').write_text(json.dumps(check,indent=1)+'\n')
    print(check['zero'],check['0']['DD90']['windows'][-1]['dd'])

if __name__=='__main__':
    main()
