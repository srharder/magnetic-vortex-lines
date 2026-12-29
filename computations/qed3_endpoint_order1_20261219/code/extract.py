"""Leading scalar one-point extrapolation only. No endpoint determinants are used."""
from onepoint import C,pi,np,json,DATA

# Select one regulator window at fixed radius before sending radius to zero.
def extrapolate(y,v,powers):
    X=(v.max()/v[:,None])**np.array(powers)
    return (np.linalg.pinv(X)@y)[0]

# Use a linear term in r since the second regular component need not be even.
def radial(t,d,lo,hi):
    choose=(t>=lo-1e-10)&(t<=hi+1e-10)
    x=t[choose]
    z=d[choose]
    H=np.column_stack([x**0,x,x**2])
    regular=np.linalg.lstsq(H,z,rcond=None)[0]
    pole=np.linalg.lstsq(np.column_stack([1/x,H]),z,rcond=None)[0]
    simple=np.linalg.lstsq(np.column_stack([1/x,x**0]),z,rcond=None)[0]
    return dict(lo=lo,hi=hi,h=regular[0],b=-1024*C*regular[0]/pi,
                residual=max(abs(z-H@regular)),pole1=pole[0],h_pole=pole[1],pole_simple=simple[0])

# The DD coefficient is measured at fixed radii with the primitive cutoff.
def analyze(key):
    s=np.load(DATA/(key+'.npz'))
    t=s['theta']
    lam=s['lam']
    sub=s['D1']-s['DD']
    idx=t>=.12
    c=s['DD'][1,-1]*np.sin(t)**2
    data=dict(vmax=int(lam[-1]),E=int(s['E']),mmax=int(abs(s['tail'][-1,0])),
              c_mean=c[idx].mean(),c_maxdiff=max(abs(c[idx]-C)),balanced=max(abs(s['balanced'][1,-1]*np.sin(t)**2)),
              last_sector=s['tail'][-2:,1].max())
    for reg,powers in enumerate(([0,2,4],[0,1,3],[0,3,5])):
        d=extrapolate(sub[reg,-5:],lam[-5:],powers)
        rows=[radial(t,d,lo,hi) for lo,hi in ((.010,.050),(.005,.030),(.020,.080),(.040,.120))]
        data[str(reg)]=dict(windows=rows,curve=d.tolist(),raw=radial(t,sub[reg,-1],.01,.05))
    return data

# Include resolution, fitting intervals, regulator and saddle variations in separate columns.
def main():
    r={key:analyze(key) for key in ('pole','s320','s420','s540','s420p10')}
    for k,z in r.items():
        a=z['2']['windows'][0]
        print(k,z['c_mean'],z['c_maxdiff'],a['h'],a['b'],a['pole1'],a['pole_simple'])
    best=r['s540']['2']['windows'][0]
    variations={k:r[k]['2']['windows'][0]['b']-best['b'] for k in r}
    variations['interval']=max(abs(row['b']-best['b']) for row in r['s540']['2']['windows'])
    variations['regulator']=max(abs(r['s540'][str(i)]['windows'][0]['b']-best['b']) for i in range(3))
    print(variations)
    r['variations']=variations
    (DATA/'pole_limit.json').write_text(json.dumps(r,indent=1)+'\n')

if __name__=='__main__':
    main()
