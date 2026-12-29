"""Use gn.diagonalize, not stored energies, for the paired leading endpoint subtraction."""
from gn import *
from scipy.special import erfc
sys.path.insert(0,str(SOURCE/'code'))
from extrapolate import joint

# Subtract matched towers with the electric and scalar contact terms of eq:app-sphere-E.
def check(tag='D1',Ls=(12,16,20,24,28,32),scale=5.3,mass=1.):
    z=dict(S[tag])
    z['c']*=mass
    if 'fractional' in z:
        z['fractional']=list(z['fractional'])
        z['fractional'][1]*=mass
    a,b,u=np.split(np.asarray(z['coeff']),3)
    z['coeff']=np.r_[a,mass*b,u]
    z['I256']*=mass**2
    L=np.array(Ls,dtype=float)
    cutoff=int(np.ceil(scale*max(L)))+3
    energy=np.zeros((2,len(L)))
    charge=0.
    for m in range(-cutoff,cutoff+1):
        n=max(8,int(np.ceil(scale*max(L)-abs(m+.5)))+18)
        val,occ,_,_=diagonalize(z,m+.5,n)
        if m==0:
            eps=val[n]
        change=occ-(val<0).astype(float)
        g=erfc(abs(val[:,None])/L)
        energy+=val@change-.5*abs(val)@g
        energy[0]+=.5*L*np.exp(-(val[:,None]/L)**2).sum(0)/np.sqrt(pi)
        charge+=change.sum()-.5*np.sign(val)@g
    energy-=(sphere.free(L,.5,z['c'],0.)+sphere.free(L,0.,0.,0.))/2
    energy[0]+=L*(z['I256']-z['U256'])/(4*pi**1.5)
    file=SOURCE/'data'/z['source']
    original=json.loads((file if file.exists() else ROOT/'data'/z['source']).read_text())['result'] if 'fractional' not in z else {'L':[]}
    ref=np.array(original['E'])[:,[original['L'].index(i) for i in L]] if all(i in original['L'] for i in L) else None
    return dict(L=Ls,E=energy.tolist(),F=joint(L,energy)[0],skip=joint(L[1:],energy[:,1:])[0],
                err=float(np.max(abs(ref-energy))) if ref is not None and mass==1. else None,eps=eps,occ_half=eps/2)
if __name__=='__main__':
    out={key:check(key) for key in ('D1','P7')}
    print(out)
    (ROOT/'data/leading.json').write_text(json.dumps(out,indent=2)+'\n')
