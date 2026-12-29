"""Test QED with Pufu Eq. (6.25) and the cubic window reported by
Dupuis et al. after Eq. (4.62). The quadratic is a sensitivity check,
not an attribution of this window to Dyer et al.
"""
from recouple import kernels,base
import numpy as np
import json

# Integrate each positive frequency interval with its actual sharp endpoint.
def sharp(Q,ng,J=240):
    L=np.arange(5,46)
    total=np.zeros(len(L))
    x,w=np.polynomial.legendre.leggauss(ng)
    for l in range(1,L[-1]):
        cuts=L[L>l]
        end=np.sqrt(cuts*(cuts+1)-l*(l+1))
        om=((x+1)*end[:,None]/2).ravel()
        v=kernels(Q,l,om,J)
        f=np.log(256*v['E']*v['B']/(l*(l+1)+om*om))
        total[L>l]+=(2*l+1)*end*(f.reshape(-1,ng)@w)/(4*np.pi)
    return dict(L=L.tolist(),G=total.tolist(),
                cubic=np.polyfit(1/L,total,3)[-1],quadratic=np.polyfit(1/L,total,2)[-1])

if __name__=='__main__':
    runs={}
    for Q in range(1,5):
        a=runs[Q]={ng:sharp(Q,ng) for ng in (48,80)}
        print(Q,a[80]['cubic'],a[80]['quadratic'],abs(a[80]['cubic']-a[48]['cubic']),flush=True)
    (base/'data/sharp.json').write_text(json.dumps(runs,indent=1)+'\n')
