"""Taper moments for full (b) in the production convention.

Run python code/c25_moments.py. Integrate the transition by quadrature
and include the moment tail above u=1 analytically. A reflected taper
evaluates the small complement without subtracting numbers close to one.
"""
import math
import numpy as np
from scipy.integrate import quad
from c03_stageB_fits import C1, PC, hd
from c17_production import DATA, write_csv

TAPERS=(0.,.15,.3,.5)


# Check the linear subtraction against the two production constants.
def moments(x):
    a=math.sqrt(x)
    opts=dict(epsabs=5e-13,epsrel=5e-13)
    I,e=quad(lambda u:float(hd.taper(u*u,x)),a,1.,**opts)
    I+=a
    c1=3*I/math.pi**2
    if x in C1:
        assert abs(c1-C1[x])<1.e-10,(x,c1,C1[x])
    ms=[]
    for p in (1.,2.,PC,3.):
        v,err=quad(lambda u:float(hd.taper(1+x-u*u,x))*u**(-p-1),a,1.,**opts)
        ms.append(v+1/p)
        e=max(e,err)
    return [x,I,c1,*ms,e]


# Verify the pre-existing tapers before supplying the two new subtractions.
def constants():
    vals={x:moments(x) for x in (.3,.5,0.,.15)}
    return {x:vals[x][2] for x in TAPERS}


if __name__=='__main__':
    vals={x:moments(x) for x in (.3,.5,0.,.15)}
    for x in vals:
        print(*vals[x])
    write_csv(DATA/'c25_moments.csv','x0 I_W c1 m1 m2 m_core m3 max_quad_error',[vals[x] for x in TAPERS])
