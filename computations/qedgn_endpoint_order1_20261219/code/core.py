"""Coefficient of log(v)/v in individual calibrated matrices at fixed external modes."""
from gn import *

# Evaluate the smooth harmonic at either pole. A given local component carries the common azimuth phase.
def coefficient(tag,M,lg,fields):
    z=S[tag]
    poles={'end':[0.],'line':[0.,pi],'bulk':[]}[z['kind']]
    basis=hy.fluct_basis(M,lg,np.array(poles or [0.]),fields)
    X=np.zeros((len(basis),len(basis)),complex)
    for p in range(len(poles)):
        vals=np.zeros((3,len(basis)),complex)
        for j,(f,l,terms) in enumerate(basis):
            if f=='gn':
                vals[0,j]=terms[0][1][p]
            elif f in ('E','B'):
                vals[1:,j]=[a[p] for v,a in terms]
        X+=vals.conj().T@np.diag([-2,1,1])@vals
    return 2*pi*z['c']**2/(4*np.sqrt(pi))*X

# This leaves the unknown regular 1/v term inside the extrapolation.
def adjust(K,tag,M,v,lg,fields):
    A=coefficient(tag,M,lg,fields)
    return K-(np.log(v)/v)[:,None,None,None]*A
