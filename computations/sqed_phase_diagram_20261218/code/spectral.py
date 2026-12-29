"""Check the resolvent calculation by summing oscillator eigenstates directly."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh_tridiagonal
from radial import Grid


# Sum the gap gradient and projected curvature for one background using d² Tr sqrt.
def spectral(grid, mass, sigma, a, mode):
    d=1/grid.r
    h,dp=grid.h,2*np.pi/grid.n
    off=-d[:-1]*d[1:]/h**2
    gap=np.zeros_like(d)
    curvature=0.
    for j in range(grid.n):
        x=dp*(j-a)
        pot=(2*np.sin(x/2)/dp)**2+sigma
        diagonal=d**2*(2/h**2+pot)
        gamma=2*np.arcsinh(h*np.sqrt(pot[0]+(mass/d[0])**2)/2)
        diagonal[0]-=d[0]**2*np.exp(-gamma)/h**2
        lam,U=eigh_tridiagonal(diagonal,off,lapack_driver='stebz',tol=1e-26)
        e=np.sqrt(lam+mass**2)
        local=d**2*((U*U)@(.5/e))
        gap+=local
        if mode is None:
            continue
        v=-2*np.sin(x)/dp*d**2*mode
        vertex=U.T@(v[:,None]*U)
        curvature+=local@(2*np.cos(x)*mode**2)
        curvature-=np.sum(vertex**2/(2*e[:,None]*e[None,:]*(e[:,None]+e[None,:])))
    return gap,curvature


# Check the massive gap and the projected Maxwell-normalized soft eigenvalue.
def check(row,data):
    grid=Grid()
    key=row['key']
    ratio,mass=float(row['ratio']),float(row['mc'])
    s=np.zeros_like(grid.r)
    section=slice(grid.first,grid.first+grid.size-1)
    if np.isfinite(ratio):
        s[section]=data[key+'_sigma_c']
    mode=data[key+'_soft']
    v=np.pad(mode,(grid.first,grid.first-1),mode='edge')
    v[:grid.first]=0
    zero=np.zeros_like(s)
    G0,_=spectral(grid,mass,zero,zero,None)
    G,curv=spectral(grid,mass,s,zero+.5,v)
    res=None
    if np.isfinite(ratio):
        res=max(abs((G-G0)[section]+ratio*grid.quartic*s[section])/grid.sweight)
    action=mode@grid.maxwell@mode
    return [ratio,mass,res,action,curv,1+curv/action]


# Project on the stored radial mode for all nine filled symbols.
def run(folder):
    with np.load(folder/'profiles.npz') as data, (folder/'thresholds.csv').open() as f, (folder/'spectral.csv').open('w') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow('ratio mc gap_res maxwell matter normalized'.split())
        for row in csv.DictReader(f):
            if row['tag']=='series' and int(row['n'])==24:
                values=check(row,data)
                print(values)
                writer.writerow(values)


if __name__=='__main__':
    run(Path(sys.argv[1]))
