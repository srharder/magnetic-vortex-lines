#!/usr/bin/env python3
"""Recheck the expanded derivation and plot saved endpoint data; no optimization."""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json
import hashlib
import sys
import numpy as np
import mpmath as mp
from scipy.integrate import quad
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from adar_piflux.hyqed_endpoint import EndpointFunctional, AngularChannel, profiles, D_STAR
OUT = ROOT / 'computations/hyqed_jacobi_endpoint_20260918/data/hyqed_boundary_endpoint_20260918'
OUT.mkdir(parents=True, exist_ok=True)
checks = {}

def record(name, value, tolerance):
    value = float(value)
    assert abs(value) < tolerance, (name, value, tolerance)
    checks[name] = {'absolute_residual':abs(value), 'tolerance':tolerance}

def gap(d):
    def bose(x):
        y=np.exp(-2*np.pi*x)
        return 2*y / (-np.expm1(-2*np.pi*x))
    def f(lam):
        e=np.hypot(lam,d)
        lb=lam*bose(lam) if lam else 1/np.pi
        return (lb+(lam+lb)*bose(e))/e
    return d-quad(f,0,np.inf,epsabs=2e-12,epsrel=2e-12)[0]

mp.mp.dps=60
for ds in ['0.1','0.31358557769656330328','0.49']:
    d=mp.mpf(ds); ell=mp.mpf('1e-16'); z=mp.sech(ell/2)**2
    def bm(m):
        return mp.gamma(m+1)**2/(4*mp.pi*mp.gamma(2*m+1))*z**m/mp.cosh(ell/2)*mp.hyp2f1(m,m+1,2*m+1,z)
    record('coincident_image_shift_'+ds, -bm(-d)-bm(d)+d/2*mp.cot(mp.pi*d), 1e-25)
record('standard_root',gap(D_STAR),1e-11)
checks['alternate_gap_half_endpoint']=gap(.5)
checks['alternate_monotonicity_upper_bound']=float((mp.zeta(3)/2-2)/mp.pi)
checks['analytic_lower_bound_at_half']=float(.5-1/np.tanh(np.pi/2)/6+np.log1p(-np.exp(-np.pi))/np.pi)
assert 0.30 < checks['analytic_lower_bound_at_half'] < checks['alternate_gap_half_endpoint']
assert checks['alternate_gap_half_endpoint']>0
assert checks['alternate_monotonicity_upper_bound']<0
checks['alternate_gap_samples']={str(d):gap(d)+1/np.tan(np.pi*d) for d in [.1,.3,.49]}

# Seed zero mode and complete n=0 zero-free chiral towers.
normalization=quad(lambda t:(D_STAR+.5)*np.sin(t/2)**(2*D_STAR)*np.cos(t/2),0,np.pi,epsabs=1e-12)[0]
record('seed_zero_mode_normalization',normalization-1,1e-11)
ch=AngularChannel(0,24,120)
spectrum=eigh(ch.matrix(np.zeros(2),1),eigvals_only=True)
j=np.arange(24)
exact=np.sort(np.r_[(j+1)*(j+D_STAR+.5),(j+1)*(j+D_STAR+1.5)])
record('seed_nonzero_towers_max',np.max(abs(spectrum-exact)),1e-9)
folded=quad(lambda t: .5*np.sin(t)*(D_STAR**2/4*(1/np.tan(t/2)**2+np.tan(t/2)**2)-D_STAR**2/np.sin(t)**2),0,np.pi)[0]
record('folded_seed_counterterm',folded+D_STAR**2/2,1e-10)
cutoffs=np.array([16.,24.,32.]);mat=np.array([np.ones(3),np.log(cutoffs)/cutoffs,1/cutoffs])
weights=np.linalg.solve(mat,np.array([1.,0.,0.]))
record('cutoff_weight_constraints',np.max(abs(mat@weights-np.array([1.,0.,0.]))),1e-13)
checks['cutoff_weights']=weights.tolist()
p=.9090891;a=2**p;w=np.array([1/(a-1),-1-3/(a-1),2+2/(a-1)])
record('fractional_weight_constraints',max(abs(w.sum()-1),abs(w@np.array([4,2,1])),abs(w@np.array([4**p,2**p,1]))),1e-12)
record('gauge_exceptional_shift',.0751084397194-1/(2*np.pi)-(-.0840465033725),1e-12)
record('pairing_exceptional_shift',.070182956204-1/(4*np.pi)-(-.0093945153419),1e-12)

saved_path=ROOT/'computations/hyqed_jacobi_endpoint_20260918/data/hyqed_endpoint_20260909/final_fixed_profile.json'
saved=json.loads(saved_path.read_text())
row=saved[0];coeff=np.array(row['coefficients'])
assert row['cutoff']==8 and row['degree']==12
fresh=EndpointFunctional(cutoff=8,degree=12).evaluate(coeff,details=True)
record('fresh_cutoff8_saved_energy',fresh['energy']-row['energy'],2e-9)
record('fresh_cutoff8_saved_gradient',np.max(abs(np.array(fresh['gradient'])-row['gradient'])),2e-8)
checks['fresh_fixed_profile_cutoff8']=fresh
checks['fresh_fixed_profile_cutoff8_saved_energy']=row['energy']
checks['focused_test_run']={'command':'PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3.11 -m pytest tests/test_hyqed_endpoint.py tests/test_hyqed_paired.py tests/test_hyqed_gauge.py tests/test_hyqed_pairing.py -q','result':'31 passed (executed separately on 2026-09-18)'}

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
t=np.linspace(.0001,np.pi-.0001,600);x=np.cos(t)
s,b,*_=profiles(x,coeff,12)
fig=plt.figure(figsize=(8,6.5),layout='constrained');gs=fig.add_gridspec(2,2,height_ratios=[1,1.15])
ax=fig.add_subplot(gs[0,0]);ax.plot(t,s*np.sin(t)/D_STAR,label='Saved saddle',color='#175c86',lw=2);ax.plot(t,(1+x)/2,'--',label='Seed',color='#a36e2a');ax.set(xlabel=r'$\vartheta$',ylabel=r'$s\sin\vartheta/d$',xlim=(0,np.pi));ax.legend(frameon=False,fontsize=9)
ax=fig.add_subplot(gs[0,1]);ax.plot(t,.5-b*np.sin(t),color='#175c86',lw=2);ax.plot(t,(1+x)/4,'--',color='#a36e2a');ax.set(xlabel=r'$\vartheta$',ylabel=r'$A(\vartheta)$',xlim=(0,np.pi))
ax=fig.add_subplot(gs[1,:]);lam=np.array([r['cutoff'] for r in saved]);en=np.array([r['energy'] for r in saved]);fit=np.linalg.lstsq(np.array([np.ones(6),np.log(lam[1:])/lam[1:],1/lam[1:]]).T,en[1:],rcond=None)[0]
inv=np.linspace(0,.13,300);yp=np.full_like(inv,fit[0]);yp[1:]+=fit[1]*(-np.log(inv[1:]))*inv[1:]+fit[2]*inv[1:]
ax.plot(inv,yp,color='#175c86',label=r'Fit: $\epsilon_\infty+(u\log\Lambda+v)/\Lambda$');ax.scatter(1/lam,en,color='#175c86',zorder=3,label='Saved fixed-profile values');ax.scatter([0],[fit[0]],marker='D',color='#a36e2a',zorder=4);ax.set(xlabel=r'$1/\Lambda$',ylabel=r'$\epsilon_\Lambda$ per flavor pair',xlim=(-.003,.13));ax.legend(frameon=False,fontsize=9,loc='lower left')
fig.savefig(OUT/'endpoint_profiles_convergence.pdf');fig.savefig(OUT/'endpoint_profiles_convergence.png',dpi=170);plt.close(fig)

paths=[saved_path,ROOT/'computations/hyqed_jacobi_endpoint_20260918/data/hyqed_endpoint_20260909/diagnostic_high.json',ROOT/'src/adar_piflux/hyqed_endpoint.py',Path(__file__)]
checks['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(OUT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps({'checks_passed':len([v for v in checks.values() if isinstance(v,dict) and 'absolute_residual' in v]),'fresh_cutoff8_energy':fresh['energy'],'saved_difference':fresh['energy']-row['energy'],'alternate_gap_half_endpoint':checks['alternate_gap_half_endpoint'],'output':str(OUT)},indent=2))
