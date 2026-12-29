#!/usr/bin/env python3
"""Evaluate the leading paired-line log(g), with independent normalization checks."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import sys
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'src'))

import mpmath as mp
import numpy as np

from adar_piflux.hyqed_gfunction import (
    direct_density, free_half_flux_log_g_per_dirac, free_log_g_from_current,
    log_g_per_pair, log_g_derivative_per_pair,
)
from adar_piflux.hyqed_paired import gap_function, potential, saddle_amplitude


def high_precision(precision):
    with mp.workdps(precision):
        pi=mp.pi
        def coth_correction(x):
            return 2*mp.exp(-2*pi*x)/(-mp.expm1(-2*pi*x))
        def gap(d):
            def integrand(lam):
                e=mp.sqrt(lam*lam+d*d)
                lc=1/pi if lam == 0 else lam*coth_correction(lam)
                return (lc+(lam+lc)*coth_correction(e))/e
            return d-mp.quad(integrand,[0,1,mp.inf])
        d=mp.findroot(gap,(mp.mpf('.30'),mp.mpf('.33')))
        def curvature(lam):
            lc=1/pi if lam == 0 else lam*coth_correction(lam)
            return lc*d*d/(mp.sqrt(lam*lam+d*d)+lam)
        def thermal(lam):
            lc=1/pi if lam == 0 else lam/mp.tanh(pi*lam)
            e=mp.sqrt(lam*lam+d*d)
            return lc*(mp.log(-mp.expm1(-2*pi*e))-mp.log1p(mp.exp(-2*pi*lam)))
        curv=mp.quad(curvature,[0,1,mp.inf])
        therm=mp.quad(thermal,[0,1,mp.inf])
        density=d**3/(3*pi)-curv/pi-therm/pi**2
        coefficient=4*pi*pi*density
        # A separate massless spectral integral checks the free normalization.
        free_spectral=-2*mp.quad(lambda t:t/mp.tanh(t)*mp.log(mp.tanh(t)),
                                [0,1,mp.inf])/pi**2
        free_exact=mp.log(2)/4+7*mp.zeta(3)/(8*pi*pi)
        values=dict(d=d,gap_residual=gap(d),density=density,
                    log_g_per_pair=coefficient,log_g_per_dirac=coefficient/2,
                    formal_g_at_Nf2=mp.exp(coefficient),free_per_dirac=free_exact,
                    free_spectral_minus_exact=free_spectral-free_exact,
                    potential_shift=density-free_exact/(2*pi*pi))
        return dict(precision=precision,**{k:mp.nstr(v,precision-5) for k,v in values.items()})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--precision',type=int,default=55)
    p.add_argument('--output',default=str(REPO/'computations/hyqed_gfunction_20260916/data/results.json'))
    args=p.parse_args();started=time.time()
    d=saddle_amplitude()
    direct=log_g_per_pair(d)
    integrated=log_g_per_pair(d,method='integrated_gap')
    free_exact=free_half_flux_log_g_per_dirac()
    free_current=free_log_g_from_current()
    derivative_checks=[]
    for mass in (.1,.2,d,.45,.8):
        step=2e-5
        numeric=(log_g_per_pair(mass+step)-log_g_per_pair(mass-step))/(2*step)
        exact=log_g_derivative_per_pair(mass)
        derivative_checks.append(dict(d=float(mass),finite_difference=float(numeric),
            from_gap=float(exact),absolute_error=float(abs(numeric-exact))))
    out=dict(status='completed_leading_large_Nf_determinant',N_f_convention='N_f=2N',
        normalization='g_identity=1; standard radial quantization; no extra decoupled core Hilbert space',
        scope='Leading log(g) for the paired conformal candidate; collective corrections and full stability are not established.',
        d_star=float(d),gap_residual=float(gap_function(d)),
        direct_density=direct_density(d,details=True),
        log_g_per_pair=float(direct),log_g_per_dirac=float(direct/2),
        free_log_g_per_dirac=float(free_exact),free_reference_from_current=float(free_current),
        pairing_density_shift=float(potential(d)),
        pairing_log_g_shift_per_pair=float(4*np.pi**2*potential(d)),
        integrated_gap_log_g_per_pair=float(integrated),
        direct_minus_integrated=float(direct-integrated),
        free_current_minus_exact=float(free_current-free_exact),
        formal_g_at_Nf2=float(np.exp(direct)),
        derivative_checks=derivative_checks,
        tail_checks=[dict(upper=cut,log_g_per_pair=float(4*np.pi**2*direct_density(d,upper=cut)))
                     for cut in (2.,4.,6.,8.,12.)])
    print('Double precision result',direct,'per pair;',direct/2,'per Dirac',flush=True)
    out['high_precision']=high_precision(args.precision)
    out['seconds']=time.time()-started
    source=[Path(__file__).resolve(),REPO/'src/adar_piflux/hyqed_gfunction.py',
            REPO/'src/adar_piflux/hyqed_paired.py']
    out['source_sha256']={str(f.relative_to(REPO)):hashlib.sha256(f.read_bytes()).hexdigest() for f in source}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['high_precision'],indent=2),flush=True)
    print('Saved',path,flush=True)


if __name__=='__main__':
    main()
