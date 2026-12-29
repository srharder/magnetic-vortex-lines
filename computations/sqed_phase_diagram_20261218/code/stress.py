"""Stress-test polynomial extrapolation by fitting a free power on three fine grids."""
from pathlib import Path
import sys
import csv
import numpy as np
from scipy.optimize import brentq
from limits import sequence


# Eliminate intercept and amplitude using the ratio of two consecutive differences.
def power_fit(h,x):
    observed=(x[0]-x[1])/(x[1]-x[2])
    # Scale by the middle spacing to avoid taking powers of dimensional quantities.
    def residual(p):
        return np.expm1(p*np.log(h[0]/h[1]))/(-np.expm1(p*np.log(h[2]/h[1])))-observed
    p=brentq(residual,.01,6)
    intercept=x[2]+(x[2]-x[1])/np.expm1(p*np.log(h[1]/h[2]))
    return intercept,p


# Fit mass, radius and their product independently on the rows shown with open symbols.
def run(folder):
    with (folder/'thresholds.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (folder/'power.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('ratio levels mc p_mc rs p_rs product p_product'.split())
        for u in [0.,1.,100.,np.inf]:
            for sizes in ([(48,96,192),(72,96,192)] if u in (0.,np.inf) else [(48,96,192)]):
                data=sequence([r for r in rows if float(r['ratio'])==u and r['tag']=='series'
                               and int(r['n']) in sizes])
                writer.writerow([u,'-'.join(map(str,sizes)),
                                 *[v for y in data[:,1:].T for v in power_fit(data[:,0],y)]])


if __name__=='__main__':
    run(Path(sys.argv[1]))
