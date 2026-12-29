"""Estimate continuum values and report sensitivity to fit choices and grid aspect."""
from pathlib import Path
import csv
import sys
import numpy as np


# Fit the last count levels at fixed n*h, retaining h and h^2 separately.
def intercept(series,degree,count):
    sub=series[-count:]
    return np.polyfit(sub[:,0],sub[:,1:],degree)[-1]


# Read a set of refinements in coarse-to-fine order.
def sequence(rows):
    return np.array([[float(row[k]) for k in ('h','mc','rs','product')]
                     for row in sorted(rows,key=lambda row:-float(row['h']))])


# Test the leading power and estimate a range from the finite data.
def fit(rows, ratio):
    selected=[r for r in rows if float(r['ratio'])==ratio]
    levels=sequence([r for r in selected if r['tag']=='series'])
    main=intercept(levels,2,len(levels))
    fits=[main,intercept(levels,1,2),intercept(levels,1,3),intercept(levels,2,3)]
    # Use unequal spacing correctly by forming secant slopes in h.
    secants=np.diff(levels[:,1:],axis=0)/np.diff(levels[:,0,None],axis=0)
    aspect=sequence([r for r in selected if r['tag']=='spacing' and abs(float(r['h'])*int(r['n'])-7.2)<1.e-7])
    if len(aspect):
        fits.append(intercept(aspect,2,3))
    # The continuum product can also be formed from two separate extrapolations.
    delta=np.max(np.abs(fits-main),axis=0)
    delta[2]=max(delta[2],abs(main[2]-main[0]*main[1]))
    var=[]
    for r in selected:
        if r['tag'] in ('box','pad','quad','finebox'):
            original=next(x for x in selected if x['tag']=='series' and x['n']==r['n'])
            var.append(np.abs(sequence([r])[0,1:]-sequence([original])[0,1:]))
    variation=np.max(var,axis=0)
    # Add the two-sided crossing tolerance and the measured box/quadrature drift.
    err=delta+variation+1e-5*main*[1,0,1]
    return [ratio,len(levels),*main,*err,*delta,*variation,secants[-2,0],secants[-1,0],
            *intercept(levels,1,2),*intercept(levels,2,3),*(fits[-1] if len(aspect) else ['']*3)]


# Write the summary and the data behind the proposed error estimates.
def run(folder):
    with (folder/'thresholds.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (folder/'limits.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(('ratio grids mc rs product dmc drs dproduct fit_mc fit_rs fit_prod box_mc box_rs box_prod '
                      'slope_prev slope_last linear_mc linear_rs linear_prod quad_mc quad_rs quad_prod '
                      'other_mc other_rs other_prod').split())
        for u in sorted({float(row['ratio']) for row in rows}):
            result=fit(rows,u)
            print('%g (%d) %.7g %.6g %.6g  +/- %.2g %.2g %.2g'%tuple(result[:8]))
            out.writerow(result)


if __name__=='__main__':
    run(Path(sys.argv[1]))
