"""Recreate the field and determinant checks in checks.json."""
from improved import *
from scipy.integrate import quad
from scipy.optimize import brentq
import json, pathlib, time
root=pathlib.Path(__file__).resolve().parents[2]
data=root/'qedgn_radial_flows_20261213'/'data'
def run(h,K,sub,field,pad=8):
    g=Fine([((1,.5)[field],1)],xmin=(-4,-8)[field],xmax=16,h=h,K=K,sub=sub,pad=pad)
    Y=np.zeros((3,g.n))
    Y[0]=.5
    if field==0:Y[0]=.5/(1+g.r/21.8)
    else:Y[1]=-.3136/(1+1/g.r)-.165*np.exp(-.18*(g.x-2)**2)
    Y[:,0]=[.5,0,0]
    T,hist,J=g.newton(Y,[field],tol=3e-8)
    assert hist[-1]<3e-8,hist
    ret=dict(h=h,K=K,sub=sub,field=field,pad=pad,residual=hist[-1])
    if field==0:
        ret['rs']=np.exp(brentq(CubicSpline(g.x,T[0]-.25),1,5))
        ret['image']=float(np.max(abs(Fine([(0,1)],xmin=-4,xmax=16,h=h,K=K,sub=sub,pad=pad).residual(np.array([1-T[0],T[1],T[2]]))[0])))
    else:
        f=root/'hyqed_defect_rg_20261025'/'data'/'solver'/'S3_A0h05.json'
        ret['peak']=-T[1].min()
        ret['c']=T[1,-1]
        if f.exists():  # optional comparison with the Higgs-Yukawa-QED3 solver profile
            b=json.load(open(f))
            ret['HY_error']=np.max(abs(CubicSpline(g.x,T[1])(b['nodes'])+b['Sigma_nodes']))
    return ret
def analytic():
    table=np.loadtxt(root/'qedgn_gn_cloud_20261009'/'data'/'table_V_G_half.csv',delimiter=',',skiprows=1)
    c=brentq(lambda s:uniform(.5,s,J=60)[1],-.35,-.25)
    x=table[np.isin(table[:,0],[-.35,-.32,-.31,-.28])]
    base=quad(lambda a:uniform(a,0,J=60)[0],0,.5)[0]
    G=uniform(.5,x[:,0],J=60)[1]
    V=[2*pi*(base+quad(lambda z:uniform(.5,z,J=60)[1],0,u)[0]) for u in x[:,0]]
    a=np.arange(.05,.5,.05)
    err=np.max(abs(uniform(a,0,J=60)[0]-(1-4*a*a)*np.tan(pi*a)/8))
    return dict(c=c,c_test=x[:,0].tolist(),F_err=err,G_err=max(abs(G-x[:,1])),entropy_err=max(abs(V-x[:,4])))
def charges():
    result=[]
    for phases in [[(.5,1)],[(1,.5),(0,.5)],[(.75,1)]]:
        g=Fine(phases,h=.25,xmin=-8,xmax=10,K=4)
        Y=np.zeros((3,g.n))
        Y[0]=.5
        const=g.source(Y)[:,32]
        Y[1]=-.31*g.r/(1+g.r)
        if len(phases)==1 and phases[0][0]==.75:Y[0]-=.18*g.r/(3+g.r)
        Q=g.source(Y)[2]
        result.append(dict(phases=phases,free=const.tolist(),maxQ=max(abs(Q)),x=g.x[np.argmax(abs(Q))]))
    return result

if __name__=='__main__':
    out={'constants':analytic(),'charge':charges(),'flows':[]}
    print(out,flush=True)
    for h,K,sub,pad in [(.25,3,1,8),(.25,6,2,8),(.125,6,1,8),(.125,10,2,8),(.25,6,2,10)]:
        for field in (0,1):
            row=run(h,K,sub,field,pad)
            print(row,flush=True)
            out['flows'].append(row)
            json.dump(out,open(data/'checks.json','w'),indent=2)
