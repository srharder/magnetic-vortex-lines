"""Independent G1 check of the scaling limit against the HYQED mass-only saddle."""
from improved import *
from pathlib import Path
import json
here=Path(__file__).resolve().parents[1]

class Scaling(Fine):
    def residual(self,Y,src=None):
        if src is None:src=self.source(Y)
        R=super().residual(Y,src)
        R[1]=src[1]+2*pi*self.r*Y[1]
        R[1,0]=Y[1,0]+.31358558
        return R
    def jac(self,Y,ids=(1,),eps=1e-6):
        return Grid.jac(self,Y,ids,eps)

def run(K,h):
    g=Scaling([(.5,1)],K=K,h=h,xmin=-12,xmax=8,pad=8,high=7)
    Y=np.zeros((3,g.n)); Y[0]=.5
    Y[1]=-.31358558/(1+12.38*g.r)
    T,hist,_=g.newton(Y,[1],tol=1e-7)
    ref=json.load(open(here.parent/'hyqed_defect_rg_20261025/data/solver/S2_summary.json'))
    diff=abs(CubicSpline(g.x,T[1])(ref['nodes'])+ref['Sigma_h0_linear'])
    use=(np.array(ref['nodes'])>=-6)&(np.array(ref['nodes'])<=6)
    print(h,K,hist[-1],np.max(diff[use]),np.interp(-.31358558/2,T[1],g.r),-T[1,-1]*g.r[-1],ref['Mr_half'],flush=True)
    np.savez_compressed(here/'data'/('scaling_%d.npz'%K),x=g.x,Y=T,phase=g.phases_at(T),src=g.source(T),err=hist[-1],diff=diff)
if __name__=='__main__':
    for K,h in [(4,.25),(7,.2)]:run(K,h)
