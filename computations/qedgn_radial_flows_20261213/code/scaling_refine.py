"""G1. Compare interpolation, placement of the wall, and higher angular cutoffs."""
from tailcheck import *
from scipy.optimize import brentq
def measure(g,values):
    target=.31358557769656/2
    return [float(np.interp(-target,values,np.exp(g))),float(np.exp(brentq(CubicSpline(g,values+target),-4,-1)))]
def main():
    b=json.load(open(here.parent/'hyqed_defect_rg_20261025/data/solver/S2_summary.json'))
    rows=[]
    for tag in ['Sigma_h0_linear','Sigma_h0_quadratic','Sigma_base_h0.1','Sigma_h0.05']:
        rows.append([tag,*measure(np.array(b['nodes']),-np.array(b[tag]))])
    for K in [4,7]:
        z=np.load(here/'data'/('scaling_%d.npz'%K))
        rows.append(['R0_'+str(K),*measure(z['x'],z['Y'][1])])
    print(rows,flush=True)
    for K,h,sub,left in [(12,.2,2,-12),(18,.2,2,-12),(12,.125,2,-15),(24,.125,2,-15),(12,.125,3,-15)]:
        g=Scaling([(.5,1)],K=K,h=h,xmin=left,xmax=8,pad=8,high=8,sub=sub)
        Y=np.array([np.interp(g.x,z['x'],u) for u in z['Y']])
        # Scaling.jac differentiates full source. Use a low-cutoff preconditioner.
        coarse=Scaling([(.5,1)],K=3,h=h,xmin=left,xmax=8,pad=8,high=7)
        T,hist,_=g.newton(Y,[1],J=Grid.jac(coarse,Y,[1]),tol=1e-7)
        rows.append([K,h,sub,left,*measure(g.x,T[1]),hist[-1]])
        print(rows[-1],flush=True)
        json.dump(rows,open(here/'data'/'scaling_refinement.json','w'),indent=2)
if __name__=='__main__':main()
