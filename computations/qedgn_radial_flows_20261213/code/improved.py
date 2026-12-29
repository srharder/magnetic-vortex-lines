"""Substep extrapolation on a common field grid."""
from radial import *
class Fine(Grid):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        kw['sub']=2*self.sub
        self.fine=Grid(*args,**kw)
    def source(self,Y):
        return (4*self.fine.source(Y)-super().source(Y))/3
    def jac(self,Y,ids=(0,1,2),eps=1e-6):
        coarse=Grid(self.phases,self.alpha,self.lam,self.quart,self.M,self.x[0],self.x[-1],self.h,min(3,self.K))
        return coarse.jac(Y,ids,eps)
