"""Export finite-regulator entries and measure Ward residuals before any projection."""
from gn import *

# Construct the normalized pure gauges in each angular sector.
def gauges(labels,w):
    R=np.zeros((len(labels),len(labels)),complex)
    for i,(f,l) in enumerate(labels):
        if f=='tau':
            R[i,i]=-1j*w
            if l:
                R[labels.index(('E',l)),i]=np.sqrt(l*(l+1))
    keep=np.linalg.norm(R,axis=0)>0
    return R[:,keep]/np.linalg.norm(R[:,keep],axis=0)

# Cartesian parts of one complex element in the declared row and column order.
def entry(K,labels,f,l,g,k):
    a=K[labels.index((f,l)),labels.index((g,k))]
    return [a.real,a.imag]

# Save signed sectors independently so frequency and azimuthal folding can be checked.
def pilots():
    out=[]
    om=[.5,.7,2.,8.]
    pairs=[('tau',1,'tau',1),('B',1,'B',1),('tau',1,'B',2),('tau',2,'B',1),
           ('gn',1,'gn',1),('tau',1,'gn',1),('B',1,'gn',1)]
    for tag in ['D1','DD','11','C90','DD0','Q1','Q2']:
        for M in [0,1,-1]:
            labels,K,P=kernel(tag,M,om,[5],3,24.25)
            for w,A,V in zip(om,K[0],P):
                R=gauges(labels,w)
                row=dict(tag=tag,M=M,w=w,lg=3,Emax=24.25,Lambda=5,
                         ward=np.linalg.norm(A@R)/np.linalg.norm(A),vac_null=np.max(abs(V@R)))
                row.update({f'{f}{l}_{g}{k}':entry(A,labels,f,l,g,k) for f,l,g,k in pairs})
                out.append(row)
                if M==0 and w==.7:
                    print(tag,*[row[k] for k in ('tau1_tau1','B1_B1','tau1_B2','tau2_B1')])
    (ROOT/'data/pilot.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':
    pilots()
