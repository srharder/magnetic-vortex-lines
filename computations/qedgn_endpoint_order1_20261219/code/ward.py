"""Measure the commutator Ward test, regulated pure-gauge response and change of slice."""
from gn import *
from pilot import gauges
from core import adjust
from straight import intercept

# Compare the vacuum-whitened electric blocks on Coulomb and orthogonal slices.
def slices(A,P,labels,w):
    indexes=[i for i,(f,l) in enumerate(labels) if f!='E' and (f,l)!=('tau',0)]
    C=np.eye(len(A),dtype=complex)[:,indexes]
    T=C.copy()
    for i,j in enumerate(indexes):
        f,l=labels[j]
        if f=='tau':
            T[labels.index(('E',l)),i]=-1j*w/np.sqrt(l*(l+1))
    logd=[]
    for V in (C,T):
        R=V.conj().T@P@V
        H=V.conj().T@A@V
        logd.append(np.linalg.slogdet(H)[1]-np.linalg.slogdet(R)[1])
    return abs(logd[1]-logd[0])

# The spatial gradient relates to the temporal vertex through the single-particle gap.
def commutator(tag,M,pad):
    t,w=grid(24.25,3)
    labels,V=vertices(M,3,t,w,('tau','E'))
    labels=[(f,l) for f,l,r in labels]
    error=0.
    for m in range(-3,4):
        A=channel(tag,m,t,24.25,pad)
        B=channel(tag,m+M,t,24.25,pad)
        G,d,_,_=transitions(A,B,V)
        for l in range(1,4):
            test=np.sqrt(l*(l+1))*G[:,labels.index(('E',l))]-d*G[:,labels.index(('tau',l))]
            error=max(error,max(abs(test)))
    return error

# Test signed azimuthal sectors before taking the gauge quotient.
def run():
    v=np.array([5.,6.,8.,10.,12.,16.])
    out=[]
    for tag in ('D1','DD','11'):
        for M in (0,1,-1):
            lab,K,P=kernel(tag,M,[.7],v,3,80.25)
            G=gauges(lab,.7)
            C=adjust(K,tag,M,v,3,('tau','E','B','gn'))
            row=dict(tag=tag,M=M,comm=[commutator(tag,M,n) for n in (14,40)])
            for name,mat in [('vac',P[0]),('v5',K[0,0]),('v16',K[-1,0]),
                             ('C12',np.tensordot(intercept(v[:-1]),C[:-1,0],axes=1)),
                             ('C16',np.tensordot(intercept(v[1:]),C[1:,0],axes=1)),
                             ('R16',np.tensordot(intercept(v[1:]),K[1:,0],axes=1))]:
                row[name]=[np.linalg.norm(mat@G)/np.linalg.norm(mat),slices(mat,P[0],lab,.7)]
            print(row,flush=True)
            out.append(row)
            (ROOT/'data/ward.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    run()
