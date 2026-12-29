"""Quarter-minus-half check for the local mass-bilinear squared photon tail.
Only the azimuth m=0 containing the j=0 orbital changes for M=0.
The triangle rule couples that state to j=l. All other terms cancel.
"""
from axial import np,hd,grid,harmonics,loop,smooth,rich,json,DATA
from limits import mask,matrices,L,X0,CENTRAL

# Compute the change in the full density/magnetic block from axial spinors.
def change(om,lam,emax,nth):
    t,w=grid(nth)
    b=harmonics(0,16,t,w,False)
    blocks=[]
    for fill in (.25,.5):
        st={0:[(None,1.,smooth(0,1,t,emax,fill))]}
        blocks.append(loop(st,0,b,om,lam)[0])
    return blocks[0]-blocks[1]

# Apply the same five-scale kernel intercept before the occupation difference of logs.
def trace(d,z,stop,sign):
    v=z['Lams'][stop-5:stop]
    q=rich(d[stop-5:stop],v)
    k=rich(z['K'][stop-5:stop],v)
    tt,bb=k[:,:16],k[:,16:]
    j=np.arange(16)
    gain=-q[:,j,j+16]*q[:,j+16,j]/(tt*bb)
    assert abs(gain.imag).max()<1e-11
    assert gain.real.min()>-1e-11
    ell=j+1
    om=z['omega']
    terms=np.log1p(sign*gain.real)*(2*ell+1)*z['weights'][:,None]/(2*np.pi)
    arg=(ell*(ell+1)+om[:,None]**2)/L[:,None,None]**2
    return np.array([(hd.taper(arg,x)*terms).sum(axis=(1,2)) for x in X0])

# Fit M1 and M3 terms on the primary and late windows.
def main():
    z=np.load(DATA/'axial1.npz')
    lam,om=z['Lams'],z['omega']
    d=change(om,lam,20.,136)
    check=change(om,lam,26.,172)
    j=np.arange(16)
    off=d.copy()
    off[:,:,j,j+16]=off[:,:,j+16,j]=0.
    result=dict(max_off=abs(off).max(),grid_difference=abs(check-d).max(),prediction=-4/np.pi**3)
    for sign in (1,-1):
        r48=trace(d,z,7,sign)
        r56=trace(d,z,8,sign)
        data=r56+CENTRAL*(r56-r48)
        for lo in (8.,10.):
            X,P,sel=matrices(lo,16.)
            coeff=P@data[sel]
            result[f'{sign}_{lo}']=dict(intercept=coeff[0],M1=coeff[1],M3=coeff[2],
                    rel=abs(coeff[1]/result['prediction']-1),rms=np.std(data[sel]-X[sel]@coeff))
    print(result)
    (DATA/'quarter.json').write_text(json.dumps(result,indent=1)+'\n')

if __name__=='__main__':
    main()
