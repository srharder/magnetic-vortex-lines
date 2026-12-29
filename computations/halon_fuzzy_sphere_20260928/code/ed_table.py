import json,glob,sys
import numpy as np
def load(pattern):
    rows=[]
    for f in sorted(glob.glob(pattern)):
        r=json.load(open(f))
        if 'E_pp_Q0_M1' not in r: continue
        E0=r['E00']; Epp=r['Epp']; sh=(Epp-E0)/2
        pp0=r['E_pp_Q0_M0']; m1=r['E_pp_Q0_M1']
        d=dict(N=r['N_orb'],h=r['h'],h0=r['couplings']['h0'],vT=r['vT'],vJ=r['vJ'],g=r['g']['g'],
               e_end=r['E_p0_Q_half'][0]-E0-sh, e_end_desc=r['E_p0_Q_half'][1]-E0-sh, e_end3=r['E_p0_Q_3half'][0]-E0-sh,
               e_Q1=r['E_pp_Q1_M0'][0]-Epp, e_Q1b=r['E_pp_Q1_M0'][1]-Epp, e_Q2=r['E_pp_Q2_M0'][0]-Epp,
               e_odd=[x['E']-Epp for x in pp0[1:] if x['C']<0][0],
               e_even=[x['E']-Epp for x in pp0[1:] if x['C']>0][0],
               e_disp=[x['E']-Epp for x in m1 if x['C']>0][0],
               e_m1odd=[x['E']-Epp for x in m1 if x['C']<0][0],
               e_phi=r['E_bulk_Q1_M0'][0]-E0, e_t=r['E_bulk_Q2_M0'][0]-E0, e_S=r['E_bulk_Q0_M0'][1]-E0,
               e_J=r['E_bulk_Q0_M1'][0]-E0, e_T=r['E_bulk_Q0_M2'][0]-E0, line_energy=sh, secs=r.get('seconds'))
        rows.append(d)
    return rows
if __name__=='__main__':
    rows=load(sys.argv[1])
    print(' N     h      g     end(T)   Q1(T)   odd(T)  even(T) disp(T) | odd(D)  Q1(D) even(D)  Q2(D) | J(T)')
    for d in sorted(rows,key=lambda d:(d['h0'],d['N'],d['h'])):
        vT=d['vT']; vD=d['e_disp']/2
        print('%2d %6.3f %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f | %6.4f %6.4f %6.4f %6.4f | %6.4f'%(d['N'],d['h'],d['g'],d['e_end']/vT,d['e_Q1']/vT,d['e_odd']/vT,d['e_even']/vT,d['e_disp']/vT,
              d['e_odd']/vD,d['e_Q1']/vD,d['e_even']/vD,d['e_Q2']/vD,d['e_J']/vT))
