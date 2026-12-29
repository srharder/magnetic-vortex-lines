"""Run all angular channels for each case together. Checkpoint each solution in this directory."""
import sys, time, subprocess, json
from pathlib import Path
start=time.time()
which=sys.argv[1]
if which=='A':
    cases=[('bulk',0,-1,1,'flux1'),('bulk',0,-2,1,'flux2'),
           ('balanced',0,-.5,4,'balanced4'),('balanced',0,-.5,7,'balanced7'),
           ('end',0,-.5,4,'qed4'),('end',0,-.5,7,'qed7')]
    cases += [('line',-.3136*i/8,0,1,'line'+str(i)) for i in range(9)]
elif which=='B':
    cases=[]
    for P in [4,7]:
        for label,c,f in [('pure',-.3135855777,0.),('f01',-.3106751913,.01),('f02',-.3076843935,.02)]:
            cases.append(('end',c,-.5,P,label+str(P),'--f',f))
        for q in [-1,-2]:
            cases.append(('def',-.3135855777,q,P,'def'+str(-q)+'P'+str(P)))
    cases.append(('end',-.3135855777,-.5,7,'fine','--solve',10,12,16,20,24,'--extra',36,'--scale',5.8))
elif which=='C':
    cases=[]
    for label,c,f in [('pure',-.3135855777,0.),('f01',-.3106751913,.01),('f02',-.3076843935,.02)]:
        cases.append(('end',c,-.5,10,label+'10','--f',f,'--solve',12,16,20,24,'--seed',label+'7.json'))
    for q in [-1,-2]:
        name='def'+str(-q)+'P'
        cases.append(('def',-.3135855777,q,10,name+'10','--solve',12,16,20,24,'--seed',name+'7.json'))
else:
    cases=json.loads(sys.argv[2])
for k,c,q,P,name,*rest in cases:
    cmd=[sys.executable,'scan.py',k,str(c),str(q),str(P),name,'--jobs','8',*map(str,rest)]
    subprocess.run(cmd,check=True)
    Path('elapsed_'+which+'.txt').write_text(str(time.time()-start))
print('seconds',time.time()-start)
