# lambda-path on G(N,1/2): optimal damage vs alarm price, three detectors, two sizes, with continuation
import numpy as np, json, time
from legacy_solver import *   # pilot runs of Section 7.6 used this pre-refactor penalised solver
rng=np.random.default_rng(11); p=0.5
mus=np.exp(np.linspace(np.log(0.3),np.log(40),18))
out={}
for N in [60,120]:
    A=(np.triu(rng.random((N,N))<p,1)); A=(A|A.T).astype(np.uint8); P=N*(N-1)/2
    D=p*p*(N-2)
    for kind in ["lin","sq","c3"]:
        F=ftable(kind,N); fD={"lin":D,"sq":D**2,"c3":D**3/6}[kind]
        prev=None; rows=[]
        for mu in mus[::-1]:                       # from expensive alarms to cheap, warm-started
            lam=mu/fD; t=time.time()
            lab,J=solve(A,lam,F,standard_starts(A,rng,prev=prev,n_random=1),seed=int(mu*100),ils_rounds=5)
            _,s,pc=objective(A,lab,lam,F); prev=lab
            rows.append(dict(mu=float(mu),d=1-pc/P,J=J/P,susp=lam*s/P,parts=sorted([int(c) for c in np.bincount(lab)],reverse=True)))
            print(N,kind,round(mu,2),round(1-pc/P,3),rows[-1]["parts"][:5],f"{time.time()-t:.0f}s",flush=True)
        out[f"{N}_{kind}"]=rows
json.dump(out,open("expA.json","w"))
