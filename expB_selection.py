# how much does choosing WHICH vertices to cut help, versus a random choice of the same shape? (k^2 detector, mu=6)
import numpy as np, json, time
from legacy_solver import *   # pilot runs of Section 7.6 used this pre-refactor penalised solver
rng=np.random.default_rng(5); p=0.5; mu=6.0
res=[]
for N in [40,60,90,120,180,240]:
    for h in range(3 if N<=180 else 2):
        A=(np.triu(rng.random((N,N))<p,1)); A=(A|A.T).astype(np.uint8); P=N*(N-1)/2
        D=p*p*(N-2); F=ftable("sq",N); lam=mu/D**2
        t=time.time()
        lab,J=solve(A,lam,F,standard_starts(A,rng,n_random=1),seed=h,ils_rounds=4)
        # same block sizes, random vertices
        sizes=np.bincount(lab); Jr=[]
        for _ in range(20):
            perm=rng.permutation(N); lr=np.empty(N,np.int64); i=0
            for b,sz in enumerate(sizes): lr[perm[i:i+sz]]=b; i+=sz
            Jr.append(objective(A,lr,lam,F)[0]/P)
        res.append(dict(N=N,h=h,Jopt=J/P,Jrand_same_shape=float(np.mean(Jr)),parts=sorted([int(c) for c in sizes],reverse=True)))
        print(res[-1],f"{time.time()-t:.0f}s",flush=True)
json.dump(res,open("expB.json","w"))
