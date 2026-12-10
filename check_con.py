import numpy as np, json, time
from stealthsolve import *
rng = np.random.default_rng(7)
def host(N, p):
    A = np.triu(rng.random((N, N)) < p, 1); return (A | A.T).astype(np.uint8)
for N, p in [(10, 0.6), (10, 0.75)]:
    for h in range(4): host(N, p)
N, p = 60, 0.5; A = host(N, p); M = N * (N - 1) // 2
D = json.load(open("frontier_demo2.json"))
rng2 = np.random.default_rng(99)
for kind in ["c3"]:
    F = ftable(kind, N)
    pen = D[kind]["penalised"]
    for dmg, s_pen, lb in pen[::3]:
        phi = M - dmg; t = time.time()
        lab, s, pc = solve_constrained(A, F, phi, rng2)
        print(kind, f"damage={dmg} penalised susp={s_pen:.0f} | solve_constrained susp={s:.0f} pc={pc}<= {phi}  ratio={s/s_pen:.3f} ({time.time()-t:.0f}s)", flush=True)
