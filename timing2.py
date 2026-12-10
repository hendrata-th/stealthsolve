import numpy as np, time, json
from stealthsolve import *
rng = np.random.default_rng(3); rows = []
for N in [60, 120]:
    A = np.triu(rng.random((N, N)) < 0.5, 1); A = (A | A.T).astype(np.uint8); M = N * (N - 1) // 2
    F = ftable("c3", N)
    t = time.time(); lab, s, pc = solve_constrained(A, F, int(0.8 * M), rng); rows.append(dict(N=N, solve_constrained_s=round(time.time() - t, 1)))
    print(rows[-1], flush=True)
json.dump(rows, open("timing2.json", "w"))
