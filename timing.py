import numpy as np, time, json
from stealthsolve import *
rng = np.random.default_rng(3); rows = []
for N in [60, 120, 240]:
    A = np.triu(rng.random((N, N)) < 0.5, 1); A = (A | A.T).astype(np.uint8); M = N * (N - 1) // 2
    F = ftable("c3", N); cbar = 0.25 * (N - 2); lam = 6.0 / (cbar ** 3 / 6)
    t = time.time(); lab, s, pc = solve(A, F, standard_starts(A, rng, n_random=1), lam=lam, seed=1, ils_rounds=6)
    tp = time.time() - t
    t = time.time(); lab2, s2, pc2 = solve(A, F, standard_starts(A, rng, n_random=1), phi=int(0.8 * M), seed=1, ils_rounds=6)
    tc = time.time() - t
    rows.append(dict(N=N, penalised_s=round(tp, 1), constrained_s=round(tc, 1)))
    print(rows[-1], flush=True)
json.dump(rows, open("timing.json", "w"))
