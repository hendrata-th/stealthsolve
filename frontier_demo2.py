import numpy as np, json, time
from stealthsolve import *
rng = np.random.default_rng(7)
def host(N, p):
    A = np.triu(rng.random((N, N)) < p, 1); return (A | A.T).astype(np.uint8)
# reproduce the same G(60,1/2) host as frontier_demo.py: it was drawn after the 24 small hosts
for N, p in [(10, 0.6), (10, 0.75)]:
    for h in range(4): host(N, p)
out = {}
N, p = 60, 0.5; A = host(N, p); M = N * (N - 1) // 2
for kind in ["c3", "sq"]:
    F = ftable(kind, N); cbar = p * p * (N - 2); fc = {"sq": cbar ** 2, "c3": cbar ** 3 / 6}[kind]
    t = time.time()
    phis = sorted(set(int(M * (1 - d)) for d in np.linspace(0.0, 0.95, 25)))
    lams = [lb / fc for lb in np.exp(np.linspace(np.log(0.3), np.log(40), 14))]
    env, pen, con = frontier(A, F, phis, lams, rng)
    # how often does a penalised point beat the constrained-only result at the same phi?
    out[kind] = dict(N=N, p=p, envelope=[(int(M - pc), float(s)) for pc, s, _ in env],
                     penalised=[(int(M - pc), float(s), float(lam * fc)) for pc, s, _, lam in pen],
                     constrained=[(int(M - pc), float(s), int(phi)) for pc, s, _, phi in con])
    beat = 0
    for pc, s, _, lam in pen:
        fr = min([c[1] for c in con if c[0] <= pc] or [np.inf])
        beat += s < fr - 1e-9
    print(kind, f"{time.time()-t:.0f}s", "envelope points", len(env), "| penalised points beating seeded constrained:", beat, "of", len(pen), flush=True)
json.dump(out, open("frontier_demo2.json", "w"))
