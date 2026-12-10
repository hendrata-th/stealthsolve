"""(1) Exact frontiers on small hosts: how many Pareto-optimal attacks does a lambda-sweep miss?
   (2) G(60,1/2): constrained (epsilon-constraint) frontier vs penalised lambda-sweep."""
import numpy as np, json, time
from stealthsolve import *
rng = np.random.default_rng(7)
def host(N, p):
    A = np.triu(rng.random((N, N)) < p, 1); return (A | A.T).astype(np.uint8)
def lower_hull(xs, ys):
    pts = sorted(zip(xs, ys)); hull = []
    for x, y in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= 0: hull.pop()
            else: break
        hull.append((x, y))
    return hull
out = {"small": [], "big": {}}
# (1) exact
for N, p in [(10, 0.6), (10, 0.75)]:
    for h in range(4):
        A = host(N, p); M = N * (N - 1) // 2
        for kind in ["lin", "sq", "c3"]:
            F = ftable(kind, N); best = exact_frontier_partitions(A, F)
            # Pareto points in (damage, Susp): damage = M - pc, want large damage, small Susp
            pts = [(M - pc, best[pc]) for pc in range(M + 1) if np.isfinite(best[pc])]
            pts.sort(key=lambda t: -t[0])                      # by damage descending
            pareto = []; cur = np.inf
            for d, s in sorted(pts, key=lambda t: (t[1], -t[0])):  # by Susp ascending
                if not pareto or d > pareto[-1][0]: pareto.append((d, s))
            # supported = on lower convex hull of (Susp vs damage) i.e. minimise lam*s - d
            sup = set()
            for lam in np.exp(np.linspace(-12, 6, 4000)):
                j = min(range(len(pareto)), key=lambda i: lam * pareto[i][1] - pareto[i][0]); sup.add(j)
            sup.add(0)
            out["small"].append(dict(N=N, p=p, h=h, kind=kind, pareto=[(int(d), float(s)) for d, s in pareto],
                                     supported=sorted(int(i) for i in sup)))
tot = sum(len(r["pareto"]) for r in out["small"]); uns = sum(len(r["pareto"]) - len(r["supported"]) for r in out["small"])
print(f"exact small hosts: {uns}/{tot} Pareto-optimal attacks are unsupported (missed by every lambda)", flush=True)
# (2) heuristic frontier on G(60,1/2), C(k,3) detector
N, p = 60, 0.5; A = host(N, p); M = N * (N - 1) // 2
for kind in ["c3", "sq"]:
    F = ftable(kind, N); t = time.time()
    phis = sorted(set(int(M * (1 - d)) for d in np.linspace(0.0, 0.95, 25)))
    con = []; prev = None
    for phi in sorted(phis, reverse=True):             # from small damage to large, warm-started
        extra = [prev] if prev is not None else []
        lab, s, pc = solve(A, F, standard_starts(A, rng, extra=extra, n_random=1), phi=phi, seed=phi, ils_rounds=6)
        prev = lab; con.append(dict(phi=phi, damage=int(M - pc), susp=float(s), blocks=sorted(np.bincount(lab).tolist(), reverse=True)[:6]))
    cbar = p * p * (N - 2); fc = {"sq": cbar ** 2, "c3": cbar ** 3 / 6}[kind]
    pen = []
    for lb in np.exp(np.linspace(np.log(0.3), np.log(40), 14)):
        lab, s, pc = solve(A, F, standard_starts(A, rng, n_random=1), lam=lb / fc, seed=int(lb * 100), ils_rounds=6)
        pen.append(dict(lambar=float(lb), damage=int(M - pc), susp=float(s)))
    out["big"][kind] = dict(N=N, p=p, constrained=con, penalised=pen, fc=fc)
    print(kind, f"{time.time() - t:.0f}s", flush=True)
json.dump(out, open("frontier_demo.json", "w"))
