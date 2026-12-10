import json, numpy as np, matplotlib
from fractions import Fraction
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S1,S2,S3="#2a78d6","#eb6834","#1baf7a"; INK="#0b0b0b"; INK2="#52514e"; GRID="#e4e3df"
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.edgecolor":INK2,"axes.labelcolor":INK,
  "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,
  "axes.grid":True,"grid.color":GRID,"grid.linewidth":0.6,"lines.linewidth":2})
D = json.load(open("frontier_demo.json"))
def supported(pareto):
    """Exact test: point i is optimal for min lam*s - d for some lam >= 0 (ties allowed)."""
    out = []
    for i, (di, si) in enumerate(pareto):
        lo, hi, ok = Fraction(0), None, True
        for j, (dj, sj) in enumerate(pareto):
            if i == j: continue
            si_, sj_ = Fraction(si), Fraction(sj)
            if si_ > sj_:
                b = Fraction(di - dj) / (si_ - sj_); hi = b if hi is None else min(hi, b)
            elif si_ < sj_:
                b = Fraction(dj - di) / (sj_ - si_); lo = max(lo, b)
            elif dj > di: ok = False
        out.append(ok and (hi is None or lo <= hi))
    return out
tot = uns = 0; inst_unsup = []
for r in D["small"]:
    sup = supported(r["pareto"]); tot += len(sup); uns += len(sup) - sum(sup)
    inst_unsup.append(len(sup) - sum(sup))
print(f"exact: {uns}/{tot} Pareto-optimal attacks unsupported ({100*uns/tot:.0f}%); instances with >=1 unsupported: {sum(1 for x in inst_unsup if x)}/{len(inst_unsup)}")
by = {}
for r, x in zip(D["small"], inst_unsup): by.setdefault(r["kind"], []).append((x, len(r["pareto"])))
for k, v in by.items(): print(k, "unsupported/pareto:", sum(a for a, _ in v), "/", sum(b for _, b in v))
# pick a c3 instance with the median number of unsupported points among those with >= 2
cands = [(x, i) for i, (r, x) in enumerate(zip(D["small"], inst_unsup)) if r["kind"] == "c3" and x >= 2]
x, i = sorted(cands)[len(cands) // 2] if cands else max((x, i) for i, x in enumerate(inst_unsup))
r = D["small"][i]; P = r["pareto"]; sup = supported(P)
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.1))
ax = axs[0]
ds = [d for d, s in P]; ss = [s for d, s in P]
ax.step(ds, ss, where="post", color=INK2, lw=1, zorder=1)
hull = [(d, s) for (d, s), k in zip(P, sup) if k]
ax.plot([h[0] for h in hull], [h[1] for h in hull], color=S1, lw=1.2, ls="--", zorder=2, label="lower convex hull (reachable by some $\\lambda$)")
ax.scatter([d for (d, s), k in zip(P, sup) if k], [s for (d, s), k in zip(P, sup) if k], s=28, color=S1, zorder=3, label="supported")
ax.scatter([d for (d, s), k in zip(P, sup) if not k], [s for (d, s), k in zip(P, sup) if not k], s=28, facecolor="white", edgecolor=S2, lw=1.6, zorder=3, label="unsupported (no $\\lambda$ finds it)")
ax.set_xlabel("damage (pairs disconnected)"); ax.set_ylabel(r"suspicion (red $K_{2,3}$)")
ax.set_title(f"Exact frontier, $G({r['N']},{r['p']})$, $f(k)=\\binom{{k}}{{3}}$", fontsize=9)
ax.legend(frameon=False, fontsize=7.3, loc="upper left")
ax = axs[1]; D2 = json.load(open("frontier_demo2.json")); B2 = D2["c3"]; N2 = B2["N"]; M = N2 * (N2 - 1) // 2
env = sorted(B2["envelope"], key=lambda t: t[0])
ax.step([d / M for d, s in env], [s for d, s in env], where="post", color=S2, label="frontier: $\\lambda$-sweep + seeded Con($\\varphi$)")
ax.scatter([d / M for d, s in env], [s for d, s in env], s=12, color=S2, zorder=3)
B1 = D["big"]["c3"]
ax.scatter([c["damage"] / M for c in B1["constrained"]], [c["susp"] for c in B1["constrained"]], s=14, color=INK2, alpha=0.6, zorder=2, label="Con($\\varphi$) alone, unseeded")
ax.scatter([d / M for d, s, lb in B2["penalised"]], [s for d, s, lb in B2["penalised"]], s=40, marker="x", color=S1, lw=1.6, zorder=4, label="penalised form, 14 values of $\\lambda$")
ax.set_yscale("symlog", linthresh=1)
ax.set_xlabel("damage (fraction of pairs)"); ax.set_ylabel(r"suspicion (red $K_{2,3}$)")
ax.set_title(f"$G({N2},1/2)$, $f(k)=\\binom{{k}}{{3}}$", fontsize=9)
ax.legend(frameon=False, fontsize=7.3, loc="upper left")
fig.tight_layout(); fig.savefig("../paper/fig_solver_frontier.pdf"); fig.savefig("fig_solver_frontier.png", dpi=110)
print("example instance", r["N"], r["p"], r["h"], r["kind"], "pareto", len(P), "unsupported", len(P) - sum(sup))
print("N=60 c3 envelope points", len(env), "penalised", len(B2["penalised"]))
