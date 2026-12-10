"""Validation suite for stealthsolve (all comparisons against exact methods)."""
import numpy as np, time, json, sys
from stealthsolve import *
rng = np.random.default_rng(2026)
def host(N, p):
    A = np.triu(rng.random((N, N)) < p, 1); return (A | A.T).astype(np.uint8)
report = {}

# V1: incremental updates vs recomputation from scratch
t = time.time(); bad = tot = 0
for trial in range(400):
    N = int(rng.integers(5, 16)); A = host(N, rng.uniform(0.2, 0.9))
    F = ftable(["lin", "sq", "c3"][trial % 3], N)
    lab = relabel(rng.integers(0, 4, N)); R, C = build(A, lab); sizes = np.bincount(lab, minlength=N + 1).astype(np.int64)
    for _ in range(10):
        v = int(rng.integers(N)); b = int(rng.integers(0, N + 1))
        if b == lab[v] or (sizes[lab[v]] == 1 and sizes[b] == 0): continue
        s0, _ = susp_pc(A, lab, F); d = move_dsusp(v, b, lab, A, R, C, F)
        apply_move(v, b, lab, sizes, A, R, C); s1, _ = susp_pc(A, lab, F)
        R2, C2 = build(A, lab); off = ~np.eye(N, dtype=bool); tot += 1
        bad += (abs(s1 - s0 - d) > 1e-9) or (not np.array_equal(C2[off], C[off])) or (not np.array_equal(R2, R))
report["V1_incremental"] = dict(moves=tot, errors=int(bad), secs=round(time.time() - t, 1))
print(report["V1_incremental"], flush=True)

# V2 + V3: penalised and constrained heuristics vs exhaustive frontier (all set partitions)
t = time.time(); pen_ok = pen_tot = con_ok = con_tot = sc_ok = sc_tot = 0; misses = []
for N, p in [(9, 0.6), (10, 0.6), (10, 0.75)]:
    for h in range(3):
        A = host(N, p); M = N * (N - 1) // 2; D = p * p * (N - 2)
        for kind in ["lin", "sq", "c3"]:
            F = ftable(kind, N)
            best = exact_frontier_partitions(A, F); front = np.minimum.accumulate(best)
            pcs = np.arange(M + 1)
            for mu in [0.3, 1.0, 2.5, 6.0, 20.0]:
                fD = max(F[int(round(D))], 1.0); lam = mu / fD
                ex = np.min(np.where(np.isfinite(best), lam * best + pcs, np.inf))
                lab, s, pc = solve(A, F, standard_starts(A, rng), lam=lam, seed=h, ils_rounds=15)
                pen_tot += 1; ok = abs(lam * s + pc - ex) < 1e-7; pen_ok += ok
                if not ok: misses.append(("pen", N, kind, mu, ex, lam * s + pc))
            for phi in range(0, M + 1, 3):
                lab, s, pc = solve(A, F, standard_starts(A, rng), phi=phi, seed=h, ils_rounds=15)
                con_tot += 1; ok = (pc <= phi) and abs(s - front[phi]) < 1e-7; con_ok += ok
                if not ok: misses.append(("con", N, kind, phi, front[phi], s, pc))
            for phi in range(1, M + 1, 5):
                lab, s, pc = solve_constrained(A, F, phi, rng, ils_rounds=10)
                sc_tot += 1; ok = (pc <= phi) and abs(s - front[phi]) < 1e-7; sc_ok += ok
                if not ok: misses.append(("solve_constrained", N, kind, phi, front[phi], s, pc))
report["V2_penalised_vs_exhaustive"] = dict(ok=int(pen_ok), total=pen_tot)
report["V3_constrained_vs_exhaustive"] = dict(ok=int(con_ok), total=con_tot, secs=round(time.time() - t, 1))
report["V3b_solve_constrained_vs_exhaustive"] = dict(ok=int(sc_ok), total=sc_tot)
print(report["V2_penalised_vs_exhaustive"], report["V3_constrained_vs_exhaustive"], report["V3b_solve_constrained_vs_exhaustive"], misses[:5], flush=True)

# V4: penalised heuristic vs subset DP (f(k)=k), N = 16, 18
t = time.time(); ok = tot = 0; dpm = []
for N in [16, 18]:
    for h in range(3):
        A = host(N, 0.5); F = ftable("lin", N); D = 0.25 * (N - 2)
        for mu in [0.5, 1.5, 2.5, 6.0]:
            lam = mu / D; ex = exact_dp_additive(A, lam)
            lab, s, pc = solve(A, F, standard_starts(A, rng), lam=lam, seed=h, ils_rounds=15)
            tot += 1; good = abs(lam * s + pc - ex) < 1e-7; ok += good
            if not good: dpm.append((N, mu, ex, lam * s + pc))
report["V4_penalised_vs_DP_lin"] = dict(ok=int(ok), total=tot, secs=round(time.time() - t, 1))
print(report["V4_penalised_vs_DP_lin"], dpm[:5], flush=True)

# V5: constrained heuristic never worse than the exact best 2-block attack (N = 20)
t = time.time(); ok = tot = 0
for h in range(2):
    N = 20; A = host(N, 0.5)
    for kind in ["lin", "sq", "c3"]:
        F = ftable(kind, N); bb = exact_bipartition_frontier(A, F)
        for s_ in [1, 2, 3, 5, 8, 10]:
            phi = comb(s_, 2) + comb(N - s_, 2)
            lab, s, pc = solve_constrained(A, F, phi, rng, ils_rounds=8)
            tot += 1; ok += (pc <= phi) and (s <= bb[s_] + 1e-7)
report["V5_constrained_vs_exact_bipartitions_N20"] = dict(ok=int(ok), total=tot, secs=round(time.time() - t, 1))
print(report["V5_constrained_vs_exact_bipartitions_N20"], flush=True)
json.dump(report, open("validation_report.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
