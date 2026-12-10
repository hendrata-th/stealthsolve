"""stealthsolve: attacker's problem for the pair-level stealth/damage objective.

Host: graph Gamma on V = {0..N-1}, adjacency matrix A (uint8, symmetric, zero diagonal).
Attack: red edge set R. Blue graph B = Gamma - R.
  Susp_f(R) = sum_{u<v} f(codeg_R(u,v))        (risk: alarms)
  PC(B)     = #pairs joined by a blue path      (service; damage = C(N,2) - PC)

By the partition lemma, every attack can be replaced by "red = host edges between blocks of a
vertex partition P" without increasing Susp or PC. We therefore search over partitions, encoded
as labels lab[v] in {0..N-1}, using PC_lab(P) = sum_blocks C(|block|,2) (>= PC; equal once blocks
are Gamma-connected, which split_components enforces at no cost).

Problems solved
  penalised   : minimise lam*Susp + PC_lab
  constrained : minimise Susp subject to PC_lab <= phi   (minimum-damage / epsilon-constraint form;
                ties broken by smaller PC_lab)
Exact methods (for certification)
  exact_frontier_partitions : all set partitions (N <= 11): exact min Susp for every PC value
  exact_bipartition_frontier: Gray-code enumeration of all 2-block attacks (N <= ~24)
  exact_dp_additive         : subset DP, exact for f(k)=k (cost additive over blocks), N <= ~20
"""
import numpy as np
from numba import njit
from math import comb

# ----------------------------------------------------------------------------- detectors
def ftable(kind, N):
    """f as a lookup table on 0..N.  'lin': k; 'sq': k^2; 'cB': C(k,B) (red K_{2,B} count)."""
    k = np.arange(N + 1, dtype=np.float64)
    if kind == "lin": return k.copy()
    if kind == "sq":  return k ** 2
    if kind[0] == "c":
        b = int(kind[1:]); return np.array([comb(int(x), b) for x in k], dtype=np.float64)
    raise ValueError(kind)

# ----------------------------------------------------------------------------- state
@njit(cache=True)
def build(A, lab):
    """Red matrix R (host edges between different blocks) and red codegree matrix C = R R."""
    N = A.shape[0]
    R = np.zeros((N, N), np.int8)
    for i in range(N):
        for j in range(N):
            if A[i, j] and lab[i] != lab[j]: R[i, j] = 1
    C = np.zeros((N, N), np.int32)
    for i in range(N):
        for w in range(N):
            if R[i, w]:
                for j in range(N):
                    if R[w, j]: C[i, j] += 1
    return R, C

@njit(cache=True)
def susp_pc(A, lab, F):
    """(Susp, PC_lab) of a labelling, from scratch: O(N^3)."""
    N = A.shape[0]
    R, C = build(A, lab)
    s = 0.0
    for i in range(N):
        for j in range(i + 1, N): s += F[C[i, j]]
    sizes = np.zeros(N + 1, np.int64)
    for i in range(N): sizes[lab[i]] += 1
    pc = 0
    for t in range(N + 1): pc += sizes[t] * (sizes[t] - 1) // 2
    return s, pc

@njit(cache=True)
def move_dsusp(v, b, lab, A, R, C, F):
    """Exact change of Susp when v moves to block b (Lemma: only pairs (v,y) and pairs meeting W change).
    W = {w in N(v): red status of vw flips}; cost O(|W| N)."""
    N = A.shape[0]
    if lab[v] == b: return 0.0
    rnew = np.zeros(N, np.int8); delta = np.zeros(N, np.int8)
    W = np.empty(N, np.int64); nW = 0
    for w in range(N):
        if A[v, w]:
            rnew[w] = 1 if lab[w] != b else 0
            d = rnew[w] - R[v, w]
            if d != 0:
                delta[w] = d; W[nW] = w; nW += 1
    if nW == 0: return 0.0
    ds = 0.0
    for y in range(N):                       # pairs (v, y): codeg changes by sum_{w in W} delta_w R[w,y]
        if y == v: continue
        add = 0
        for k in range(nW):
            w = W[k]
            if w != y and R[w, y]: add += delta[w]
        if add != 0:
            c = C[v, y]; ds += F[c + add] - F[c]
    for k in range(nW):                      # pairs (x, y), x in W, y != v: change rnew_x rnew_y - r_x r_y
        x = W[k]
        for y in range(N):
            if y == v or y == x: continue
            if delta[y] != 0 and y < x: continue      # pair inside W counted once
            ch = rnew[x] * rnew[y] - R[v, x] * R[v, y]
            if ch != 0:
                c = C[x, y]; ds += F[c + ch] - F[c]
    return ds

@njit(cache=True)
def apply_move(v, b, lab, sizes, A, R, C):
    """Move v to block b and update R, C (off-diagonal entries exact; diagonal unused)."""
    N = A.shape[0]
    a = lab[v]
    rold = R[v].copy()
    for w in range(N):
        if A[v, w]:
            nr = 1 if lab[w] != b else 0
            R[v, w] = nr; R[w, v] = nr
    for y in range(N):
        s = 0
        for w in range(N):
            if R[v, w] and R[w, y]: s += 1
        C[v, y] = s; C[y, v] = s
    for x in range(N):
        if x == v or rold[x] == R[v, x]: continue
        for y in range(N):
            if y == v or y == x: continue
            if rold[y] != R[v, y] and y < x: continue
            ch = R[v, x] * R[v, y] - rold[x] * rold[y]
            if ch != 0:
                C[x, y] += ch; C[y, x] += ch
    lab[v] = b; sizes[a] -= 1; sizes[b] += 1

@njit(cache=True)
def _sizes(lab, N):
    sizes = np.zeros(N + 1, np.int64)
    for i in range(N): sizes[lab[i]] += 1
    return sizes

@njit(cache=True)
def _empty_label(sizes):
    for t in range(sizes.shape[0]):
        if sizes[t] == 0: return t
    return -1

# ----------------------------------------------------------------------------- local search
@njit(cache=True)
def local_search(A, lab, lam, phi, F, constrained, seed, max_sweeps=500):
    """Best-improvement vertex relocation (to any existing block or a new block).
    penalised  : accept iff lam*dS + dPC < 0
    constrained: only moves with PC + dPC <= phi; accept iff (dS, dPC) <lex (0, 0)
    Every accepted move strictly decreases the objective, so the search terminates."""
    N = A.shape[0]
    np.random.seed(seed)
    R, C = build(A, lab)
    sizes = _sizes(lab, N)
    pc = 0
    for t in range(N + 1): pc += sizes[t] * (sizes[t] - 1) // 2
    for sweep in range(max_sweeps):
        improved = False
        for v in np.random.permutation(N):
            a = lab[v]; empty = _empty_label(sizes)
            bS = 0.0; bP = 0; bv = 0.0; bt = -1
            for t in range(N + 1):
                if t == a: continue
                if sizes[t] == 0 and (t != empty or sizes[a] == 1): continue
                dpc = sizes[t] - (sizes[a] - 1)
                if constrained and pc + dpc > phi: continue
                dS = move_dsusp(v, t, lab, A, R, C, F)
                if constrained:
                    better = (dS < -1e-9) or (abs(dS) <= 1e-9 and dpc < 0)
                    if better and (bt < 0 or dS < bS - 1e-9 or (abs(dS - bS) <= 1e-9 and dpc < bP)):
                        bS = dS; bP = dpc; bt = t
                else:
                    val = lam * dS + dpc
                    if val < -1e-9 and (bt < 0 or val < bv - 1e-12):
                        bv = val; bt = t; bP = dpc
            if bt >= 0:
                apply_move(v, bt, lab, sizes, A, R, C); pc += bP; improved = True
        if not improved: break
    return lab

@njit(cache=True)
def swap_pass(A, lab, lam, F, constrained, seed, max_rounds=50):
    """Exchange two vertices in different blocks. Block sizes (hence PC_lab and feasibility) are unchanged,
    so a swap is accepted iff it lowers Susp. Evaluated exactly as two successive relocations."""
    N = A.shape[0]
    np.random.seed(seed)
    R, C = build(A, lab); sizes = _sizes(lab, N)
    for rnd in range(max_rounds):
        improved = False
        for u in np.random.permutation(N):
            for v in range(N):
                a = lab[u]; b = lab[v]
                if a == b: continue
                d1 = move_dsusp(u, b, lab, A, R, C, F)
                apply_move(u, b, lab, sizes, A, R, C)
                d2 = move_dsusp(v, a, lab, A, R, C, F)
                if d1 + d2 < -1e-9:
                    apply_move(v, a, lab, sizes, A, R, C); improved = True
                else:
                    apply_move(u, a, lab, sizes, A, R, C)
        if not improved: break
    return lab

@njit(cache=True)
def repair(A, lab, phi, F):
    """Restore PC <= phi by repeatedly moving one vertex into a new block, choosing the move with the
    smallest Susp increase per unit of PC removed (moves to a new block always lower PC)."""
    N = A.shape[0]
    R, C = build(A, lab); sizes = _sizes(lab, N)
    pc = 0
    for t in range(N + 1): pc += sizes[t] * (sizes[t] - 1) // 2
    while pc > phi:
        empty = _empty_label(sizes)
        best = 1e300; bv = -1; bgain = 0
        for v in range(N):
            a = lab[v]
            if sizes[a] <= 1: continue
            gain = sizes[a] - 1
            dS = move_dsusp(v, empty, lab, A, R, C, F)
            r = dS / gain
            if r < best: best = r; bv = v; bgain = gain
        apply_move(bv, empty, lab, sizes, A, R, C); pc -= bgain
    return lab

def relabel(lab):
    _, inv = np.unique(lab, return_inverse=True); return inv.astype(np.int64)

def split_components(A, lab):
    """Split every block into its Gamma-components: same red set, PC_lab does not increase."""
    import scipy.sparse.csgraph as cg
    lab = lab.copy(); nxt = lab.max() + 1
    for t in np.unique(lab):
        idx = np.where(lab == t)[0]
        if len(idx) < 2: continue
        n, comp = cg.connected_components(A[np.ix_(idx, idx)], directed=False)
        for c in range(1, n):
            lab[idx[comp == c]] = nxt; nxt += 1
    return relabel(lab)

def value(A, lab, F, lam, phi, constrained):
    s, pc = susp_pc(A, lab, F)
    if constrained: return (s, pc) if pc <= phi else (np.inf, pc)
    return (lam * s + pc, 0)

def merge_pass(A, lab, F, lam, phi, constrained, max_blocks=40):
    """Merge the pair of blocks that improves the objective most, while some merge improves it.
    (Merging never increases Susp: Lemma 'lattice monotonicity'.)"""
    lab = relabel(lab); cur = value(A, lab, F, lam, phi, constrained)
    while lab.max() + 1 >= 2 and lab.max() + 1 <= max_blocks:
        k = lab.max() + 1; best = (cur, None)
        for a in range(k):
            for b in range(a + 1, k):
                t = lab.copy(); t[t == b] = a; t = relabel(t)
                vt = value(A, t, F, lam, phi, constrained)
                if vt < best[0] and (vt[0] < best[0][0] - 1e-9 or not constrained): best = (vt, t)
        if best[1] is None: break
        cur, lab = best
    return lab

def polish(A, lab, F, lam, phi, constrained, seed):
    lab = relabel(lab).copy()
    if constrained: lab = repair(A, lab, phi, F)
    lab = local_search(A, lab, lam, phi, F, constrained, seed)
    lab = local_search(A, split_components(A, lab), lam, phi, F, constrained, seed + 1)
    lab = local_search(A, merge_pass(A, lab, F, lam, phi, constrained), lam, phi, F, constrained, seed + 2)
    if A.shape[0] <= 40:
        lab = swap_pass(A, relabel(lab), lam, F, constrained, seed + 3, 5)
        lab = local_search(A, lab, lam, phi, F, constrained, seed + 4)
    return relabel(lab)

def solve(A, F, starts, lam=None, phi=None, seed=0, ils_rounds=30):
    """Iterated local search. Give lam (penalised) or phi (constrained). Returns (labels, Susp, PC_lab).
    Anytime: the returned labelling is feasible and its value is exactly recomputed from scratch."""
    constrained = phi is not None
    lam = 0.0 if lam is None else float(lam); phi = 0 if phi is None else int(phi)
    N = A.shape[0]; rng = np.random.default_rng(seed)
    best, bestv = None, (np.inf, np.inf)
    for i, s0 in enumerate(starts):
        cur = polish(A, s0, F, lam, phi, constrained, seed + 10 * i)
        curv = value(A, cur, F, lam, phi, constrained)
        for r in range(ils_rounds):
            t = cur.copy(); m = max(1, int(rng.uniform(0.04, 0.3) * N))
            vs = rng.choice(N, m, replace=False); t[vs] = rng.integers(0, t.max() + 2, m)
            t = polish(A, t, F, lam, phi, constrained, seed + 1000 * i + 3 * r)
            tv = value(A, t, F, lam, phi, constrained)
            if tv < curv: cur, curv = t, tv
        if curv < bestv: best, bestv = cur, curv
    best = split_components(A, best)        # same red set, PC_lab = true PC; feasibility preserved
    s, pc = susp_pc(A, best, F)
    return relabel(best), s, pc

def standard_starts(A, rng, extra=(), n_random=2):
    N = A.shape[0]
    st = [np.zeros(N, np.int64), np.arange(N, dtype=np.int64)]
    for k in range(2, 7):
        for _ in range(n_random): st.append(rng.permutation(np.arange(N) % k).astype(np.int64))
    L = np.diag(A.sum(1)) - A.astype(float)
    _, V = np.linalg.eigh(L); st.append((V[:, 1] > np.median(V[:, 1])).astype(np.int64))
    Cg = A.astype(np.int32) @ A.astype(np.int32); np.fill_diagonal(Cg, 10 ** 9)
    u, v = np.unravel_index(np.argmin(Cg), Cg.shape)
    s = np.zeros(N, np.int64); s[[u, v]] = 1; st.append(s)
    st.extend([np.asarray(e, np.int64).copy() for e in extra])
    return st

# ----------------------------------------------------------------------------- exact methods
@njit(cache=True)
def exact_frontier_partitions(A, F):
    """Enumerate every set partition once (restricted growth strings) and return
    best[pc] = min Susp over partitions with PC_lab = pc. The exact frontier is the running minimum."""
    N = A.shape[0]; M = N * (N - 1) // 2
    best = np.full(M + 1, np.inf)
    lab = np.zeros(N, np.int64); mx = np.zeros(N, np.int64)
    while True:
        s, pc = susp_pc(A, lab, F)
        if s < best[pc]: best[pc] = s
        i = N - 1
        while i > 0 and lab[i] == mx[i - 1] + 1: i -= 1
        if i == 0: break
        lab[i] += 1; mx[i] = max(mx[i - 1], lab[i])
        for j in range(i + 1, N):
            lab[j] = 0; mx[j] = mx[i]
    return best

@njit(cache=True)
def exact_bipartition_frontier(A, F):
    """All 2-block attacks {S, V\\S} (vertex N-1 fixed outside S) by Gray code; one vertex moves per step,
    Susp updated exactly by move_dsusp. Returns best[s] = min Susp over |S| = s."""
    N = A.shape[0]
    lab = np.zeros(N, np.int64); sizes = _sizes(lab, N)
    R, C = build(A, lab)
    best = np.full(N, np.inf); best[0] = 0.0
    susp = 0.0
    for i in range(1, 1 << (N - 1)):
        v = 0
        while not (i >> v) & 1: v += 1          # Gray code: flip the lowest set bit of i
        b = 1 - lab[v]
        susp += move_dsusp(v, b, lab, A, R, C, F)
        apply_move(v, b, lab, sizes, A, R, C)
        s = sizes[1]
        if susp < best[s]: best[s] = susp
    return best

@njit(cache=True)
def exact_dp_additive(A, lam):
    """Exact min of lam*Susp + PC_lab for f(k)=k, where Susp = sum_w C(d_out(w),2) is additive over
    blocks. g(B) = C(|B|,2) + lam*sum_{w in B} C(|N(w)\\B|,2); F(U) = min_{B ∋ min U} g(B) + F(U\\B)."""
    N = A.shape[0]; full = (1 << N) - 1
    nb = np.zeros(N, np.int64)
    for i in range(N):
        for j in range(N):
            if A[i, j]: nb[i] |= 1 << j
    g = np.zeros(1 << N)
    for B in range(1, 1 << N):
        sz = 0; s = 0.0
        for w in range(N):
            if (B >> w) & 1:
                sz += 1
                d = 0; x = nb[w] & ~B
                while x:
                    x &= x - 1; d += 1
                s += d * (d - 1) / 2
        g[B] = sz * (sz - 1) / 2 + lam * s
    Fv = np.full(1 << N, np.inf); Fv[0] = 0.0
    for U in range(1, 1 << N):
        low = U & (-U); rest = U ^ low
        sub = rest
        while True:
            B = sub | low
            val = g[B] + Fv[U ^ B]
            if val < Fv[U]: Fv[U] = val
            if sub == 0: break
            sub = (sub - 1) & rest
    return Fv[full]

# ----------------------------------------------------------------------------- frontier (hybrid)
def frontier(A, F, phis, lams, rng, ils_rounds=6, n_random=1):
    """Stealth-damage frontier by the hybrid method:
      1. penalised sweep over lams (continuation warm starts)  -> supported points (Prop. 'forms' (i));
      2. constrained solve at every phi, seeded with all penalised solutions and the neighbouring phi
         solution                                               -> also unsupported points;
      3. Pareto envelope of every attack evaluated.
    Returns (envelope list of (pc, susp, labels), raw penalised list, raw constrained list)."""
    pen = []; prev = None
    for lam in sorted(lams, reverse=True):
        extra = [prev] if prev is not None else []
        lab, s, pc = solve(A, F, standard_starts(A, rng, extra=extra, n_random=n_random), lam=lam,
                           seed=int(rng.integers(1 << 30)), ils_rounds=ils_rounds)
        prev = lab; pen.append((pc, s, lab, lam))
    con = []; prev = None
    for phi in sorted(phis, reverse=True):
        extra = [p[2] for p in pen] + ([prev] if prev is not None else [])
        lab, s, pc = solve(A, F, standard_starts(A, rng, extra=extra, n_random=n_random), phi=phi,
                           seed=int(rng.integers(1 << 30)), ils_rounds=ils_rounds)
        prev = lab; con.append((pc, s, lab, phi))
    allpts = [(p[0], p[1], p[2]) for p in pen] + [(c[0], c[1], c[2]) for c in con]
    env = []                                    # Pareto: minimise susp and pc (i.e. maximise damage)
    for pc, s, lab in sorted(allpts, key=lambda t: (t[1], t[0])):
        if not env or pc < env[-1][0]: env.append((pc, s, lab))
    return env, pen, con

# ----------------------------------------------------------------------------- constrained form via Lagrangian seeds
def mean_codegree(A):
    N = A.shape[0]; Ai = A.astype(np.int64); C = Ai @ Ai
    return (C.sum() - np.trace(C)) / (N * (N - 1))

def solve_constrained(A, F, phi, rng, iters=10, ils_rounds=6, n_random=1, extra=()):
    """Con(phi). Exact optima of Pen(lam) have PC nondecreasing in lam, so bisect on log lam for the
    largest price whose penalised optimum still satisfies PC <= phi; every penalised solution found
    seeds the constrained iterated local search (an optimum of Pen(lam) solves Con(PC), Prop. 'forms')."""
    N = A.shape[0]; M = N * (N - 1) // 2
    if phi >= M: return np.zeros(N, np.int64), 0.0, M
    fc = max(F[min(int(round(mean_codegree(A))), N)], 1.0)
    lo, hi = np.log(1e-3 / fc), np.log(1e3 / fc)        # lo: attack everything; hi: no attack
    seeds = list(extra); prev = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ex = [prev] if prev is not None else []
        lab, s, pc = solve(A, F, standard_starts(A, rng, extra=ex, n_random=n_random), lam=float(np.exp(mid)),
                           seed=int(rng.integers(1 << 30)), ils_rounds=max(2, ils_rounds // 2))
        seeds.append(lab); prev = lab
        if pc <= phi: lo = mid
        else: hi = mid
    return solve(A, F, standard_starts(A, rng, extra=seeds, n_random=n_random), phi=phi,
                 seed=int(rng.integers(1 << 30)), ils_rounds=ils_rounds)
