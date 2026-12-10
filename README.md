# stealthsolve

Solver for the attacker's problem in "Stealth versus damage: A framework for detection-constrained attacks on networks" (Sections 8-9 of the arXiv version).

Host Γ (adjacency matrix A), detector f (lookup table F), attack = vertex partition, red = host edges between blocks.
- Susp(P) = Σ_{u<v} f(codeg_red(u,v)) (alarms), PC(P) = connected pairs, damage = C(N,2) − PC.

## API (stealthsolve.py)
- `ftable(kind, N)`: kind = "lin" (k), "sq" (k²), "cB" (C(k,B), e.g. "c3" = red K_{2,3} count).
- `solve(A, F, starts, lam=...)`: penalised form Pen(λ): min λ·Susp + PC.
- `solve(A, F, starts, phi=...)`: constrained form Con(φ): min Susp s.t. PC ≤ φ (unseeded).
- `solve_constrained(A, F, phi, rng)`: Con(φ) with Lagrangian seeding (bisection on λ). **Use this for Con.**
- `frontier(A, F, phis, lams, rng)`: λ-sweep + seeded Con(φ) solves; returns the Pareto envelope.
- `standard_starts(A, rng, extra=...)`: no attack, singletons, random balanced 2..6-partitions, spectral bisection, A0 pair, extras.
- Exact: `exact_frontier_partitions(A, F)` (all set partitions, N ≤ 11), `exact_bipartition_frontier(A, F)` (Gray code, N ≤ 24),
  `exact_dp_additive(A, lam)` (f(k)=k, subset DP, N ≤ 20).
- Internals: `move_dsusp` (exact O(|W|N) delta, Lemma "Exact incremental evaluation"), `apply_move`, `local_search`, `repair`, `swap_pass`, `merge_pass`, `split_components`.

Returned (Susp, PC) are recomputed from scratch for the returned attack (after splitting blocks into Γ-components).

## Reproduce
```
pip install numpy scipy numba matplotlib
python validate.py          # V1–V5 against exact methods -> validation_report.json
python frontier_demo.py     # exact unsupported-point census (24 small hosts) + unseeded N=60 runs
python frontier_demo2.py    # hybrid frontier on G(60,1/2)
python frontier_figs.py     # solver-frontier figure of the paper
python check_con.py         # seeded Con(φ) vs penalised optima at equal damage
python timing.py; python timing2.py
```
First call compiles with numba (~20–30 s); later runs use the cache.
