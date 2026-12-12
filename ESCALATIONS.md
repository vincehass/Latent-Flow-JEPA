# Escalations (human needed)

Add new entries at the top. ORCHESTRATOR forwards each OPEN entry to Vincent. Vincent (or ORCHESTRATOR quoting him) writes the answer and sets CLOSED.

## ESC-005 — Maze2D-N's stated velocity noise makes the task uncontrollable open-loop, so every Maze2D metric is vacuous  [OPEN]
- Raised by: BUILD, 2026-12-12, report `reports/build/2026-12-12_011_M2.4.md`
- Trigger: E-5 (a pre-registered **dynamics constant** — one the appendix itself marks
  "(prelim.)" — determines whether a pre-registered prediction can be tested at all)
- What is blocked: nothing yet. The environment, its tests and the data generator are written and
  work under **any** of the readings below; only the choice of constant is open. It must be
  answered before the 36,000 Maze2D episodes are generated (M2.4, Sun 27) and before any run of
  **Main-3 / E4** (Maze2D-2), **E6** (Maze2D-N, P5) or **E7** (plan-dependent noise).
- The sentence: "N point masses on an 8x8 walled grid ... impulse 0.2 cell widths, wall
  restitution 0.4, velocity noise N(0,0.05 I) (prelim.) ... Goals are in a room different from all
  starts ... horizon 50 (prelim.)", with success "within one cell width of its goal".
- Why it is a problem. Plans are open-loop (`lem:openloop`), so the noise injected into the
  velocity is never corrected, and with no damping term in the stated dynamics a velocity
  perturbation at step `k` displaces the agent for all `T-k` remaining steps. Free-space drift
  after `T` steps is `sigma * sqrt(sum_k (T-k)^2)`, i.e. `0.19 * sigma * T^1.5`. Measured, 300
  episodes of 50 no-ops on the medium maze, mean `||x_T - x_0||` in cell widths:

  | reading | damping 1.0 (as stated: only the stated constants act) | 0.9 | 0.8 |
  |---|---|---|---|
  | `0.05` is the **variance** (sd 0.2236) | **2.89** | 2.50 | 2.27 |
  | `0.05` is the **sd** | 1.94 | 1.50 | 1.07 |

  The free interior of the maze is 6 cells across and the success tolerance is **1 cell**, so
  under the literal reading an agent that does nothing for 50 steps ends up nearly uniformly
  placed: the end state carries almost no information about the plan. Shortening the horizon does
  not rescue it — drift is already 1.11 cells at `T=5` and 1.80 at `T=15`
  (`--mode drift --horizon 5`) — and neither does
  reading the noise as *action* noise (E7's phrasing), because without damping the noise injected
  by the first few impulses persists to the end, and those are the steps with the largest `T-k`.
- Measured consequence, 200 episodes per cell, one open-loop goal-directed plan per episode
  (breadth-first waypoints, staggered departures; `scripts/diagnose_maze_noise.py --mode all`,
  written to `results/_smoke/maze-noise-diagnostic/maze2d/open_loop_all_h50/seed_0.json`):

  | sigma per step | N=1 | N=2 | N=4 | N=8 |
  |---|---|---|---|---|
  | 0 (no noise) | 0.445 | 0.185 | 0.015 | 0.000 |
  | 0.010 | 0.200 | 0.040 | 0.000 | 0.000 |
  | 0.050 (sd reading) | 0.105 | 0.000 | 0.000 | 0.000 |
  | 0.2236 (variance reading, **as stated**) | 0.065 | 0.000 | 0.000 | 0.000 |

  A best-of-128 search (the appendix's own `R*` recipe in miniature: 128 candidates scored on 4
  noise draws each, winner re-evaluated on a fresh draw, 12 episodes) does not change the
  picture: with no noise it reaches SR **1.000** at N=1 and 0.250 at N=2, and at the stated noise
  **0.167** at N=1 and **0.000** at N=2. So this is not a weak baseline —
  it is the task. Under the stated constants `tab:twoagent`'s Maze2D-2 column, E4's
  steps-to-90%-of-final-SR and E6's SR-vs-N would read 0.000 for **every** method, and NashConv
  and the optimality gap would be 0 because no deviation can change the outcome. P5's claim about
  `C(N)` (planning cost against the number of agents) would still be measurable, since it is a
  cost, not a reward.
- What is needed, exactly: which of the four constants to change, and to what. All are marked
  "(prelim.)" in the appendix except the impulse and the restitution.
- Recommended answer: **read `N(0,0.05 I)` as a standard deviation of 0.05 and add a velocity
  damping of 0.8 per step** (`MazeConfig(noise_is_variance=False, damping=0.8)`, both switches
  already in the code and already covered by tests). Drift then falls to 1.07 cells, just inside
  the tolerance, and SR becomes a quantity methods can differ on. Cost: one DEVIATIONS entry, one
  paper sentence (a damped point mass is what D4RL's maze2d actually simulates), and the fourth
  constant, which is the honest price of a horizon of 50 open-loop steps. No metric, seed count,
  tuning budget or prediction changes.
- Alternatives, with their costs:
  1. *Keep the stated constants exactly.* Costs nothing to implement and is defensible as
     pre-registration, but three table columns and one experiment then report 0.000 everywhere and
     test nothing. The paper would have to say so.
  2. *sd reading alone, no damping* (drift 1.94 cells): halves the problem without fixing it —
     N=2 and above still read 0.000.
  3. *Shorten the horizon.* Does not work (drift 1.11 cells at T=5), and T is what E6's cost
     scaling is measured over.
  4. *Make the task closed-loop.* Contradicts `lem:openloop` and the whole method. Not proposed.
- Work continuing meanwhile: yes. `MazeConfig` carries `velocity_noise`, `noise_is_variance` and
  `damping` as parameters, every number above is reproducible from
  `scripts/diagnose_maze_noise.py`, and the committed default stays the **literal** reading
  (variance, no damping) so that nothing is silently changed. Data generation for the 36,000
  episodes is held until this is answered, because the answer changes every stored `o_T`.
- Answer (Vincent/ORCHESTRATOR, date):

## ESC-004 — the GRN-500 reward is numerically 0, so the "Opt. gap" column cannot be computed as specified  [OPEN]
- Raised by: BUILD, 2026-12-12, report `reports/build/2026-12-12_006_M1.1.md`
- Trigger: E-5 (a pre-registered **metric** cannot be produced as written)
- What is blocked: the **Opt. gap** column of `tab:grn` and of `tab:twoagent`, and the
  `R̄* − R̄(π)` definition in `app:metrics`. **Not** blocked: SR (it thresholds `||x_T−x*||₂`
  against τ), CJAS, CIPE, DE-gene F1, time, NashConv, and all of M1.1/M1.2/M1.3. Every planner
  works in log space already, so training and plan selection are unaffected.
- The measurement (graph seed 0, 500 genes, 32 cells, 1,000 micro-steps, this branch):
  | plan | `‖x_T − x*‖²` | `R = exp(−‖·‖²)` |
  |---|---|---|
  | the plan that *produced* `x*`, re-rolled with fresh noise — the best any method can do | 282 | 3.6e-123 |
  | a different uniform plan | 1021 | 0.0 (underflows float64) |
  | best plan, 128 cells instead of 32 | 165 | 2.6e-72 |
  The cause is intrinsic, not a bug: the stationary CLE fluctuation is ≈ 2.2 per gene, so summing
  a squared difference over 500 genes gives `‖·‖²` in the hundreds no matter how good the plan is.
  More cells shrink it only as `1/n_cells`: reaching `R ≈ 0.1` would need ≈ 2,000 cells per
  condition (≈ 60× the generation cost). So `R̄* − R̄(π) = 0.000 − 0.000` for every method.
  `tab:grn`'s Opt. gap column is entirely `\TBD`, so no preliminary number contradicts this.
- What is needed, exactly: the units the GRN-500 optimality gap is reported in.
- Recommended answer: **report the gap in log-reward units**,
  `gap = mean_episodes[ log R* − log R(π) ] = mean_episodes[ ‖x_T(π) − x*‖² − ‖x_T(expert) − x*‖² ]`.
  Reasons: it changes no definition of the environment, the reward, τ, SR or any other metric; it
  is a strictly monotone transform of the same pre-registered quantity, so the *ordering* of
  methods and the sign of every comparison are identical; and it is the only option that needs no
  change to the data. It needs a DEVIATIONS entry and one sentence of paper text
  (`docs/PAPER_TODO.md` #7). Welch + Holm and the seed bootstrap apply unchanged to the
  log-scale per-seed means.
- Alternatives, with their costs:
  1. *Log1p-transform the profiles* (`o_t := log(1+x_t)`), as the Perturb-seq pipeline already
     does. Then `R_best = 0.015` and `R_other = 3e-23` — readable, but it changes the observation
     space, so SR, τ, CJAS, CIPE and DE-gene F1 all change meaning and every preliminary GRN-500
     number in `tab:grn`/`tab:cipe` becomes incomparable. Not recommended.
  2. *Raise the cell count to ≈ 2,000.* Keeps every definition literally, costs ≈ 60× the
     generation budget (≈ 30,000 CPU-h) and still only gets `R` to order 0.1. Not recommended.
  3. *Drop the Opt. gap column for GRN-500.* Dropping a pre-registered element; Vincent's call
     only, and the weakest option since the quantity is measurable in log units.
- Work continuing meanwhile: yes. BUILD computes and stores `log_reward` per episode, which is
  sufficient for any of the four answers; no number is published until this is answered.
- Answer (Vincent/ORCHESTRATOR, date):

## ESC-003 — the GRN-500 "dynamic-programming expert" is intractable as specified  [OPEN]
- Raised by: BUILD, 2026-12-12, report `reports/build/2026-12-12_006_M1.1.md`
- Trigger: E-5 (a pre-registered element — the expert that defines τ and `R̄*` — cannot be built
  as written). `prompts/BUILD.md` M1.1 says: "If an exact DP over the action space as specified is
  intractable, do not substitute silently: log a deviation and raise E-5 with options."
- What is blocked: the success threshold τ (`app:metrics` SR: "τ set so that the
  dynamic-programming expert succeeds on 100% of validation episodes"), `R̄*` in the optimality
  gap, and the expert half of the training data ("plans are drawn half uniformly at random and
  half from the expert"). **Not** blocked: the uniform half of the data, the world model (M1.2),
  the planners (M1.3), CIPE, DE-gene F1 and CJAS, none of which use the expert.
- Why it is intractable: actions are no-op or knockout of one of 500 genes with T=5, so there are
  `501^5 = 3.2e13` plans. Knockouts persist but the 1,000 micro-steps between them differ, so
  order matters and the order-invariant count `C(500,5) = 2.6e11` is not available either. The
  state is a 500-dimensional continuous expression profile, so there is no finite state space to
  tabulate a value function over, and no additive stage cost: the reward depends only on `x_T`.
  Exact DP therefore has neither a tractable action enumeration nor a tractable state space.
- What is needed, exactly: which oracle defines τ and `R̄*`, and on how many validation episodes.
- Recommended answer: a **greedy oracle over the true simulator** — at each of the 5 steps,
  simulate all 501 actions for 1,000 micro-steps from the current population and keep the best by
  `log R`; optionally a beam of width `w`. Reasons: it uses the true environment and the true
  graph (so it is still an oracle no learned method has access to), it is the strongest search the
  budget allows, and the appendix already uses this kind of fallback elsewhere — `app:metrics`
  defines `R̄*` off GRN-500 as "the best-known reward: the maximum over all methods of a
  10×-budget search, reported as such". Measured cost (this branch, 32 cells):
  `5 × 501 × (1.03 CPU-s per 1,000-micro-step segment) ≈ 0.72 CPU-h per episode per beam width`.
  | use | episodes | greedy (w=1) |
  |---|---|---|
  | τ calibration + `R̄*`, 100 test episodes × 10 seeds | 1,000 | ≈ 720 CPU-h |
  | τ on all 5,000 validation episodes × 10 seeds | 50,000 | ≈ 36,000 CPU-h — not affordable |
  | τ on 200 validation episodes × 10 seeds | 2,000 | ≈ 1,440 CPU-h |
  So BUILD recommends: greedy (w=1) oracle; τ calibrated on **200** validation episodes per seed
  rather than all 5,000; expert-half training plans drawn from the same greedy oracle. Total
  ≈ 2,200 CPU-h on top of the 502 CPU-h of data generation. Both the "greedy, not DP" substitution
  and the 200-of-5,000 subset are deviations and need Vincent (E-5); the paper must call it a
  simulator-based greedy oracle, not dynamic programming.
- Work continuing meanwhile: yes. M1.1 lands with the environment, the uniform plan generator and
  the compositional split; the expert is a separate commit once this is answered. `--source
  expert` is already an unimplemented option in `scripts/gen_grn_data.py` so the gap is visible.
- Answer (Vincent/ORCHESTRATOR, date):

## ESC-002 — committed text ties this public repo to the unpublished paper  [OPEN]
- Raised by: BUILD, 2026-12-12, report `reports/build/2026-12-12_005_stack-fixups.md`
- Trigger: E-8 (text tying this repo to a submission, in a public repo)
- What is blocked: nothing. This is pre-existing text on `main`, not something BUILD added.
- What is needed, exactly: a decision on two strings that are already public.
  1. **`README.md` line 2** is a **verbatim sentence from the paper's abstract**:
     "We study planning in this end-point, combinatorial regime and make four contributions."
     The abstract reads `We study planning in this \emph{end-point, combinatorial} regime and make
     four contributions.` — identical once the markup is stripped, so anyone reading the paper later
     can match the two exactly. This is a stronger tie than the one VERIFY flagged.
  2. **`pyproject.toml` `description`** = "Latent Flow: end-point world models and factored
     GFlowNet planning", which paraphrases the paper's title. VERIFY raised this one in
     `reports/verify/2026-12-12_001_B0.1.md` §6 as a judgement call.
- Recommended answer: neutralise both. BUILD has already replaced the `pyproject.toml` description
  with a neutral one-liner on this branch (trivial, reversible, and rule 8 is unconditional).
  **BUILD has deliberately not touched `README.md`:** it is the repo's public face, the sentence is
  Vincent's own prose, and rewriting it is editorial, not a build fix. Suggested replacement: one
  sentence about what the code does that shares no wording with the paper. The repository name
  ("Latent-Flow-JEPA") is a weaker tie that matters only if the method name is final — flagging it,
  not proposing a rename.
  3. **`LICENSE` names the copyright holder** (a personal name, in a public repo). VERIFY raised
     this in `reports/verify/2026-12-12_002_B0.3.md` note 5. BUILD has removed the name from its own
     ESCALATIONS.md text, which was repeating it unnecessarily, but has **not** touched `LICENSE`:
     an MIT licence needs a named holder, and who that is cannot be decided by BUILD. If the repo
     must stay unlinkable until the paper is out, the options are to keep the name (and accept that
     the repo is attributable), or to hold the repo private until acceptance. Vincent's call.
- Work continuing meanwhile: yes, all items. Nothing depends on this.
- Answer (Vincent/ORCHESTRATOR, date):

## ESC-001 — SERGIO is GPL-3.0 and this MIT repo is to be released with the paper  [CLOSED]
- Raised by: BUILD, 2026-12-11, report `reports/build/2026-12-11_003_B0.3.md`
- Trigger: E-1 (dataset/tool licence) — the open half of D-8, which asks "any licence constraint?"
- What is blocked: nothing yet. M1.1 and every GRN-500 experiment depend on SERGIO and proceed
  under the arrangement below; what needs a decision is whether that arrangement is acceptable
  for the code release the appendix promises ("Code and configuration files will be released").
- What is needed, exactly: confirmation that we may depend on a GPL-3.0 tool from an MIT-licensed
  public repository without relicensing our code, given that we neither copy nor modify it.
- Facts: SERGIO (github.com/PayamDiba/SERGIO, commit `a6190b7`, "v1.0.0") ships `LICENSE` =
  GNU GPL v3. This repo's `LICENSE` is MIT. SERGIO has no `setup.py`, so
  it cannot be a pip dependency; it has to be a source tree on `sys.path`. It also needs two
  compatibility fixes under current NumPy (`np.int`, `np.float`, removed in NumPy 1.24).
- Recommended answer: keep SERGIO at arm's length, which is what BUILD has already implemented —
  (a) the clone lives in git-ignored `third_party/SERGIO` and is never vendored or committed;
  (b) no file in it is modified: the NumPy shim lives in our `latentflow/envs/sergio_loader.py`;
  (c) it is pinned by commit in `docs/DATA.md` and cloned by the user, so what we distribute
  contains no GPL code and is not a derivative work; (d) the paper and the README cite SERGIO and
  state its licence and commit. If Vincent would rather not rely on that reading, the fallback is
  to relicense this repo as GPL-3.0, which is his call and nobody else's. BUILD is not qualified
  to give a legal opinion and is not treating this recommendation as one.
- Work continuing meanwhile: yes — B0.3 is done, and M1.1 will use SERGIO through the loader above.
  If the answer is "do not depend on SERGIO at all", M1.1 has to be redesigned and that is E-5.
- Answer: **ORCHESTRATOR 2026-12-11, D-10; Vincent informed.** BUILD's arm's-length
  arrangement accepted as is: SERGIO stays in git-ignored `third_party/`, unmodified,
  pinned by commit, installed by a setup script; never vendored; no relicensing. README
  and paper licence line tracked in `docs/PAPER_TODO.md` #1. **CLOSED.**

<!-- template
## ESC-NNN — <title>  [OPEN]
- Raised by: BUILD | VERIFY | ORCHESTRATOR, YYYY-MM-DD, report <path>
- Trigger: E-1 … E-8 (PROTOCOL.md §7)
- What is blocked: item IDs
- What is needed, exactly:
- Recommended answer:
- Work continuing meanwhile:
- Answer (Vincent, date):
-->
