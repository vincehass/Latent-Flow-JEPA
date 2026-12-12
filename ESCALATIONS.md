# Escalations (human needed)

Add new entries at the top. ORCHESTRATOR forwards each OPEN entry to Vincent. Vincent (or ORCHESTRATOR quoting him) writes the answer and sets CLOSED.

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
