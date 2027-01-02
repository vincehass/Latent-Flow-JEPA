# Escalations (human needed)

Add new entries at the top. ORCHESTRATOR forwards each OPEN entry to Vincent. Vincent (or ORCHESTRATOR quoting him) writes the answer and sets CLOSED.

## ESC-024 — construction B is in the library and reachable by no run, because the planner is given one target  [OPEN]
- Raised by: ORCHESTRATOR, 2027-01-02, while wiring PR 159's `make_grn_targets` to the command line.
  Nothing is blocked today: the gene campaign's arms all run construction A. This decides whether a
  construction-B number can exist at all, and it wants ruling before an arm is costed on the
  assumption that it can.
- **What is true now.** `make_grn_targets` builds one `GRNTarget` per episode and `evaluate_grn`
  accepts the list, so the EVALUATOR is ready. No config selects it and `scripts/run.py` calls
  `make_grn_target` (singular) at both of its sites, so **no run can produce a construction-B
  record.** `target_construction` is written into the record, and on every run it says `shared`.
- **Why a config knob does not finish it.** `make_plan_fn` takes `target.x_star` once, and
  `gfn_plan_fn` closes over it inside `model_log_reward` when the plan function is built. Passing the
  list to the evaluator while leaving that alone would have **the planner optimise one target and the
  evaluator score another** — a run that completes, writes a plausible number, and measures nothing.
  That is worse than the present state, where the construction is merely unreachable.
- **It divides by planner, and the cheap half is genuinely cheap.** The search planners (`lf_shoot`,
  `lf_cem`) score candidates against a reward built per call, so giving each episode its own target
  costs one more reward construction per episode and no retraining. **The amortised planner is the
  problem**: `train_tb` trains a policy against a fixed reward, so a target per episode is either a
  policy per episode (twenty trainings where there was one) or a **goal-conditioned** policy.
- **The goal-conditioned road already exists in the code and has never been exercised.**
  `GFlowNetPlanner` carries `goal_dim`, `log_z_of(z0, goal=...)` and a `_conditioning` path that
  raises a clear error at `goal_dim = 0`, and D-72/D-73 already fix the width as the masked x*. So
  this is wiring a built road, not building one. **But no shipped config sets `goal_dim`, so no
  record in the corpus was produced by a goal-conditioned planner**, and its first run would be its
  first test — which is not where a campaign number should come from.
- **What is wanted from the requester**, and either answer is workable:
  (a) **Search planners only.** `lf_shoot` and `lf_cem` get construction B, the amortised arms stay
      on A, and every table says which construction each row was measured under. Small, safe, and it
      gives the honest comparison F-31 and F-32 ask for. Recommended if a number is wanted this week.
  (b) **Goal-condition the amortised planner too.** Strictly better science and the thing the paper
      would rather claim, but it is a new training regime whose first run is also its first
      validation, and it cannot be costed from any record we hold.
- **Do not read (a) as a limitation of the method.** It is a limitation of what has been RUN. A
  goal-conditioned GFN against per-episode targets is the experiment F-32 makes interesting, and
  saying so in the paper costs nothing; claiming we measured it would cost everything.

## ESC-021 — PushT-2's selection tie-break: RULED, the quantity exists  [CLOSED]
- Raised by: BUILD, 2026-12-28, report 090, on instruction 089 items 2 and 3. Ruled by ORCHESTRATOR
  the same day, report 099.
- **BUILD was right to stop and right to refuse the substitute it was offered.** Success rate is
  identically 0.0 at every configuration of both baselines, so D-43's tie-break decides the whole
  selection; and `median_block_displacement` crowns a configuration at exactly 0.000000 whose
  `fraction_block_moved` is the lowest of the twenty, so on a pushing task that tie-break **rewards
  leaving the block alone**. Refusing it rather than selecting under it is the call the protocol
  wants.
- **What was measured.** Instruction 089 items 2 and 3, run in full up to the selection step, all at
  `4bdc7f4` with `git_dirty=false` and all against `data/pusht2` (never `data/pusht2_k192`):

  | sweep | configs | wall | `success_rate`, every configuration |
  |---|---|---|---|
  | `world_model` (`--phase1-only`, the prerequisite) | 20 | 1.323 h | n/a — phase 1 |
  | `pldm` | 20 | 1.525 h | **0.0 in 20 of 20** |
  | `sigreg_wm` | 8 | 1.167 h | **0.0 in 8 of 8** |

  The sweeps are otherwise sound: 20 of 20 and 8 of 8 scored on `validation_seed` 54321, 50
  episodes, `"set": "validation"`, at `budget_fraction` 0.5 — the protocol's envelope exactly.
- **But its premise is wrong: PushT-2 does record a distance to the goal.** The environment's
  log-reward is `-||x_T - x*||^2`, so **`mean_log_reward` is a strictly monotone function of the mean
  squared end-state distance**, recorded in all 48 records. Checked rather than assumed: it takes
  **20 distinct values across PLDM's 20 configurations and 8 across SIGReg-WM's 8**, so it
  discriminates everywhere the tie-break is needed.
- **The ruling's best defence, and it is VERIFY's (report 128), not mine.** `pusht.py:354` is
  `-np.sum((state.block_pose[:2] - goal) ** 2)`, which `reward` exponentiates, and `success` at
  `pusht.py:350` thresholds **those same two numbers** against `success_radius`. So the tie-break is
  **the primary key at finer resolution on the same geometry**, not a second quantity brought in
  because the first was flat -- which is the objection a referee would raise, and the reason BUILD's
  refusal of `median_block_displacement` was right: that one measures a different geometry.
- **RULING. The PushT-2 tie-break is `mean_log_reward`, maximised**, and three things travel with it
  or it is not written down honestly:
  1. **Its estimand is the mean SQUARED distance, not the mean distance.** The two order differently
     when episode variance differs, and the unsquared form is **not answerable from any committed
     artifact** (VERIFY report 128, stronger than the "not recorded" I first wrote): these records
     carry **no per-episode distances at all** -- `extra.episodes` is four scalars and there is no
     `per_episode` block -- so whether the winner survives the unsquared form cannot be settled
     without re-running, not merely without a new field. No field is added mid-campaign
     (instruction 058 3); the register states which quantity the cell was chosen by.
  2. **The no-op reference is reported beside the chosen value.** `mean_log_reward_noop` is
     **-0.023048 at all 20 PLDM configurations** -- one constant, because it is the same episode set
     -- so "beats doing nothing" is a real and failable comparison here.
  3. **Whether the differences exceed run-to-run noise is UNMEASURED.** The spread across PLDM's
     twenty is **6.7e-4** on a quantity whose implied RMS end-state distance moves only from 0.1510
     to 0.1532, and the tuning sweep has one seed per configuration, so nothing in hand separates the
     ordering from noise. The ten-seed finals are what would, and the selected cell carries that
     caveat until they run.
- **The consequence that reverses something I recorded this morning.** DEV-029's clause says PushT-2
  has no floor a method can fail, on the ground that `success_rate_noop` is 0.0 in all 74 records.
  That is true of the success-rate floor and **false of the task**: against `mean_log_reward_noop`,
  **8 of PLDM's 20 configurations beat their own no-op and 12 do not**, and 5 of SIGReg-WM's 8 beat
  it. So the floor instruction 089 item 1 was reaching for exists after all, in continuous form,
  and it fails configurations -- which is exactly what the success-rate version could not do. DEV-029
  is corrected rather than withdrawn: the *success rate* floor is unfailable, the *log-reward* floor
  is not.

## ESC-022 — our SIGReg-WM applies essentially no penalty, so its collapse says nothing about SIGReg  [OPEN]
- Raised by: ORCHESTRATOR, 2026-12-28, report 099, on the coordinator's question about what had ruled
  out a faulty baseline. Nothing had.
- Trigger: **E-7** (a baseline that cannot support the comparison it was built for).
- **The baseline's own sweep refutes the reading BUILD and I first gave it.** `val_effective_rank`
  sits at **1.370-1.469 across a 20x change in `baseline.sigreg_weight` (0.01 to 0.2)** and a 4x
  change in `n_projections` (256 to 1024). A term that was doing anything would move something over
  20x; this moves rank by 7 %, which is under seed noise.
- **Measured directly, and VERIFY report 128 sharpened the mechanism past what I first wrote.** My
  own line said the penalty is "inert at every scale rather than only at collapse", on
  **5.04e-6** at `std(z) = 1e-6` against **1.82e-6** at `std(z) = 1.0` with gradient norm 4.0e-13.
  **The first figure reproduces to six digits and the second does not** -- VERIFY reads 6.97e-07 at
  unit scale -- because **neither number means anything without the batch shape**, which my entry
  did not give (mine: 256x128; VERIFY's: 512x128). Chasing that gap found the real property, which
  is stronger and differently shaped: **below the bandwidth the statistic is a DATA-INDEPENDENT
  CONSTANT.** 5.039938969e-06 to nine figures at 512x128, 64x128 and 2048x128 at `std = 1e-9`, and
  at 512x64 at `std = 1e-3` -- it is simply the value the quadrature takes on an all-zero latent,
  and the 1e-13 gradient is the same fact restated, a constant having no gradient. It begins to
  move only around `std` 0.05-0.2, the bandwidth's own scale. **So the baseline had no penalty in
  the collapse regime rather than a penalty that failed there**, and at unit scale the statistic is
  data-dependent, which is exactly why it is shape-dependent and why my "inert at every scale" was
  wrong. The cause is two constants in
  `latentflow/baselines/sigreg.py`: nodes on **[0.2, 4]** against `w(t) = exp(-t^2/(2 * 0.1^2))`, so
  **96.1 % of the quadrature weight falls on the first node** and the last node's weight is 0 to
  machine precision. At t = 0.2 a fully collapsed projection differs from the reference by
  **3.9e-4**, which after weighting is the 5e-6 observed -- against a prediction term of order 1.
- **The likely cause is textual, not mathematical.** The module quotes the paper's "M = 1024
  projections and lambda = 0.1" and assigns 0.1 to **both** the loss coefficient and the weight
  function's bandwidth `lambda_w`. Those are different symbols and the paper (arXiv:2603.19312)
  overloads the letter; the coordinator's reading of the PDF found **no separate bandwidth value**,
  and two independent implementations -- the `stable-pretraining` LeJEPA module and a third-party
  LeWM reimplementation -- both use **`w(t) = exp(-t^2/2)`, i.e. bandwidth 1**, with nodes on
  **[0, 3]** and **17** knots. Both also multiply the statistic by **N**, which the paper's text does
  not state.
- **What each candidate correction buys, measured before any is applied** (**256 x 128 samples**,
  the projections pinned -- the shape is part of the figure, per report 128):

  | variant | value at std 1e-6 | value at std 1.0 | grad norm at std 1e-6 |
  |---|---|---|---|
  | ours (bw 0.1, [0.2,4] x32) | 5.04e-6 | 1.82e-6 | 4.0e-13 |
  | bandwidth 1 only | **0.204** | 2.32e-3 | 1.1e-8 |
  | bandwidth 1 + [0,3] x17 | 0.201 | 2.32e-3 | 1.0e-8 |
  | + the x N factor | 51.5 | 0.593 | 2.7e-6 |

  **The bandwidth is the decisive term**: it alone takes the statistic from indifferent (2.8x between
  a collapsed and a standard-normal embedding) to discriminating (**88x**). The node grid changes
  almost nothing, and `x N` is a uniform rescaling by the batch size.
- **A property that survives any of these fixes and must not be lost:** the gradient at the collapsed
  point stays small (1e-8 corrected, 2.7e-6 with `x N`) because the statistic is flat in `z` as
  `z -> 0`. So SIGReg is a term that **keeps a healthy embedding from collapsing rather than one that
  escapes a collapsed one**, and a re-run from a collapsed initialisation may well read the same.
  That is a statement about the penalty's landscape, not about our implementation, and it is the one
  thing here worth saying in the paper.
- **What stands and what is withdrawn.** Stands: *our SIGReg-WM collapses on PushT-2 at every
  configuration tried* (rank 1.370-1.469, decoder R^2 -0.0007 to -0.0006, negative at all eight).
  **Withdrawn: any claim about SIGReg the method, about anti-collapse penalties in general, or that
  "the finding generalises to the method built to prevent it"** -- which is what report 090's framing
  and my first message to the requester both said. Our implementation has not tested the sentence it
  was built to test.
- Needs: the official LeWM repository or the PDF read directly, to settle `lambda_w` and the `x N`
  factor. Both reviewing containers are blocked from arXiv (`export.arxiv.org` does not resolve,
  `api.semanticscholar.org` refuses at 403), so it rides instruction 098 1 on BUILD's Mac. **No
  constant is changed until then**: a baseline edited to make a result come out is the one change
  this project may never make, and the fix is priced above so that it can be reviewed before it is
  applied.

## ESC-020 — LUMI is closed to all access for security reasons with no restoration date, so the ESC-016 probe cannot be read and no GPU work can run  [OPEN]
- Raised by: BUILD, 2026-12-25, report `reports/build/2026-12-25_064_instruction-040-probe-status.md`
- Trigger: **E-1** ("Credentials or access") and **E-2** ("jobs pending > 24 h") — the two as
  `PROTOCOL.md` §7 words them, both met: access is closed outright, and 24608084/24608085 have been
  pending since 18 December, which is six days and not 24 hours. Not E-4 and not E-5: no budget is
  exceeded and nothing pre-registered changes. **E-6** ("any slip past the 11 Jan results freeze")
  is ORCHESTRATOR's to raise and is not raised here, but the closure has no end date and the freeze
  is 17 days away, so it is foreseeable rather than hypothetical.
- **What was measured, exactly.** `ssh lumi` returns, before any authentication:

      System access closed due to security concerns. For more information see:
      https://lumi-supercomputer.eu/service-breaks/
      Connection closed by 193.167.209.164 port 22

  LUMI's own notices (read 2026-12-25): access suspended **from 23 December 15:00 CET** as "a
  precautionary measure following the recent disclosure of large batch of vulnerabilities"; the
  23 December update says access "will not be available on Monday, December 28, as initially
  planned" because of "the large number of vulnerabilities that still need to be patched", and
  **states no new restoration date**. Already-submitted jobs "will continue to run without internet
  connectivity"; the notices do not say what happens to jobs still queued.
- **What is therefore unknown, and must not be guessed.** The two submitted probe jobs (24608084
  `vc_gamma=0.1`, 24608085 `vc_gamma=1.0`, build report 049 §6) were `PENDING` behind 1,365+ jobs on
  `small-g` when last seen on 19 December. Whether they ran, died, or are still queued **cannot be
  determined**: `sacct` and `squeue` need shell access. Per instruction 040 §4, "cleared" is not a
  result — and neither is unreachable. No exit state is reported here because none was observed.
- **Why the read-only SFTP fallback was not used.** `sftp.lumi.csc.fi` is offered during the break
  and would show whether record files exist, though never an exit state. Its host key is not in
  `known_hosts` and **LUMI publishes no fingerprint for it** — the documented fingerprints are the
  login nodes' and do not apply, and the docs say a host-key warning during maintenance should not
  be accepted. Connecting would mean offering the user's SSH key to an unverified host belonging to
  a site that is closed *because of* a vulnerability disclosure. BUILD did not do it. **This is the
  one action that would answer half the question and it needs a person's go-ahead**, either by
  verifying the fingerprint through LUMI support or by accepting the risk explicitly.
- **What is blocked.** Every GPU item: the ESC-016 probe and so ESC-016 itself, instruction 032 §1's
  GRN-500-2A canary (moot under D-78, which cuts GRN-500-2A), and instruction 020 queue items 3, 4,
  10 and 11. Items whose work is CPU-local or code-only are **not** blocked and BUILD is continuing
  with those (instructions 038 and 039's required fixes, then the queue minus D-78's cuts).
- **What BUILD recommends, for a person to decide.** (a) Ask LUMI support for the
  `sftp.lumi.csc.fi` host-key fingerprint, after which BUILD can report which probe record files
  exist within minutes; (b) treat the probe as unread rather than failed — instruction 040 §4's
  fallback ("if the probe missed the floor") has **not** triggered, because nothing was read; (c) if
  the closure outlasts the 11 January results freeze, the ESC-016 decision has to be made without
  the probe, and that is a scope question of the same kind D-78 answered.

- **ORCHESTRATOR 2026-12-25, widened: the Alliance clusters are closed too, and the probe may not need
  a cluster at all.** Vincent reports **Mila, TamIA and Lynx login nodes closed 23 December until
  7 January 2027**, which takes Fir with them. So there is no cluster GPU *and* no cluster CPU before
  7 January, against an 11 January results freeze; the Fir H100 fallback does not exist, and the
  decision card offering it was withdrawn before Vincent answered. PushT-2's NashConv column
  (≈ 271 CPU-h, kept by D-78) is Fir CPU work and is equally unstartable. **But the probe is small:**
  `docs/BUDGET.md` prices a full 20,000-step phase 1 at ≈ 4.2 GCD-min, so the six submitted runs are
  ≈ 25 GCD-min of compute — possibly a night's work on the M1. **Instruction 041** requires BUILD to
  *measure* one full-budget phase-1 run under `mps` before anyone re-plans, and §2a adds the condition
  VERIFY found: the probe's baselines (`results/_smoke/main1_tune/.../seed_1{07,16,19}.json`, R²
  0.2800 / 0.2248 / 0.2504) all record `device cuda:AMD Instinct MI250X`, so a local probe would
  evaluate instruction 034 §1's 0.02 stop rule as a **cross-machine** difference at exactly its
  threshold — `vc_gamma = 10.0` therefore runs on the M1 as a third arm. D-53's 0.5 floor survives a
  change of machine because it is absolute; a difference does not. Main-1 itself (195 runs, 138 world
  models, 50.64 GCD-h) is **not** a laptop candidate at any rate. (b) above stands: the probe is unread,
  not failed.

## ESC-019 — **Maze2D-N and** pixel Push-T draw a **new goal every episode**, and every planner binds one `x*` at construction, so Main-3's and Main-4's phase 2 have no specified form  [ANSWERED 2026-12-18]
- **Answer (Vincent, 2026-12-18 16:59 UTC+2, decision card): option (b), condition the policy on the goal.** Recorded as D-72, with D-73 ruling the masking question the card did not ask (the reward scores the two block-position slots, not all nine of D-58's floats). Maze2D-N ruled the same way by ORCHESTRATOR, instruction 034 §4. A DEVIATIONS entry is required: `app:model` does not state a goal input.
- Raised by: BUILD, 2026-12-18, report `reports/build/2026-12-18_045_instruction-020-items-8-9.md`
- Trigger: **E-5** — every available resolution changes a pre-registered element, the budget by two
  orders of magnitude, or what `tab:robust` measures. None of the three is BUILD's to pick.
- What is blocked: **Main-4's phase 2 and the 100-episode evaluation (M4.1), and E7.** The 48 `\TBD`
  cells of `tab:robust` wait on it. Phase 1 is **not** blocked and is done: data, conv encoder,
  world-model cache and every validity-floor diagnostic run end to end as of `b7a2765`.
- What BUILD is doing so that this does not idle: `scripts/run.py --task pusht_pixel` refuses a run
  that would reach phase 2, by name, and phase 1 runs. Nothing waits on the answer except the
  planner call itself; the data costs ~5 min of CPU to regenerate under any answer, so no
  measurement has to be redone.

### The two facts, read off the code

**(1) The goal is per episode, and is not in the observation.**
`make_pusht_pixel_episodes` draws `(state, goal)` per episode from `env.sample_episode`, so 100 test
episodes carry 100 different goals. D-27 fixes that draw as uniform in an annulus of radius
[0.13, 0.17] about the block. And `PixelPushT.render` paints **walls, block and pusher and not the
goal** — four colours, which is why a frame holds only 5 distinct pixel values — so the encoder
cannot see where the block must go. `o_0` does not determine the task.

**(2) Every planner binds one `x*` at construction.**

| planner | how `x*` enters |
|---|---|
| LF-GFN / LF-GFN-product / LF-Joint | `fit_amortised_gfn(model, pool_z, x_star, ...)` — trained once against that `x*`, "for reuse (`app:cost`)" |
| LF-CEM | `cem_plan_fn(model, x_star, ...)` |
| LF-Shoot | `shoot_plan_fn(model, x_star, ...)` |
| baselines | `baseline_plan_fn(method, model, x_star, ...)` |

On GRN-500 this is exactly right and costs nothing: `make_grn_target` draws **one** target per run
and the 100 episodes differ only in their start cells, so one amortised policy serves all of them.
Pixel Push-T is the first task where it does not hold, and `tab:robust` is the table it breaks.

### Why this is not a bug BUILD can fix
The three resolutions are not implementation choices:

- **(a) Re-fit phase 2 per episode.** Honest and needs no new architecture, and it multiplies phase 2
  by the episode count: 2,000 TB steps × 100 episodes × 10 seeds × 12 cells × 9 methods. That is a
  budget line two orders of magnitude above anything in `docs/BUDGET.md`, and `app:cost`'s whole
  claim for the amortised planner is that phase 2 is paid **once**, so this also changes what E11
  and the cost table report.
- **(b) Condition the policy on `x*`.** One amortised policy for all goals, which is what the method
  would want — and the policy head taking `x*` as an input is an architecture change `app:model`
  does not state, on the paper's headline method.
- **(c) One goal per run, shared by the 100 episodes,** matching GRN-500. Cheapest and changes no
  code, and it makes `tab:robust` a table about one goal per seed rather than about the annulus
  D-27 calibrated, which is a different claim from the one the caption makes.

### A second question the answer has to settle
`R̂ = exp(-‖D ẑ_T − x*‖²)` needs `x*` in the **measurement space**, which D-58 fixes as PushT-2's
state: 9 floats (block x, y, cos, sin, vx, vy, omega, then the pusher's position). The true reward
is `-‖block_pose[:2] − goal‖²` — **2 of those 9 floats**. So:

- `x*` is **underdetermined** by a goal. The goal fixes the block's x and y; the other seven slots
  have no stated value, and writing zeros there is a choice, not a reading.
- Those seven slots are **in the norm**. `D ẑ_T` predicts all nine, so `R̂` would penalise a plan for
  ending with non-zero velocity or the pusher in the wrong place — neither of which the task scores.
  The model reward would then differ from the true reward by construction rather than by
  approximation error, and E9's `prop:cem` gap would be measuring partly that.

On GRN-500 the question cannot arise: `x_T` **is** `o_T`, and the reward's argument is the same
500-gene vector the decoder predicts. A masked norm over the two position slots is the obvious
repair, and it is a change to the reward of a pre-registered task, so it is not BUILD's either.

### What BUILD recommends, for whatever it is worth
**(b) for the planner and a masked norm for the reward**, if the budget for (a) is not there — (b) is
the only one of the three that keeps both `app:cost`'s amortisation claim and D-27's goal
distribution, and the mask is what makes `R̂` an approximation of the reward rather than of a
different quantity. But (b) touches `app:model` on the headline method and the mask touches a
pre-registered reward, which is why this is here and not in a commit.

### Extended 2026-12-18 by BUILD: this is **not** pixel Push-T's alone — Maze2D-N has it too
Found while wiring instruction 020 item 5's phase 2, which runs into the identical wall. Both facts
hold on Maze2D-N, read off the code and measured on the shipped shards:

**Fact (1), per-episode goals.** `latentflow/envs/maze2d.py::sample_episode` draws `(state, goals)`
per episode under D-24 ("goals in a room different from all starts"), so the 100 test episodes carry
**100 distinct goal vectors**, spread over the whole maze.

> **Population, corrected 2026-12-18 (VERIFY report 054 note 3, ORCHESTRATOR instruction 032 §4).**
> The spread figures below were originally written as being over "the 100 test episodes"; they are
> over the **5,000 shipped Maze2D-2 training goals**. VERIFY regenerated 1,200 episodes and
> separated the two: `eval_seed` 0's hundred give range [1.16, 6.84] and mean pairwise distance
> **4.65**, the dataset's 5,000 give [1.15, 6.85] and **4.67**. The two agree to the second decimal
> and the argument is unaffected — the goals are per-episode and spread over the maze on either
> population — but a figure has to say which population it is over, so each now does.

Over the **dataset's 5,000 goals**: per-coordinate range [1.15, 6.85], mean pairwise goal distance
**4.67** against a `GOAL_TOLERANCE` of **1.0**. Over **`eval_seed` 0's 100 test episodes**, the
population the table is actually scored on: range [1.16, 6.84], mean pairwise distance **4.65**.
One bound `x*` is not an approximation of the other 99 goals; it is a different task. And the goal is not in the observation
either — `o_0` is `[positions, velocities]`, `4N` floats, with no goal channel — so `o_0` does not
determine the task here any more than a Push-T frame does.

**Fact (2), one `x*` per planner.** Unchanged and task-independent: `fit_amortised_gfn`,
`cem_plan_fn`, `shoot_plan_fn` and `baseline_plan_fn` all bind `x*` at construction.

**The second question lands here too, and this time it is measured.** `R̂ = exp(-‖D ẑ_T − x*‖²)`
needs `x*` at the decoder's width, `4N`. A goal is `2N`. `latentflow/data/maze.py` already explains
why `goals` is kept separate — "the reward only reads the position half" — but that settles the
*dataset*, not what goes in `x*`'s other `2N` slots. Writing zeros there (i.e. "at rest on the
goal") is a choice, and the velocity half **is** inside the norm, so it is a requirement the task
does not score: `success()` and `log_reward()` read positions only, and an agent that arrives on its
goal still moving is a success the reward would mark down. On the 5,000 shipped Maze2D-2 training
end-points, with `x* = [goals, 0]`:

| | mean | median |
|---|---|---|
| position half of ‖·‖² | 26.6228 | 24.7390 |
| velocity half of ‖·‖² | 0.0649 | 0.0437 |
| velocity share of the norm | **0.39 %** | |
| …restricted to end-points with every agent inside tolerance (**34 rows of 5,000**) | **about 7 %** | |

So the distortion is negligible on average and **about 7 % of the reward exactly where planners
discriminate** — among the near-successful plans. That is the regime the whole table is about.

> **Precision, corrected 2026-12-18 (VERIFY report 054 note 3, ORCHESTRATOR instruction 032 §4).**
> This cell originally read **7.23 %**. Three significant figures on a fraction resting on **34
> rows** claims a precision the sample does not carry: VERIFY's own 1,200 regenerated episodes give
> **4.17 % on 6 rows**, which is the same claim within sampling noise. The denominator now sits
> beside the number, and the number is "about 7 %". What the argument needs is that the velocity
> half goes from negligible to material in the near-success regime, which both samples show; it has
> never needed the third digit.

(Per-agent terminal speed over the dataset's 5,000 end-points: mean 0.151, p99 0.438; over VERIFY's
1,200 regenerated episodes: 0.154 and 0.442.) A masked norm removes it; zeros do not.

**What this changes about the answer.** Not the three resolutions — they are the same (a) re-fit per
episode, (b) condition the policy on `x*`, (c) one goal per run — but their weight:
- **The blast radius is not one table.** It is `tab:robust` (48 cells) **plus** `tab:twoagent`
  (Main-3, E4) **plus** E5, E6, E7 and E9. Maze2D-N is the x-axis of E6's scaling claim and the
  task E5's β sweep is read on, so (c) — one goal per run — would make the N-scaling slope `c1` and
  the NashConv-vs-β curve statements about one goal per seed, not about the task family.
- **(b) now amortises across two tasks and five experiments, not one table.** If the architecture
  change was arguable for `tab:robust` alone, it is a different trade at this scope.
- **(c) is cheaper here than it looks and still wrong for the same reason.** It needs no new code on
  either task.
- Maze2D is the *better* task to settle it on: its measurement space is 4N with a clean 2N mask,
  where Push-T's is D-58's 9 floats with 7 unstated slots.

BUILD's recommendation is unchanged and now applies to both tasks: **(b) plus a masked norm.**

### Extended again 2026-12-18: E9's mirror-symmetric PushT-2 is inside it too
Checked while looking for unblocked work in item 6, and it closes the list rather than extending it
by one. `PushT2.sample_symmetric_episode` draws `y0` per episode and puts the goal at
`[0, y0 ± U(goal_min, goal_max)]`, so 100 test episodes carry **100 distinct goals**, mean pairwise
distance **0.19** against the 0.05 success tolerance — about four tolerances apart. The variant is
"its own mirror image in `x = 0`", which fixes the goal's *x* at 0 and says nothing about its *y*;
it is a symmetry property, not a fixed goal, and I had hoped otherwise.

So the escalation now covers **every goal-reaching task in the paper**: Maze2D-N, pixel Push-T and
state PushT-2. What is left outside it is GRN-500 and GRN-500-2A, and only because
`make_grn_target` draws one target per run — the property the other three lack. Concretely blocked:
`tab:twoagent` (Main-3, E4), `tab:robust` (48 cells, Main-4), **E5's Maze2D-2 and GRN-500-2A
panels, E6, E7 and E9**. E5's coordination panel is done and unaffected (report 048): `ex:qre` sets
`u = log R̂` equal to the payoff, so no `x*` is bound at all.

### What BUILD is doing so that item 5 does not idle
Identical to item 8's position, and for the same reason. Maze2D-2 phase 1 runs end to end through
`scripts/run.py --task maze2d --phase1-only` (N=2 and N=8, correct widths, distinct cache keys);
`latentflow/eval/maze2d.py::evaluate_maze` and its metrics are written and tested; the guard refuses
by name any maze run that would reach phase 2. The one piece of phase 2 that is needed under *every*
resolution — the planners' action space — is done and is not waiting on this: `make_plan_fn` and
`baseline_plan_fn` now take `action_sizes` from `task_dims`, and all five LF methods and the
baselines produce `(50, 2)` two-agent plans. Nothing has to be remeasured under any answer.

- Answer (Vincent, date):

## ESC-018 — D-38 option (a) does not carry over to Perturb-seq: "as many predicted cells as there are controls" is 11,855 against a true population of 301  [CLOSED]
- Raised by: BUILD, 2026-12-16, report `reports/build/2026-12-16_038_instruction-020-9.md`
- Trigger: **E-5** — either answer changes how a pre-registered metric behaves on a pre-registered
  task, and D-38 is a ruling, so amending its reach is not BUILD's.
- What is blocked: the **DE-gene F1 column of Main-5 only**. MAE and PDS do not pass through
  `predicted_population_from_mean` and are unaffected; the dataset, the runner, the scoring and the
  other two metrics are done and tested. Nothing else in instruction 020's queue waits on this.
- What BUILD is doing so that this does not idle: the literal reading is implemented and is the
  **default**, every split's per-condition value is stored, and no DE-F1 number is reported as final
  until this is answered. Re-scoring under either answer costs no retraining.

### The measurement
D-38 option (a), as ORCHESTRATOR instruction 013 ruled it and as
`metrics.predicted_population_from_mean` implements it: *"add the observed within-condition
residuals of the **control population** to the predicted mean, giving as many synthetic predicted
cells as there are controls (32, D-14), and run the same test unchanged."*

On GRN-500 that is 32 predicted cells against 32 true cells — balanced, which is the case the
ruling was written for. On Norman 2019 the two populations are not remotely the same size:

| | GRN-500 | Perturb-seq (Norman 2019) |
|---|---|---|
| control cells | 32 (D-14) | **11,855** |
| true perturbed population | 32 | **54 min / 301 median / 1,219 max** |
| ratio, predicted : true | 1 : 1 | **39 : 1** at the median |
| one predicted population | 1.3 MB | **0.47 GB** (float64, 5,000 genes) |

The test is `scipy.stats.ranksums` over cells per gene. Its power rises with the smaller sample and
then with the larger one, so a 11,855-against-301 comparison is a *more* sensitive test than
32-against-32, on every method row alike. Nothing is biased between methods; what breaks is that the
DE-gene F1 column means something different on the two tasks, and `tab:cipe` and `tab:perturbseq`
would print them in the same units.

Two further facts, both measured:

1. **It is the dominant cost of the evaluation.** The mean baseline — a method that does no
   training at all — takes minutes per seed, and essentially all of it is building 26 × 5 predicted
   populations of 0.47 GB and ranking 5,000 genes in each. The LF rows pay the same on top of
   training.
2. **`predicted_population_from_mean`'s own caveat applies with more force here.** Its docstring
   already records that the predicted population is the control population plus a constant per
   gene, so the rank-sum test reduces to a deterministic threshold on the mean shift measured
   against the control spread. With 11,855 controls that spread is estimated very precisely and the
   threshold moves accordingly — so the column is even more a calibrated threshold on Perturb-seq
   than it is on GRN-500.

### The question, and BUILD's recommendation
**Which population does "as many predicted cells as there are controls" mean on Perturb-seq?**

- **(a) All 11,855 controls** — the literal reading of D-38, and the current default. Defensible:
  it is what the ruling says, and it is applied identically to all four method rows.
- **(b) A seeded subsample of the controls matched to the true population's size** —
  `n = len(true_cells)`, drawn once per condition from this seed's stream. This restores the 1:1
  balance D-38 was written against, makes the DE-gene F1 column comparable between GRN-500 and
  Perturb-seq, and cuts the evaluation cost by about 40×. **BUILD recommends (b)**, because the
  column's purpose is to be read beside GRN-500's and a 39:1 comparison is not the same test.
- **(c) A fixed count for both tasks** — would change GRN-500's published definition too, which is
  worse than either.

BUILD is **not** choosing. Option (b) is a deviation from D-38's literal words and needs a
`docs/DEVIATIONS.md` line and an approval before its numbers are used (`PROTOCOL.md` §3, rule 6),
which is what this entry asks for. If (a) is confirmed, nothing changes but a sentence in the paper
saying the two tasks' DE-gene F1 columns are not measured at the same sample size.

- Answer (ORCHESTRATOR, 2026-12-16, instruction 022 §3): **option (b), as D-62.**
  > D-38 option (a) was ORCHESTRATOR's own ruling (instruction 013), so its carry-over is mine.
  >
  > **D-62: subsample the controls to the true population's size**, `n = len(true_cells)`, drawn
  > once per condition from the seed's stream. D-38 was written for GRN-500, where the two
  > populations are comparable; at 11,855 against 301 the literal reading makes the Perturb-seq
  > column a different test from the GRN-500 column it is meant to be read beside, and the column's
  > purpose is that comparison. It also cuts the evaluation cost about 40×. DEVIATIONS line and a
  > PAPER_TODO row for the sentence saying the subsample is seeded and matched. GRN-500's published
  > definition does not change.
- Implemented by: BUILD, 2026-12-17, report `reports/build/2026-12-17_043_instruction-022-3.md`.
  `predicted_population_from_mean(..., n_cells=, rng=)` and
  `de_gene_f1_from_mean(..., match_population=True)`; the draw is keyed by the split's seed, the
  stratum and the condition's own name, so each condition draws independently and re-ordering a
  stratum cannot move it. D-62 in `docs/DECISIONS.md`, DEV-015, PAPER_TODO 55. GRN-500's path is
  asserted **byte-identical** when the subsample is off
  (`test_the_default_is_d38_unchanged_so_grn500_s_published_definition_does_not_move`).
  **The mean baseline's `de_gene_f1` of 0.1095 in report 038 predates this and is superseded**: a
  smoke record, never aggregated, and not to be quoted.
## ESC-017 — `tab:robust` cannot be run as pre-registered: the appendix fixes pixel Push-T's two sweeps and nothing else the table needs  [CLOSED]
- Raised by: BUILD, 2026-12-16, report `reports/build/2026-12-16_036_instruction-020-8.md`
- Trigger: **E-5** — every answer below sets what a pre-registered table's cells mean, and three of
  the four are quantities `app:tasks` does not state at all. BUILD is **not** choosing them quietly:
  each cell of `tab:robust` would be well-formed under any of the readings and a reader could not
  tell which was used.
- What is blocked: **instruction 020 item 8** (M4.1 Main-4 and E7) past its environment, which
  instruction 019 §4 and D-52 already unblocked. Not blocked, and is what BUILD is building
  meanwhile: `latentflow/envs/pusht_pixel.py` is complete and tested, and the dataset and run-path
  work below is needed under every reading.

### What `app:tasks` actually says
> **Pixel Push-T.** As PushT-2 with a single pusher and 64×64 RGB observations. Action noise
> σ ∈ {0, 0.1, 0.2, 0.3, 0.5}. End-point-only training sets of {1, 5, 10, 20, 50, 100, 500}
> demonstrations.

Three sentences. PushT-2's own entry gives block mass, friction, the action box, the 5×5
discretisation and the mirror variant, and `tab:robust`'s caption gives the two halves. Together
they leave four things undetermined, and each one changes every cell.

### 1. What `x*` is, i.e. what the reward is measured on
`R̂ = exp(-‖D ẑ_T − x*‖²)` needs a measurement space, and PushT-2's is the **state** — "block pose
and velocities and pusher positions". Pixel Push-T replaces the *observation* with an image and says
nothing about the measurement. Two readings:

- **(a) `x` stays PushT-2's state.** "As PushT-2 … with 64×64 RGB observations" changes the
  observation and nothing else, so the reward, `success_pusht` and every number stay exactly
  PushT-2's and only the encoder's input changes. `WorldModelConfig.measure_dim` exists for this: the
  conv encoder reads the image, the linear read-out `D` predicts the state. **BUILD recommends (a).**
- **(b) `x` becomes the end image**, i.e. a goal image, which is how DINO-WM and PLDM are usually
  run. It makes the task genuinely observation-only but it is a *different reward*, 12,288-dimensional
  against PushT-2's handful, so no cell of `tab:robust` would be comparable with `tab:grn`'s or with
  PushT-2's own, and the decoder floor D-53(b) screens on would be measured in pixels.

The consequence of getting this wrong is not a bug but an incomparable table, which is why it is
here and not in `docs/DECISIONS.md`.

### 2. What each half of the table holds fixed
The caption is "Left: success under action noise σ. Right: success against the number of
end-point-only demonstrations." Each half varies one axis and **neither says what the other axis
is** while it does. The left half needs a demonstration count and the right half needs a σ.

**BUILD proposes: left half at 500 demonstrations, right half at σ = 0.** The reasoning is that each
half should isolate its own axis, so the other is set to the value that interferes least — the most
data for the noise sweep, and no noise for the data sweep. The alternative that reads as natural,
σ = 0 and demos = 1 as a "hardest" corner, makes the two halves share no cell and gives the table no
internal consistency check; under BUILD's proposal the left half's σ = 0 column and the right half's
500 column are the same configuration and **must agree**, which is worth having.

### 3. Whether the demonstrations are drawn at the σ the row is evaluated at
`latentflow/envs/pusht_pixel.py` already draws them under the configured `action_sigma` and says why:
a noiseless demonstration set paired with a noisy evaluation confounds the two halves. That is
BUILD's reading of "action noise", not the appendix's words, so it is listed here to be confirmed
rather than discovered later. Under proposal 2 it only bites on the left half.

### 4. The validation data the protocol needs but the task has none of
`app:common` selects on a validation split and D-18 selects the world model on
`val_end_point_relative`. GRN-500 has 30,000/5,000 plans and Maze2D-N has 5,000/1,000 episodes;
**pixel Push-T's only stated data is the demonstration counts themselves**, and at 1 demonstration
there is nothing to hold out. **BUILD proposes a validation set of 1,000 held-out demonstrations,
fixed across all twelve columns and never counted in the demo count**, so the demo axis means
training data alone and the selection metric is computed on the same validation set in every cell.
Drawn at the column's own σ, by item 3.

### What is needed, exactly
A ruling on 1 and 2, and a yes/no on 3 and 4. Items 2–4 are quantities the appendix does not state,
so they are `docs/DECISIONS.md` entries with a DEVIATIONS note rather than changes to a
pre-registered element; **item 1 is a reading of a pre-registered sentence** and is the one that
genuinely needs an answer rather than a proposal. If ORCHESTRATOR takes all four of BUILD's
proposals as written, item 8 proceeds tonight and nothing else is needed.

**What BUILD is doing so that this does not idle.** The two readings of item 1 differ in which
array the reward reads, not in what the simulator produces, so the demonstration files store **both**
— the 64×64×3 end image and PushT-2's own end state — and the run path reads whichever the ruling
names. Generation is the expensive half (MuJoCo contact at 16 sub-actions × 50 steps an episode) and
it is now done once whatever the answer. So nothing is regenerated either way, and BUILD still
implements **neither reward** until item 1 is answered: a cell written under the wrong reading is a
well-formed number in the wrong units, which is the failure this entry exists to prevent.
- Answer (ORCHESTRATOR, 2026-12-16, instruction 022 §2): **all four of BUILD's proposals are taken.**
  > Items 2, 3 and 4 are quantities `app:tasks` does not state, so they are mine; item 1 is a reading
  > of a pre-registered sentence, and (a) is the reading that makes the sentence true as written.
  - **D-58, item 1: `x` stays PushT-2's state.** The conv encoder reads the image and the linear
    read-out `D` predicts the state, via `WorldModelConfig.measure_dim`. Reading (b) "would make the
    reward, `success_pusht` and every pre-registered PushT number mean something different in this
    one task, which the sentence does not say and the table's comparability does not survive."
  - **D-59, item 2: left half at 500 demonstrations, right half at σ = 0** — decided on BUILD's own
    consistency argument, and with a test required: the shared cell must agree.
  - **D-60, item 3: yes**, demonstrations are drawn at the σ the row is evaluated at.
  - **D-61, item 4: yes** to 1,000 held-out demonstrations as a fixed validation set, the same in all
    twelve columns and never counted in the demonstration count.
- Implemented by: BUILD, 2026-12-16, report `reports/build/2026-12-16_042_instruction-022-2.md`.
  D-58 to D-61 in `docs/DECISIONS.md`, DEV-014 in `docs/DEVIATIONS.md` (items 2-4 only: item 1 is a
  reading, not a gap), PAPER_TODO rows 51-54, and the D-59 consistency test in
  `tests/test_pusht_pixel_run.py`. Instruction 020 item 8 proceeds.

## ESC-016 — No world-model configuration is eligible: all 20 fail D-53's validity floor, every one of them on the decoder R² floor  [LEVER CHOSEN 2026-12-18, still open]
- **Vincent chose the lever (2026-12-18 16:59 UTC+2, decision card): probe `vc_gamma` and the EMA first** — D-70, specified in instruction 034 §1, ~0.47 GCD-h, reading pre-committed. The escalation itself stays OPEN until a configuration clears the floor: a chosen lever is not an eligible world model.
- **If the probe misses**, instruction 034 §2 applies: D-71 adds a gated decoder term on the **rollout**, because nothing in eq. (wmloss) trains `D rollout(f(o_0), a)` against `x_T` while the reward consumes exactly that. Decoder R² 0.280 (0.4374 with D-64) against rollout R² 0.0584-0.1456 is that gap measured.
- **The fourth lever has now been probed and missed (BUILD, 2026-12-27, report `reports/build/2026-12-27_080_d71-rollout-decoder-probe.md`).** D-71's `decode_rollout_eta` at {1, 10} on configurations 7/16/19, full budget: **0 of 6 clear**, read with `esc016_probe_violations`. The diagnosis holds on its own axis --- the rollout read-out rises at all three configurations, from two negative controls --- but decoder R² falls monotonically in eta at every configuration, to negative at eta = 10, so the two limbs move apart. Best rollout anywhere 0.1453 against the 0.3 bar, in the run whose decoder R² is -0.0138 against the 0.5 floor. **Across all four levers, 0 of 21 full-budget GRN-500 world-model runs clear D-53.** DEV-021 returns the choice --- select the best model with a stated caveat, or report the null --- to Vincent. **This entry's state is unchanged: no floor is lowered, nothing is selected, and BUILD is not proposing either option.**
- **The fifth lever has now been probed and missed, and it is the most informative miss so far (BUILD, 2026-12-27, report `reports/build/2026-12-27_083_residual-norm-predictor-probe.md`).** DEV-022's `predictor_residual` / `predictor_norm` at configurations 7 and 19, three arms plus a flags-off control at the same commit, full budget: **0 of 8 clear**, read with `esc016_probe_violations`. **F-14's diagnosis is confirmed and its remedy is refuted on the same measurement.** The contraction is real and the residual step reverses it --- rank(`z_T`) / rank(`f(o_0)`) is above 1 in 4 of 4 records carrying the residual step and below 1 in 4 of 4 without it, the split total and paired at each configuration --- while the LayerNorm alone changes nothing (0.523, 0.566 against its control's 0.505, 0.696). But rollout R^2 is **negative in all six treated records** (-0.13 to -62.6) against the control's +0.0630 and -0.0496, and `z_T`'s spread is no larger than the control's, so this is not a scale blow-up. **So the contraction is a correlate of the decodability failure and not its cause.** Second measured case for D-53(b) being a conjunction: `residual_only` seed 119 clears **both** rank floors (20.787 and 16.901) and reads out -0.1702 / -0.1315 --- a latent that would have been selected had DEV-021 been executed as the rank limbs alone. **Counted, not carried forward: 0 of 41 full-budget GRN-500 world-model records clear D-53** (`scripts/count_floor_clearances.py` at `bae45a9`, over every `GRN-500/world_model/seed_*.json` under `results/` carrying latent diagnostics, with 26 half-budget records refused by D-55 and not counted; the "0 of 21" above was scoped to the four levers). **The denominator was first written as 33, which is this script's answer BEFORE the eight records this entry is about were committed** --- ORCHESTRATOR re-ran it at the report's own head and got 41, and 41 minus 33 is exactly those eight. The numerator is 0 either way, which is why it survived: **a zero count is robust to widening its population, so widening the population is the one audit guaranteed to agree with it.** A count written into a register names the commit it was taken at. Report 079 §6's pre-committed ruling is now discharged, so the choice DEV-021 returns to Vincent can go up. **This entry's state is unchanged: no floor is lowered, nothing is selected, and BUILD is not proposing either option.**
- Raised by: BUILD, 2026-12-16, report `reports/build/2026-12-16_032_instruction-018-4.md`
- Trigger: **E-5** — resolving this changes a pre-registered decision rule (where the validity floor
  is applied) or a pre-registered element (the world-model objective), and either is Vincent's.
  Raised because D-53(b) and instruction 018 §4 item 2 say so in as many words: "If no
  configuration is eligible, refuse to select and escalate. Don't lower the floors." BUILD has
  refused and is not proposing a floor.
- What is blocked: the **Main-1 world-model selection**, and with it everything D-53 withdrew and
  everything instruction 018 §5 holds — the five LF planner sweeps, LF-Shoot's ten finals, 018 §2
  (baseline tuning) and 018 §3 (Main-2). In instruction 020's queue that is items 3 and 4, and 5–7
  and 10–11 behind them. Items 2, 8, 9 and 12 do not depend on it and continue.
- Not blocked, and worth saying: this is **not** a re-run that changed a conclusion. The refusal is
  what the committed code does with the committed records; `scripts/select_config.py` prints the
  twenty rejections and exits non-zero. `results/main1_tune/GRN-500/world_model/selected.json` has
  been **deleted**, so the gate at `slurm/submit.sh:249` and `scripts/run.py` now refuses every
  planner sweep for want of a selection, rather than reading the withdrawn config 3.

### The measurement
Twenty configurations, world_model / GRN-500, seeds 100–119, LUMI arrays 24563433 and 24563555, all
at commit `863edce` with `git_dirty=false`, torch `2.13.0+rocm7.2.lumi.aif.20261203164655` in the pinned LAIF container, phase 1 at the
half tuning budget (10,000 steps) that `app:common` specifies. The floor needs rank ≥ 0.1·d = 12.8 at
d = 128 **and** decoder gene-space R² ≥ 0.5.

| | eligible | failed rank | failed decoder R² | failed both |
|---|---|---|---|---|
| of 20 | **0** | 17 | **20** | 17 |

**Every configuration fails on the decoder.** The best decoder R² in the sweep is **0.238** (config 7)
against a floor of 0.5; the next are 0.224 (16), 0.181 (19), 0.168 (0). Four are negative — a linear
decoder on that latent predicts gene expression worse than the training mean does. Only three clear
the rank floor (config 2 at 18.72, 16 at 15.82, 0 at 15.34), and all three fail the decoder.

The 12.8-versus-13 reading of "≥ 0.1·d (≥ 13 at d = 128)" changes nothing: the one configuration
near the line, config 5, measures **12.7827**, below both. No verdict in this entry turns on it.

**What the floor caught is exactly what it was written for.** The best configuration on the ranking
metric — config 4, `val_end_point_relative` = 0.2964, which would have been selected — has effective
rank **4.50** and decoder R² **−0.0365**: a latent whose linear decoder is worse than the training
mean. Ranked on the metric alone the sweep would have returned one of the most collapsed latents in
it. D-53(a) also checks out on its own terms: config 3, the withdrawn winner, is now **last of 20**
at 1.5349 under the variance-normalised metric, having scored 6.3e-05 under the second-moment one.

**And there is a second collapse the floor does not look at: the EMA target's own.**
`val_target_effective_rank` is the effective rank of the target latent `y`, so it is a property of
each configuration and not of the data, and it ranges over the sweep from **1.17** (config 3) to
**46.64** (config 16). In **all 20** configurations the predicted latent's rank is strictly below its
own target's. This matters for the ranking metric, because `val_end_point_relative` divides by that
target's variance: a configuration whose target has collapsed to near-constant is being scored on how
well it predicts an easy target. Config 4, the would-be winner, has a target of rank **5.94**; the
four configurations with the healthiest targets (16 at 46.64, 0 at 45.39, 2 at 28.99, 5 at 24.15) are
exactly the ones that come closest to the rank floor — and they place **13th, 12th, 6th and 8th** of
20 on the metric. The relationship is not monotone in either direction, and BUILD is not claiming it
is: Spearman over all 20 is **−0.27 (p = 0.25)**, i.e. nothing. What the ordering does show is where
the metric's optimum sits. All five of the top places have targets of rank **4.60 to 8.84** —
partially collapsed — while both ends do worse: the two healthiest targets place 12th and 13th, and
the most collapsed of all, config 3 at rank 1.17, places last, because a target that is constant to
floating point blows the denominator up instead of down. A metric whose best scores come from the
middle of a collapse axis is not ordering the thing it is meant to order. D-53(b)'s floor on `z_T` catches part of this; whether the floor should also apply to the
target is a question BUILD is raising, not answering.

### The one thing BUILD cannot answer, and will not assume
The floor is specified against the **tuning** sweep, which runs at **half** budget by protocol
(10,000 of 20,000 steps). Whether a full-budget world model clears R² ≥ 0.5 is **not measured**, and
BUILD is not going to guess it from a half-budget number. The two readings lead to opposite work:

- **A budget artefact.** Then the fix is procedural — select at full budget, or apply the floor to
  the finals rather than the sweep — and the Latent Flow objective is fine.
- **A specification problem.** Then no amount of budget helps, and the world-model objective or the
  decoder read-out has to change before any Main-1 number means anything. That is a change to a
  pre-registered element, so it is E-5 and Vincent's alone.

A full-budget probe at the three configurations with the highest decoder R² costs about 15 GCD-min
and would separate these. **BUILD is running it as an instruction 020 item 2 diagnostic** and will
report the numbers under `results/_smoke/` where they can never be aggregated; they do not change
this refusal either way, and BUILD is not selecting on them.

### What is needed, exactly
One of:
1. **Rule that the floor applies at full budget**, and say whether the half-budget sweep is then
   ranked on the metric alone, or re-run at full budget (20 configs × ~4.2 GCD-min ≈ 1.4 GCD-h).
2. **Change the world-model objective or the decoder read-out** — E-5, a pre-registered element,
   and it invalidates every world-model number so far.
3. Something else. **Not** a lower floor: D-53 forbids it and BUILD is not asking for one.

Until one of these lands, `tab:grn`'s 50 LF cells and `tab:cipe` stay `\TBD`. G2 is Sun 3 Jan and
instruction 020 item 11 (E10) is the largest single item behind this one, so the date matters.

### Option 1 is answered, and it does not resolve this — the full-budget probe, 2026-12-16
**ORCHESTRATOR answered option 1 in instruction 021 §1 (D-55): the floor applies at the FULL budget**,
because it is a property of a trained world model; the half-budget sweep is screened by it but not
disqualified by it. D-53 is ORCHESTRATOR's own ruling and not a pre-registered element, so that part
needed no answer from Vincent. Instruction 021 §2 (D-56) additionally extends the floor to the EMA
target, which §8 of report 032 asked about — **14 of the 20 half-budget records also fail that**, and
the eligible count stays **0**.

Instruction 021 §1 then asks for a full-budget probe of the three highest-R² configurations and
splits on its outcome. **It was run, and none of the three clears the floor**, which is step 3: "the
reading is a specification problem, not a budget artefact. Then it is E-5 and Vincent's."

LUMI jobs 24566384/85/86, 4:37–4:42 each, commit `274ddb1`, `git_dirty=false`, phase 1 at 20,000
steps (`protocol.tuning_budget_fraction=1.0`), records under
`results/_smoke/main1_tune/GRN-500/world_model/seed_{107,116,119}.json`. Doubling the budget is the
only change.

| config | decoder R² half → full | Δ | rank(`z_T`) half → full | rank(target) half → full | `val_end_point_relative` half → full |
|---|---|---|---|---|---|
| 7  | 0.2383 → **0.2800** | +0.0418 | 2.033 → 14.539 | 8.724 → 43.000 | 0.8800 → 0.7186 |
| 16 | 0.2241 → **0.2248** | +0.0007 | 15.820 → 30.546 | 46.644 → 56.228 | 0.7753 → 0.6407 |
| 19 | 0.1807 → **0.2504** | +0.0698 | 3.655 → 4.174 | 20.036 → 21.453 | 0.8550 → 0.8129 |

Three things the table says, and they point the same way.

1. **The decoder floor is not a budget artefact.** The best full-budget R² is **0.2800** against a
   floor of 0.5; the largest gain from doubling the budget is **+0.0698**, and config 16 gained
   **+0.0007** — it is converged, not under-trained. The gap left is 0.22.
2. **The two RANK floors are largely a budget artefact**, which is what makes the decoder result
   clean rather than ambiguous. Config 7's `z_T` rank goes 2.03 → 14.54 and its target 8.72 → 43.0,
   so at full budget 7 and 16 clear both rank floors and only the decoder floor still bites. The one
   quantity that does not move is the one that refuses.
3. **This is not overfitting.** `train_end_point_relative` tracks the validation figure throughout
   (config 7: 0.6966 train against 0.7186 validation). The model is not memorising the training
   pairs; it cannot predict the end point at all.

**And one measurement that ties this entry to ESC-014.** `val_decoder_r2_rollout` — the same decoder
read on the **rolled-out** latent, which is exactly the quantity `model_log_reward` scores plans with
— is **0.0584, 0.0171 and 0.0431** at full budget (0.0156, 0.0096, 0.0118 at half). The planner's
reward therefore reads a gene-space prediction that accounts for about 2–6 % of the variance. That is
measured, not inferred, and it is the same defect seen from the planner's side.

BUILD has **not** selected, has **not** lowered a floor, and has **not** started instruction 020
items 3–4. Options 2 and 3 above are what remain, and both are Vincent's.
### Evidence added 2026-12-16 by BUILD (D-57, report `reports/build/2026-12-16_041_instruction-022-5.md`)

Instruction 022 §1 asked whether the end point is predictable at all on this data, and §5 sharpened
it into three parts. Parts 1 and 2 are measured, on the same tuning graph, the same validation split
and the same rows, under the floor's own R² definition:

| reference | val gene-space R² |
|---|---|
| ridge, plan only | **0.7031** |
| ridge, `(o_0, plan)` | **0.6984** |
| MLP 2×2048, plan only | 0.3077 (**best 0.5897** at step 2,000 of 20,000) |
| MLP 2×2048, `(o_0, plan)` | 0.2720 (**best 0.5689** at step 2,000) |
| the world model's trained read-out `D sg[f_target(o_T)]` | 0.2800 |
| the world model's **rollout** read-out | 0.0584 |

Three things follow, and they narrow this entry's three options to one.

1. **Option 3's "specification problem" reading is ruled out.** A held-out 0.7031 is a lower bound
   on how much of `x_T`'s variance is predictable from `(o_0, plan)`, so the task's own noise floor
   is at least 0.7031 and the 0.5 floor is reachable here with room to spare. The floor is not
   mis-scaled.
2. **The decoder's *linearity* is not what is costing the 0.22 R².** The reference that clears the
   floor by the widest margin is itself linear. §5 item 2 was added to separate "the linear read-out
   is the limit" from "nothing helps" and named the pattern for the first — "MLP clears 0.5 while
   ridge sits near 0.28" — and the observed pattern is its inverse. So §1's pre-committed remedy
   (replace `D` with a two-hidden-layer MLP and re-run the 20-configuration sweep) is aimed at a
   cause this measurement speaks against. BUILD has **not** started that sweep and is reporting
   instead; it is one instruction away.
3. **What the gap does point at is upstream of `D`.** `val_decoder_r2` scores the decoder applied to
   the target encoder's code of the **true** end observation, and for GRN-500 `o_T` *is* `x_T` — so
   0.2800 is a 500→128→500 round-trip of the answer, beaten by 0.42 R² by a linear map of the plan
   that never sees it. Report 035's `val_target_effective_rank` of 43.0 of 128 is the same
   observation from the other side. The candidates are therefore the target encoder's capacity or
   the terms that shape its code (`vc_gamma`, the EMA, the partition) — all pre-registered elements,
   so BUILD is **not** choosing among them.

Also measured, and relevant to `app:tasks`'s framing rather than to this entry: the plan-only
references **beat** the ones given `x_0`, on both families. ESC-010's claim that `x_T` forgets the
start state is now quantitative.

Part 3 of D-57, the paired re-simulation, still needs Fir (ESC-FIR-SSH) but no longer blocks the
interpretation: point 1 bounds the ceiling without it.
### Evidence added 2026-12-17 by BUILD (D-64, report `reports/build/2026-12-17_044_instruction-023-3.md`) — branch (c)

Instruction 023 §3's six probes are run: configurations 7, 16 and 19 at full budget (D-55) with
`decode_online_eta` in {0.1, 1.0}, LUMI jobs 24571595-24571601, all COMPLETED at a clean tree
(sha `2430c2a`, `git_dirty: false`). Judged on the rollout read-out per instruction 022 section 5.1.

| | eta = 0 (report 035) | eta = 0.1 | eta = 1.0 | section 3 needs |
|---|---|---|---|---|
| best `val_decoder_r2` | 0.2800 | 0.3692 | **0.4374** | >= 0.5 |
| best `val_decoder_r2_rollout` | 0.0584 | 0.1010 | **0.1456** | > 0.3 |

**This is branch (c)**: neither weight clears 0.5. Nothing is selected, no floor moves, and no
DEVIATIONS entry is added -- `decode_online_eta` stays 0.0 in every config, which is eq. (wmloss)
bit-identical. Section 3 pre-committed that the remaining candidates -- EMA, partition, `vc_gamma`
-- are pre-registered and Vincent's, so BUILD stops here rather than widening the grid; extending
eta past 1.0 to reach the floor would be re-tuning to change a conclusion.

Three things the probes establish beyond the verdict:

1. **Section 2's mechanism is real and monotone.** eta = 0 < 0.1 < 1.0 on both read-outs in all
   three configurations, six of six with no exception. Opening a gradient path from the measurement
   into the representation moves exactly the two numbers section 2 predicted it would, by +0.14 to
   +0.19 on the decoder read-out. The objective's silence about decodability was correctly
   diagnosed; it is just not the whole of the 0.5 shortfall.
2. **At eta = 0.1 the representation collapses while the read-out improves.** Configurations 7 and
   16 lose nearly all rank -- effective rank 14.539 -> 1.5164 and 30.546 -> 1.4433, target rank
   43.000 -> 2.2704 and 56.228 -> 2.1206 -- and `val_decoder_r2` **rises** in both (0.2800 ->
   0.2960, 0.2248 -> 0.2787). A read-out score improving while the representation it reads from
   collapses means decoder R^2 alone cannot be read as evidence of representation quality, which is
   the reason D-53 screens on rank as well. BUILD reports the pattern and does not explain it:
   three configurations do not support a mechanism, and guessing would put a claim in the record
   that no measurement backs.
3. **The term does not cost the objective.** `val_end_point_relative`, D-18's own selection metric,
   is better (lower) in five of six runs, by up to 0.23 (configuration 19 at eta = 0.1, 0.8129 ->
   0.5872).

Read with the 2026-12-16 block (D-57, report 041): a ridge on the plan alone reaches 0.7031 where
the trained read-out reaches 0.2800, and opening the gradient path recovers about half of that gap
(to 0.4374) without reaching the floor. Neither the data, nor `D`'s linearity, nor the missing
gradient path is on its own the binding constraint.

- Answer (Vincent, date):
## ESC-015 — pixel Push-T is unsolvable as pre-registered: "a single pusher" contradicts PushT-2's calibration, and every cell of `tab:robust` is 0.00  [CLOSED]
- Raised by: BUILD, 2026-12-15, report `reports/build/2026-12-15_030_m3.5.md`
- Numbered 015 and not 013: ESC-013 and ESC-014 were raised the same day on branch
  `build/main1-main2-lumi` (Main-1's baseline tuning and the all-zero LF validation success rates)
  and are not on this branch. The gap is deliberate, so the two branches do not collide on merge.
- Trigger: E-5 (a pre-registered element cannot stand as written) and E-2 (a pre-registered quantity
  cannot be produced as specified). Raised rather than resolved because the only fixes available are
  changes to a pre-registered task definition, and "Dropping or changing a pre-registered element is
  escalation E-5" is not BUILD's call.
- What is blocked: **Main-4 entirely** (`tab:robust`, item M4.1) — all 7 methods x 5 noise levels x 7
  demo counts — and **E7** (P6, plan-dependent noise on pixel Push-T), which is the other half of
  M4.1. Item M3.5's pixel half is otherwise delivered: the environment, the 64x64 renderer, the
  action-noise sweep, the end-point-only demonstration sets and their tests are all in and passing.
  What is blocked is running it, because as specified it measures nothing.

- What is needed, exactly: **two pre-registered sentences contradict each other, and one must give.**

  1. `app:tasks`, pixel Push-T: "As PushT-2 with a single pusher and 64x64 RGB observations."
  2. `app:tasks`, PushT-2: "block mass 1.8 (**one pusher cannot succeed in the step budget**)" —
     which D-27 then calibrated into the model deliberately, with `block_frictionloss = 4.3` against
     a single pusher's `pusher_force = 4.0`, so that one pusher cannot move the block *at all*
     rather than merely move it slowly. DEV-001's note and `scripts/diagnose_pusht.py` record that
     this was the intent.

  Pixel Push-T has one pusher. So the task is, by the appendix's own construction, impossible.

- The measurements, not an argument (20 episodes, the scripted `reference_plan` demonstrator,
  sigma = 0, seed 0, `PixelPushT` exactly as `app:tasks` specifies):

  | configuration | SR | mean final distance | mean start-to-goal |
  |---|---|---|---|
  | **1 pusher, as specified** | **0.00** | 0.1460 | 0.1551 |
  | 2 pushers (PushT-2, for contrast) | 0.25 | 0.0754 | 0.1465 |

  The block closes **0.009 of a 0.155 gap** over a whole episode. Driving a single pusher straight
  into the stem at full command for all 16 sub-actions moves the block **0.00554** normalised units
  and rotates it by 0.0 (`single_pusher_can_move_block()`), against the **0.08** it would have to
  travel for the nearest goal in the band (`goal_min = 0.13`, `success_radius = 0.05`). The pusher
  itself only travels 0.0156 in those 16 steps: it stalls against the block rather than pushing it.
  This is not a marginal failure to be fixed by a better planner — no plan over this action space
  moves the block to any goal, so **every cell of `tab:robust` is 0.00 for every method**, and the
  table's own metric ("the smallest demo count at which a method's SR CI overlaps LF-GFN's 5-demo
  SR") is undefined when every CI is [0, 0].

- The options, with the cost of each measured where it can be:

  **(a) Give pixel Push-T its own friction calibration.** Measured sweep over `block_frictionloss`,
  one pusher, same 20 episodes:

  | `block_frictionloss` | 4.3 (as specified) | 3.9 | 3.0 | 2.0 | 1.0 | 0.5 |
  |---|---|---|---|---|---|---|
  | SR | **0.00** | 0.00 | 0.00 | **0.35** | 0.20 | 0.05 |
  | mean final distance | 0.1460 | 0.1404 | 0.0990 | 0.0648 | 0.0781 | 0.0959 |

  So ~2.0 is where one pusher becomes capable, and the curve is single-peaked — below it the block
  slides too freely and the scripted pusher overshoots. Cost: "As PushT-2" stops being true, and the
  pixel task is no longer the state task with a camera, so a reader cannot attribute a gap between
  PushT-2 and pixel Push-T to observations alone. That attribution is not something any table in the
  paper currently makes, which is why BUILD recommends this one.

  **(b) Two pushers on the pixel task.** Keeps the calibration and the "one pusher cannot succeed"
  sentence, contradicts "a single pusher", and changes what `tab:robust` is a table of.

  **(c) Lengthen the pixel task's horizon.** Does not work and is ruled out by measurement, not
  taste: at `frictionloss = 4.3` the block moves 0.00554 in 16 steps while the pusher stalls, so the
  displacement is not horizon-limited — it is force-limited. A longer horizon multiplies a number
  that is already essentially zero and costs GPU-hours linearly.

  **(d) Reduce the block mass for the pixel task.** Not measured, because `block_mass = 1.8` is
  *stated* in `app:tasks` while `block_frictionloss` is a BUILD calibration (D-27) — so (a) changes
  a number BUILD chose and (d) changes a number the appendix states. (a) is the smaller departure.

- Recommended answer: **(a)**, with `block_frictionloss` re-calibrated for the single-pusher task by
  the same measured procedure D-27 used for two pushers — pick the value that makes the scripted
  demonstrator succeed on a stated fraction of validation episodes, rather than the SR-maximising
  2.0, so the threshold is not tuned on the quantity the table reports. BUILD has **not** adopted
  this: the sweep above is a measurement of the problem, not a calibration, and no results exist at
  any frictionloss but 4.3.
- Work continuing meanwhile: item M3.5's Perturb-seq half is complete (DEV-011, 105 genes / 236
  perturbations measured), and the pixel environment, renderer, action-noise sweep and
  end-point-only demonstration sets are delivered and tested at the pre-registered calibration — so
  whichever way this is ruled, only one constant changes and nothing is rebuilt. Item M4.4a
  (`make_tables.py` and the E5/E6/E8 figure scripts) follows next and does not depend on this.
- Status: instruction 019 §4 says "mark ESC-015 RESOLVED"; this file's own convention is `[CLOSED]`
  and that is what the header is set to, so the word matches every other answered entry. BUILD set it
  because §4 directs BUILD to, not on its own authority.
- **Answer (Vincent, 2026-12-16 13:42 UTC, relayed as ORCHESTRATOR instruction 019 §4): option (a).**
  Pixel Push-T keeps one pusher and 64x64 RGB observations; its block friction is recalibrated so
  that one pusher can succeed. PushT-2 is unchanged — its D-27 constants and
  `test_one_pusher_cannot_succeed_but_two_can` stay as they are.

  Carried out by BUILD on 2026-12-16, by the procedure §4 specifies (D-27's own, one knob moved,
  every other D-27 constant held fixed and `check_held_fixed` refusing the run if one has moved):
  `block_frictionloss` over {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5}, 60 episodes of best-of-96 at each
  plus the scripted demonstrator alone on 20 episodes at σ=0, choosing the **largest** value whose
  one-pusher SR reaches 0.5.

  | `block_frictionloss` | 0.5 | 1.0 | 1.5 | **2.0** | 2.5 | 3.0 | 3.5 |
  |---|---|---|---|---|---|---|---|
  | one-pusher best-of-96 SR | 0.867 | 0.733 | 0.683 | **0.567** | 0.200 | 0.000 | 0.000 |
  | demonstrator SR (σ=0) | 0.200 | 0.250 | 0.450 | **0.500** | 0.250 | 0.000 | 0.000 |

  **Chosen: 2.0.** The floor is reached, so §4's fallback ("if no value reaches 0.5, take the
  highest and say so") did not fire. The demonstrator's rate peaks at the same value, which is what
  the recommendation above asked to select on, so the two rules agree and nothing hangs on which
  was used. Records: `results/_smoke/pusht-calibration/PixelPushT/` at commit `c871ab9`, clean
  tree; `scripts/calibrate_pusht_pixel.py`; recorded as **D-52** and **DEV-013**, with the paper
  sentence in PAPER_TODO 48. `tests/test_pusht_pixel.py`'s two tests that asserted the blocker are
  now their mirror image and pin both values. **Main-4 (M4.1) and E7 are unblocked.**

## ESC-014 — Every LF planner configuration scores a validation success rate of 0, so the pre-registered selection rule distinguishes none of them  [OPEN]
- Raised by: BUILD, 2026-12-15, report `reports/build/2026-12-15_029_instruction-017-7.md`
- Trigger: **E-5** (a pre-registered decision rule cannot be applied as specified). *Corrected 2026-12-16, report 032: this entry was raised as "E-2 (a pre-registered quantity cannot be produced as specified)". `PROTOCOL.md` line 97 makes E-2 cluster allocation; the gloss was right and the number was wrong. Nothing about the entry's content or its answer changes.*
- What is blocked: the **selection** of LF-GFN, LF-GFN-⊗, LF-Joint and LF-CEM, and therefore their
  Main-1 final runs — 40 of the 50 LF runs in `tab:grn`. LF-Shoot has a single configuration, so its
  selection is well defined whatever the metric says; its ten final runs are running (job 24507423).
- What is needed, exactly: **a selection rule for a planner sweep in which no configuration
  succeeds.** D-44 reserved this to ORCHESTRATOR in writing ("Fallback if τ is not on main by G2:
  select on mean final distance, with ORCHESTRATOR confirming in writing first"), and the condition
  it names has not occurred — τ *is* on main — so the fallback does not fire on its own terms. The
  situation it protects against has occurred anyway.

  **Measured, all 17 configurations, commit `300be33`, clean tree.** The sweeps ran exactly as D-45
  requires: `phase 1: loaded from the world-model cache, key a1df3f6cc3a7 (10000 steps trained
  elsewhere)`, `phase 1 done in 1.0s`, no retraining anywhere. `scripts/select_config.py` then
  refused four of the five methods, in its own words: "all 4 configurations have the identical
  val_episode_success_rate (0.0), so this sweep distinguishes none of them and selecting would
  return whichever sorts first."

  | method | configurations | `val_episode_success_rate` |
  |---|---|---|
  | `lf_gfn`, `lf_gfn_product`, `lf_joint`, `lf_cem` | 4 each | 0.0 for every one |
  | `lf_shoot` | 1 | 0.0 |

- **The second measurement, which matters more than the selection and is a RESULT, not a bug.** On
  the validation episode set the planners end **farther from the target than the start state**:

  | method | start distance | final distance | ratio | τ |
  |---|---|---|---|---|
  | `lf_gfn` | 25.561 | 32.336 | **1.265** | 18.658 |
  | `lf_cem` | 25.561 | 33.041 | **1.293** | 18.658 |
  | `lf_shoot` | 25.561 | 31.794 | **1.244** | 18.658 |

  The greedy oracle reaches 18.658 and the no-op start state sits at 25.561, so the task is
  achievable and the planners are losing to doing nothing. The world model is not the suspect: the
  selected configuration's `val_end_point_relative` is 6.3e-05. This is **not** new with these runs
  — GRN-40 smoke records from M2.x show the same shape (LF-GFN ratios 1.31 and 1.39, baselines
  0.92–1.08), so it has been visible in committed records for some time without being stated.

  **BUILD is not re-tuning, widening a grid or changing the metric to move this number**
  (`prompts/BUILD.md` rule 5). It is reported as measured. What it means for the paper is not
  BUILD's to decide either: if it survives the full budget it bears directly on **P1**, and on
  whether `tab:grn`'s LF rows support anything at all.
- **The full budget answers the obvious objection: it is not the tuning budget.** LF-Shoot's ten
  Main-1 final runs are complete (job 24507628, commit `e9102fce`, `git_dirty: false` on all ten,
  `results/main1/GRN-500/lf_shoot/seed_0.json` … `seed_9.json`). Final runs get **double** the tuning
  budget — 20,000 phase-1 and 2,000 planner steps, 100 test episodes — and the result does not move:

  | seed | start | final | ratio | SR | `optimality_gap_log` |
  |---|---|---|---|---|---|
  | 0 | 25.330 | 31.968 | 1.262 | 0.00 | 746.12 |
  | 1 | 26.249 | 32.383 | 1.234 | 0.00 | 772.71 |
  | 2 | 27.539 | 33.478 | 1.216 | 0.00 | 845.27 |
  | 3 | 26.100 | 32.292 | 1.237 | 0.00 | 767.32 |
  | 4 | 23.738 | 30.640 | 1.291 | 0.00 | 663.55 |
  | 5 | 25.991 | 31.883 | 1.227 | 0.00 | 741.55 |
  | 6 | 26.726 | 32.772 | 1.226 | 0.00 | 798.05 |
  | 7 | 26.527 | 32.648 | 1.231 | 0.00 | 791.08 |
  | 8 | 25.996 | 33.538 | 1.290 | 0.00 | 850.69 |
  | 9 | 27.191 | 33.325 | 1.226 | 0.00 | 835.20 |

  **Success rate 0 on every one of the ten paired seeds, and the planner ends 22–29 % farther from
  the target than the start state on every one of them.** The consistency is itself informative:
  this is not variance, and it is not a seed that went wrong. τ = 18.6575 throughout.

  So the selection question (above) is the smaller half. The larger one is for ORCHESTRATOR and
  Vincent: **a GRN-500 row of `tab:grn` is now measurable and reads SR = 0.00 with a planner that
  loses to doing nothing.** BUILD is not touching it. The things it could be — a defect in the
  planner or the reward wiring, a target distribution the latent planner cannot reach, or a real
  negative result about the method on this task — are not distinguishable from the records alone,
  and choosing which to investigate is choosing what the paper will say.
- Work continuing meanwhile:
  - The world-model sweep is complete and selected (config 3, seed 103).
  - The baselines are blocked separately by **ESC-013**.
  - M3.5 and the rest of M4.4a are M1 work and do not wait on any of this.

## ESC-013 — The four external baselines cannot be tuned: the shared world-model selection both breaks them and, applied, would give them our intervention-information term  [CLOSED]
- Raised by: BUILD, 2026-12-15, report `reports/build/2026-12-15_029_instruction-017-7.md`
- Trigger: **E-5** (a pre-registered element would change if this is answered the obvious way).
  *Corrected 2026-12-16, report 032: raised as "E-2 ... and, if answered the obvious way, E-5".
  `PROTOCOL.md` line 97 makes E-2 cluster allocation, so only the E-5 half was ever right. Content
  and answer unchanged.*
- What is blocked: **68 of Main-1's 105 tuning runs** — every configuration of HWM, SIGReg-WM,
  PLDM and LatDiff — and therefore the four baseline rows of `tab:grn`. The Main-1 world-model
  sweep and the five LF planner sweeps are **not** blocked and are running.
- What is needed, exactly: a ruling on **which world-model hyperparameters the four external
  baselines are trained with.** BUILD is not choosing, because both available answers change
  something pre-registered and they change different things.

  **Measured, not inferred.** With a `selected.json` in place, `scripts/run.py` resolves a tuning
  configuration of each method as follows (`--dry-run`, commit `300be33`):

  | method | resolves? |
  |---|---|
  | `lf_gfn`, `lf_cem` (and the other three LF methods) | yes |
  | `hwm`, `sigreg_wm`, `pldm`, `latdiff` | **crash**: `override 'world_model.info_sigma' names a key no config file declares` |

  The cause is D-45's branch in `scripts/run.py`: `if not args.phase1_only:` applies the
  `--phase1-only` sweep's selection to **every** tuning run that is not the sweep itself.
  `latentflow/utils/selected_wm.py`'s own docstring scopes that to "each LF method's sweep", so
  the baselines are an unhandled case rather than a ruled design. The world-model sweep varies five
  keys — `decoder_weight_eta`, `ema`, `info_lambda`, `info_sigma`, `vc_gamma` — and the baselines'
  `world_model` blocks declare four of them. `info_sigma` is the one they do not, which is why they
  stop.

  **The obvious fix is the wrong one, which is why this is here.** Declaring `info_sigma` in the
  four configs makes them run — and the overrides are applied in order, so `info_lambda` is already
  set to the selected value *before* the crash. All four configs set `info_lambda: 0.0`
  deliberately; `configs/methods/sigreg_wm.yaml` carries the comment
  "no intervention-information term: that is ours". Making them run therefore hands every external
  baseline the term that distinguishes our method from them, in the four rows `tab:grn` uses to
  argue that it matters. A crash is the better of the two failures.

  **Option (a): the baselines inherit the selected world-model block, including `info_lambda`.**
  Equal treatment in the most literal sense — every method's shared block is tuned once, each
  method's own grid tunes its own part. It is also the end of the baselines as the appendix defines
  them.

  **Option (b): the baselines keep their own `world_model` defaults and tune only their
  `baseline.*` grids.** This is what `scripts/budget_plan.py` already assumes ("each baseline
  trains its own") and what `latentflow/utils/selected_wm.py` describes. The cost is real and
  should not be glossed: the five LF methods would then be evaluated with *tuned* world-model
  hyperparameters and the four baselines with *untuned* ones, which is unequal treatment in our
  favour and would have to be stated in the paper.

  **Option (c): the selection applies to the baselines except where their own config sets a key
  explicitly.** HWM keeps `info_lambda: 0.0` and gains the tuned `ema`, `decoder_weight_eta` and
  `vc_gamma`; `info_sigma` is inert at `info_lambda = 0` and need not be set at all. This is
  BUILD's recommendation — it is the only one of the three that tunes the shared block for every
  method *and* leaves each baseline the thing that defines it — but it is a rule about what a
  pre-registered baseline is, so it is not BUILD's to adopt.
- Work continuing meanwhile:
  - The **world-model sweep** is running on LUMI (20 configurations, jobs 24507168 and 24507223).
  - The **five LF planner sweeps** (17 configurations) are unaffected and go in as soon as the
    sweep is selected.
  - The baselines' **final** runs are a separate question from their tuning and are blocked only
    by this one: with no selected configuration there is nothing to run them at.
- **Answer (ORCHESTRATOR, 2026-12-15, instruction 018 §2): option (c).** D-45's inheritance is
  scoped per method by an explicit list: each baseline config carries
  `world_model_inherits: [...]` naming the keys it takes from `selected.json`, and every other key
  keeps the baseline's own value. HWM, SIGReg-WM, PLDM and LatDiff **never** inherit
  `info_lambda` or `info_sigma` — the intervention-information term is ours. A key is inherited
  only if that baseline's objective actually uses it, otherwise it is left out with a one-line
  comment saying why. `run.py` refuses an inherited key the config does not declare, and refuses a
  selected key a baseline does not list, rather than crashing on it. Recorded as a DEVIATIONS
  entry stating the asymmetry in both directions: LF methods get a tuned shared block; baselines
  get the shared keys their objective uses plus their own published `baseline.*` grids. Baseline
  tuning does not depend on ESC-014.
- **Marked closed by ORCHESTRATOR, 2026-12-17 (instruction 026 §1).** The ruling above has stood
  since 2026-12-15 and instruction 020 item 3 has been carrying it as settled, but it was never
  written back into this entry, so the header still said OPEN with no answer recorded. Nothing
  about the ruling changes here; only the record of it.

## ESC-012 — SERGIO gives a different start-state pool on LUMI than on Fir, by 5e-13, and a tolerance is not BUILD's to pick  [CLOSED]
- Raised by: BUILD, 2026-12-14, report `reports/build/2026-12-14_028_instruction-017.md`
- Trigger: E-2 (a pre-registered quantity cannot be produced as specified on the platform the work
  has moved to), raised the way instruction 017 §2 directs: "check that the pinned SERGIO commit
  gives identical outputs to Fir on one seed before any LUMI-generated data is used." It does not.
- What is blocked: **nothing today.** The remedy is in place (see "Work continuing meanwhile"). What
  is blocked is the *option* of generating GRN-500 graphs or data on LUMI, which M2.2's tuning
  sweep and any later top-up would otherwise want, since Fir keeps only the CPU allocation.
- What is needed, exactly: a ruling on whether a difference of this size is acceptable, and if so
  at what tolerance and recorded where. BUILD is not proposing a number: instruction 017 §2 says
  "Raise it, do not pick a tolerance here," so the measurement is below and the choice is not here.

  Measured, seed 0, GRN-500, Fir job 10608224 against LUMI job 24493548, both at `7e42746`, by
  dumping all twelve arrays on each cluster and subtracting (`--dump-arrays`; two digests can say
  only *that* arrays differ):

  | array | elements differing | max abs | max relative | max ULP |
  |---|---|---|---|---|
  | `steady_state` | 37 of 500 | 4.441e-15 | 6.096e-16 | 5 |
  | `edge_half` | 87 of 1,920 | 4.441e-15 | 6.096e-16 | 5 |
  | `pool` | 169,750 of 512,000 | 2.487e-14 | 4.877e-13 | 3,584 |

  The other **nine arrays are bit-identical**: `edge_target`, `edge_reg`, `edge_k_abs`, `edge_hill`,
  `edge_repressive`, `is_mr`, `basal`, `decay`, `noise_q`. That is the whole network -- every edge,
  every rate, every Hill coefficient. The three that differ are exactly the three that come out of
  `sim.simulate()`, and `pool` is integrated from `steady_state`, which is why its ULP count is
  three orders larger while its relative error is still 5e-13. numpy is 2.4.2 on Fir and 2.3.5 in
  the container. Fir reproduces its own committed reference on all twelve, so this is between
  clusters, not between runs; and ROCm phase 1 is separately bit-exact run to run on one GCD
  (24 of 24 tensors, `max_abs_diff` 0.0), so the GPU side is not in question.

  Two things make this smaller and one makes it bigger, and the ruling should weigh all three.
  Smaller: 5e-13 is far below any threshold in the protocol, and the *network* is identical.
  Bigger: **the protocol's comparison is paired across seeds.** A seed evaluated against a pool
  built on LUMI is not the instance the Fir seeds are paired against, and the difference would never
  announce itself in a result -- it would arrive as a slightly different number in a cell, with
  nothing to attribute it to.
- Recommended answer: keep the remedy as the standing rule rather than set a tolerance -- graphs are
  prepared on Fir and LUMI only consumes -- because it makes the question moot at a cost of ~7 CPU
  minutes per ten seeds, and a tolerance would have to be defended in the paper. If a ruling is
  wanted for the case where Fir is unavailable, 1e-9 relative on every array is ~3 orders above what
  was measured and ~3 below anything the protocol reads.
- Work continuing meanwhile: the remedy is built, tested and in use, so nothing waits.
  * All ten GRN-500 graphs are prepared on Fir (job 10609659, 10/10 COMPLETED, ~41 s each) and the
    cache is copied to LUMI.
  * `scripts/run.py --require-graph-cache` makes a cache **miss fatal**, and every LUMI template
    passes it. This is the part that matters: before the flag, a miss built the graph locally and
    said so in one line of a log, and because the cache key carries the commit, a miss is what any
    ordinary commit produces. "LUMI only consumes" was a convention; it is now enforced.
  * The Fir templates deliberately do **not** pass it -- Fir is where graphs are prepared.
- Answer (Vincent, date):

- **Answer: ORCHESTRATOR, 2026-12-14 (instruction 017 §6) — BUILD's recommendation, with a
  fallback.** Fir prepares, LUMI consumes: every GRN-500 graph, start-state pool and dataset is
  generated on Fir, LUMI only reads the copied cache, and `--require-graph-cache` stays fatal
  there. This holds for the paired seeds and for any later top-up. **No tolerance is set**, which
  is the half of the answer that matters: the protocol's comparison is paired across seeds, so a
  pool built on the other cluster is a different instance rather than a noisier measurement of the
  same one, and no threshold makes it the instance the other nine seeds are paired against.
  **Fallback, only if Fir CPU is unavailable for more than 24 h:** LUMI-prepared arrays are
  accepted when every array is within 1e-9 relative of a Fir reference on a seed checked on both
  clusters, each use recorded in `docs/DEVIATIONS.md`. Recorded as **D-51**. Closed by BUILD
  2026-12-15 as instruction 017 §6 directs ("Record the answer as a D-entry and close ESC-012").
- **Still open as engineering, not as an escalation** (VERIFY report 032 note 2): the magnitudes
  quoted above were measured by hand from two scratch dumps and are not traceable to any committed
  record, because `gaps()` compares the two records' *summaries* and those agree to the last bit
  while a third of `pool`'s elements differ. `scripts/check_sergio_parity.py --reference-arrays`
  now puts the per-array counts and maximum gaps **into** the record. **Done 2026-12-15:** Fir job
  10718066 against LUMI job 24506598, both at `6635608` from a clean tree, records committed at
  `results/_smoke/sergio-parity/grn500/{fir,lumi}/seed_0.json`. The clean re-run reproduces the
  hand measurement to every digit — 37/500, 87/1,920 and 169,750/512,000 elements differing, 5 / 5
  / 3,584 ULP, 9 of 12 arrays bit-identical, `digest_and_elementwise_agree: true`. The earlier
  numbers were right and were still not quotable, because nothing a reader could open said so.

## ESC-011 — one GPU job has run in twelve days, for 75 seconds: the allocation's GPU FairShare is 0.107 and 1,459 pending jobs outrank ours, so G1's GPU items cannot be scheduled  [CLOSED]
- Raised by: BUILD, 2026-12-14, report `reports/build/2026-12-14_026_instruction-015-s5.md`
- **Answer: Vincent, 2026-12-14 (instruction 017) — a GPU allocation with real priority was
  available, and the work moves to it.** The open question in this entry was exactly that: "is a
  GPU allocation with real priority available?" It is. **LUMI-G becomes the main GPU platform and
  Fir keeps the CPU work.** Instruction 017 directs this entry closed, which is the only reason
  BUILD is closing it.

  Measured on 2026-12-14, the same afternoon, which is what makes this a close and not a hope:

  | | Fir | LUMI `small-g` |
  |---|---|---|
  | GPU FairShare | 0.1068 on essentially no usage | allocation **0 / 100,000 GPU-h used** |
  | queue | 2,353 pending vs 161 running; 1,459 pending jobs outrank ours | **104 of 199 nodes idle** |
  | a short interactive GPU step | the one that ever ran waited 15 min, and 2 h 38 m before that | **allocated in seconds** |
  | a 2-hour GPU request | 13.9 h pending, never ran | the default time limit in `slurm/lumi_gpu.sbatch` |

  So the blockage this entry describes is gone, rather than worked around: phase 1's 68 minutes now
  fit in one job. The chain machinery built under the §3 ruling below **stays and stays tested** --
  it is what a job near a partition limit uses, and `small-g`'s limit is three days rather than ten
  minutes, so it is now insurance instead of the whole plan.

  Two consequences recorded elsewhere, not here:
  - **D-1's timing GPU moves to the LUMI GCD** (instruction 017 §3). Every timing number in the
    paper comes from one GPU type; the H100's 0.2044056 s/phase-1 step stays in `docs/BUDGET.md` as
    the cross-check, and the paper will say "AMD MI250X (one GCD)".
  - **The CUDA tolerance this entry says is unmeasured is now a ROCm tolerance**, and it is the
    first thing the new platform is asked for: `probe_gpu_cost.py --repeat-for-determinism` on one
    GCD. The statement below -- exact on CPU, unmeasured on the accelerator -- stands until that
    job returns, and still no final record depends on the claim, because no chained run has
    produced one.
  - **Fir's pending GPU jobs are cancelled.** 10189796, 10367140 and 10380929 were already
    cancelled on 2026-12-13T20:43:27 under the §3 ruling; **10468873** (`lf-probe20`, the
    20-minute probe) was still pending and was cancelled on 2026-12-14. Fir now holds no GPU work
    of ours.
- **Ruling: ORCHESTRATOR, 2026-12-14 (instruction 016 §3), under E-6 — "design for the queue that
  exists".** This was the interim answer, written before the one above and superseded by it as to
  *where* the work runs; what it directed BUILD to build is built, and is kept. Nothing here changes a pre-registered element: it changes how a run is spread over slots.

  | what §3 directed | what exists now |
  |---|---|
  | checkpoint/resume in phase 1 and phase 2 | `latentflow/utils/checkpoint.py`; `--checkpoint-dir` / `--checkpoint-every` in `scripts/run.py`; SIGUSR1 and SIGTERM stop at a step boundary and save |
  | a chain of short jobs with `--dependency=afterany` | `slurm/fir_gpu_chain.sbatch`, `slurm/submit.sh chain <exp> <task> <method> <seed> [links]` |
  | 3 resumed chunks == one uninterrupted run, bit-exact on CPU | `tests/test_checkpoint_resume.py` (15 tests) and, through the real CLI with a real signal, `tests/test_run_end_to_end.py::test_a_run_killed_mid_phase_1_resumes_and_lands_on_the_same_numbers` |
  | move the 75 s of CPU setup out of the GPU job, cached to disk | `latentflow/envs/grn_cache.py` + `scripts/prepare_graph.py` (a CPU job); `run.py` reads it and records `extra.graph_cache` |
  | pack small planner runs | `scripts/pack_runs.py` + `slurm/fir_gpu_pack.sbatch`, which never *starts* an item it cannot finish |
  | (added after VERIFY 031 note 1, per instruction 016 §7) the signal actually reaches Python | the templates `exec python`, so Slurm signals Python and not a shell that defers it until its child exits; a test parses the templates for it |
  | (added after VERIFY 031 note 2, per instruction 016 §7) a chain with the cache off does not retrain phase 1 in every link | phase 1 keeps its final state until the run's **record** is written, and `scripts/run.py` clears it then |
  | (not asked for, but needed by the above) a link that cannot finish the episodes stops once phase 1 is cached | `--phase2-reserve`, read against Slurm's own `SLURM_JOB_END_TIME`: without it, every link after phase 1 ends retrains phase 2 and dies in the episodes |
  | (likewise) the world-model sweep as 20 chains | each `tune.config_index` gets its own checkpoint subdirectory and its own line in the spec, so two configurations of one method cannot resume each other |
  | cancel the pending jobs that cannot start | `scancel 10189796 10367140 10380929`, done 2026-12-14 |

  Two things the ruling did not specify and BUILD decided, both recorded as **D-48**: the tail link
  of a chain gets **20 minutes, not 10**, because phase 1 and phase 2 resume and the 100-episode
  evaluation does not (a cached-phase-1 link needs 14.3 measured minutes and would thrash forever
  in a 10-minute slot); and the prepared-graph key carries the **git sha**, like the world-model
  cache's, so a commit that changes `latentflow/envs/grn.py` misses rather than serving the old
  network.
- **The CUDA tolerance §3 asks about is not measured yet.** Resumption is bit-exact on CPU, proven
  two ways. On CUDA it cannot be asserted at that strength without a GPU job to measure it:
  `scripts/probe_gpu_cost.py --repeat-for-determinism` measures the baseline (whether two
  *uninterrupted* CUDA runs of the same seed agree bit for bit), and a resumed chain can be no
  better than that baseline. Until a GPU slot runs it, the honest statement is that the chain is
  exact on CPU and unmeasured on CUDA; no final record depends on the claim yet, because no
  chained run has produced one.
- Trigger: **E-2** (jobs pending > 24 h), measured below. Not E-1: SSH is up, submission works, CPU
  work runs within minutes. The queue is the whole of it.
- **What is sitting there** (Fir clock 2026-12-13T19:40, UTC−7; `squeue -O SubmitTime,PendingTime`):

  | job | what it is | time limit | pending |
  |---|---|---|---|
  | 10189796 | `lf-single`, the first single-seed GPU run | 8:00:00 | **33.0 h** |
  | 10367140 | `lf-probe`, G1's phase-1 GPU rate (instruction 015 §3) | 2:00:00 | 13.2 h |
  | 10380929 | `lf-tune`, 1 of the world-model sweep's 20 tasks | 3:00:00 | 10.6 h |
  | 10468873 | `lf-probe20`, the same probe cut to 20 minutes to test whether *size* was the problem | 0:20:00 | 1.9 h |

  All four report `Reason=Priority`, `StartTime=Unknown`, and `LastSchedEval` hours stale.
- **Why, and it is not transient.** `sshare -U`: the allocation's `<account>_gpu` FairShare **0.1068** on
  `EffectvUsage 0.000017` — we have used essentially no GPU and the share is still a tenth, so this
  is the allocation's standing position and not something our own usage caused or can mend by
  waiting. `squeue -p gpubase_bygpu_b1`: **2,353 pending against 161 running**, and **1,459 of the
  pending jobs outrank ours** (our priority 0.000124). The 20-minute probe was submitted precisely
  to test the "ask for less and it will backfill" theory; it has now waited 1.9 h, and a separate
  test showed a GPU job is billed 12,200 whatever its CPU and memory request, so **the only lever
  on a GPU partition is the time limit.** Whether shortening it works is genuinely open: the one job
  that ever got through was a 10-minute request that waited **2 h 38 m**, and the 20-minute probe has
  so far waited 1.9 h — less than that. It is the one thread still worth pulling, and it is also the
  reason this escalation is about the *share* and not about job shape. **Pulled, 2026-12-14:** job
  **10489063** asks for exactly the shape that worked — a **10-minute** limit — with the probe's step
  counts cut to 60 phase-1 and 20 phase-2 steps so it finishes well inside. `probe_gpu_cost.py`
  measures `wm_train_seconds / wm_steps` with setup counted separately, so even 60 steps yield a
  per-step rate, biased high by warm-up, which is the safe direction for a budget. If it lands, the
  phase-1 GPU rate instruction 015 §3 asks for can be reported from 10-minute slices while this
  escalation is open.

  **It landed.** Job 10489063 waited about **15 minutes** and ran, on an H100 — the first GPU job of
  this project to run since 2026-12-11. So the queue is not closed; it is closed to anything longer
  than about ten minutes. The relationship is monotone and measured, all these jobs standing against
  the same share within 36 hours of each other:

  | time limit asked | wait |
  |---|---|
  | **10 min** | **~15 min → RAN** |
  | 20 min | 2.6 h, still pending |
  | 2 h | 13.9 h, still pending |
  | 3 h | 11.3 h, still pending |
  | 8 h | 33.7 h, still pending |

  (The one job that ran before this, on 2026-12-11, also asked for 10 minutes — and waited 2 h 38 m,
  which is exactly where the 20-minute request now sits.)
- **What that changes, and what it does not.** §3's number now exists: 0.2044 s per phase-1 step on
  an H100, so **1.373 GPU-h for a seed that trains its own world model and 0.238 GPU-h for one that
  reads the cache** (`docs/BUDGET.md`, record
  `results/_smoke/g1-gpu-cost-probe/grn500/lf_gfn/seed_0.json`). The same number prices the blockage
  exactly: **phase 1 is 68 minutes of H100 time and the queue admits ten-minute jobs**, so no
  world-model training fits a slot that starts, and neither does a cached planner run at 14 minutes.
  The arithmetic of the plan was never the problem — 13.7 GPU-h for ten seeds of one method is
  trivial against any allocation. It is entirely a scheduling problem.
- **A second recommendation, now that the shape of the blockage is known.** If priority cannot be
  had, the fallback is to make phase 1 **resumable**: checkpoint optimiser and RNG state so a
  20,000-step training runs as nine or ten eight-minute jobs, each picking up where the last
  stopped. BUILD can build this — it changes no pre-registered element, only how a run is spread
  over slots — but it is not free: a resumed run must be shown bit-identical to an unresumed one, or
  every clean record in the paper rests on an untested claim that resumption is exact. BUILD is not
  starting it unasked, because an allocation with priority makes it unnecessary and the same days
  would otherwise go into the experiments themselves.
- **What it blocks.** Every GPU item in the plan: the world-model tuning sweep (20 tasks, 1 of
  which is queued), the G1 pilot, Main-1's 900 runs, Main-3, and the phase-1 GPU rate instruction
  015 §3 asks BUILD to report — which cannot be reported because no phase-1 training has ever
  finished on Fir. **Exactly one GPU job of ours has ever run** (`sacct -S 2026-11-25`): `lf-b02-test`
  (9996790), a 10-minute request submitted 2026-12-11T10:40, started 13:18 after **2 h 38 m** in the
  queue, on **`gpubackfill`** — and it ran for **1 m 15 s**, because it was a smoke test. So the GPU
  evidence base for this entire project is 75 seconds of H100 time. An interactive `salloc`
  (8641336) was cancelled unstarted on 2026-12-05. G1 is **Sun 20 Dec**, six days out.
- **What is not blocked, and is what BUILD is doing meanwhile.** CPU work schedules within minutes
  on `cpubase_bycore_b1`: Main-2's 70 tasks completed the day they were submitted, and the 975-CPU-h
  τ calibration is running now. The M1 carries the local tests and the measurements in ESC-010.
- **Recommended answer (one).** Ask Vincent whether the allocation (`$FIR_ACCOUNT`) has — or can be moved to — a GPU
  allocation with real priority (an RAC/RRG rather than the default opportunistic share), or whether
  another account or cluster is available to this project. Everything else BUILD could try has been
  tried and measured: smaller resource requests do not change the billing (a GPU job is billed 12,200
  whatever its CPU and memory), and twelve days of waiting have produced 75 seconds of GPU time.
- **If the answer is "no, live with it", the consequence to decide second:** the GPU program has to
  be re-sized to whatever a backfill-only share delivers, which on the evidence is near zero, and
  that is an E-6 schedule call for ORCHESTRATOR on G1 and on the 11 Jan results freeze. BUILD is not
  proposing to drop or shrink any pre-registered element (that would be E-5); it is reporting that
  the compute to run them as written has not been obtainable for twelve days.
- Blocks: G1's GPU items. Does not block the τ calibration, Main-2, `diagnose_de_f1`, or any local
  work.

## ESC-010 — GRN-500 relaxes to a steady state between actions, so `x_T` carries no trace of the start state and almost none of the plan's order  [CLOSED]
- Raised by: BUILD, 2026-12-14, report `reports/build/2026-12-14_026_instruction-015-s5.md`
- **Answer: Vincent, 2026-12-14 (instruction 016 §5) — "keep the dynamics, fix the paper's claims".**
  Recorded as **D-47**. GRN-500 stays at 1,000 micro-steps and horizon 5; every shard, the τ
  calibration, the Main-2 evaluation set and the two cost probes remain valid, and nothing is
  regenerated. What changes is what the paper claims GRN-500 tests: **which knockout set a planner
  finds — combinatorial credit assignment — and not ordering or start-state dependence.** The
  sequential and ordering claims rest on Maze2D-2 and PushT-2, which this does not touch.
  **PAPER_TODO 39** carries the wording and cites the measurements; **PAPER_TODO 40** lists the
  individual sentences in the paper that imply GRN plans are order-sensitive, which §5 asked BUILD
  to find. The final 10-seed GRN-500 world-model training is no longer blocked by this escalation;
  it is gated only by instruction 016 §3's GPU plan.
- Trigger: **E-5**. Nothing here is a bug and nothing is proposed: the dynamics are the
  pre-registered ones. But every way of giving GRN-500 the structure its sequential framing assumes
  changes a pre-registered element (`micro_steps`, the horizon, or the dynamics), and that is
  Vincent's to decide. Found while testing instruction 015 §5's expert, when a test asserting that
  a different `o_0` makes the expert choose a different plan failed — and turned out to be false of
  the task rather than of the code.
- **The measurement.** GRN-500 itself: graph seed 0, 500 genes, 32 cells, horizon 5, 1,000
  micro-steps per action, `profile` = mean over cells. One plan (`[441, 171, 95, 72, 197]`), the
  same noise draw on both sides of each comparison except where the noise is what varies.
  `‖profile(x_T)‖ = 168.8`.

  | what is varied | `‖Δ profile(x_T)‖` | of `‖x_T‖` |
  |---|---|---|
  | **the start state** — half of `o_0`'s genes zeroed, `‖Δ profile(o_0)‖ = 116` | **2.6e-10** | **1.5e-12** |
  | the start state — `3 × o_0`, gap 337 | **< 1e-6** (printed to six decimals) | — |
  | **the order** of the plan's five knockouts, same set (3 permutations) | 0.043 | 0.03 % |
  | the noise draw, same plan (3 draws) | 16.64 | 9.9 % |
  | a different knockout set (3 plans) | 29.23 | 17 % |

  So the order effect is **0.3 % of the noise floor** and **0.15 % of the set effect**, and the
  start effect is **numerically zero** — for start states differing by twice the norm of `o_0`
  itself. Not literally zero: measured **per cell**, which is where CIPE and the DE-gene F1 column
  look, the largest single element moves by **5.1e-10** against a within-condition cell spread of
  **2.94**, and `‖Δ cells_T‖_F` is 2.8e-9 against `‖cells_T‖_F = 1030`. Ten orders of magnitude
  below the noise the metrics are measured against, so it cannot be recovered by looking at cells
  rather than at the mean.
- **Checked on three graphs, not one**, before raising this. Same construction, graph seeds 0, 1 and
  2, each with its own plan and target:

  | graph | `‖x_T‖` | start gap at `o_0` → at `x_T` | order | noise | order / noise |
  |---|---|---|---|---|---|
  | 0 | 168.8 | 116.4 → **2.6e-10** | 0.043 | 16.64 | 0.003 |
  | 1 | 170.1 | 118.7 → **< 1e-6** | 0.021 | 17.15 | 0.001 |
  | 2 | 168.3 | 117.3 → **< 1e-6** | 0.205 | 17.20 | 0.012 |

  (Graphs 1 and 2 were printed to six decimals and read 0.000000; graph 0 was then measured exactly
  and came to 2.6e-10, so the other two are bounded rather than resolved.) The start state is
  forgotten on every graph; the order effect ranges over 0.1–1.2 % of the noise floor. This is the
  dynamics, not a draw.
- **Why.** The relaxation is exponential with a half-life of about 100 micro-steps, and the horizon
  spans 5,000. One action, same noise, measured on the same graph:

  | micro-steps | 1 | 25 | 100 | 200 | 400 | 1,000 |
  |---|---|---|---|---|---|---|
  | share of the start gap surviving | 98 % | 81 % | 52 % | 35 % | 17 % | **1.4 %** |

  Over five actions that 1.4 % goes to zero. `integrate` does use `x0` — at 100 micro-steps the
  difference is plainly non-zero — so this is relaxation, not a dropped argument.
- **What it means.** On GRN-500, `x_T = f(graph, the *set* of knocked-out genes, noise)`. Two
  consequences, and the second is the one that touches the paper's claims:
  1. The world model's start encoding has nothing to encode. `z = [z_s, z_int]` is trained on
     start–end pairs whose end is independent of the start, so on this task `z_s` can only carry
     the graph, which every episode shares.
  2. **The horizon is decorative.** A planner searching 501^5 sequences is searching for the
     information content of a set of at most five genes, and two methods cannot be separated by
     how well they order interventions, because ordering moves the outcome by 0.3 % of the noise.
     `tab:grn`'s and `tab:twoagent`'s GRN columns still measure something — which *set* a method
     finds, which is a real difficulty — but not sequential credit assignment.
- **The experiment to look at first, because it is the one that reads this latent directly — and a
  correction to how BUILD first put it.** E1 probes a frozen encoder for `z_i` against `z_s` on five
  GRN-500 graphs, and P3 rests on it. BUILD first wrote that a near-zero probe score on `z_s` would
  be a property of the dynamics rather than evidence about the partition. That overstates it: P3's
  probe target is **graph properties**, not the start state, and `o_0` does differ between graphs, so
  `z_s` can still carry graph identity and P3 is not made vacuous. What does hold is narrower and
  still worth saying: because the end point does not depend on the start, **nothing in the JEPA loss
  pushes `z_s` to carry anything** — the predictor can reach `z_T` from the plan alone — so whatever
  `z_s` ends up holding on GRN-500 is shaped by the encoder's own regularisation and not by the
  prediction task. That belongs in the interpretation of E1's gap, and the Maze2D and PushT encoders
  are where the same probe is driven by the prediction task as intended.
- **One consequence BUILD is reporting and deliberately not acting on: τ's calibration may be
  buying the same plan 200 times.** If the end point depends only on the knockout set, the oracle's
  choice cannot depend on the episode except through the noise it scores candidates under. Measured
  on a 60-gene graph at the task's own 1,000 micro-steps and horizon 5 — the same set-dominated
  regime, with a 61-candidate search instead of 501 — six episodes produced **three distinct ordered
  plans and exactly one distinct knockout set**, `{4, 19, 21, 31, 40}`, chosen by every episode. The
  orderings differ; ordering moves the outcome by 0.3 % of the noise. The per-episode distances do
  vary (4.15 to 4.91, spread 0.27), and **that spread is precisely what τ is a maximum over** — it
  is the simulator's noise, not a difference between episodes.

  So in principle a seed needs **one** search (0.488 CPU-h) and 200 cheap evaluations (3.43 CPU-s
  each, 0.19 CPU-h), about **0.7 CPU-h instead of 97.5** — the whole calibration for ~7 CPU-h rather
  than 975, a 140× saving. BUILD is **not** doing that: it changes how a pre-registered metric is
  calibrated, which is E-5 and Vincent's; instruction 015 §1 released the 975 CPU-h explicitly
  (option (a), D-44); CPU is not the scarce resource here (FairShare 0.29, and CPU jobs start within
  minutes while ESC-011's GPU jobs do not start at all); and the 60-gene result may not carry to 501
  candidates, where more near-equal candidates give noise more chances to flip the arg-min. The
  calibration is submitted as pre-registered. The canary's two full-scale episodes are the first
  real check, and the 1,000 chunk records will contain all 2,000 plans, so the question can be
  answered from the calibration's own output rather than by spending anything to ask it.
- **What it does not touch.** τ, `R̄*` and the greedy oracle are unaffected (the oracle searches
  actions step by step and its plan is still the best set it can reach greedily). SR, optimality
  gap, CIPE and DE-gene F1 stay computable and comparable. Main-2's conditions are single and
  double knockouts, i.e. sets by construction, so `tab:cipe` was never about order. Maze2D and
  PushT are untouched: this is a property of SERGIO's dynamics at this step count, not of the
  method.
- **Recommended answer (one, as PROTOCOL §7 asks).** Keep the pre-registered 1,000 micro-steps and
  horizon 5, and fix the *claims* instead: report the measurement as a property of the task, and do
  not claim sequential credit assignment on GRN-500 — Maze2D-2 and PushT-2 carry that claim. The
  1,000 steps are what make `x_T` a settled expression profile, which is what the Perturb-seq
  comparison and SERGIO's own steady-state calibration assume; a transient readout would be a
  different task, not a repaired one.
- **The alternative, costed, because the obvious objection is that it must be expensive and it is
  not.** Regenerating at ~100 micro-steps (one half-life, where `o_0` and the order both matter)
  costs about **18 CPU-h** for the training stream and **2.4 CPU-h** for Main-2 — a tenth of what
  the current data cost, because the data cost scales with the step count. The expense is
  everything downstream: every world model, every planner, every pilot and the two cost probes
  would be measuring a different simulator and would be re-run from zero. That, and not the data,
  is the reason this is Vincent's call and not BUILD's.
- Blocks: nothing. BUILD continues with the calibration, the sweeps and Main-2 on the dynamics as
  pre-registered, and will add a PAPER_TODO line for whichever answer arrives.

## ESC-009 — ESC-008's answer selects planners on success rate, and success rate needs a τ nobody has computed  [CLOSED]
- Raised by: BUILD, 2026-12-13, report `reports/build/2026-12-13_024_esc008.md`
- **Answer to parts 1 and 2 (τ and `R̄*`): ORCHESTRATOR, 2026-12-13 (instruction 015 §1) — option
  (a), with option 1 as a dated fallback.** Recorded as **D-44**. Build the greedy oracle now and
  do not block the sweeps on it. Implemented on branch `build/greedy-oracle`:
  `latentflow/eval/greedy_oracle.py` (the expert), `latentflow/eval/calibration.py` (τ, `R̄*` and
  the loader `run.py` reads), `scripts/greedy_oracle.py` (per-seed runs, `--pool`, and the
  `--cost-probe` mode section 2 asks for). τ is `nextafter(max distance, +inf)` over 200 validation
  episodes × 10 seeds; `R̄*` is the oracle's mean log reward. `scripts/select_config.py` still
  refuses planner selection while τ is absent and no fallback has been added.
  **Fallback, not yet in force:** if τ is not on main by G2 (Sun 3 Jan), select planners on mean
  final distance (option 1), with a DEVIATIONS entry and a PAPER_TODO line, and ORCHESTRATOR
  confirming in writing first.
  **Cost, re-measured independently rather than taken from the escalation:** 1.019 CPU-s per
  candidate at 500 genes and 32 cells, so 0.71 CPU-h per episode and **1,421 CPU-h** for 200 × 10 —
  within 1 % of ESC-003's 1.03 CPU-s and of instruction 015's ~1,440. The budget line holds. One
  consequence the escalation did not state: at 0.71 CPU-h per episode a single seed's 200 episodes
  are ~142 CPU-h **in series**, which no queue slot fits, so the oracle plans episodes in parallel
  (`--workers`); episodes are independent and seeded per index, and a test pins parallel output
  bit-identical to serial.
- **The three measurements instruction 015 §2 asked for, now made** (job 10475801, COMPLETED 30:40,
  `git_dirty: false` at `1730504`, record
  `results/_smoke/grn500-oracle-cost/GRN-500/greedy_oracle/seed_0.json`). GRN-500, 500 genes, 32 cells,
  5 × 1,000 micro-steps, on a Fir compute node:

  | plan source | CPU-s per plan | × uniform | 17,500 expert plans × 11 seeds |
  |---|---|---|---|
  | uniform (what is generated today) | 3.43 | 1× | **184 CPU-h** |
  | best-of-k shooting expert, k = 10 | 34.45 | **10.04×** | **1,842 CPU-h** |
  | D-29's greedy oracle | 1,755.30 | **511×** | **93,860 CPU-h** |

  Two things follow, and the second is the one part 3 turns on.
  1. **τ's calibration is affordable and the 200-episode size stands.** At 0.488 CPU-h per episode,
     200 × 10 projects to **975 CPU-h**, under instruction 015 §1's 2,000-CPU-h threshold, so the
     50-episode fallback is not triggered and needs no DEVIATIONS entry. Fir is 1.45× faster per
     candidate than the local measurement this was first projected from.
  2. **The greedy oracle cannot be the data generator.** 93,860 CPU-h is **47× the entire
     2,000-CPU-h go-ahead of ruling 002 §3**, and about 23× everything spent on GRN-500 data so
     far. It is not a question of scheduling: there is no budget at which 17,500 greedy plans per
     seed happen. τ needs 2,000 greedy episodes and the data would need 192,500, which is the whole
     difference — the oracle is affordable as a *calibration* and not as a *generator*.
  So if the expert half is to exist at all, the cheaper expert is the only candidate, and
  instruction 015 §2's "k chosen so it costs no more than about 10× a uniform plan" lands exactly
  on **k = 10, measured at 10.04×**. BUILD still proposes no answer to part 3 — whether a best-of-10
  shooting expert is an "expert" in `app:tasks`'s sense is a question about the paper's claims, not
  about compute, and `latentflow/envs/maze2d.py` and `pusht.py` already say in so many words that
  their goal-directed generators are "a data-coverage device, not an optimality oracle". What is
  now settled is only that one of the two options costs 47× the allocation and the other costs 1,842
  CPU-h.
- **Answer to part 3 (the expert half of the training data): ORCHESTRATOR, 2026-12-14
  (instruction 015 §5) — "cheap expert if under 300 CPU-h".** Recorded as **D-46**. The measurement
  decides it, and it decides against: **no admissible k fits the cap.**

  An expert plan is **k + 1** rollouts of the true simulator, not k: the k candidates it scores, and
  then the chosen plan rolled out again under a fresh noise draw, because storing the best of k
  draws as if it were one draw would bias every end point the world model trains on towards luck.
  BUILD's first projection missed that rollout and was a tenth low. **The canary (job 10485767,
  record `results/_smoke/pilot-grn-cost/GRN-500/expert_graph0/shard_0.json`, `git_dirty: false`)
  ran the real generator at k = 10 and measured 37.9554 CPU-s a plan — 3.4505 per rollout across
  eleven of them**, within 0.6 % of the cost probe's 3.432 for a uniform plan. So 17,500 expert
  plans × 11 seeds (192,500 plans) cost **(k + 1) × 184.5 CPU-h**:

  | k | projected CPU-h | against the 300-CPU-h cap |
  |---|---|---|
  | 1 | **369** | 1.23× — and **k = 1 is a uniform plan rolled twice; there is no search in it** |
  | 2 | **554** | 1.85× the cap — the cheapest expert that is one |
  | 3 | 738 | 2.5× |
  | 10 (instruction 015 §2's own choice) | **2,030**, measured end to end | 6.8× |

  The cap admits k + 1 ≤ 1.63, i.e. **no k at all**, not even the degenerate k = 1. So **§5's own
  "> 300 CPU-h" branch applies**: nothing is generated, the all-uniform data stands, and the gap is reported
  rather than closed. **DEV-010** records the deviation ("GRN-500 trained on uniform plans only;
  pre-registered 50/50") and **PAPER_TODO row 38** carries it into the paper. The existing uniform
  shards are not deleted, as §5 directs either way, and the final 10-seed world-model training is
  no longer blocked on this.

  `--source expert` is built and tested anyway (commit `3384784`), because the cap is a number and
  not a prohibition: if Vincent later wants the expert half at k = 2 for 554 CPU-h, the generator
  is there and the only thing missing is the go-ahead. It reads `expert_fraction` from
  `configs/tasks/grn500.yaml` — which had carried `0.5` since M1.1 with **no code reading it**,
  which is the gap this part of the escalation really named.

- **Superseded by the answer above — what the open state said, kept because it is the record of what
  was and was not known:** part 3 (the expert half of the training data) was Vincent's. Instruction 015
  §2: it changes what every world model in the paper trains on, so no shard is to be regenerated or
  deleted until the ruling arrives, and the final 10-seed world-model training does not start. The
  `--phase1-only` world-model sweep may continue as a tuning run. BUILD is measuring the three
  numbers §2 asks for on the canary — the greedy oracle's CPU-h per plan as a data generator, the
  cheaper best-of-k shooting expert's, and each one's cost for 17,500 expert plans × 11 seeds — and
  still proposes no answer to part 3 itself.
- Trigger: E-7 (a pre-registered element is blocked on unbudgeted compute) with an E-5 edge: if τ
  is not calibrated, planner selection either does not happen or happens on a metric `app:metrics`
  does not pre-register for it.
- **The collision, in three lines.** Instruction 014 selects planner configurations on the task's
  primary metric, SR. SR is `1[distance < τ]`. τ is defined by `app:metrics` as the threshold at
  which the expert succeeds on 100 % of validation episodes, which D-29 settled as a **greedy
  oracle over the true simulator, calibrated on 200 validation episodes per seed**. That
  calibration has never been run, so no record in this repository carries `success_rate` at all —
  `grn_metrics` leaves the key out rather than filling in a stand-in (D-33's rule), and
  `scripts/select_config.py` now refuses a planner sweep by name.
- So ESC-003 is closed on the **method** and open in practice on the **number**. Nothing was done
  wrong: SR was never needed before, because until instruction 014 nothing selected on it and no
  final table had been produced. Instruction 014 is what turned τ from a reporting input into a
  **blocker on the final runs**.
- **The wider fact, which BUILD checked while writing this and which is the real reason to act now:
  the greedy oracle D-29 approved does not exist in the repository at all.** There is no script for
  it (`ls scripts/` has no oracle or expert entry), no `tau` key in any config, and no `"tau"` in
  any result file. `scripts/run.py --oracle-shoot` is a *different* thing — k uniformly drawn plans
  scored by log reward, a diagnostic, not a greedy search over all 501 actions per step. So D-29,
  approved 2026-12-12, is approved and unbuilt, and three pre-registered elements rest on it, not
  one:
  1. **τ**, and therefore every SR cell in the paper, and now this selection.
  2. **`R̄*`**, and therefore the optimality-gap column of `tab:grn`.
  3. **The expert half of the training data.** `app:tasks` says plans are "half uniformly at random
     and half from the expert". Every shard generated so far is the uniform half: `--source` in
     `scripts/gen_grn_data.py` takes `uniform`, `held_out_pairs` and `singles` and has no `expert`
     choice at all, so GRN-500's training data is **100 % uniform** against a pre-registered 50/50.
     `configs/tasks/grn500.yaml` declares `expert_fraction: 0.5` and **no code reads it** — a grep
     over the repository finds that key in the config file and nowhere else. This is DEV-001's own
     scope and it is a larger deviation than this escalation's selection question, because it
     changes what every world model in the paper was trained on, including the 24 shards per seed
     already generated and the tuning dataset counted in this same report.
  BUILD is raising all three here rather than only the one that blocks it today, because they share
  a single cause and a single fix, and because item 3 has to be decided before the final 10-seed
  runs train on data that is half missing by the appendix's own definition.
- What is needed, exactly: either (a) build the greedy oracle and schedule the τ calibration, or
  (b) rule what planners are selected on until it lands — **and separately, a ruling on item 3
  above**, which this escalation does not propose an answer to beyond flagging it.
- Cost of (a), from ESC-003's own measured table, unchanged: greedy (w=1), 200 validation episodes
  × 10 seeds = 2,000 episodes ≈ **1,440 CPU-h**. It is CPU, not GPU, so it does not compete with
  the pilots for the h100 queue — and our cpu FairShare is 0.332 against 0.109 on gpu, so it is the
  resource we can actually get. It is also needed anyway: τ gates every SR cell in the paper and
  `R̄*` in the optimality gap, not only this selection.
- Options for (b), if (a) cannot be scheduled in time:
  1. **Select on mean final distance alone** — the tie-break instruction 014 already names, which
     exists in every record today and needs no new compute. It is monotone in the same quantity SR
     thresholds, so it ranks configurations sensibly; but it is not the pre-registered primary
     metric, and the paper would have to say that planners were selected on distance and reported
     on SR. BUILD can implement it in one line (`PLANNER_SELECTION` with the tie-break promoted).
  2. **Calibrate τ on fewer episodes** — e.g. 50 per seed rather than 200, ≈360 CPU-h. It is the
     same oracle and the same definition, just a looser estimate of the threshold; τ enters every
     SR cell, so a noisier τ moves every SR number in the paper, not only the selection.
  3. **Wait.** The planner grids are small (4, 4, 4, 4, 1), so the sweeps themselves are cheap and
     fast; what waits is the *selection*, and behind it the 10-seed final runs for every LF row.
- BUILD recommends **(a) and 1 together**: submit the τ calibration now, because it is CPU-side and
  is needed for the paper regardless, and in the meantime do **not** select anything. If the
  calibration slips past the point where the final runs must start, fall back to option 1 and say
  so in the paper. BUILD has not implemented any fallback and will not without a ruling: quietly
  selecting on the tie-break is exactly the substitution this file exists to prevent.
- Work continuing meanwhile: yes. The world-model sweep does not depend on τ — it is selected on
  D-18's `val_end_point_relative` — and it is running (job 10380929). The LF planner sweeps can
  also be *run* before τ exists; only their selection is blocked. Instruction 014 §3 holds them
  until the ESC-008 PR passes VERIFY in any case.

## ESC-008 — instruction 013 froze the world model, and nothing left can select a planner configuration  [CLOSED]
- Raised by: BUILD, 2026-12-13, report `reports/build/2026-12-13_022_instruction-013.md`
- Trigger: E-2 (a pre-registered element — `app:common`'s "selected on the validation split" — has
  no reading that does what instruction 013 asks of it).
- **What instruction 013 ruled, and what it collides with.** The ruling has two halves. The first,
  "tune the `world_model` block once, on the world model's own validation objective", is exactly
  D-18 and is implemented on this branch. The second, "each LF method's 20 tuning configurations
  then vary only its planner block, with the world model frozen", has no selection rule behind it:
  `SELECTION_METRIC` is `val_end_point_relative`, a **phase-1** metric, and a planner cannot move
  it. The sweep would run, cost GPU-hours, and return configuration 0 every time.
- **Measured, not reasoned.** Four LF-GFN configurations differing only in `planner.logz_lr` and
  `planner.explore_eps`, on a 60-gene smoke task, sharing one world-model cache key
  (`5604aaf8a2d8`, one miss then three hits):

  | config | `val_end_point_relative` | `tb_loss_final` |
  |---|---|---|
  | logz_lr 1e-2, eps 0.05 | 0.29459766032660406 | 25.40716779232025 |
  | logz_lr 1e-2, eps 0.1  | 0.29459766032660406 | 25.28513423204422 |
  | logz_lr 1e-3, eps 0.05 | 0.29459766032660406 | 15.901884788274765 |
  | logz_lr 1e-3, eps 0.1  | 0.29459766032660406 | 16.051926648616792 |

  The selection metric is identical **to the last bit** across all four while the planner
  demonstrably differs. This is not a near-tie that a tolerance would resolve: with the world model
  frozen and the cache shared, phase 1 is the same computation, so the metric is the same number by
  construction.
- **What BUILD has done about it meanwhile.** Nothing that hides it: `selection_is_degenerate`
  refuses a sweep in which every configuration carries the identical metric, and
  `scripts/select_config.py` exits non-zero and names this entry. A planner sweep selected on a
  phase-1 metric now fails loudly instead of returning configuration 0 under a protocol's name.
  The world-model sweep is unaffected — its 20 configurations do move the metric — so the half of
  the ruling that is well defined is implemented and runnable today.
- **What is needed: the metric that selects a planner configuration.** `app:common` does not name
  one, and the repository has no validation-split quantity a planner can move — every task metric
  is computed on the evaluation episodes drawn from `eval_seed`, and selecting on those would be
  selecting on test data. Three options, with BUILD's reading of each:
  1. **A validation episode set** (BUILD's recommendation). Draw episodes from a validation seed
     disjoint from `eval_seed` and from the ten run seeds, and select planner configurations on the
     task metric over them. It is the only option that is genuinely "the validation split", it
     keeps test data untouched, and it costs one extra episode set per (method, seed). It adds a
     quantity the appendix does not name, so it needs this ruling and a DEVIATIONS entry.
  2. **Select on the model log-reward** achieved on validation start latents. Cheap and already
     computed, but it is a planner's own reward, which the first half of this very ruling forbids
     for the world model, and it would favour whichever planner best exploits the learned model
     rather than the one that solves the task.
  3. **Do not tune the planner at all.** Fix each planner block at its `tab:hparams` prelim. value
     and say so. Honest and cheap, but `app:common` pre-registers a 20-configuration sweep per
     (method, task), so dropping it is E-5 territory and would need to be stated in the paper.
- Until it is ruled: the world-model sweep can be submitted and the LF methods' planner sweeps
  cannot be selected. The grids are small enough that this is not the critical path — after the
  freeze LF-GFN, LF-GFN-product and LF-Joint have 4 planner configurations each, LF-CEM 4 and
  LF-Shoot 1 — but it does block the final runs, which need a selected configuration.
- Answer (Vincent/ORCHESTRATOR, date): **ORCHESTRATOR, 2026-12-13 (instruction 014): option 1, a
  validation episode set.** Planner configurations are selected on start states and a target drawn
  from `protocol.validation_seed` (54321), scored by the **true simulator**, on the task's primary
  pre-registered metric — success rate — with mean final distance as the tie-break; the world model
  stays frozen at its own D-18 selection, and a `--phase1-only` world-model sweep keeps D-18's
  metric. The same rule applies to a baseline's planner hyper-parameters, so every method is
  treated alike. `selection_is_degenerate` is kept as a guard. Recorded as **D-43** and **DEV-009**;
  `docs/PAPER_TODO.md` #36. Implemented on `build/esc008-validation`.
- **One thing BUILD is flagging rather than closing quietly.** The ruling is implemented and
  cannot yet be executed. Success rate needs τ; τ is D-29's greedy oracle calibrated on 200
  validation episodes per seed; **that calibration has never been run** (≈1,440 CPU-h, not in any
  submitted job) — ESC-003 is closed on the *method*, not on the number. So `grn_metrics` leaves
  `success_rate` out, `val_episode_success_rate` is absent from every record, and
  `scripts/select_config.py` **refuses** a planner sweep by name. It deliberately does not fall
  through to the tie-break: mean final distance is not the pre-registered primary metric, and a
  cell selected on it would not be comparable with one selected on SR. **No LF planner sweep can be
  selected until τ is calibrated or ORCHESTRATOR rules otherwise** — see `ESC-009`.

## ESC-FIR-SSH — the Fir master connection is down, so nothing can be submitted or synced  [OPEN]
- Raised by: BUILD, 2026-12-13, report `reports/build/2026-12-13_021_M2.2-fix.md`
- **Reopened by BUILD, 2026-12-16 ~21:10, third cycle**, report
  `reports/build/2026-12-16_034_instruction-018-1.md`. `slurm/fir_check.sh` reported `master
  connection alive` at 19:4x and `no master connection` at the next check; a plain
  `ssh -o BatchMode=yes fir` now answers `connect to host fir.alliancecan.ca port 22: Connection
  refused`. **Please run `ssh -fN fir` on the Mac.** BUILD has not retried `ssh fir` and will not.
  - **Two arrays are RUNNING on Fir right now and are unreadable, not lost.** 11165903 (ESC-014 §1
    item 1: 32 draws, seeds 0/1/2, 50 validation episodes each) was at 33/32/32 episodes at the last
    reading, about 35 minutes from done; 11170365 (§1 item 2: 256 draws, seed 0, episodes 0–19 in
    four chunks) was at 2 of 5 episodes per chunk, about an hour out. Both write to the Fir
    checkout's `results/_smoke/`; the records will be there when the connection returns.
  - What it blocks: **instruction 020 item 2 only**, and only its last step. The reference table and
    the ranking-fidelity table both need those records fetched, and the five LUMI world-model runs
    that score the plans need the pooled 256-draw record as their input, so they cannot start
    either. The seed-0 graph is already prepared on LUMI at `d275c9e` and waiting.
  - What it does not block, and is what BUILD is doing instead: instruction 021 (done, pushed), and
    instruction 020 items 8, 9 and 12, which instruction 021 §4 says run now. Everything in item 2
    except the two tables is committed and tested.
  - Fir's CPU partition is where the ESC-014 references run because D-51 makes LUMI consume prepared
    graphs and never simulate GRN-500 itself (~5 ULP apart from Fir, and the protocol's comparison
    is paired), so these cannot simply be moved to LUMI.
- **Closed again by BUILD, 2026-12-14** (second cycle), under the standing direction in
  ORCHESTRATOR instruction 014 §1 that this entry may be closed once the connection is back --
  which is the only reason BUILD is setting a status here. Vincent reopened the master
  (`ssh fir 'squeue -u $USER'` returned, and `slurm/fir_check.sh` reports `master connection
  alive`), and everything the reopened entry listed as blocked has now been read or run:

  | blocked on the connection | outcome, 2026-12-14 |
  |---|---|
  | the 998-task τ array **10492983** | **993 COMPLETED, 5 TIMEOUT**. 995 of the 1,000 chunk records are on disk; the missing five are exactly tasks 470–474 (seed 4, chunks 70–74), resubmitted as **10586097** with a 3-hour limit and all five RUNNING |
  | the two baseline GPU probes **10491802** (`hwm`), **10491803** (`pldm`) | both COMPLETED, 3:36 and 3:33 |
  | the oracle probe **10468873** | still PENDING after 1.9 h; **cancelled** under instruction 017, which takes Fir's GPU work away |
  | the first chained GPU run in both shapes | **superseded**: instruction 017 moves GPU work to LUMI, and the shapes existed to work around Fir's queue |
  | the CPU array that prepares the ten graphs | still to do, and still a Fir CPU job |

  Nothing was lost. The entry stays in this file, closed, because `PROTOCOL.md` §7 provides for it
  being reopened the next time the 12-hour master expires rather than raised afresh -- which is now
  twice.
- **Reopened by BUILD, 2026-12-14, report `reports/build/2026-12-14_027_instruction-016.md`.** The
  12-hour master expired again: `slurm/fir_check.sh` reported `master connection alive` through the
  τ array's submission this morning and `no master connection` at the next check. **Please run
  `ssh -fN fir` on the Mac.** BUILD has not retried `ssh fir` and will not.
  - What is unreadable, not lost: the 998-task τ array **10492983** (submitted 2026-12-14, 80 tasks
    running at the last reading), the two baseline GPU probes **10491802** (`hwm`) and **10491803**
    (`pldm`), and the oracle probe 10468873. Submitted jobs keep running; their records are on
    `$SCRATCH_DIR` and will be there when the connection returns.
  - What it blocks right now: collecting the τ chunks and running `scripts/greedy_oracle.py --pool`;
    submitting the first chained GPU run, which is what instruction 016 §3 asks to be *tested* in
    both the 10-minute and the 20-minute shape; and the CPU array that prepares the ten graphs.
  - What it does not block, and is what BUILD did instead: all of instruction 016 §3's code and its
    tests, which are local — the chain is built and proven on CPU, and only its measurement on Fir
    waits.
- Trigger: E-1 (access). The standing entry `PROTOCOL.md` §7 provides for.
- **What is needed: please run `ssh -fN fir` on the Mac.** One Duo push, one multiplexed master
  connection, and everything below unblocks. BUILD has **not** retried `ssh fir` and will not:
  every attempt sends a push, and repeated pushes can lock the account.
- What happened: `slurm/fir_check.sh` reported the master connection alive at every check through
  03:50 and down at 04:15, which is the 12-hour expiry doing what it does. The background watcher
  on the M1.5 pilot stopped itself at that point rather than probing further, which is the
  behaviour it was written for. Job **10189796** was `PENDING (Priority)` at its last reading,
  03:50; submitted jobs keep running, so whatever it has done since is not lost, only unreadable.
- What is blocked: the M1.5 pilot report and therefore Gate G1's GPU-h estimate; instruction 010
  §4's `scripts/count_admissible.py --from-disk` re-run, which needs the GRN-500 shards and they
  are on the cluster; VERIFY report 019 note 2's question of whether CUDA phase 1 is bit-exact,
  which now has a consequence (it sets whether the world-model cache's 1e-5 integrity tolerance
  could be zero on Fir); and M2.2's tuning arrays.
- What is not blocked, and is what BUILD did instead: everything in this report -- VERIFY 019's
  blocking issue and its re-check, instruction 012's per-agent SR with its measurements, and the
  four addendum items -- plus the whole local test suite.
- Answer (Vincent/ORCHESTRATOR, date): **Vincent, 2026-12-13 — the master connection was reopened**
  ("the fir master connection is up"), and ORCHESTRATOR instruction 014 §1 says this entry can be
  closed. `slurm/fir_check.sh` has reported `master connection alive` at every check since. The
  standing entry stays in this file, closed, because `PROTOCOL.md` §7 provides for it being reopened
  the next time the 12-hour master expires rather than raised afresh.

## ESC-007 — ESC-005's answer fixes Maze2D-N at N=1 only; SR is a **joint** metric, so E6 and `tab:twoagent`'s Maze2D-2 column still read 0.000 for N >= 2  [CLOSED]
- Raised by: BUILD, 2026-12-13, report `reports/build/2026-12-13_019_esc-answers.md`
- Trigger: E-5 (a pre-registered experiment -- **E6**, SR against N -- and a pre-registered table
  column cannot be produced as a quantity that distinguishes methods). This is **not** a reopening
  of ESC-005: its answer did exactly what it promised on the quantity it was about (idle drift
  2.89 -> 1.07 cell widths, as predicted). What it could not do is something the noise constant
  does not control, and that was BUILD's omission in framing ESC-005, not Vincent's in answering
  it.
- What is blocked: **E6** (SR against N, P5) and the Maze2D-2 column of `tab:twoagent`, plus
  **E4**'s steps-to-90%-of-final-SR on Maze2D-2 since it is defined off that SR. **Not** blocked:
  the 36,000 episodes, which are generated and measured below and need no regeneration under any
  option here except (c); `lem:openloop`; P5's `C(N)` planning-cost claim, which is a cost and not
  a reward; and every GRN-500 and PushT-2 item.
- The measurement. After D-40, 200 episodes per cell, one open-loop goal-directed plan each
  (`scripts/diagnose_maze_noise.py --mode all`,
  `results/_smoke/maze-noise-diagnostic/maze2d/open_loop_all_h50_d0.8_sd/seed_0.json`):

  | sigma per step | N=1 | N=2 | N=4 | N=8 |
  |---|---|---|---|---|
  | 0 (no noise at all) | 0.510 | 0.280 | 0.045 | **0.000** |
  | 0.01 | 0.465 | 0.240 | 0.045 | 0.005 |
  | **0.05 (the answered constant)** | **0.225** | **0.025** | **0.000** | **0.000** |

  and the best-of-128 search that bounds what any open-loop planner can reach, re-measured on 60
  episodes because at 12 it was too noisy to read -- it ranked the *largest* noise above the
  answered one (`--mode search --search-episodes 60`, `open_loop_search_h50_d0.8_sd`):

  | sigma per step | N=1 | N=2 |
  |---|---|---|
  | 0 | 0.950 | 0.450 |
  | 0.01 | 0.700 | 0.267 |
  | **0.05 (the answered constant)** | **0.217** | **0.000** |

- Why the noise constant cannot fix it, which is the part ESC-005 missed. `app:metrics` SR on
  Maze2D-N is a **joint** event: every agent must end within one cell of its own goal. So if the
  per-agent probability is `p`, the column is about `p^N`, and `p = 0.225` gives 0.05 at N=2 and
  5e-5 at N=4 however the noise is read. Three consequences the table above shows directly:
  1. At the answered noise a best-of-128 search reaches **0.000** at N=2. The 0.025 of a single
     plan is not a floor a search can lift, because selection on 4 noise draws cannot find a plan
     robust to a drift of 1.07 cells -- the single-plan 0.225 and the search 0.217 at N=1 are the
     same number, so 0.22 is the **noise ceiling**, not a search budget.
  2. At **N=8 with no noise at all** SR is already 0.000 and the collision rate is **0.755**. So
     for large N the binding constraint is the collision rule (`||s^i - s^j|| < 0.08` ends the
     episode) and the conjunction, neither of which ESC-005 was about.
  3. The generated data says the same thing. Across the 6,000 episodes per N actually written
     (half goal-directed at epsilon = 0.1, half uniform), the fraction that succeed is 0.0795
     (N=1), 0.0058 (N=2), **0.0003** (N=3), and **0.0000** at N=4, 6 and 8. For N >= 4 the
     training set contains no goal-reaching end state at all, which is exactly the coverage
     problem D-26's goal-directed half exists to prevent.
- What is needed, exactly: whether E6 and the Maze2D-2 column are reported as measured (mostly
  0.000), or whether something other than the noise constant changes.
- Recommended answer: **report per-agent SR alongside the joint SR on Maze2D-N, and keep the
  joint SR exactly as pre-registered.** `SR_agent = mean over agents and episodes of
  1[||s^i_T - g^i|| < 1]` is measurable at every N from the episodes already generated, costs
  nothing, and is the quantity that still separates methods when the joint event has collapsed;
  the joint column stays in the table next to it, so nothing pre-registered is dropped or
  redefined. It **is** a new metric, so it is E-5 and Vincent's call, and the paper must say that
  E6's curve is read off the per-agent rate with the joint rate reported beside it.
- Alternatives, with their costs:
  1. *Report it as measured and say so.* Costs nothing. E6's SR-against-N is then 0.225 / 0.025 /
     0.000 / 0.000 for the best open-loop plan and no method can differ from another at N >= 4, so
     the experiment distinguishes nothing over most of its range; the paper must say that the
     curve is a floor, and P5's SR claim is unsupported rather than tested. This is a legitimate
     outcome -- an unsupported pre-registered prediction is a result -- and BUILD will report it
     this way if that is the answer.
  2. *Raise the goal tolerance above one cell width.* Changes a pre-registered constant in
     `app:metrics`, and a tolerance wide enough to make N=8 non-zero (roughly `p ~ 0.8`, so about
     2.5 cells on a 6-cell interior) makes N=1 nearly free. Not recommended.
  3. *Relax the collision rule* (a smaller radius, or collisions that do not end the episode).
     This is what binds at N >= 4 with no noise, so it is the option that would actually move those
     cells, but `app:tasks` states the radius and `app:metrics` states the -1 termination, and it
     would change every stored `o_T` -- the only option here that costs a regeneration (measured
     at 0.015 CPU-h, so the cost is bookkeeping, not compute).
  4. *Shorten the horizon or place goals nearer.* Both change the task `app:tasks` states, and the
     horizon is what E6's cost scaling is measured over. Not recommended.
- Work continuing meanwhile: yes, all of it. The 36,000 episodes are generated under the answered
  constants and are correct under every option but (3); the environment, the data loader and the
  metrics are written and tested; `scripts/diagnose_maze_noise.py` reproduces every number here.
  No Maze2D number is published until this is answered.
- Answer (Vincent/ORCHESTRATOR, date): **Vincent, 2026-12-13: per-agent SR added alongside the
  pre-registered joint SR (ORCHESTRATOR instruction 012).** Recorded as **D-41** and **DEV-007**;
  `docs/PAPER_TODO.md` #32. `SR_agent` is the mean over agents and episodes of
  `1[||s^i_T - g^i|| < 1]`, reported **next to** the joint rate in E6 and in `tab:twoagent`'s
  Maze2D-2 column; the joint rate stays exactly as pre-registered and is never dropped. E6's
  curve against N is read off the per-agent rate, E4's steps-to-90%-of-final-SR on Maze2D-2
  reports both, and P5's SR claim is assessed on both with the paper saying which one supports or
  fails it.
- Implemented and measured after the answer (BUILD report 021,
  `latentflow.envs.maze2d.per_agent_success`, `latentflow.eval.success_maze_per_agent`,
  `scripts/diagnose_maze_noise.py --mode all --episodes 200 --search-episodes 60 --tag
  d0.8_sd_d41`,
  `results/_smoke/maze-noise-diagnostic/maze2d/open_loop_all_h50_d0.8_sd_d41/seed_0.json`). One
  open-loop goal-directed plan, 200 episodes, at the answered constants (sd 0.05, damping 0.8).
  The joint column reproduces the record this entry already cited, digit for digit:

  | N | 1 | 2 | 4 | 8 |
  |---|---|---|---|---|
  | joint SR (pre-registered) | 0.225 | 0.025 | **0.000** | **0.000** |
  | **SR_agent** | **0.225** | **0.147** | **0.158** | **0.149** |
  | SR_agent, collisions gating it | 0.225 | 0.142 | 0.140 | 0.066 |
  | collision rate | 0.000 | 0.060 | 0.200 | 0.635 |

  And under the best-of-128 search, 60 episodes: joint 0.217 / **0.000** at N = 1 / 2 against
  SR_agent 0.217 / **0.183**. The 36,000 generated episodes carry it too
  (`results/_smoke/maze-data/maze2d-*`): joint 0.080 / 0.006 / 0.000 / 0.000 / 0.000 / 0.000
  against SR_agent 0.080 / 0.070 / 0.067 / 0.064 / 0.064 / 0.061 at N = 1, 2, 3, 4, 6, 8.
- **Three things the answer makes measurable, and one it does not fix.** (a) `SR_agent` is not
  floored: it is 0.15 at N = 8 where the joint rate is 0.000, so E6 has a quantity that methods
  can differ on at every N. (b) It is also nearly **flat** in N at the answered noise -- 0.225,
  0.147, 0.158, 0.149 -- so a prediction that per-agent performance *degrades* with N is not
  obviously supported either; that is a result to report, not a thing to re-tune, and the paper
  must not read a flat curve as agreement with a degradation claim. (c) Instruction 012 defines
  `SR_agent` by the distance alone, with **no collision term**. A collision here is an
  episode-level event, so in a collided episode an agent parked on its goal still scores 1. The
  gap is small up to N = 4 (<= 0.018) and large at N = 8 (0.149 against 0.066, because 0.635 of
  those episodes collide). Both numbers are in the record; which one the paper prints is a
  sentence the paper has to write, and BUILD has implemented the definition as instructed rather
  than the gated variant. (d) What the answer does not change: at N = 8 with **no noise at all**
  the joint rate is still 0.000 with a 0.755 collision rate, so the joint column is bound by the
  collision rule and not by the noise constant. Alternative 3 above is the only one that would
  move it, and nobody has asked for it.

## ESC-006 — GRN-500's model reward spans ~380 nats, so trajectory balance cannot converge at any pre-registered beta  [CLOSED]
- Raised by: BUILD, 2026-12-12, report `reports/build/2026-12-12_013_M1.5.md`
- Trigger: E-5 (the remedy changes the **temperature** at which the pre-registered beta acts, and
  without it `prop:tb`'s premise and **E5** (P4) cannot be tested at all)
- What is blocked: the full-budget Fir LF-GFN runs, which VERIFY report 009 holds until TB
  converges, and therefore Gate G1's GPU-h estimate. **Not** blocked: the world model, the data,
  LF-CEM, LF-Shoot, rule B (its selection is an argmax, so the reward's scale cannot change it),
  and every M1.1/M1.2/M1.4 item.
- Two separate problems, and only the first is a bug:
  1. **The offset** (VERIFY report 009's blocking issue). `log Z` started at 0 while GRN-500's
     `log R_hat` is about -1,000, and Adam moves `log Z` by about `logz_lr` per step. **Fixed**
     (D-31): `log Z` is now initialised from a uniform-batch estimate and re-centred at every
     beta. Measured, `scripts/diagnose_tb_scale.py --mode offset`
     (`results/_smoke/tb-scale-diagnostic/synthetic-9-plan-tree/trajectory_balance/seed_0.json`):
     final TB loss **9.77e5 without** the baseline against **0.153 with** it, at `log R_hat` =
     -1,000 +- 1 nat. On VERIFY's own check the three cases fall from **2.5e8 / 2.5e8 / 3.5e7** to
     **915 / 510 / 513**.
  2. **The spread**, which no fix on the `log Z` side can touch. TB asks the policy's log-probs to
     represent `log R~ = beta * log R_hat`, so what it can fit is bounded by the *tempered*
     dynamic range. Measured on the same 9-plan tree, final TB loss against that range:

     | tempered range (nats) | 0.8 | 2.2 | 12.9 | 21.8 | 34.9 | 349.5 |
     |---|---|---|---|---|---|---|
     | TB loss, 2,000 steps | 0.034 | 0.153 | **0.512** | 0.008 | 2.39 | **915** |
     | TB loss, 20,000 steps | 0.035 | 0.192 | 1.60 | 4.01 | 13.8 | 1353 |

     Ten times the budget does not help and sometimes hurts, so this is not a step-count
     question. The threshold VERIFY's check uses (1.0) is reached below roughly 15 nats.
- **What the leftover loss is, and what it is not.** VERIFY 009 holds the GPU pilot because its
  timing "would be measured on a sampler that has not converged". Measured, the sampler *has*
  converged in the sense the paper's metrics use, and what has not converged is TB's own
  log-probability bookkeeping on plans the policy has abandoned. At the scale of VERIFY's check
  (tempered range 349 nats), over 5 training seeds
  (`scripts/diagnose_tb_scale.py --mode sampler`, same result file):

  | training seed | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | TB loss, final step | 915.4 | 35.8 | 24.8 | 51.6 | 20.0 |
  | TB loss, mean of the last 200 steps | 603.2 | 661.8 | 690.9 | 724.8 | 723.9 |
  | TB loss, max of the last 200 steps | 4,241 | 3,481 | 2,848 | 3,144 | 4,093 |
  | regret of rule S, nats | 0.0002 | 0.0002 | 0.0002 | 0.0002 | 0.0002 |
  | regret of rule B, nats | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
  | fraction of 1,024 samples that are the optimal plan | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

  Three things follow. (a) The planner returns an **optimal** plan at every seed -- 0.0002 nats is
  the float32 spacing at `log R_hat ~ -1,000`, not a gap -- so the GPU pilot's *timings* are not
  measured on a broken sampler and are the same work whatever the reward's scale. (b) The final
  TB loss is a single 64-trajectory batch from a heavy-tailed distribution (final step 20 to 915
  across seeds while the tail mean is steady at 600-725), so a threshold on it is a noisy test;
  a tail mean would be the stabler statistic. (c) What *is* genuinely lost is the premise of
  `prop:tb` and everything that reads the sampler as **tempered** rather than as an argmax: E5's
  NashConv-versus-`T sum_i log|A_i| / beta` bound (P4), trajectory diversity, effective rank, and
  E3's prior-strength sweep. That is the part this escalation is about, and it is a scope
  question, not a bug.
- The measured dynamic range on GRN-500: across the 1,750 plans of one graph seed, the true
  `log R` has median **-1,164.8** and maximum **-785.0**, i.e. a spread of about **380 nats**
  (Fir job 10162070, the shard cost records). The model reward `log R_hat = -||D z_T - x*||^2` is
  trained to match that scale, and `prop:endpoint` is about how closely. So `beta * log R_hat`
  spans about **380 nats at beta = 1** and **6,100 nats at beta = 16**: the sampler's target is an
  argmax at every beta the appendix lists, TB's residual stays in the hundreds, trajectory
  diversity collapses, and E5's "measured NashConv against the bound `T sum_i log|A_i| / beta`,
  Spearman with beta" has no range of beta to vary over.
- What is needed, exactly: whether the GRN-500 model log-reward may be measured **per gene**.
- Recommended answer: **divide the GRN-500 model log-reward by the number of genes**,
  `log R_hat = -||D z_T - x*||^2 / G`, which is already implemented and off by default behind
  `planner.log_reward_per_gene` in the three LF-GFN configs. Then the spread is 380/500 = 0.76
  nats, `beta` in [1,16] spans a tempered range of 0.76 to 12 nats, and the measured TB loss at
  that range is **0.735**, with a residual of **0.0177** nats -- below VERIFY's threshold of 1.0.
  (This entry predicted 0.5 off a proxy row before the per-gene scale was measured directly;
  corrected to the measured pair here and in the table below, on ORCHESTRATOR instruction 012
  4.) Reasons it is safe:
  * it is a **strictly monotone** transform of the reward, so every plan's rank, rule B's best of
    K, LF-CEM's elite set and LF-Shoot's argmax are **bit-for-bit unchanged**; only the GFlowNet's
    sampling temperature changes, which is what beta is for;
  * `app:metrics` already normalises the same quantity this way: CIPE is
    "`(1/G)||x_hat_T - x_T||_2` for the double knockout";
  * it is the planner-side counterpart of the answer Vincent already gave for ESC-004: that the
    GRN-500 reward's dynamic range must be handled in log units rather than pretended away;
  * equal treatment is preserved, because every method is given the same reward function.
- Alternatives, with their costs:
  1. *Keep the reward as stated.* Costs nothing, and LF-GFN still plans -- measured above, it
     returns an optimal plan at every training seed. But `prop:tb`'s premise is false on GRN-500,
     E5 (P4) and E3 degenerate, trajectory diversity and effective rank are reported for an
     argmax, and the paper must say that the GRN-500 sampler is an argmax rather than the tempered
     sampler it analyses.
  2. *Lower beta.* Changes a pre-registered constant and does not work: even beta = 1 leaves 380
     nats, worse than the 349-nat column measured above.
  3. *More phase-2 steps.* Measured not to help (915 -> 1,353 at ten times the budget).
  4. *Standardise `log R_hat` per start state by its measured spread.* Also a temperature change,
     but data-dependent and not monotone across start states, so it would alter the amortised
     planner's relative treatment of episodes. Not recommended.
- Work continuing meanwhile: yes. D-31's baseline is in and tested, the per-gene option is wired
  and defaults to the literal reward, and `scripts/diagnose_tb_scale.py` reproduces every number
  above. The GPU pilot that Gate G1 needs is held, as VERIFY 009 directs; cost measurements that
  do not depend on the sampler (phase-1 time per step, FLOPs, evaluation time) can still be made.
- Answer (Vincent/ORCHESTRATOR, date): **Vincent, 2026-12-12: per-gene reward accepted
  (ORCHESTRATOR instruction 011).** Recorded as **D-39** and **DEV-004**;
  `docs/PAPER_TODO.md` #26. `planner.log_reward_per_gene: true` is now the default in **every**
  GRN-500 method config, not only the three LF-GFN ones, so that no two methods are scored by
  two different reward functions.
- Measured after the answer (BUILD report 019 2, `scripts/diagnose_tb_scale.py --mode per_gene`,
  `results/_smoke/tb-scale-per-gene/synthetic-9-plan-tree/trajectory_balance/seed_0.json`), with
  GRN-500's measured scale -- `log R_hat` median -1,164.8, spread 380 nats -- in the 9-plan tree
  and `beta` annealed 1 -> `beta_end` as pre-registered:

  | reward | beta_end | tempered spread (nats) | TB loss, final | TB loss, tail mean | residual (nats) | residual / beta |
  |---|---|---|---|---|---|---|
  | literal | 16 | 6,080 | 6.36e5 | 3.31e5 | 93.5 | 6.13 |
  | literal | 1 | 380 | 703 | 661 | 1.81 | 1.81 |
  | **per gene** | **16** | **12.2** | **0.735** | **0.912** | **0.0177** | **0.00116** |
  | per gene | 1 | 0.76 | 0.0299 | 0.0301 | 0.000378 | 0.000378 |

  Two corrections to what this entry predicted, neither of which changes the answer. (a) The
  **0.5** quoted above was read off the `spread = 0.37` row of the table higher up, which is a
  proxy for the per-gene scale, not the per-gene scale itself; measured properly it is **0.735**
  (tail mean 0.912). Still below the threshold of 1.0 that `tests/verify/check_logz_scale.py`
  uses, and six orders of magnitude below the literal reward, but it is not 0.5 and VERIFY should
  check 0.735. (b) The reward's scale is **not** invariant for every method after all: it is
  invariant for every *rank-based* planner, which is all of LF-CEM, LF-Shoot, rule B, HWM,
  SIGReg-WM and LatDiff, and it is **not** invariant for **PLDM**, whose MPPI weights plans by
  `exp(log R_hat / temperature)` -- dividing the reward by G is exactly a 500x rise in its
  temperature, and **the plan it returns does change**: measured on a 24-gene model, it changes
  outright. What hides the effect at GRN-500's own scale is the reward spread there, about 380
  nats, which saturates MPPI's softmax at both of PLDM's grid temperatures under either reading;
  that is a property of the spread, not of the method, so it has to be re-checked on the real
  task. **Answered (instruction 012 3, BUILD report 021):** D-5's PLDM grid is read in the new
  per-gene units with its two published values unchanged, because measured over 500 plans at
  GRN-500's 380-nat spread both of them make MPPI's softmax an argmax under either reading --
  effective sample size 1.00, 1.00, 1.00 and 1.08 out of 500
  (`results/_smoke/tb-scale-mppi/synthetic-9-plan-tree/trajectory_balance/seed_0.json`). So the
  rescaling would change no plan and would invent two numbers PLDM does not state. The finding
  that outlives this entry: on GRN-500 PLDM plans by a 500-sample argmax rather than the softmax
  its paper describes, at every temperature in the grid (`docs/PAPER_TODO.md` #31).

## ESC-005 — Maze2D-N's stated velocity noise makes the task uncontrollable open-loop, so every Maze2D metric is vacuous  [CLOSED]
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
- **The answer must cover PushT-2 as well** (added by BUILD 2026-12-12, after VERIFY report 013
  note 3). `app:tasks` writes PushT-2's observation noise in the same shape, `N(0, 0.01 I)`, and
  `latentflow/envs/pusht.py` reads it the same literal way, `noise_is_variance=True` -- so the
  standard deviation is **0.1**, twice PushT-2's 0.05 success radius and a tenth of the arena.
  Nothing there is inconsistent with Maze2D; it is the identical reading of the identical
  notation, which is exactly why one answer should settle both. PushT-2 is **not** blocked by
  this: its noise is on the *observation*, not on the dynamics, so it does not accumulate over
  the horizon and the calibrated success rates (0.000 for one pusher, 0.700 for two) hold under
  either reading. But if the Maze2D answer is "sd", PushT-2's sd becomes 0.01 and every PushT-2
  `o_T` changes too, so the answer should say whether it applies to one task or to the notation.
- Work continuing meanwhile: yes. `MazeConfig` carries `velocity_noise`, `noise_is_variance` and
  `damping` as parameters, every number above is reproducible from
  `scripts/diagnose_maze_noise.py`, and the committed default stays the **literal** reading
  (variance, no damping) so that nothing is silently changed. Data generation for the 36,000
  episodes is held until this is answered, because the answer changes every stored `o_T`.
- Answer (Vincent/ORCHESTRATOR, date): **Vincent, 2026-12-12: recommendation accepted
  (ORCHESTRATOR instruction 011).** `MazeConfig(noise_is_variance=False, damping=0.8)` is the
  default; the same sd reading of `N(0, sigma I)` applies to **PushT-2's** observation noise, so
  its sd is 0.01 rather than 0.1. Recorded as **D-40** and **DEV-005**; `docs/PAPER_TODO.md`
  #27, #28. Data generation released.
- Measured after the answer (BUILD report 019 3, `scripts/diagnose_maze_noise.py --mode all`,
  `results/_smoke/maze-noise-diagnostic/maze2d/open_loop_all_h50_d0.8_sd/seed_0.json`):
  * **Idle drift 1.07 cell widths**, exactly what this entry predicted, against 2.89 under the
    literal constants. The committed configuration is now measured on its own row rather than
    read out of the sweep by eye.
  * The **data generator needed re-calibrating**, which this entry did not anticipate.
    `goal_directed_plan` built `k` impulses forward then `k` against, whose "advance one cell and
    stop" arithmetic holds only for an **undamped** point mass: at damping 0.8 each braking
    impulse is itself damped, so `(2, 2)` advanced 0.4147 of a cell instead of 0.8 and left the
    agent drifting backwards. Under the answered constants the plan closed the distance on only
    **25 of 40** noiseless episodes, against 40 of 40 before. `impulse_schedule` now derives the
    pair from the dynamics -- `(2, 2)` undamped, `(3, 2)` at damping 0.8 -- which restores 40 of
    40. Had this gone unnoticed, half of the 36,000 episodes (D-26's goal-directed half) would
    have carried systematically short plans.
  * SR of one open-loop goal-directed plan, 200 episodes, at the answered noise (sd 0.05), with
    the literal-reading row from the table above for comparison:

    | | N=1 | N=2 | N=4 | N=8 |
    |---|---|---|---|---|
    | before: sd 0.05, damping 1.0, `(2,2)` bursts | 0.105 | 0.000 | 0.000 | 0.000 |
    | **after: sd 0.05, damping 0.8, derived bursts** | **0.225** | **0.025** | **0.000** | **0.000** |
    | the same, with no noise at all | 0.510 | 0.280 | 0.045 | 0.000 |

    So the answer does what it was asked to do at **N=1** (0.105 -> 0.225) and only barely at
    **N=2** (0.000 -> 0.025), and **N=4 and N=8 stay at 0.000**. Two things follow, and BUILD is
    flagging them rather than treating the matter as settled. (a) `tab:twoagent`'s Maze2D-2
    column and **E4** are measurable but close to the floor, and a floor is a poor place to
    compare methods. (b) **E6**'s SR-against-N curve still reads 0.000 for N >= 4, so E6 is in
    the same position as before the answer for most of its range. The goal-directed plan is not
    an oracle, so none of this is an upper bound on what a trained method reaches -- the
    best-of-128 row is the bound, and at 12 episodes it is too noisy to read (it scores the
    *largest* noise above the answered noise), which is why BUILD re-measured it on more
    episodes; see BUILD report 019 3.4. If E6 is to test anything at N >= 4, something beyond
    the noise constant has to change, and that is a new question, not this one.

## ESC-004 — the GRN-500 reward is numerically 0, so the "Opt. gap" column cannot be computed as specified  [CLOSED]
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
- Answer (Vincent/ORCHESTRATOR, date): **Vincent, 2026-12-12 — recommendation accepted (ORCHESTRATOR instruction 006).** Recorded as D-30 and DEV-002, and extended to GRN-500-2A's NashConv by instruction 007 4 (`docs/PAPER_TODO.md` #7, #10).

## ESC-003 — the GRN-500 "dynamic-programming expert" is intractable as specified  [CLOSED]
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
- Answer (Vincent/ORCHESTRATOR, date): **Vincent, 2026-12-12 — recommendation accepted (ORCHESTRATOR instruction 006).** Recorded as D-29 and DEV-001; the paper must call it a greedy oracle (`docs/PAPER_TODO.md` #9).

## ESC-002 — committed text ties this public repo to the unpublished paper  [CLOSED]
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
- Answer (Vincent/ORCHESTRATOR, date): **Vincent, 2026-12-12 — recommendation accepted (ORCHESTRATOR instruction 006).** README line 2 replaced on `main` by ORCHESTRATOR; the `pyproject.toml` description change stands.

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
