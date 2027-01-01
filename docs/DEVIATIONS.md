# Protocol deviations

Any departure from `paper/appendix.tex` app:design. Results produced under a deviation are usable only after approval. Deviations touching predictions, decision rules, seeds, metrics or tuning budget need Vincent (E-5).

<!-- template
## DEV-NNN — <title>
- Item / experiment:
- Appendix says:
- We do instead, and why:
- Effect on any number or prediction:
- Approved by: ORCHESTRATOR (date), <instruction/report that rules it> | <Name> (date, "their
  own words" or the decision card and the option taken) -- a name alone is not an approval:
  the line must carry the ROUTE by which it was given, so that a real approval is
  distinguishable from a filled-in form. See D-87 and instruction 104 section 4.
- Paper text to update:
-->

## DEV-001 — the GRN-500 expert is a greedy oracle over the simulator, not dynamic programming
- Item / experiment: M1.1; Main-1 (`tab:grn`: SR's tau and the Opt. gap column), Main-2's expert
  half of the training data, E10.
- Appendix says: SR uses "tau set so that the dynamic-programming expert succeeds on 100% of
  validation episodes", and `app:metrics` calls `R*` "the expert's reward on GRN-500 (the expert
  knows the graph and solves the control problem by dynamic programming)"; `app:tasks` says plans
  are "half uniformly at random and half from the expert".
- We do instead, and why: a **greedy oracle over the true simulator** -- at each of the 5 steps,
  roll out all 501 actions for 1,000 micro-steps from the current population and keep the best by
  `log R` (beam width as in the ESC-003 proposal). Exact DP is intractable as specified: `501^5 =
  3.2e13` ordered plans, a 500-dimensional continuous state with no finite tabulation, and no
  additive stage cost (the reward depends on `x_T` alone), so there is neither an action
  enumeration nor a state space to run DP over. The oracle still "knows the graph" and still
  depends only on `o_0` and the graph, so `ass:unconf` holds for the expert half of the data.
- Effect on any number or prediction: tau and `R*` are defined by a weaker oracle, so the
  optimality gap is measured against a *lower* reference and every gap is a lower bound on the gap
  against an optimal planner. The claim that a looser tau "makes SR higher for every method
  equally" is **withdrawn** (VERIFY report 010, instruction 008 4.3): SR is a bounded, non-linear
  function of the distance distribution, so a looser threshold does not shift every method by the
  same amount and can **saturate** -- if tau is loose enough that several methods reach SR = 1.000,
  the column stops separating them and the comparison LF-GFN is meant to win moves entirely into
  the optimality gap and the other metrics. The *direction* of no prediction changes, but the power
  of the SR comparisons does, and how close to saturation the measured SRs sit must be reported
  with them. The oracle is reported as such wherever `R*` appears.
- Approved by: Vincent (2026-12-12, "agree all"), relayed in ORCHESTRATOR instruction 006 1.
- Paper text to update: `docs/PAPER_TODO.md` #9.

## DEV-002 — the GRN-500 optimality gap (and GRN-500-2A NashConv) are reported in log-reward units
- Item / experiment: M1.4; Main-1 (`tab:grn` Opt. gap), Main-3 (`tab:twoagent` Opt. gap and
  NashConv on GRN-500-2A), E4.
- Appendix says: `R*-R(pi)` with `R = exp(-||x_T-x*||^2)`, and NashConv as a difference of mean
  true rewards.
- We do instead, and why: report both in **log-reward units**, i.e. differences of
  `||x_T-x*||^2`. At 500 genes the stationary fluctuation of the chemical Langevin equation is
  about 2.2 per gene, so `||x_T-x*||^2` is in the hundreds for the *best* reachable plan and
  `exp(-.)` underflows float64: measured `R = 3.6e-123` for the plan that produced `x*` and `0.0`
  for a different uniform plan (ESC-004). Every method's gap and every best-response gain would
  be `0.000 - 0.000`.
- Effect on any number or prediction: **a different estimand, not a change of units**
  (VERIFY report 010, instruction 008 4.2). `log R` is a monotone transform of `R`
  *per episode*, so a per-episode comparison keeps its sign -- but the columns report
  **means over episodes and seeds**, and by Jensen `E[log R] <= log E[R]`, with the gap set by the
  spread of `R` across episodes. `mean(log R* - log R(pi))` is therefore not a monotone function
  of `mean(R*) - mean(R(pi))`: a method whose distance distribution is wide is penalised more in
  log units than in reward units, and two methods' order **can** differ between the two
  quantities. What is reported, and what the Welch tests and the seed bootstrap are applied to, is
  the log-scale estimand throughout; no number is converted between the two scales. The paper must
  say which estimand each column is, and must not describe the change as a reparametrisation.
  NashConv on GRN-500-2A is **0 by construction** under the true reward, and is reported in
  log-reward units -- the same estimand change -- for the same reason.
- Approved by: Vincent (2026-12-12, "agree all"), relayed in ORCHESTRATOR instruction 006 2;
  extended to NashConv by instruction 007 4.
- Paper text to update: `docs/PAPER_TODO.md` #7, #10 and #12.


## DEV-003 — what the four external baselines are given that their papers do not specify
- Item / experiment: M2.1; Main-1 (`tab:grn`), Main-3 (`tab:twoagent`), Main-4 (`tab:robust`) --
  every table with an HWM, SIGReg-WM, PLDM or LatDiff row.
- Appendix says: "External baselines are re-implemented with our encoder size and the same search
  budget. Their method-specific settings ... are tuned in ranges taken from the respective
  papers" (`app:impl`). It does not say what to do where a paper specifies nothing that our task
  needs.
- We do instead, and why: five additions, each given to **all four baselines on the same terms**,
  with the full provenance of every published value in `docs/BASELINES.md`.
  1. **Our linear read-out `D`, at the shared weight `eta`.** No baseline's paper has one;
     `prop:endpoint`(c)'s reward `R_hat = exp(-||D z_T_hat - x*||^2)` does. Without it no baseline
     could be scored on any column. Trained on the detached end embedding, exactly as ours is.
  2. **MPPI's exploration noise becomes a categorical mixing rate.** `sobal2025pldm`'s MPPI has
     `sigma = 5`, a continuous action-noise scale with no meaning when the action is a choice of
     one gene out of `n_genes + 1`. The proposal distribution and the exponentially weighted
     update carry over unchanged; the width becomes `explore_mix`, searched in {0, 0.1, 0.3}. The
     alternative -- dropping PLDM on every discrete task -- would change `tab:grn`, which is E-5.
  3. **LatDiff is given LF-CEM's planner.** `ding2024diffusion` has none: DWM trains a critic for
     an offline-RL actor from reward-labelled data -- its diffusion model replaces the critic's value
     estimate and leaves the actor's objective alone (Sec. 4.2; given as a paraphrase because
     VERIFY report 012 could not find in v2 the sentence an earlier version of this entry quoted
     as verbatim) -- and GRN-500 is reward-free and goal-conditioned. LF-CEM's planner at
     LF-CEM's settings leaves the diffusion world model as the only difference between the two
     rows.
  4. **LatDiff predicts the end latent, not a state-reward sequence**, and diffuses a *whitened*
     target with the predicted `x^(0)` clipped to 4 standard deviations. The paper diffuses
     normalised observations and clips `x^(0)`; a latent has no fixed scale, so the whitening
     statistics are measured as EMAs over training. This is not cosmetic: unclipped, the strided
     reverse process amplifies by about `sqrt(1/alpha_bar)` per pass and the first GRN-40 smoke
     measured a relative end-point error of **3.2e16**, against **1.72** with the fix (build
     report 015).
  5. **SIGReg-WM and PLDM are scored against their own prediction target.** Neither paper has an
     EMA target encoder, so `WorldModel.prediction_target` lets each report
     `end_point_relative` against the embedding it was trained on. Without it, D-18's tuning
     criterion would select on the distance to an encoder the model never reads.
- Effect on any number or prediction: no pre-registered element changes -- same methods, same
  metrics, same 20-configuration budget, same episodes. Two caveats the write-up must carry.
  (a) `tab:grn`'s HWM row is a **two-level model whose hierarchy is trained through the end point
  only**, because GRN-500's data is start-end pairs (`app:tasks`) and no method gets intermediate
  supervision there; on that task `gamma_tf` and `gamma_roll` are the same knob
  (`tests/test_baselines.py::test_on_start_end_data_hwms_two_loss_coefficients_act_identically`),
  and the hierarchy does its work at planning time. Maze2D and PushT (M3.1) carry full
  trajectories and train the hierarchy as published. (b) HWM's macro length is searched over
  {1, 2, 3}, the whole feasible range at horizon 5, not over the paper's segment lengths, which
  have no analogue at that horizon.
- Approved by: **D-5: approved by ORCHESTRATOR 2026-12-12 (instruction 009), subject to VERIFY on
  #9.** The ranges in `docs/BASELINES.md` are approved for Main-1 tuning on the condition that
  VERIFY confirms each cited source while reviewing #9.
- **The six ranges chosen by us** (instruction 009 3: every range not stated in the source
  paper gets its own line here). None of these is a paper value; each is BUILD's choice, and the
  reason it had to be one is given:
  | system | setting | range chosen by us | why the paper does not give one |
  |---|---|---|---|
  | SIGReg-WM | SIGReg weight lambda | {0.01, 0.09, 0.1, 0.2} | the paper tuned by bisection and printed an interval, not a grid |
  | PLDM | alpha, beta, delta, omega | see `docs/BASELINES.md` | the paper gives **per-dataset** values (App. J.2 Tables 13-18) and no search range. Stronger than the other rows: the table *values* are unverified too, so the defaults are BUILD proposals as well as the grids -- see DEV-003's note below and `docs/PAPER_TODO.md` row 19 |
  | PLDM | `explore_mix` | {0.0, 0.1, 0.3} | MPPI's sigma = 5 is a continuous noise scale with no categorical analogue (3 below) |
  | PLDM | MPPI `temperature`, the values **0.05 and 0.5** | {0.0025, 0.005, **0.05**, **0.5**} | the two small values are the paper's own (Two-Rooms 0.005, PointMaze/Ant 0.0025) and are unchanged; the two large ones are BUILD's, added by ORCHESTRATOR instruction 013. Measured over 500 plans at GRN-500's ~380-nat reward spread (`scripts/diagnose_tb_scale.py --mode mppi`, `results/_smoke/tb-scale-mppi/...`), **both published temperatures make the MPPI softmax an argmax** -- largest weight 0.9988 and 0.9613, effective sample size 1.00 and 1.08 out of 500 -- so a grid holding only those two returns the same plan at every point and tunes nothing. 0.05 and 0.5 are where the softmax is measurably non-degenerate (ESS 17.7 and 473.3). The grid is a **superset** of the published one, so no stated value was replaced, and the budget stays at 20 configurations |
  | HWM | macro length | {1, 2, 3} | the published segment lengths (0.33-4 s, 25-70 steps, 60 steps) have no analogue at horizon 5 |
  | HWM | hierarchy depth | {flat, 2-level} | the paper is two-level everywhere and reports no depth sweep |
  | LatDiff | guidance omega | {1.0, 1.5, 3.0} | Algorithm 2 lists omega as a hyperparameter without giving a value |
- **What VERIFY report 012 changed here (2026-12-12).** The entry above is unchanged in substance;
  three things in PLDM's implementation were wrong and are fixed on this branch, and the write-up
  inherits them:
  1. The objective had a **sixth term**, `lambda L_time-var`, that no version of
     `sobal2025pldm` has. Removed. It had its own coefficient and its own search grid, so until
     this fix the PLDM row would have measured a method nobody published -- a worse fault than any
     range in the table above, because it was invisible in the citations.
  2. `L_sim` was **unsquared**, matching v2 eq. (3.3) verbatim; v4 eq. (3) squares it. We follow
     v4 and say so, since a reader holding v2 sees a different equation.
  3. The coefficients cited **Tables 9-12**; they are in **App. J.2 Tables 13-18**, and `omega`'s
     value of 1.0 is in none of them (Two-Rooms' is 0). Corrected, and the whole coefficient block
     is now marked unverified, because neither BUILD nor VERIFY has read those tables as source
     text -- both read the same extraction.
  Two contradictions *inside* the paper were found in the process and are resolved in favour of
  the formula over the prose: `L_var`'s variance is over the batch, as
  `Var(Z_{t,:,j})` gives it, not over time as the prose says; and `L_cov`'s off-diagonals are
  squared, since the rendered formula has lost superscripts and an unsquared signed sum is
  unbounded below. Both are in `docs/PAPER_TODO.md`, not silently resolved.
- Paper text to update: `app:impl`'s `\TODO{list ranges}` (fill from `docs/BASELINES.md`), plus a
  sentence in Main-1's setup saying that GRN-500 supervises the end point only, so HWM's
  hierarchy is trained through it.

## DEV-004 — GRN-500's model log-reward is measured per gene
- Item / experiment: every GRN-500 run of every method — Main-1 (`tab:grn`), Main-2 (`tab:cipe`),
  Main-3's GRN-500-2A **task** (its setup, `appendix.tex` l. 320 — *not* a column of `tab:twoagent`, whose printed table carries Maze2D-2 and PushT-2 only; corrected by ORCHESTRATOR 2026-12-18, instruction 032 §1, where the cell read "column (`tab:twoagent`)"), E3, E5, E9, E11. Not Maze2D-N, not PushT-2.
- Appendix says: `app:notation` defines the model reward as `R_hat = exp(-||D ẑ_T - x*||^2)`, with
  no normalisation, and `app:impl` anneals `beta` from 1 to 16.
- We do instead, and why: `log R_hat = -||D ẑ_T - x*||^2 / G`, with `G = 500` the number of genes
  (ESC-006, answered by Vincent 2026-12-12, D-39). GRN-500's `log R` spans about 380 nats (median
  -1,164.8, maximum -785.0 over the 1,750 plans of one graph seed), so `beta * log R_hat` spans
  380 to 6,100 nats over the pre-registered `beta` range: trajectory balance cannot represent that
  with a policy's log-probabilities at any budget, and the sampler the paper analyses degenerates
  into an argmax. Measured on the real phase-2 trainer at GRN-500's own scale, the final TB loss
  falls from **6.36e5** to **0.735** and the residual from **93.5** nats to **0.0177**
  (`scripts/diagnose_tb_scale.py --mode per_gene`). `app:metrics` already normalises the same
  quantity the same way: CIPE is `(1/G)||x̂_T - x_T||_2`.
- Effect on any number or prediction: it is a strictly monotone transform of the reward, so every
  plan's **rank** is unchanged, and so is anything that reads the reward only through a rank —
  rule B's best of K, LF-CEM's elite set, LF-Shoot's argmax, HWM's two-level CEM, SIGReg-WM's CEM,
  LatDiff's CEM. What it does change is the temperature `beta` acts at, which is the point:
  `prop:tb`'s premise, E5's NashConv-against-`T sum_i log|A_i| / beta` bound, trajectory diversity,
  effective rank and E3's prior-strength sweep all become measurable instead of degenerate.
  **One method is not invariant**: PLDM's MPPI weights plans by `exp(log R_hat / temperature)`
  rather than ranking them, so dividing the reward by `G` acts on it exactly as a 500x rise in its
  temperature would, and the plan it returns **does** change — measured on a 24-gene model, it
  changes outright. What hides the effect at GRN-500's own scale is the reward spread there (about
  380 nats), which saturates MPPI's softmax at both of PLDM's grid temperatures under either
  reading; that is a property of the spread rather than of the method and has to be re-checked
  once a GRN-500 PLDM run exists. Either way PLDM's `temperature` is a **tuned** hyper-parameter
  stated in log-reward units, so D-5's grid for it must be read in the new units.
  The environment reward (`envs/grn.log_reward`), from which every reported metric is computed, is
  **not** touched: this is the planner's model reward only.
- Approved by: Vincent 2026-12-12 (ORCHESTRATOR instruction 011); D-39
- Paper text to update: `docs/PAPER_TODO.md` #26.

## DEV-005 — Maze2D-N's noise is a standard deviation, the velocity is damped, and the same reading of `N(0, sigma I)` applies to PushT-2
- Item / experiment: Maze2D-N and PushT-2 — Main-3 (`tab:twoagent`), Main-4 (`tab:robust`), E4,
  E6, E7, and the 36,000 Maze2D episodes and every PushT-2 observation.
- Appendix says: Maze2D-N has "velocity noise N(0,0.05 I) (prelim.)" and states no damping term;
  PushT-2's observation carries "noise N(0,0.01 I)".
- We do instead, and why (ESC-005, answered by Vincent 2026-12-12, D-40): **three** changes.
  1. `N(0, sigma I)` is read as a **standard deviation** everywhere `app:tasks` writes it, so
     Maze2D's per-step velocity noise has sd 0.05 (not 0.2236) and PushT-2's observation noise has
     sd 0.01 (not 0.1). The notation is settled once rather than per task, so the two cannot drift
     apart.
  2. A **fourth, unstated constant**: velocity damping of 0.8 per step on Maze2D. Plans are
     open-loop (`lem:openloop`), so an undamped velocity perturbation at step `k` displaces the
     agent for all `T-k` remaining steps; measured, 50 idle steps drift **2.89** cell widths under
     the literal constants against a success tolerance of **1.0**, i.e. the end state carries
     almost no information about the plan. With both changes the drift is **1.07** cells. A damped
     point mass is what D4RL's `maze2d` actually simulates.
  3. A consequence of 2, which ESC-005 did not anticipate: `goal_directed_plan`'s impulse
     arithmetic assumed an **undamped** point mass ("`k` impulses then `k` braking impulses move
     `a k^2` and leave the agent at rest"). Under damping 0.8 that advances 0.4147 of a cell
     instead of 0.8 and leaves a backwards drift, and the generator closed the distance on only 25
     of 40 noiseless episodes. `impulse_schedule` now derives the burst lengths from the impulse
     and the damping — `(2, 2)` undamped, `(3, 2)` at 0.8 — restoring 40 of 40. The schedule is
     recorded in every generation record, since it is not derivable from the stated constants.
- Effect on any number or prediction: every Maze2D and PushT-2 `o_T` changes, which is why no data
  existed before the answer; no Maze2D or PushT-2 number has been published. Maze2D SR for one
  open-loop goal-directed plan rises from 0.105 to **0.225** at N=1 and from 0.000 to **0.025** at
  N=2, and stays **0.000** at N=4 and N=8 — SR is a joint event over agents, so the noise constant
  cannot lift it there, and that residue is **ESC-007**, not this deviation. PushT-2's D-27
  calibration (0.000 for one pusher, 0.700 for two) is unaffected: it was measured on the
  dynamics, and this changes only the observation. Both literal readings stay runnable
  (`noise_is_variance=True`, `damping=1.0`) so that alternative 1 of ESC-005 remains reproducible.
- Approved by: Vincent 2026-12-12 (ORCHESTRATOR instruction 011); D-40
- Paper text to update: `docs/PAPER_TODO.md` #27, #28.

## DEV-006 — the 20 tuning configurations share one graph and dataset, not one each
- Item / experiment: tuning for every (method, task) pair — M2.2 onwards, so every tuned number
  in `tab:grn`, `tab:cipe`, `tab:twoagent`, `tab:robust` and every E-run.
- Appendix says: `app:common`, Seeds: a seed fixes the graph, the start states and the targets;
  Tuning: "20 uniformly sampled configurations per (method, task), one tuning seed 100+j each,
  half budget, selected on validation".
- We do instead, and why: all 20 configurations train on **one** graph and dataset,
  `tune.data_seed = 100`, while the run seed stays `100+j` so the twenty runs still differ in
  initialisation, data shuffling and planner sampling. Taken literally the two bullets together
  put configuration `j` on graph `100+j`, so a configuration that drew an easy graph would win
  the selection — the comparison would be across graphs as much as across configurations, with
  one sample each and no way to tell the two apart. It would also need 20 generated graph seeds
  per task instead of one, at roughly 20x the tuning data cost. The tuning graph is deliberately
  **not** one of the ten evaluation seeds 0–9, so no evaluation seed selects its own
  hyper-parameters.
- Effect on any number or prediction: none directly — selection is a choice of hyper-parameters,
  not a reported number — but it changes which configuration is chosen, so every tuned number
  depends on it. The risk it introduces is the opposite of the one it removes: a configuration
  that suits graph 100 in particular could be selected for all ten evaluation seeds. That is the
  standard cost of a single validation split and it is the same for every method, so equal
  treatment holds. Generating the graph-100 dataset costs about **42.4 CPU-h** (`docs/BUDGET.md`).
- Approved by: ORCHESTRATOR 2026-12-12 (instruction 010 §1); D-37
- Paper text to update: `docs/PAPER_TODO.md` #30 (and #29 for D-36's without-replacement rule).

## DEV-007 — Maze2D-N reports a per-agent success rate beside the pre-registered joint one
- What the appendix says: `app:metrics`'s SR is "the fraction of test episodes meeting the task
  criterion", and Maze2D-N's criterion is "every agent ends within one cell width of its goal with
  no collision". That is a **joint** event over agents, so the rate it defines is about `p^N`.
- What we do instead: we also report `SR_agent`, the mean over agents **and** episodes of
  `1[||s^i_T - g^i|| <= 1]`. The joint rate is computed, reported and compared exactly as
  pre-registered; nothing is dropped or redefined.
- **The boundary is `<=`, where instruction 012 writes `<`** (VERIFY report 020 note 2). The code
  uses `<=` so that the per-agent flag and the pre-registered joint `success_maze` agree on an
  agent sitting exactly one cell width away: with `<` a single agent could fail per-agent while the
  joint criterion it is quoted beside passes it, and the two rates would not be commensurable. The
  measure-zero boundary makes no difference to any number measured so far. **The paper must print
  `<=`**, not `<`, so that its formula is the code's: `docs/PAPER_TODO.md` #32. E6's curve against N is read off the per-agent
  rate with the joint rate printed beside it, and E4's steps-to-90%-of-final-SR on Maze2D-2
  reports both.
- Why: measured at the constants D-40 settled, the joint rate is 0.225 at N=1, 0.025 at N=2 and
  **0.000** at N=4 and N=8, and a best-of-128 open-loop search reaches 0.000 at N=2. At N=8 with
  no noise at all it is still 0.000, at a 0.755 collision rate, so the floor is not a noise
  artefact that a constant could lift. A pre-registered experiment whose every cell reads 0.000
  distinguishes no method, which is what made this E-5 rather than a reporting choice. The
  per-agent rate on the same episodes is 0.225 / 0.147 / 0.158 / 0.149, so E6 has a quantity that
  methods can differ on at every N. **Provenance correction (VERIFY report 057, 2026-12-18):** those
  per-agent figures were planned at `epsilon=0.0` (`scripts/diagnose_maze_noise.py:78`) while the
  data is generated at `EPSILON = 0.1` (`scripts/gen_maze_data.py:54`, D-26). The conclusion stands
  — the joint rate is 0.000 at N=4 and N=8 either way, including with no noise at all — but the
  0.147 is not an independent confirmation of any figure quoted at epsilon = 0.1, and any later use
  of it must name the epsilon it was planned at.
- What it costs, honestly: `SR_agent` is a **different** claim from the one P5 makes, and it is
  nearly flat in N, so it does not rescue a prediction that performance degrades as agents are
  added — it makes that prediction testable and, on this evidence, probably unsupported. It also
  carries no collision term, by instruction 012's definition, so at N=8 it reads 0.149 where
  gating on collisions gives 0.066. Both numbers are in every record.
- Approved by: Vincent 2026-12-13, through ORCHESTRATOR instruction 012; ESC-007, D-41
- Paper text to update: `docs/PAPER_TODO.md` #32

## DEV-008 — the LF methods' tuning is read as **per planner**, with one world model tuned once
- What the appendix says: `app:common` asks for "20 uniformly sampled configurations per (method,
  task)". Read literally, each of the five LF methods samples 20 configurations over its whole
  search space, and each of those 20 trains its own world model.
- What we do instead: for each (task, seed) the five LF methods share **one** world model. The
  `world_model` block is tuned once, in its own 20-configuration sweep
  (`configs/methods/world_model.yaml`), on D-18's `val_end_point_relative` -- the world model's own
  validation objective. Each LF method's own sweep then varies its **planner** block alone with
  that world model frozen. The external baselines are handled by **ESC-013's ruling**, not by this
  entry: instruction 018 §2 answered that question as **option (c)** on 2026-12-15 — each baseline
  config declares `world_model_inherits: [...]`, naming the keys it takes from `selected.json`, and
  keeps its own value for every other key, with HWM, SIGReg-WM, PLDM and LatDiff **never**
  inheriting `info_lambda` or `info_sigma`.
  *Corrected 2026-12-17 (ORCHESTRATOR, instruction 027 §3). This sentence previously read "The
  external baselines keep full per-method tuning, as published, because each trains its own
  objective on the encoder and cannot share ours", which is ESC-013's option (b) and was written
  before that escalation was raised. It contradicted the ruling, and `docs/PAPER_TODO.md` 34 points
  a paper sentence at this entry, so it is the sentence a reader would have got wrong. The
  deviation this entry records -- the LF methods sharing one world model -- is unchanged; only the
  clause about the baselines is. The asymmetry entry that instruction 018 §2 required in its own
  right is still owed and is instruction 027 §3's second item.*
- Why: `tab:grn` compares **planners**, and the five LF methods are "single-component
  substitutions" of one another. If each tuned its own world model, five different world models
  would be compared and the column would no longer isolate the planner -- which is the one thing it
  exists to do. It also removes most of the phase-1 cost: the sweeps run `--phase1-only`, which
  trains phase 1, measures it and stops, so no configuration of the world-model sweep pays for a
  planner or for 100 episodes.
- What it costs, honestly, in three parts:
  1. **The planner sweeps shrank.** With the `world_model.*` keys removed, LF-GFN,
     LF-GFN-product and LF-Joint have **4** planner configurations each, not 20 (LF-CEM 4,
     LF-Shoot 1). `app:common`'s "20" is therefore not met for any LF method, for the reason
     already recorded in `docs/PAPER_TODO.md` #29 -- a grid smaller than 20 is enumerated whole --
     but the ruling makes it true of every LF row rather than of two.
  2. **What selects among those planner configurations is a second deviation.** `SELECTION_METRIC`
     is a phase-1 metric and a frozen world model makes it identical across them, measured to the
     last bit. ESC-008 raised it and ORCHESTRATOR instruction 014 ruled it: planner configurations
     are selected on a **validation episode set**. See DEV-009, which also records that the metric
     that ruling names does not exist yet.
  3. The world model is tuned **without reference to any planner**, so it is the best end-point
     predictor rather than the model the best plan is found under. That is the intended reading of
     D-18 and it is what makes the comparison fair, but it is a choice and the paper must say it.
- Approved by: Vincent 2026-12-13, through ORCHESTRATOR instruction 013
- Paper text to update: `docs/PAPER_TODO.md` #34

## DEV-009 — planner configurations are selected on a validation episode set, which `app:common` does not define
- What the appendix says: `app:common` says the 20 configurations are "selected on validation" and
  names no metric for it. Read with D-18, which names `val_end_point_relative`, the only selection
  quantity the appendix and the decisions together define is a **phase-1** one.
- What we do instead: a configuration that trains a **planner** is selected on a validation episode
  set — start states and a target drawn from `protocol.validation_seed` (54321), scored by the
  **true simulator** — on the task's primary pre-registered metric, success rate, with mean final
  distance as the tie-break. A `--phase1-only` world-model sweep keeps D-18's
  `val_end_point_relative`. Which rule applies follows from whether the run builds a planner at
  all, and each tuning record states the rule it was written under
  (`extra.tune.selection_metric`), so a selector cannot apply one sweep's rule to another's.
- Why: with one world model shared across a planner grid (DEV-008), the phase-1 metric is identical
  across every configuration to the last bit — measured: four LF-GFN configurations all returned
  `val_end_point_relative = 0.29459766032660406` while `tb_loss_final` ranged over 15.9–25.4 — so
  "selection" was configuration 0 wearing a protocol's name. A planner can only be compared on
  something a planner moves.
- The three properties that make this a validation set and not a second test set:
  1. **Disjoint seeds.** 54321 is not `eval_seed` (12345), not one of the ten run seeds 0–9, and
     not one of the tuning seeds 100–119, so no episode a configuration is selected on is an
     episode it is scored on.
  2. **Admissible compositions only.** The validation target plan is redrawn until the
     compositional split accepts it. The *test* target is deliberately a held-out composition —
     that is what `tab:cipe`'s seen/unseen gap measures — and selecting on a held-out composition
     would tune against the compositions the paper reports as unseen.
  3. **Inside the tuning envelope.** 50 episodes, half of `episodes_per_seed`, matching
     `tuning_budget_fraction`. These are real simulator rollouts and that count is the cost.
- **What is still blocked, and this is the part to read.** The metric the ruling names, success
  rate, **does not exist in any record yet**. SR needs τ; τ is D-29's greedy oracle calibrated on
  200 validation episodes per seed; ESC-003 is closed on the *method* and the number has never been
  computed (≈1,440 CPU-h, not scheduled). So `grn_metrics` leaves `success_rate` out rather than
  filling in a stand-in, `val_episode_success_rate` is absent, and `scripts/select_config.py`
  **refuses** a planner sweep by name. It does not fall through to the tie-break: mean final
  distance is not the pre-registered primary metric, and a cell selected on it would not be
  comparable with one selected on SR. No LF planner sweep can be selected until τ is calibrated or
  ORCHESTRATOR rules otherwise.
- Approved by: ORCHESTRATOR instruction 014, 2026-12-13 (ESC-008, option 1)
- Paper text to update: `docs/PAPER_TODO.md` #36

## DEV-010 — GRN-500's world models train on uniform plans only, where the appendix pre-registers half expert
- Item / experiment: every GRN-500 world model — Main-1, Main-2, Abl, E1, E2, E11 and the two-agent
  GRN-500-2A rows — and the tuning sweep that selects them.
- Appendix says: `app:tasks`, GRN-500's training data is "half uniformly at random and half from the
  expert". `configs/tasks/grn500.yaml` has carried `expert_fraction: 0.5` since M1.1.
- We do instead, and why: **all 35,000 plans per seed are uniform; there is no expert half.** The
  cost was measured on Fir rather than estimated — first as a cost probe (job 10475801, record
  `results/_smoke/grn500-oracle-cost/GRN-500/greedy_oracle/seed_0.json`) and then end to end with the real
  generator at k = 10 (canary job 10485767, record
  `results/_smoke/pilot-grn-cost/GRN-500/expert_graph0/shard_0.json`): **37.9554 CPU-s a plan**,
  3.4505 per rollout across **eleven** of them. An expert plan is k + 1 rollouts, not k — the k
  candidates it scores, plus the chosen plan re-rolled under a fresh noise draw so the stored end
  point is not the best of k draws. So the pre-registered half — 17,500 plans × 11 seeds — costs
  **(k + 1) × 184.5 CPU-h**. ORCHESTRATOR instruction 015 §5 set the cap at **300 CPU-h**, which
  admits k + 1 ≤ 1.63: **no k fits**. k = 1 is a uniform plan rolled twice and costs 369; k = 2, the
  cheapest search that is one, costs **554**; the k ≈ 10 the instruction names costs **2,030**.
  D-29's greedy oracle as a generator costs **93,860 CPU-h**, 47× the whole go-ahead.
  The generator exists (`scripts/gen_grn_data.py --source expert`, tested) and is not used.
- Effect on any number or prediction, **measured rather than described**: the canary's 20 expert
  plans and the 1,750 uniform plans of graph seed 0's first shard share the same graph, the same
  `x_star` and the same unperturbed profile (checked: both identical to machine precision), so their
  log rewards are comparable. The expert's median plan scores **−925.74** against the uniform
  median's **−1,064.74** — **139 nats better, and at the 92.4th percentile of the uniform
  distribution**. That gap is what the deviation removes from half of every seed's training set. In
  the other direction, and worth stating because it bounds the claim: the best of 1,750 uniform
  plans (−692.75) beats the best of 20 expert plans (−779.79), so the uniform stream does reach the
  high-reward region — it just visits it 8 times in 100 instead of 50.

  So the training distribution covers the action space more uniformly and reaches high-reward end
  points far less often than pre-registered, and **every GRN-500 world model is fit on a lower-reward
  region than the appendix describes**, and the planners are asked to
  extrapolate further than intended. This cuts the same way for all nine methods — equal treatment
  holds, since no method gets expert data — so it should not reorder `tab:grn`, and P1 and P2's
  comparisons stay internally valid. What it can change is the **level** of every GRN-500 number:
  success rates and optimality gaps are expected to be worse than a 50/50 stream would give, for
  every row. Two further notes: (i) the uniform stream's admissible fraction is already measured per
  seed (`count_admissible`), so the coverage claim rests on a number and not an assumption; (ii) the
  deviation does not interact with D-22's compositional holdout — an expert half would have been
  drawn through the same split.
- Approved by: ORCHESTRATOR instruction 015 §5, 2026-12-14 (ESC-009 part 3, D-46)
- Paper text to update: `docs/PAPER_TODO.md` #38

## DEV-011 — Norman 2019 holds 236 perturbations over 105 genes, not 287 over 112

- Item / experiment: Main-5 (Perturb-seq prediction and planning), every row of it, and the stated
  size of the Perturb-seq action space wherever the paper quotes it. Item M3.5.
- Appendix says: `app:tasks`, Norman et al. 2019 is "~110k cells, 287 perturbations over 112 genes",
  and the planning task is "choose <=2 of 112 genes (T=2)".
- We do instead, and why: **the measured counts are used, and they are smaller.** Running the
  appendix's four preprocessing steps over GSE133344's filtered barcode matrix
  (`scripts/preprocess_norman.py`, 2026-12-15) gives, as printed by the script and stored in the
  output's `provenance`:

  | quantity | measured | appendix |
  |---|---|---|
  | cells after preprocessing | **111,445** | ~110k |
  | perturbed genes | **105** | 112 |
  | perturbations (conditions) | **236** | 287 |
  | — singles | **105** | not stated |
  | — doubles | **131** | not stated |
  | control cells | **11,855** | not stated |
  | cells dropped, no identity row | 223 | not stated |
  | cells dropped, < 1,000 counts | **0** | — |

  105 singles and 131 doubles are the counts Norman 2019 is normally cited with, so the measured
  figures are not an artefact of this pipeline. The appendix's own wording narrows where its error
  is: it says "287 perturbations (single genes and 131 two-gene combinations)", and **131 doubles is
  exactly right** — it agrees with the file to the unit. So 287 implies 156 singles, where the file
  has 105, and the discrepancy is entirely in the single-gene count and the gene count. The appendix's 287 is reproducible: GSE133344 holds
  290 distinct `guide_identity` strings, 4 of which are pure negative controls, leaving **286**
  non-control strings — 286 + 1 control class = 287. That count treats six replicate-suffixed labels
  (`TGFBR2_IGDCC3__TGFBR2_IGDCC3_2`, `HOXC13_NegCtrl0__HOXC13_NegCtrl0_1`, and four more) as
  conditions of their own rather than as a second guide against a gene pair already in the list.
  Collapsing them, which is what makes a condition a *gene set*, gives 236. The appendix's "112
  genes" is not reproducible from the file by any reading found: the nearest figure is 107 distinct
  non-`NegCtrl` tokens, of which two are the digits `1` and `2` contributed by those same suffixes,
  leaving 105 real gene symbols.

  Nothing is reconciled to the appendix and no condition is synthesised to reach 287. The script
  reports what it read, and `latentflow/envs/perturbseq.py` states the measured figures in its
  docstring.

  **Every figure in the table above is read from a committed record**, not from a terminal
  (instruction 019 §1): `results/_smoke/norman-preprocess/Perturb-seq/preprocess/seed_0.json`,
  written by `scripts/preprocess_norman.py` at `c40cf1f` with `git_dirty=false`. It also carries
  the SHA-256 of each of the four GSE133344 files it read -- so the counts name the bytes they are
  a function of, and if GEO ever reposts the series the digests stop matching instead of quietly
  disagreeing -- together with the label census the paragraph below argues from (290 strings, 4
  pure controls, 105 first-half tokens against 107 whole-label tokens) and the action-space size.
  It is under `_smoke/` because it is a property of the dataset rather than a seeded measurement of
  a method, so `latentflow/stats/aggregate.py` can never pick it up as a one-seed result.
- Effect on any number or prediction: **no metric and no comparison changes.** Every method sees the
  same 236 conditions, so equal treatment holds and P5's comparison is unaffected. What changes is
  the stated size of the action space — "at most 2 of 105 genes" is 1 + 105 + 5,460 = **5,566** sets
  of which 237 are measured, where the appendix's 112 genes would give 6,329 — and therefore the
  denominator of any "fraction of the action space measured" sentence, and the retrieval task's
  difficulty, which is slightly lower than pre-registered. The 0 cells dropped by the count filter
  is also worth stating: GSE133344's *filtered* matrix is already above the threshold everywhere
  (the minimum total count measured before filtering is **3,679**), so the appendix's first
  preprocessing step is a no-op on this input rather than an unperformed step.
- Approved by: **not yet** — raised by BUILD 2026-12-15 with report 030. This is a discrepancy in the
  appendix's description of an external dataset, not a change of method, so BUILD has proceeded with
  the measured counts rather than blocking; ORCHESTRATOR decides whether the appendix text is
  corrected to 236/105 or whether 287/112 is defended by a different reading.
- Paper text to update: `docs/PAPER_TODO.md` — `app:tasks`'s Perturb-seq sentence, and any later
  sentence that quotes 112 genes or 287 perturbations.

## DEV-012 — what DINO-WM is given that `app:impl` does not specify, and what cannot survive our encoder size

- Item / experiment: Main-4 (`tab:robust`) only — `sec:experiments` says "DINO-WM on pixel tasks
  only" and `app:experiments` excludes it from Main-1 explicitly. Item M3.5.
- Appendix says: `sec:experiments` lists DINO-WM among the "external systems re-implemented at our
  encoder size"; `app:impl` names the method-specific settings to tune for HWM, SIGReg, PLDM and
  LatDiff and **does not name DINO-WM's**. So there is no stated grid for this row at all.
- We do instead, and why: this is DEV-003's situation for a fifth baseline, and it has two parts.

  **(i) The patch-token architecture is not reproduced.** DINO-WM's encoder is a frozen DINOv2
  ViT-B/14 and its predictor a transformer over patch tokens plus action tokens. Our encoder is the
  shared `ConvEncoder` of `tab:hparams` (64x64x3 -> one 128-D latent) and the predictor is the
  shared 3x256 MLP — identical to every other method, which is what `prompts/BUILD.md` 4 requires
  ("same ... encoder size ... for every method"). Giving DINO-WM a ViT over patches would give it a
  different and far larger encoder than the eight methods it is compared with. The consequence must
  be stated wherever the row is read: **this row tests DINO-WM's objective, not its architecture.**
  What is reproduced is the objective — frozen encoder, no reconstruction, no EMA target, no
  anti-collapse regulariser, CEM over learned dynamics — which is four of the paper's five
  distinguishing properties.

  **(ii) "Pre-trained" has no analogue here, and the substitute is not ruled.** DINOv2's features
  come from self-distillation over ImageNet; a frozen encoder at our size must be frozen *from*
  something. Two readings are implemented and selectable, and **BUILD has not picked one**:
  `pretrain_then_freeze` (train the encoder for `pretrain_steps`, then freeze) and `random_frozen`
  (freeze the random initialisation from step 0). Both are in the tuning grid, so the selection rule
  chooses between them on validation like any other hyper-parameter rather than BUILD choosing by
  taste.

  One asymmetry is worth recording because it is not obvious: during a `pretrain_then_freeze`
  warm-up the encoder is trainable, the target `f(o_T)` is stop-gradiented, and the objective has
  **no anti-collapse term** — so those steps can be reduced by making every feature identical. This
  is precisely the failure mode LF's InfoNCE and SIGReg's isotropy penalty exist to prevent, and
  DINO-WM itself never faces it because its encoder is frozen throughout. `random_frozen` has no
  such window. Whether a warm-up collapses is measurable with `effective_rank` on the frozen
  features and **is not yet measured**, because Main-4 cannot run (ESC-015).
- Effect on any number or prediction: **none yet — no DINO-WM run exists.** Main-4 is blocked on
  ESC-015 (pixel Push-T is unsolvable as pre-registered), so every `tab:robust` cell is `\TBD`
  including this row's. When it runs, the effect is on how the row may be *described*: a DINO-WM
  column that underperforms cannot be read as evidence against pre-trained visual features, only
  against this objective at this encoder size. Equal treatment holds — same encoder, same budget,
  same 20-configuration grid, same data — so the comparison is valid as a comparison; it is the
  attribution to DINO-WM-the-system that (i) limits.
- Approved by: **not yet** — proposed by BUILD 2026-12-15 with report 030. ORCHESTRATOR decides
  whether (i) is acceptable as a stated limitation or whether the row should be dropped as not
  reproducible at our scale, which would be an E-5 scope change and Vincent's call.
- Paper text to update: `docs/PAPER_TODO.md` #43.

## DEV-013 — pixel Push-T uses its own block friction, because "a single pusher" and "one pusher cannot succeed" cannot both hold

- Item / experiment: Main-4 (`tab:robust`, item M4.1) and E7 (P6, plan-dependent noise on pixel
  Push-T) — every cell of both. PushT-2 (Main-3, E6) is **unchanged**.
- Appendix says: `app:tasks`, pixel Push-T is "As PushT-2 with a single pusher and 64x64 RGB
  observations"; and `app:tasks`, PushT-2 is "block mass 1.8 (one pusher cannot succeed in the step
  budget)".
- We do instead, and why: **pixel Push-T sets `block_frictionloss = 2.0` where PushT-2 sets 4.3.**
  Nothing else differs: mass 1.8, `pusher_force` 4.0, horizon 16, both damping terms, the goal
  annulus [0.13, 0.17] and the success radius 0.05 are PushT-2's, and
  `scripts/calibrate_pusht_pixel.py::check_held_fixed` refuses to calibrate if any of them has
  moved.

  The two pre-registered sentences contradict each other on a task with exactly one pusher, which is
  ESC-015. D-27 calibrated PushT-2's second sentence into the model deliberately, with Coulomb
  friction 4.3 against a single pusher's force limit of 4.0, so that one pusher cannot move the
  block *at all* rather than merely move it slowly. Measured: a single pusher driven straight into
  the stem at full command for the whole horizon moved the block **0.00554** normalised units
  against the **0.080** the nearest goal in the band needs, the scripted demonstrator succeeded on
  **0 of 20** episodes, and so every cell of `tab:robust` would have been 0.00 for every method —
  with the table's own metric ("the smallest demo count at which a method's SR CI overlaps LF-GFN's
  5-demo SR") undefined when every CI is [0, 0].

  **Vincent ruled on 2026-12-16** (ORCHESTRATOR instruction 019 §4, option (a) of the escalation):
  keep one pusher and 64x64 RGB, recalibrate the friction. The value comes from D-27's own
  procedure with one knob moved — `block_frictionloss` over {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5}, 60
  episodes of best-of-96 search over perturbed reference plans at each, plus the scripted
  demonstrator alone on 20 episodes at σ=0 — and the rule was fixed before the numbers: **the
  largest value whose one-pusher best-of-96 SR reaches 0.5.** Measured
  (`results/_smoke/pusht-calibration/PixelPushT/`, commit `c871ab9`, clean tree; the seven values
  see the same 60 episodes and the same plan perturbations, because the search's generator is
  consumed identically whatever the friction):

  | `block_frictionloss` | 0.5 | 1.0 | 1.5 | **2.0** | 2.5 | 3.0 | 3.5 | 4.3 (PushT-2's) |
  |---|---|---|---|---|---|---|---|---|
  | one-pusher best-of-96 SR | 0.867 | 0.733 | 0.683 | **0.567** | 0.200 | 0.000 | 0.000 | 0.00 |
  | scripted demonstrator SR (σ=0) | 0.200 | 0.250 | 0.450 | **0.500** | 0.250 | 0.000 | 0.000 | 0.00 |
  | straight-push displacement | 0.258 | 0.221 | 0.185 | **0.149** | 0.113 | 0.077 | 0.040 | 0.00554 |

  So **2.0**, and two things are worth printing beside it. First, it is the largest solvable value
  and not the SR-maximising one: 0.5 scores 0.867, and choosing it would have bought an easier task
  with physics further from PushT-2's. Second, the demonstrator's success rate **peaks at the same
  value** — which is what BUILD had recommended selecting on in the escalation, precisely so that
  the threshold is not tuned on the quantity the table reports, and the two rules agreeing means
  nothing hangs on which was used. The straight-push row shows why the grid stops where it does:
  3.0 already moves the block only 0.077 against the 0.080 the nearest goal needs, so the task is
  force-limited there and no planner can rescue it.
- Effect on any number or prediction: **no comparison within `tab:robust` or E7 is affected** —
  every method, every noise level and every demonstration count sees the same environment, so equal
  treatment holds exactly. What changes is what a cross-task comparison may claim: pixel Push-T is
  no longer PushT-2 with a camera, so **a gap between the PushT-2 and pixel Push-T columns cannot be
  attributed to observations alone**. No table in the paper currently makes that attribution, which
  is why the escalation recommended this option; the paper must not start making it. P6's prediction
  (plan-dependent noise hurts open-loop planners more) is within pixel Push-T and is unaffected.
- Approved by: **Vincent, 2026-12-16**, ORCHESTRATOR instruction 019 §4, answering ESC-015.
  Recorded as D-52.
- Paper text to update: `docs/PAPER_TODO.md` #48 — `app:tasks`'s "As PushT-2 with a single pusher"
  becomes "As PushT-2 with a single pusher and block friction recalibrated so one pusher can
  succeed", with the value, the grid and the selection rule stated, and the attribution caveat
  above printed wherever PushT-2 and pixel Push-T appear side by side.

## DEV-014 — `tab:robust`'s protocol: the three quantities pixel Push-T needs and `app:tasks` does not state

- Item / experiment: Main-4 (`tab:robust`, item M4.1), every cell, and E7 (P6) where it inherits the
  same task. PushT-2 (Main-3, E6) is **unchanged**, and so is GRN-500.
- Appendix says: `app:tasks`, pixel Push-T, in full — "As PushT-2 with a single pusher and 64×64 RGB
  observations. Action noise σ ∈ {0, 0.1, 0.2, 0.3, 0.5}. End-point-only training sets of
  {1, 5, 10, 20, 50, 100, 500} demonstrations." — plus `tab:robust`'s caption, "Left: success under
  action noise σ. Right: success against the number of end-point-only demonstrations." Nothing else.
- We do instead, and why: three quantities the table needs are **not stated anywhere**, and each one
  changes every cell. They were raised as ESC-017 items 2–4 with a proposal each and ruled by
  ORCHESTRATOR on 2026-12-16 (instruction 022 §2, D-59, D-60, D-61). They are gaps filled, not
  pre-registered elements changed — which is why they are one DEVIATIONS entry and not an E-5.

  **1 (D-59). Each half holds the other axis fixed at: left half 500 demonstrations, right half
  σ = 0.** The caption varies one axis per half and names no value for the other, so without this
  the table is not a specification. The choice is the one that lets each half isolate its own axis —
  the most data for the noise sweep, no noise for the data sweep — and it has a property the natural
  alternative (σ = 0 with 1 demonstration, the "hardest corner") does not: the left half's σ = 0
  column and the right half's 500 column are then **the same configuration and must agree**. That is
  an internal consistency check on the table, and it is enforced rather than hoped for:
  `tests/test_pusht_pixel_run.py::test_the_two_halves_of_tab_robust_share_one_cell_and_must_agree`
  fails if the two cells are ever computed from different settings.

  **2 (D-60). A cell's demonstrations are drawn at that cell's own σ.** "Action noise σ" does not
  say whether σ applies to the demonstrator, to the evaluation, or to both. Drawing them noiselessly
  and evaluating under noise would make the left half a measurement of robustness to a train/test
  mismatch, which its caption does not claim. Under part 1 this bites on the left half only: the
  right half is at σ = 0 throughout.

  **3 (D-61). Selection uses 1,000 held-out demonstrations, the same set in all twelve columns,
  never counted in the demonstration count.** `app:common` selects on a validation split and D-18
  (amended by D-53) names `val_end_point_relative`; this task's only stated data is the
  demonstration counts, and the 1-demonstration column has nothing to hold out. Fixing the set
  across columns is what makes the demonstration axis mean *training* data alone — a validation set
  that grew with the column would move the selection metric and the training set together, and the
  table's own metric ("the smallest demo count at which a method's SR CI overlaps LF-GFN's 5-demo
  SR") would no longer be reading one axis. Excluding it from the count is the same point from the
  other side: the 1-demonstration column has to really be one demonstration.
- Scope: `tab:robust`'s twelve columns and E7. No other table, task or metric.
- Status: **recorded before any Main-4 result is used**, which is what BUILD.md rule 6 requires.
  PAPER_TODO rows 52, 53 and 54 carry the sentences that have to say so.
- Not in this entry: **D-58**, what `x_T` is measured on. That is a *reading* of a pre-registered
  sentence rather than a gap — "as PushT-2 … with 64×64 RGB observations" changes the observation
  and nothing else, and the state measurement is what makes it true as written — so it is a
  DECISIONS entry and PAPER_TODO 51, with no deviation to log.
## DEV-015 — Perturb-seq's DE-gene F1 compares populations of the **same size**, which D-38 did not have to say

- Item / experiment: Main-5's DE-gene F1 column (`tab:perturbseq`, item M4.2), every cell. **GRN-500
  is unchanged** — `tab:cipe`'s DE-gene F1 keeps D-38 option (a) exactly as ruled, and a test
  asserts the two paths are byte-identical when the subsample is off.
- Appendix says: `app:metrics` defines the DE-gene F1 through a Wilcoxon rank-sum test at FDR 0.05
  between the predicted and the control populations, and says nothing about their relative sizes —
  because on GRN-500 the question does not arise.
- We do instead, and why: **the predicted population is subsampled to the true population's size**,
  `n = len(true_cells)`, drawn once per condition from the seed's own stream (D-62, ORCHESTRATOR
  instruction 022 §3, closing ESC-018).

  D-38 option (a) builds the predicted population as the predicted mean plus the control
  population's within-condition residuals. On GRN-500 that gives 32 synthetic cells against 32 real
  ones (D-14) and the two are already matched. On Norman 2019 the control population is **11,855
  cells** and a held-out double has a median of **301** (min 54, max 1,219), so the literal reading
  compares a 39×-larger synthetic sample with the true one. A rank-sum test's power grows with the
  sample sizes, so under the unmatched reading the column's sensitivity would be set by how many
  control cells the dataset happens to contain rather than by how good the prediction is — and
  `tab:perturbseq`'s DE-gene F1 would not be the same measurement as `tab:cipe`'s, which is the
  comparison the column exists to support. It also cost 0.47 GB and about 40× the compute per call.

  Two details that are part of the deviation and not implementation noise. **The residuals are
  centred on the drawn sample's own mean**, not on the full control mean: centring on the full mean
  would add a random `subsample_mean − full_mean` shift to the point prediction the column is
  testing. Because the drawn sample is the whole control set when nothing is subsampled, this is a
  strict generalisation and the GRN-500 numbers are unmoved. **The draw is keyed by the split's
  seed, the stratum and the condition's own name**, not by its index in the stratum, so re-ordering
  a stratum cannot change which controls a condition drew, and each condition draws independently —
  one shared draw would let a single lucky subsample move a whole stratum's mean.
- Scope: `tab:perturbseq`'s DE-gene F1 cells. Not MAE, not PDS, not any GRN-500 column.
- Status: **recorded before any Main-5 DE-gene F1 result is used.** The one measured Perturb-seq
  number that predates it is the mean baseline's `de_gene_f1` of 0.10951585735348646
  (`results/_smoke/main5-prediction/`, report 038), which was computed under the unmatched reading
  and is **superseded**: it is a smoke record, it was never aggregated, and it must not be quoted.
  PAPER_TODO 55 carries the sentence.

## DEV-016 — D-64's `decode_online_eta` grid was extended to η = 10 after its first two points were seen

- Item / experiment: ESC-016's diagnostic probes only (`results/_smoke/esc016_decode_online/`). **No
  pre-registered table, metric, task or method is touched**, and **D-53's floor is not moved** —
  instruction 025 §2 is explicit that D-53 and D-55 are untouched.
- Appendix says: nothing. `decode_online_eta` is not a pre-registered quantity; it is D-64, a term
  ORCHESTRATOR added to probe why the decoder read-out misses D-53(b)'s floor. The appendix's
  silence is the reason this is recorded here rather than as an E-5: there is no pre-registered
  element to depart from.
- We do instead, and why: instruction 023 §3 fixed the probe grid at η ∈ {0.1, 1.0} and
  pre-committed a rule over it. Report 044 ran it and reported **branch (c)** — best decoder R²
  0.4374 against a 0.5 floor. Instruction 025 §1 then judged that what had been measured was *"the
  pre-registered grid does not reach the floor"* rather than *"the term misses the floor"*, on the
  grounds that both read-outs were **monotone and unsaturated** across six of six runs and the best
  point sat at the **top** of a two-point grid whose steps are 10× apart. Instruction 025 §2 extends
  the grid by one point, η = 10, on configurations 7, 16 and 19 at full budget.

  **The grid was extended after its own results were seen, and that is the deviation.** It is
  recorded whichever way η = 10 lands, because a reader is entitled to know that the search was
  widened in response to the numbers it produced — this entry exists so that the extension cannot be
  read back as part of the original design.

  Three things bound it, and they are why this is a deviation and not a fishing expedition.
  **(i)** The rule over η = 10 was pre-committed in instruction 025 §2 *before* the runs, with all
  three outcomes named, including "branch (c) stands as final". **(ii)** The grid is **closed**:
  instruction 025 §2 rules out η = 100 in advance, on the ground that three decades measure the
  response's shape and a fourth point would be chasing the floor — which `prompts/BUILD.md` rule 5
  forbids. **(iii)** The authority is ORCHESTRATOR's own: instruction 023 §3 was its ruling, not a
  pre-registration, and instruction 025 §1 states that extending it is therefore its own to do.
- Scope: the three η = 10 records under
  `results/_smoke/esc016_decode_online/decode_online_eta10.0/`, and any adoption of D-64 that
  follows from them. BUILD selected nothing and moved no floor at either stage.
- Status: **recorded before the η = 10 results are used.** BUILD did not extend this grid on its own
  initiative — report 044 §5.2 named the η = 10 question and deliberately left it unanswered for
  want of a ruling, and instruction 025 §2 states that refusal was correct.
- **Outcome, 2026-12-18 (report 046): the extension is measured and the grid is closed.** η = 10 on
  configurations 7 / 16 / 19 returned decoder R² 0.4320 / 0.4173 / 0.4348 and rollout 0.1395 /
  0.1320 / 0.1332; the best figures anywhere on the three-decade grid remain η = 1's 0.4374 and
  0.1456, against a 0.5 floor and a 0.3 bar. **Branch (c), as pre-committed in instruction 025 §2.**

  The deviation bought a real answer, which is the thing a reader should weigh it by. Report 044
  could only say that *the grid* did not reach the floor, because the best point sat at the grid's
  top. It is now interior: η 1 → 10 moves the trained read-out by **+0.01** against the **+0.12 to
  +0.14** that η 0.1 → 1 bought, and over the same step the rollout read-out falls in 3 of 3 runs,
  the latent effective rank falls in 3 of 3, the target effective rank falls in 3 of 3 and the
  end-point loss worsens in 3 of 3. So **the term saturates below the floor**. A reader who wants to
  know whether widening the search changed the conclusion can see that it did not change the
  *branch* — (c) both times — and did change what the branch means, from "we did not look far
  enough" to "looking further does not help".

  **No η = 100 was run and none will be**, per (ii) above.

## DEV-017 — LF methods and external baselines are tuned asymmetrically, and the asymmetry is deliberate

- Item / experiment: every table with both LF rows and external-baseline rows — `tab:grn` (Main-1),
  `tab:cipe` (Main-2), `tab:twoagent` (Main-3), `tab:robust` (Main-4) and the ablation table.
- Appendix says: `app:common` asks for "20 uniformly sampled configurations per (method, task)" and
  says nothing that distinguishes an LF method from an external baseline. Read literally, every
  method tunes the same object in the same way.
- We do instead, and why: **the two families tune different objects, because they are different
  objects.**
  - **An LF method** takes the `world_model` block from one shared 20-configuration sweep, selected
    on D-18's `val_end_point_relative`, and then tunes **its planner block alone** with that world
    model frozen. DEV-008 records that half and why: `tab:grn` compares planners, so five different
    world models would stop the column isolating the thing it exists to isolate.
  - **An external baseline** inherits only the keys its own objective actually reads — declared per
    method as `world_model_inherits` in `configs/methods/<baseline>.yaml` — keeps its own published
    value for every other key, and tunes **its own `baseline.*` grid** over 20 configurations,
    training its own phase 1 for each. HWM, SIGReg-WM, PLDM and LatDiff **never** inherit
    `info_lambda` or `info_sigma`.
- Why this is the honest arrangement rather than a convenience: these are the two halves of one
  equal-treatment argument, and dropping either breaks it in the opposite direction.
  - Forcing a baseline to inherit our whole selected `world_model` block would hand it
    `info_lambda` — our intervention-information term — and the four baseline rows of `tab:grn`
    would stop being external baselines at all. They would be ablations of our own method wearing
    other names, and the comparison would flatter us by construction.
  - Letting each LF method tune its own world model would give the five LF rows five different
    world models, and `tab:grn`'s planner comparison would confound the planner with the encoder.
  So the asymmetry is what keeps **both** comparisons honest, and it is reported here because a
  reader cannot infer it from `app:common`'s single sentence.
- What it costs, and in whose favour: it costs **the baselines less tuning freedom on the shared
  keys and more compute**. Each of the four pays phase 1 **per configuration** — 68 configurations,
  **13.858 GPU-h** of GRN-500's projected 50.64 at the measured LUMI rate, of which **3.358 GPU-h**
  is the phase-1 term itself (report 046 §5.3) — where an LF method's planner sweep pays none,
  reading a cached world model instead. **The direction of that cost is against us, not for us**:
  the baselines get the more expensive and more faithful treatment, each trained as its own paper
  specifies. No configuration count is reduced on either side; `app:common`'s 20 stands, and a
  method whose grid holds fewer distinct points (SIGReg-WM's 8, LF-Shoot's 1) has fewer because the
  grid does, which is DEV-008 / PAPER_TODO 29.
- Status: **recorded before any table that rests on it is filled.** Required by instruction 018 §2
  in its own right and owed since 2026-12-15; instruction 027 §3's second item is the reminder that
  it had never been written, and DEV-008's clause about the baselines — which said the opposite,
  ESC-013's option (b) — was corrected on main by ORCHESTRATOR on 2026-12-17 with the old wording
  quoted in place. The enforcement is ESC-013 option (c), built in PR #40 and passed by VERIFY 048:
  `scope_selection_to_inherits` refuses an undeclared listed key and withholds an unlisted selected
  key, before any override is applied, and every run record carries `inherits`, `applied`,
  `withheld` and a `reason`.

## DEV-018 — the planner's policy is conditioned on the goal, and the model reward is masked to the slots the task scores

- Appendix says: `app:model` gives the policy head the latent `z_t` and the peers' actions at
  time `t`, and names no goal input. `app:cost` says phase 2 is paid once per seed. The reward is
  `R̂ = exp(-‖D ẑ_T − x*‖²)` over the whole measurement vector.
- We do instead: **(a)** every policy head, and the amortised `log Z` head, take `x*` as an extra
  input, so one planner serves all 100 test episodes; **(b)** the squared error is **masked** to
  the slots the task's own reward scores, and the goal-conditioning input carries those slots
  rather than the whole measurement vector.
- Why: **ESC-019.** Maze2D-N, pixel Push-T and state PushT-2 all draw a goal **per episode**
  (`maze2d.sample_episode` under D-24; `PushT2.sample_symmetric_episode`), while every planner
  builder — `fit_amortised_gfn`, `cem_plan_fn`, `shoot_plan_fn`, `baseline_plan_fn` — binds one
  `x*` at construction. Measured rather than assumed: Maze2D-2's goals are 100 distinct vectors a
  mean 4.65 apart against a tolerance of 1.0, and PushT-2's are 100 distinct, 0.19 apart against a
  tolerance of 0.05. One bound `x*` is not an approximation of the other 99 goals; it is a
  different task. **Vincent, 2026-12-18 16:59 UTC+2, decision card: "Condition the policy on the
  goal"** — ESC-019's option (b), recorded as **D-72**. ORCHESTRATOR extended it to Maze2D-N
  (instruction 034 §4) because the mechanism is identical and ruling the two apart would make
  `tab:twoagent` and `tab:robust` incomparable on the one axis they share.
- Why **(b)** as well, and why it is not cosmetic: **D-73.** Pixel Push-T measures `x` in PushT-2's
  **9-float state** (D-58: block x, y, cos θ, sin θ, vx, vy, ω, then the pusher's x, y), and the
  task's own reward is `-‖block_pose[:2] − goal‖²` — **2 of the 9**. Writing zeros into the other
  seven would make `R̂` penalise end velocity, block angle and pusher position, none of which the
  task scores, so the model reward would differ from the true reward **by construction** and E9's
  `prop:cem` gap would be measuring partly that definitional mismatch rather than approximation
  error. Each task's mask is read off its own reward function, never assumed from another's:

  | task | measurement vector | what its reward reads | mask |
  |---|---|---|---|
  | pixel Push-T | `observe()`'s `7 + 2N` floats, `N = 1` → 9 | `PushT2.log_reward`: `block_pose[:2]` | slots 0–1 |
  | Maze2D-N | `observe()`'s `4N` floats: `[pos (2N), vel (2N)]` | `maze2d.log_reward`: `state.pos` | slots 0 … 2N−1 |
  | GRN-500 | the 500-gene profile | the whole profile | none (unmasked) |

  `tests/test_reward_mask.py` checks each mask **against the environment's own reward
  numerically**, so a mask that drifts from the reward it mirrors fails rather than quietly
  scoring something else.
- Scope: Main-3's Maze2D-2 and PushT-2 rows, Main-4 (`tab:robust`), E4, E5's Maze2D-2 panel, E6,
  E7 and E9. **GRN-500 and GRN-500-2A are untouched** — `make_grn_target` draws one target per
  run, which is the property the other tasks lack, so their planners keep one bound `x*` and an
  unmasked reward, and every number already measured on them stands.
- Alternatives rejected, and by whom: **(a) re-fit the planner per episode** — Vincent's card
  rejected it; it multiplies phase 2 by 100 and destroys `app:cost`'s "paid once". **(c) one goal
  per run** — rejected by the same card; it would make `tab:robust` a measurement of 10 goals
  rather than 1,000 and narrow what the table claims. **Zeros in the unscored slots** — rejected
  by D-73, for the reason above.
- Effect on comparability: every method on these tasks is given the same goal-conditioned
  interface and the same masked reward, so equal treatment holds. The baselines' planners take the
  goal by the same route, because a goal-conditioned LF against a goal-blind baseline would be a
  comparison of interfaces rather than of methods.

## DEV-019 — four pre-registered experiments are not run, and the paper says so

- What the appendix pre-registers: E10 (every end-point-trained world model repeated against the full
  objective, across Main-1 and Main-3), GRN-500-2A as a task of `app:design`, `tab:twoagent`'s NashConv
  column on both two-agent tasks, and E8 and E11.
- What is done instead: **none of them is run.** E10, GRN-500-2A, Maze2D-2's NashConv column, E8 and
  E11 are out of scope for the 15 January submission (**D-78**, Vincent 2026-12-25). PushT-2's NashConv
  column is run.
- Why: the 15 January deadline against a results freeze of 11 January, with the critical path
  (a selected world model, then planners, then tables) still blocked by ESC-016. Each cut was priced:
  E10 costs a second Main-1 and Main-3; GRN-500-2A costs 773.6 CPU-h, about 49 % of what remains under
  ruling 002 §3, for a task reported in the text rather than as a column; Maze2D-2's NashConv costs
  ≈ 240 CPU-h for an estimator that is mostly exact zeros on that task, its baseline reward being
  dominated by `exp(−19.36) ≈ 3.9e-09` and the −1.0 collision branch (build report 053 §4).
- **What the GRN-500-2A cut costs beyond its own row (VERIFY report 060):** GRN-500-2A is one of E5's
  three panels, and E5 is **P4's sole experiment**, so cutting it removes **a third of P4's evidence**.
  The cut stands on cost, and the exact coordination-game panel is unaffected, but P4's remaining
  support is one exact panel plus Maze2D-2's, which is itself a lower bound (`PAPER_TODO` row 69) on a
  task whose estimator is near-vacuous for the same reason the Maze2D-2 NashConv column was cut.
  `PAPER_TODO` row 76 requires the paper to say that.
- What it costs, honestly: four pre-registered elements go unanswered, and `tab:twoagent`'s NashConv
  column has a hole in it where Maze2D-2 should be. The two-agent *sequential-decision* claims still
  rest on measured tasks (Maze2D-N and PushT-2), and E10's question — how much the full objective buys
  over end-point-only training — becomes a limitation rather than a result.
- **What it does not cost: no selection on favourability.** Nothing here is cut because of which way
  its result points, and nothing kept because of which way it points. E10 and E8 would have been cut
  the same way had their numbers been excellent, because neither answers a pre-registered question.
  `PROTOCOL.md` §5.6 stands: a prediction that comes out unsupported is reported as unsupported.
- Approved by: Vincent 2026-12-25, through ORCHESTRATOR instruction 040; D-78
- Paper text to update: `docs/PAPER_TODO.md` — one row per cut, in the limitations text, naming the
  experiment and the reason. A pre-registered experiment that silently disappears is the fault this
  entry exists to prevent.

## DEV-020 — E9 runs on the M1 under `mps`, not on a cluster GPU
- Item / experiment: E9 (`scripts/run_e9_mirror.py`), P7. 70 runs = 7 arms x 10 seeds on PushT-2.
- Appendix says: nothing about hardware. `docs/EXPERIMENTS.md` assigns E9 to a cluster, and
  ORCHESTRATOR instruction 046 §4 rules that "a change of machine is a deviation to file, not a
  change to the experiment", so it is filed here rather than treated as a free choice.
- We do instead, and why: all 70 runs on BUILD's M1 under `mps`. Instruction 046 §3 sets the rule
  --- an experiment measured under ~20 wall-hours runs on the M1 now, because the clusters do not
  return before 7 January and the results freeze is 11 January. E9 measures at **2.08 wall-hours**
  with the world-model cache (10 models, one per seed, shared by all 7 arms) and **11.15 h**
  without it; both are under the bar. Measured, not extrapolated: build report 077 §3.
- Effect on any number or prediction: **no arm, seed count, population, execution mode or decision
  rule changes.** P7's verdict is still served by `latentflow/stats/predictions.py` over the same
  70 records. The exposure is numerical, not procedural: `mps` has no deterministic
  `embedding_dense_backward_mps`, so these runs are not bit-reproducible, and ROCm's determinism
  question (instruction 017 §3) is neither answered nor inherited by them. Any later cluster re-run
  of E9 should be expected to differ in low-order digits, and the paired Welch tests E9 feeds are
  computed within this set of runs, not across machines.
- Approved by: **ORCHESTRATOR, 2026-12-27**, report 067, so E9's records may be read into
  `tab:twoagent` and into
  **P7's verdict**. Raised by BUILD, which stopped on it rather than running against a pending entry.
  Filed by BUILD before any result was used, per `prompts/BUILD.md` rule 6.

  **The reason, which is narrower and better than "no arm changes".** P7 is a **paired** difference:
  `p7_cem_mean_vs_best_elite` takes best-elite minus mean **over the same seeds**
  (`latentflow/stats/predictions.py:182`, `_paired`), and both arms of every pair are produced **on the
  same machine, each by its own `scripts/run.py` process** (`run_e9_mirror.py:184` is
  `subprocess.run`, one invocation per arm and seed — the first wording said "the same process",
  which is false and which the argument does not need, since cancellation requires only the same
  machine; VERIFY's required fix, and the reason it is one: **claiming the stronger thing is what
  makes a reader stop checking the weaker one**). **A machine's effect on absolute success rate therefore cancels
  within each pair**, and the prediction is a sign on the difference, not a threshold on a level. So
  the one exposure VERIFY established for cross-machine measurement — report 072's finding that
  `val_effective_rank` moved 14.54 → 10.17 across the ≥ 13 limb, i.e. **an absolute floor is immune
  to selection and not to measurement** — does not reach P7, because P7 has no floor to cross. That
  finding stands and still binds on D-53's limbs; it is the difference between a level and a paired
  difference that makes this approvable and those not.

  **The conditions, which are part of the approval.** (1) These 70 runs are **one set**: the paired
  tests are computed within them and **no cluster re-run of E9 may be pooled with them**, since
  `mps` has no deterministic `embedding_dense_backward_mps` and the low-order digits will differ.
  A later cluster E9 is a separate measurement reported as such. (2) The hardware is stated in the
  paper wherever the other experiments' is.

  **Condition (1) is executed, not only written** (VERIFY's note on PR #80, closed on #84).
  `latentflow/stats/predictions.py::one_device` refuses a prediction set spanning two machines,
  names this entry in the refusal, and refuses an empty set separately. It is the **first** call on
  E9's seventy records rather than a check afterwards, because with this entry approved it is what
  decides whether they may be pooled at all. **The guard exists because a condition stated in a
  register is executed by nothing** — the same shape as DEV-023, from the other end.
  - **What the guard got wrong on its first pass, and the structural reason it cannot recur.**
    `r.get("device", "")` turned a missing key into a value, so seventy records with **no** `device`
    had exactly one "device", cleared the count check, and returned `''` **as the machine the
    prediction ran on** — it manufactured an answer rather than withholding one. Absence is now
    refused **in its own right, ahead of the count**, and the order is load-bearing: a set both
    absent and mixed must name the absence, where "2 devices ['', 'mps']" sends a reader hunting a
    second machine. The ordering is **not** a convention a later editor can quietly invert, because
    the count now reads `str(r["device"])` as a **direct subscript** — moved ahead of the absence
    check it raises `KeyError` rather than agreeing. Stated here because *"the order is
    deliberate"* is exactly the sort of comment a tidying edit deletes, and the subscript is what
    makes the claim enforced rather than asserted. (3) Three things about the **cost** figure that this
  entry's own text quotes, to be carried into E9's report rather than discovered later: **2.08
  wall-hours is a weighted mix and not a per-run rate** (ten `cem_mean_pop512` runs carry 77 % of
  it, so 2.08 ÷ 70 = 106.97 s is a mean over unlike arms, never a rate); its three inputs have
  **mixed provenance** (26.65 s and 573.42 s from `m1_cost_e9`, 655.03 s from the full PushT-2
  sweep); and that 655.03 s record
  (`results/_smoke/m1_full_pusht2/PushT-2/lf_gfn/seed_0.json`) is **`git_dirty: true`** — it is the
  forced-dirty record from #65, which exists only because `run.py` had never been able to write a
  PushT-2 record at all, so it is covered by this entry rather than being a second problem.
- Paper text to update: wherever E9's hardware is stated alongside the other experiments'
  (`app:common`'s compute paragraph); `docs/PAPER_TODO.md` gains a row if the paper names hardware
  per experiment rather than once.

## DEV-021 — a third decoder term, taken on the rollout, enters eq. (wmloss)
- Item / experiment: the world-model objective itself, so Main-1, Main-2, `tab:grn`, `tab:cipe`,
  `tab:ablation`, `tab:collapse` and P1. Filed under D-71.
- Appendix says: eq. (wmloss) (`app:model`) has three terms — the end-point term, one decoder term
  on `D sg[f_target(o_T)]`, and the VC penalty, plus the InfoNCE term at `info_lambda`. D-64 added
  a fourth, `decode_online_eta * E|| D f(o_T) - x_T ||^2`, which is also filed as a deviation.
  **Neither reads the predicted latent.**
- We do instead, and why: a fifth, gated term,
  `decode_rollout_eta * E|| D rollout(f(o_0), a) - x_T ||^2`, default **0.0**. The planner's reward
  is `R_hat = exp(-|| D z_T_hat - x* ||^2)` over exactly that composition (`log_reward`), and no
  pre-registered term trains it: the end-point term matches the prediction to the target **in latent
  space**, and both decoder terms read out the **real** `o_T`. The measured gap is the evidence —
  decoder R² reaches 0.2894, and 0.4374 with `decode_online_eta`, while **rollout R² is 0.0584 to
  0.1456** — and D-53's floor fails on the rollout limb in every configuration tried. Three levers
  have now missed it (reports 032, 076, 078) and this is the fourth and last pre-specified one
  (instruction 034 §2, written before any of the three missed).
- Effect on any number or prediction: **none while `decode_rollout_eta` is 0.0**, which is the
  default in all eleven method configs and in `WorldModelConfig`, so every number in reports 032,
  035, 041, 076 and 078 reproduces unchanged. `tests/test_decode_rollout.py` holds the default and
  the guard. If the probe clears D-53's floor and the term goes into Main-1, the model is **partly a
  direct regressor from `(o_0, a)` to `x_T`** — which `prop:endpoint`(a) licenses as the
  identification target, and which the draft must state in one sentence rather than leave for a
  reviewer to find. The partition, the InfoNCE term and the VC penalty still shape the latent, and
  E1/E2 still test whether the intervention block carries graph structure.
- Approved by: **ORCHESTRATOR, 2026-12-27**, on Vincent's choice of the fourth lever on the ESC-016
  card (option A, "Try the fourth lever, then decide"). The term may be **probed** on that warrant.
  It may not enter Main-1 until the probe is read against the decision rule below, which is fixed
  here **before the runs** rather than after them. **Corrected on VERIFY's required fix, 27 Dec: the
  rule as first written named two conditions and called them "both limbs of D-53", which substituted
  the rollout read-out for the rank floor and silently dropped two eligibility conditions — and the
  ones dropped are precisely those that catch the failure mode this escalation is about.** There are
  **four**, each attributed to the row that rules it:

  1. **Effective rank of `z_T` ≥ 0.1·d (**12.8** at d = 128, D-92)** — D-53(b), first limb.
  2. **Linear decoder gene-space R² of `D z_T` against `x_T` ≥ 0.5** — D-53(b), second limb.
  3. **`val_target_effective_rank` ≥ 0.1·d** — **D-56**, the same floor on the EMA target a
     configuration is scored against, because D-53(a)'s denominator *is* the target's variance, so a
     collapsed target shrinks numerator and denominator together and the ratio stops being evidence.
  4. **Rollout R² ≥ 0.3** — **not** a limb of D-53. It is D-70's pre-committed reading through
     instruction 022 §5.1, whose three-part reference measurement rules that a trained read-out
     clearing 0.5 while the rollout stays at 0.02–0.06 is **not** a pass.

  **All four, at full budget, in one configuration.** Why the rank limbs are not a formality here,
  **over the 30 records at tuning seeds 107, 116 and 119 — the three configurations this probe runs
  on, which is the population the claim is about**: `val_effective_rank` is **below 13 in 18 of the
  30**, with 1.04, 1.05, 1.10, 1.14 and 1.44 among the lowest against a 13-of-128 floor, and
  `val_target_effective_rank` is below floor in **8 of 30**. Widening to every `method=world_model`
  record in the repository it is **35 of 49** and **23 of 49**, so the reading does not depend on the
  cut. A configuration reaching decoder 0.5 and rollout 0.3 **on a rank-1.04 latent** would have
  passed the rule as first written while failing D-53(b) and D-56 — and `tab:collapse`, the table
  this probe feeds, is built on the rank limbs. Eligibility is a conjunction and is checked as one.

  (**The population is named because the first version's was not** — VERIFY's second fix on this
  entry. "33 probe records carrying a `vc_gamma`" selected on a field's *presence in a config*, which
  swept in `lf_cem` and `lf_gfn` records and matches no set a reader would reconstruct. That is
  cycle 37's fault again: **a config declaring a field is not a statement about what the runs
  varied.** The conclusion was if anything understated, which is exactly why it went unchecked.)

  **The illustrative example is withdrawn too**, same family: the rule cited report 041's 0.4374 as an
  instance of "clearing the decoder limb alone". **It cleared no limb** — D-65 says of that grid "it
  clears neither", 0.4374 against 0.5 and 0.1456 against 0.3 — so the example did not instantiate the
  rule it was offered for. Instruction 022 §5.1 carries the ruling without it.

  On a miss the choice between selecting the best model with a stated caveat and reporting the null
  returns to Vincent.
- Paper text to update: eq. (wmloss) and `app:model`'s surrounding text; the one-sentence statement
  of the direct-regressor objection; `docs/PAPER_TODO.md` row 59 if the ablation gains an arm.

## DEV-022 — a residual, normalised predictor step, probed before any selection

**Status:** Approved by: **Vincent, 2026-12-27** (decision card, option A, "Try it, probe at two
seeds first"). Raised by ORCHESTRATOR report 076; the measurement behind it is report 075 / F-14.

**What departs from the pre-registration.** `tab:hparams` fixes the predictor as a 3-layer MLP of
width 256 with GELU, and `step` as `g(z, a)`. Two config flags are added, **both defaulting to
`false`, at which the loss is bit-identical to the published objective**:

* `predictor_residual` — `step` becomes `z + g(z, a)`.
* `predictor_norm` — a `LayerNorm` on the step's output, applied to the **iterate** (`norm(z + g)`),
  not to the update.

**Why.** Measured over all 49 `method=world_model` records (report 075): the rolled-out latent's
effective rank is below the EMA target's in **47 of 49** runs, median ratio **0.486**, and the same
decoder `D` scores a median R² of **0.1807** on a real embedding against **0.0118** on the predicted
latent, worse in **46 of 49**. The encoder builds a representation and the predictor destroys it. A
map iterated T times — 5 on GRN-500, 16 on PushT-2, 50 on Maze2D-2 — with nothing holding its scale
is free to contract, and that is what the records look like. **This is not representation collapse
in the encoder**, whose own rank has median 20.04.

**The decision rule, fixed before the runs** (DEV-021's lesson: an early rule quoted wrongly is an
early rule that has been loosened). Six runs: three arms — residual only, norm only, both — at
configurations **107 and 119**. Each arm is judged on **the same D-53 floor as every other lever, all
four limbs quoted from the rows that rule them**: effective rank of `z_T` ≥ 0.1·d, i.e. ≥ 12.8 at (D-92) 
d = 128, **and** decoder gene-space R² ≥ 0.5 (both D-53(b)); `val_target_effective_rank` ≥ 0.1·d
(D-56); and rollout gene-space R² **strictly above 0.3** (D-64, branch (b): "≤ 0.3 ⇒ not a pass").
**No new floor is introduced and none of these is relaxed.** `latentflow/utils/tuning.py
::esc016_probe_violations` is the code that applies them, and the probe is read through it rather
than through a report's summary.

Beside the floor, and **diagnostic only, not a criterion**: the gap between
`val_source_effective_rank` and `val_effective_rank`, which is the quantity this deviation is meant
to move. It requires report 075's column, so the probe runs after that lands.

**What it costs, stated.** Declaring the two keys in all eleven method files moves
`world_model_kwargs` and therefore `GRN500_KWARGS`, so **a record written after this commit carries
two keys a record written before it does not**. It costs no retraining: `wm_cache.py` already carries
`git_state_at_import()` in the cache key, so every commit invalidates it regardless. The declaration
is not optional — without it `latentflow/utils/config.py` refuses `world_model.predictor_residual=true`
outright, and the probe could not be launched at all.

**If an arm clears the floor**, the draft says plainly that the published architecture did not and
this one did, with the rank measurements beside it; **if none does**, F-14 and F-15 stand as findings
and the contraction goes in the limitations as a diagnosis that was acted on and did not resolve it.

## DEV-023 — a sixth LF method config, which by construction cannot share DEV-008's one world model

**Status:** Approved by: **ORCHESTRATOR, 2026-12-27**. Raised by VERIFY as the required fix on PR #90;
the arm itself is report 077, the finding behind it F-16.

**What departs.** DEV-008 states that "for each (task, seed) the five LF methods share **one** world
model", tuned once in `configs/methods/world_model.yaml` with each method's own sweep varying its
**planner** block alone. `configs/methods/` now holds a **sixth** file matching `lf_*`,
`lf_no_partition.yaml`, and it cannot share that world model: `world_model.partition: false` is the
one thing it changes, and the partition is a world-model field.

**Why the file exists rather than an override.** `tab:cipe`, `tab:ablation` and `tab:perturbseq` each
carry a `Row(..., "lf_no_partition")`, and `scripts/prediction_verdicts.py` wires
`cipe_no_partition` to that key as an input to **P2** — one of the seven pre-registered predictions.
Nothing produced it. An override cannot: `refuse_hand_typed_world_model_overrides` refuses
`world_model.*` on a **planner** sweep because phase 1 is fixed by `selected.json`, and `tab:cipe`'s
cell is a planner metric. **The question is never whether a field can be set, it is whether the sweep
that produces the model a table reads can select it** (VERIFY, on #90).

**What this entry is for, and it is the fault it was written to close.** The exception lived **only in
a test docstring and an exclusion by name** in `tests/test_configs.py`. **That is DEV-020 inverted**:
there a register condition was enforced by nothing; here a register rule has a code-level exception
the register does not know about. DEV-008 is also the entry already corrected once, on 17 December,
because a paper sentence points at it.

**Scope, stated exactly rather than overstated.** `docs/PAPER_TODO.md` row 34's sentence **survives**:
it is scoped to `tab:grn`'s rows and `lf_no_partition` is not among them. What was missing is this
entry and the caption fact, which is now row 78.

**What it does not change.** The five LF methods of DEV-008 still share one world model; this arm is
outside that set, not an amendment to it. Equal treatment holds within the comparison `tab:grn` makes.
`tests/test_configs.py::test_the_no_partition_arm_differs_from_the_shared_block_in_exactly_one_field`
fixes what may differ, as an exact set, so the exclusion is a carve-out and not a hole.

**Not run.** The arm needs its own phase-1 selection whose search space contains `partition: false`;
that is compute nobody has approved, so `tab:cipe`'s row and P2's input stay `\TBD` — as a missing
**run** rather than a missing **arm**.

## DEV-024 — the reward may be taken in latent space, with no decoder on the planner's path

- Item / experiment: the **reward**, so every planner that calls `log_reward` — Main-1, Main-2,
  `tab:grn`, `tab:cipe`, `tab:ablation`, `tab:collapse`, E5, and P1. Flag `world_model.latent_reward`,
  default **false**. ESC-016's first lever; report 078.
- Appendix says: `prop:endpoint`(c) and `ex:bias` are both stated **in measurement space**. The
  reward is `R_hat = exp(-|| M (D z_T - x*) ||^2)`, the variance-aware form subtracts
  `tr(D Sigma_omega D^T)`, and `ex:bias` works the bias through the decoder `D`. D-73's mask `M`
  selects the measurement slots a task scores.
- We do instead, and why: at `latent_reward: true` the reward becomes
  `log R_hat = -|| z_T_hat - sg[f_target(x*)] ||^2`, with `tr(Sigma_omega)` as the variance term —
  **the end-point training term of eq. (wmloss) evaluated at the goal.** The decoder leaves the
  planner's path entirely.

  **The measurement that motivates it is F-14, not a preference.** Over all 49 `method=world_model`
  records the encoder's own representation has median effective rank **20.04** while the rolled-out
  prediction has **5.23**, lower within the same run in **47 of 49** (median ratio 0.486), and the
  same decoder scores median R² **0.1807** on a real embedding against **0.0118** on the predicted
  latent, worse on the prediction in 46 of 49. The planner's reward is the one quantity that reads
  the composition `D rollout(f(o_0), a)`, and that composition is the weakest thing in the model.
  **Nobody asks a published JEPA to decode a rolled-out prediction back to observation space** — we
  ask one thing more than the literature does, and D-71 pays for it with a third decoder term where
  this removes the requirement instead.

- Effect on any number or prediction: **none at the default**, which is bit-identical — asserted in
  `tests/test_latent_reward.py` against an explicit reconstruction of the formula rather than
  against `log_reward` calling itself. At `true` it changes **what the planner ranks**, so it is a
  paper-level change and not a tuning knob:
  - `prop:endpoint`(c) and `ex:bias` must be **restated in latent space**, with `tr(Sigma_omega)`
    in place of `tr(D Sigma_omega D^T)` — the same derivation with the identity for `D`.
  - **It moves the decodability problem rather than removing it.** A latent distance is meaningful
    only where `f` separates measurements that differ, and the decoder R² was the *evidence* for
    that — which is what D-53(b)'s floor is built on. So `val_decoder_r2` and both rank columns stay
    as **diagnostics** under this flag, the floor is neither relaxed nor replaced, and the paper owes
    a sentence on what makes the latent distance meaningful.

    **The direction, which VERIFY supplied and which this entry understated in its own favour.**
    "Moves rather than removes" is right and says nothing about *which way*. F-14 measured the
    rolled-out latent at median effective rank **5.23** against the encoder's **20.04**, so a plan can
    match `f_target(x*)` **inside the rollout's own degenerate subspace** while `D z_T_hat` is nowhere
    near `x*`. **The latent reward is satisfiable in exactly the subspace F-14 shows is collapsed** —
    the planner is then optimising a distance the predictor has already made cheap. That is the
    concrete failure mode this flag must be probed against, and it is why the decoder and rank columns
    are not optional diagnostics but the only thing that would detect it.
  - **It does not generalise across tasks**, so every table produced under it must say which reward
    produced it. See the two refusals below.
  - **`PAPER_TODO` row 26's scope moves with it** (VERIFY's required fix on PR #91). D-39/DEV-004
    points the per-gene division at `app:notation`, `app:impl` and `tab:grn`'s and `tab:cipe`'s
    captions, and under this flag that division is by the **latent width, 128**, where every GRN-500
    config divides by G = 500: **the same plan's reported log-reward differs by 3.906x between the
    two rewards, in the captions row 26 governs.** Rows 79 and 80 do not reach it — 79 is the bound
    and 80 is which reward produced which table — so row 26 is amended rather than a third row added.
    The flag is **not** renamed; see the note on `log_reward_per_gene` below.
- Approved by: **Vincent, 2026-12-27** ("yes I agree go ahead", 16:06 UTC), on ORCHESTRATOR's
  statement of the costs above. The flag was his call rather than ORCHESTRATOR's precisely because
  it restates a proposition.

**What is refused rather than silently degraded, and this is half the item.**
1. **A reward mask.** D-73's `M` indexes *measurement* slots; a latent coordinate is not one and
   there is no correspondence to mask through. A dropped mask would score every slot the task
   ignores and say nothing about it, so `log_reward` and `model_log_reward` both raise.
2. **A task whose `x*` is not an observation.** The flag *encodes* `x*`, so it needs `x*` to be
   something `f` has seen. It holds on **GRN-500**, where `GRNEndPointDataset.batch` sets
   `x_T = o_T` and `measure_dim` is left unset — which is why the main task needs no new machinery.
   It does **not** hold on PushT-2 or pixel Push-T, where `measure_dim = 9` and `x*` is a block
   pose: those need a goal encoder that does not exist, or they keep the measurement-space reward.
   `reward_target` raises on `measure_dim is not None`.
3. The goal is embedded by the **target** encoder, not the online one, for the same reason the
   end-point term is: the reward has to be the training objective evaluated at the goal, and
   `encode` would make it a different quantity whose difference is invisible at convergence.

**Every caller lands on the deep guard, and D-72's reward is refused twice over.** VERIFY traced the
callers on #91: `goal_conditioned_log_reward` (`latentflow/planners/interface.py:180,205`),
`latent_log_reward` (`latentflow/baselines/__init__.py:148`) and `WorldModel.reward` (`:575`) all
reach `log_reward`, so the refusals hold on every path and not only the two that raise by name. The
strength not claimed when this was written: `goal_conditioned_log_reward` builds its mask
**unconditionally**, so under the flag it raises on the mask as well as on `measure_dim` — **D-72's
per-episode goal reward is refused by two independent routes**, which is the shape to prefer, since
either one alone would be a single point of failure for a silent change of quantity.

**One consequence worth stating because it moves `beta`.** `planner.log_reward_per_gene` (D-39)
divides by the width of the vector whose squared norm was taken — the measurement under the decoded
reward, the **latent dimension** under this one. That is one rule, not two, but the flag's *name*
misleads here and is not changed, because it appears in every GRN-500 LF-GFN config and in D-39.

**Not run.** No record has been produced under this flag. Nothing may be read into a table from it
until a decision rule is fixed in a further entry, as DEV-022 does for the residual step, since
choosing a reward after seeing which reward suits the result is `PROTOCOL.md` §5.6's fault.
## DEV-025 — PushT-2's demonstrator becomes a best-of-K search, as GRN-500's expert already is

- Item / experiment: PushT-2's training data, so Main-3's PushT-2 column, `tab:twoagent`'s second
  group, E9 and **P7**. `scripts/gen_pusht2_data.py`, the `goal_directed_fraction` half.
- Appendix says: `app:tasks` describes the data as half uniform and half **"from the expert"**, and
  D-76 mirrors that onto PushT-2 as `envs.pusht.reference_plan` — a single scripted three-phase push
  with **no search**, whose own docstring calls it "a data-coverage device and a calibration probe,
  not an oracle".
- We do instead, and why: the goal-directed half is drawn as a **best-of-K search over perturbed
  reference plans, scored by the true simulator**, K to be fixed in the instruction that orders the
  run. `reference_plan` already takes `epsilon` and an `rng`, and `scripts/diagnose_pusht.py
  --mode sr` already performs exactly this search.

  **The measurement, report 080.** On identical committed constants a best-of-192 search reaches
  **success rate 0.700** with two pushers and **0.000** with one — precisely what D-27 calibrated for
  — while the data the scripted demonstrator generates reaches **0.1905** on its goal-directed half
  and **0.090** overall, with a median block displacement of **0.0058** against the roughly 0.08 that
  success needs. **E9's seventy runs then reproduce the data's modal episode**: median displacement
  0.0042 and a realised end-state distance of 0.1503, the middle of the goal band, i.e. the block
  finishes where it started, which is why no arm separates from the no-op.

  **Two qualifications, both VERIFY's and both load-bearing.** (a) **0.1503 is a derivation, not a
  recorded field**: no E9 record carries an end-state distance, and `sqrt(-median(mean_log_reward))`
  is a distance in the block's units **only because `log_reward_per_gene` is 0.0 in all seventy** --
  and DEV-024 has just made that field's space configurable, so under `latent_reward` the same square
  root is not a distance in the block's units at all. (b) **"No arm separates from the no-op" is a
  fact about these seventy records, not about the method.** This entry's own diagnosis is why: the
  planner was trained on data whose modal episode does not move the block, so the comparison was
  **uninformative about the arm rather than unfavourable to it**, and the paper must not write the
  stronger sentence.

  **Why this is a correction rather than a new licence.** `app:tasks` calls both halves "the expert",
  and **GRN-500's expert is a greedy oracle search over the simulator** (DEV-001). PushT-2's is a
  single scripted attempt. The 0.19-against-0.70 gap is exactly that asymmetry, so this makes the two
  task families' experts the **same kind of object** the appendix already describes them as.
- Effect on any number or prediction: **every PushT-2 number is reproduced from new data**, so
  Main-3's column, `tab:twoagent`'s PushT-2 group and E9's seventy runs are re-run. **No floor,
  threshold, metric, seed set or decision rule moves** — not the success radius, not the goal band,
  not D-53's limbs, not P7's rule. §5.6 is untouched: this changes what the model is **shown**, not
  what counts as succeeding, and the direction was fixed by a calibration record that **predates any
  new data** (`straight_push_sr_T16_f4_d20_k4.3_g0.13-0.17`, committed 2026-12-12).
- **What it does not promise, stated before the runs.** It raises what the model is trained on; it
  does not guarantee the planner clears the radius. **If E9 re-runs at zero on data that succeeds
  50 %, the zero is then about the method rather than the data** — which is a result, and a
  publishable one. The present seventy records cannot answer P7 either way, and that is unchanged.
- **K is fixed at 192 and the perturbation at 0.35, neither of them chosen from this measurement
  — but they are vouched for by two different things, and saying "the record" for both was wrong.**
  **K is in the record**: `config.best_of` reads **192** in
  `straight_push_sr_T16_f4_d20_k4.3_g0.13-0.17/seed_0.json`, committed **2026-12-12**, where the 0.700
  was measured. **The perturbation is not** — 0.35 appears in no record, being a literal at
  `scripts/diagnose_pusht.py:88` inside the search that produced that record. So **the record vouches
  for K and the script for the perturbation**, and the second is the weaker provenance of the two: a
  literal can be edited without any record disagreeing. Choosing K from the new data's success rate is how a
  deviation becomes selection on favourability; the K that was already written down is the one that
  cannot be.
- **The search scores the QUANTISED plan, which is the one design decision not implied by "add a
  search".** The shard stores `quantise(cont)` and the end state `rollout_discrete` reaches from it,
  and `median_quantisation_block_gap` is 0.0579 against a 0.050 radius, so a search optimising the
  continuous plan hands its winner to a quantiser able to push it back out of the goal. Measured over
  forty seeds at K=8, the two scores pick **different** candidates on **21**; at seed 8 the continuous
  winner ends **0.1388** from the goal after quantisation against the quantised winner's **0.0504**.
- **Measured effect on the data, K=1 against K=192 on the same 120 episodes** (report 082): the
  goal-directed half's success rate goes **0.2586 → 0.6552**, against the **0.700** the 2026-12-12
  calibration record measured — so the regenerated data reaches the task's calibrated ceiling, and
  the shortfall that remains is sampling on 58 directed episodes. Overall shard success goes
  **0.1250 → 0.3167**, which is the mixture's ceiling: D-76 draws half the episodes uniformly at
  random and those succeed essentially never, by construction and not by fault.
- Approved by: **Vincent, 2026-12-27** (decision card, "Regenerate with best-of-K search"), as E-5
  required, D-76 mirroring a sentence of `app:tasks`. Put to him with report 080's numbers the same
  day; the search was implemented and measured only after the card was answered, and **K=1 is
  bit-identical to the shards that predate it**, so nothing already generated changes meaning.
- Paper text to update: `app:tasks`'s PushT-2 data paragraph, wherever D-76's mixture is stated, and
  `tab:twoagent`'s caption; `docs/PAPER_TODO.md` row 81 carries the independent quantisation ceiling.

## DEV-026 — DINO-WM is reported as two arms, and "frozen from what" is not tuned

- Item / experiment: M3.5, the DINO-WM row of `tab:robust` (Main-4, pixel Push-T). Also the frozen
  encoder as a change to our own method, adopted by Vincent on 2026-12-28, which this ruling
  unblocks without being the same thing — see "What this is not" below.
- Appendix says: `sec:experiments` places DINO-WM "on pixel tasks only" and `app:impl` says the
  baselines are "re-implemented with our encoder size". The method's central claim is a world model
  on **pre-trained** features, and `app:common` asks for "20 uniformly sampled configurations per
  (method, task)".
- We do instead, and why: **DINOv2 has no analogue at a 64x64x3 -> 128-D `ConvEncoder`**, so
  "pre-trained" has to be read some way, and the two readings are not interchangeable.
  `random_frozen` is the **baseline** and `pretrain_then_freeze` a **separately named second arm**;
  `encoder_init` leaves `search_space`. D-83 carries the reasoning. In short: the warm-up
  reintroduces the collapse this paper is about, so it cannot be the default in a collapse paper;
  and while it sat in the grid the sweep chose the baseline's identity.
- Effect on any number or prediction: **`tab:robust` gains a row rather than changing one.** No
  floor, metric, seed set or prediction moves, and the configuration count is unchanged (1 + 3 = 4
  distinct models either way), so no budget row moves. P1-P7 are untouched: none of them mentions
  DINO-WM.
- **What this is not.** Vincent's frozen-encoder change applies to **our** objective, keeping InfoNCE,
  the variance-covariance term, the EMA target and reconstruction, and varying only whether the
  encoder receives gradient. DINO-WM removes all four. They are different single-variable changes
  and must not be conflated: using `DINOWMWorldModel` on GRN-500 would be a **new baseline row the
  paper never promised**, which is DEV-023's fault exactly. Our change gets its own flag, its own
  register row and its own arm.
- Approved by: ORCHESTRATOR (2026-12-28), report 088. Vincent approved the frozen encoder as a
  method change at 01:08 UTC the same day; this entry rules only how the **baseline** reads.

## DEV-027 — the encoder may be held still, and only against a trainable encoder at vc_gamma = 0

- Item / experiment: our own objective, eq. (wmloss). The frozen arm of `tab:ablation`, and any
  `tab:collapse` cell produced under it.
- Appendix says: `tab:hparams` fixes a trained encoder with the variance-covariance term at
  `vc_gamma`, and `app:model` writes the objective with every term reaching `f`.
- We do instead, and why: `world_model.encoder_frozen`, **default false and bit-identical there**,
  freezes `self.encoder` so only the predictor, the critic and the decoder train. Vincent adopted
  the published-JEPA recipe on 2026-12-28 at 01:08 UTC, on the reasoning that published JEPAs are
  never asked to invert a latent and are scored by a probe on frozen features of real inputs — the
  half of this project that works (F-14).
- Effect on any number or prediction: **none at the default**, and the flag appears nowhere in
  `WorldModel.loss`, which a test asserts — freezing is `requires_grad_(False)` in `__init__` and
  nothing else, so the arm is the same objective with the encoder held still rather than a second
  objective. Under the flag: VICReg leaves the graph entirely and the arm is therefore **refused**
  at any non-zero `vc_gamma` (D-84), `decode_online_eta` is refused, the EMA target tracks a
  constant so D-56's limb reads the initialisation, and `tab:collapse` cells from a frozen run
  carry that sentence. No floor, bar, seed set or prediction moves; no budget row moves until an
  arm is actually queued.
- **What this is not.** It is not DINO-WM (DEV-026), which also removes InfoNCE, the
  variance-covariance term, the EMA target and reconstruction. Here exactly one variable changes:
  whether the encoder receives gradient. And it is not a remedy for collapse — a frozen encoder
  cannot collapse, so a frozen arm that works is the known recipe working.
- Approved by: Vincent (2026-12-28, 01:08 UTC, project chat: "we strictly need them to
  make our paper strong"), on all three published-JEPA changes; implemented by
  ORCHESTRATOR in report 092. **The route is recorded because a genuine approval with no
  route is indistinguishable from an invented one** (instruction 104 section 4).
## DEV-028 — several rollout steps may be supervised, and the data for it does not exist yet

- Item / experiment: our own objective, eq. (wmloss). The multi-step arm of `tab:ablation`.
- Appendix says: eq. (wmloss) supervises the **end point** alone,
  `|| z_T_hat - sg[f_target(o_T)] ||^2`.
- We do instead, and why: `world_model.multistep_eta`, **default 0.0 and bit-identical there**, adds
  `(1/(T-1)) sum_{t=1}^{T-1} || z_t - sg[f_target(o_t)] ||^2`. Vincent adopted the published-JEPA
  recipe on 2026-12-28 at 01:08 UTC; supervising intermediate predictions is what keeps a published
  latent world model's rollout on the data manifold, and F-14 measured that it is the **rollout**,
  not the encoder, that loses the representation here -- rolled-out rank median 5.23 against the
  encoder's 20.04, lower within the same run in 47 of 49.
- Effect on any number or prediction: **none at the default.** D-85 carries the two choices that keep
  it from moving anything else: the sum stops at T-1 so the end point is not reweighted, and one
  rollout feeds both terms.
- **What is NOT done, and must not be read as done.** No shard carries `o_steps`. GRN-500 keeps
  `(o_0, a_0..4, o_5)` and PushT-2 keeps `o_0/plans/o_T/goals`; both simulators pass *through* the
  intermediate states (`rollout_plan`'s per-action loop, `record_every`), so nothing is lost in
  principle and only **regeneration** recovers them. The objective therefore **raises** rather than
  running on end-point data, and `tests/test_multistep.py` asserts that neither corpus's
  `EXPECTED_KEYS` promises the key. Required shape: `(N, T-1, obs_dim)`, the observations at
  t = 1 .. T-1, t = T already being `o_T`. Cost: PushT-2 ~46 CPU-minutes for 6,000 episodes
  (measured, report 082); GRN-500's 413.3 CPU-h were already spent on Fir in December, so its arm
  waits on the 7 January login window rather than on new generation compute.
- **"Both simulators pass through the intermediate states" is true of the SIMULATION and false of
  the code, in opposite ways on the two tasks. Checked in the source rather than carried forward.**
  * GRN-500: `envs/grn.py::rollout_plan` already takes `record_every` and returns a trace of
    `profile(x)`, and at `record_every = MICRO_STEPS` that is exactly one observation per plan
    action -- so `o_steps` is `trace[:-1]` and costs **no extra simulation**, only the arrays. The
    intermediates were therefore discarded for free during the 413.3 CPU-h already spent.
  * PushT-2: `envs/pusht.py::rollout` returns a trace of **`block_pose` alone**, three numbers,
    while the observation is `state.observe(rng, sigma)` -- block pose, pusher poses and noise.
    **So its trace is not `o_t` and the generator cannot emit `o_steps` without the rollout
    retaining the states.** And `observe` draws from the episode generator, so recording per-step
    observations **moves the random stream** and every later episode with it; the flag must either
    draw that noise from a generator of its own or be understood as producing a different corpus,
    which it does anyway since the arm requires regeneration.
- Approved by: Vincent (2026-12-28, 01:08 UTC, project chat: "we strictly need them to
  make our paper strong"), on all three published-JEPA changes; implemented by
  ORCHESTRATOR in report 093. Route recorded for the same reason as DEV-027.

## DEV-029 — "20 uniformly sampled configurations" is above the grid for eight of thirteen methods

- Item / experiment: every tuned cell in every table. Surfaced by BUILD on 2026-12-28 while reading
  instruction 089: SIGReg-WM's sweep returns **8** configurations, not 20.
- Appendix says: `app:common` asks for "20 uniformly sampled configurations per (method, task)".
- We do instead, and why: `sample_configs` draws **without replacement from the product grid**, so
  it returns `min(20, |grid|)`. That is not a cut and no run was thinned -- it is what the search
  spaces hold. **Measured over all thirteen method configs rather than the one that raised it**,
  which is the half that matters:

  | method | search keys | grid |
  |---|---|---|
  | `pldm` | 6 | 2304 |
  | `world_model` | 5 | 144 |
  | `hwm` | 4 | 36 |
  | `latdiff` | 3 | 24 |
  | `sigreg_wm` | 2 | **8** |
  | `dino_wm`, `dino_wm_warmup` | 2 | **6** |
  | `lf_cem`, `lf_gfn`, `lf_gfn_product`, `lf_joint`, `lf_no_partition` | 2 | **4** |
  | `lf_shoot` | 0 | **1, the empty configuration** |

  **Eight of thirteen are under 20**, which is DEV-008's planner-only reading showing up as a
  number: each LF method varies its planner block alone with the shared world model frozen, so its
  grid is small **by construction**. The baselines' grids are the published intervals (D-5).
  Verified at the sampler: `sample_configs(sigreg_wm.search_space, 20, seed) -> 8 distinct`.

  **AMENDED 2026-12-29 (ORCHESTRATOR, instruction 104 §3 / PR #125 `999ceea`; the count re-measured
  on BUILD's flag in report 093). `sigreg_wm` has left the list.** ESC-022's repair adds
  `baseline.bandwidth: [0.1, 1.0, 2.0]`, so its grid is **8 × 3 = 24** and the sweep draws
  **20 of 24**. **Not the first grid to cross the cap** — `pldm` (2304), `world_model` (144),
  `hwm` (36) and `latdiff` (24) were all over it at `160e409`, and `pldm` and `world_model` were
  each swept at 20 on PushT-2, so **the cap has bound on the two largest grids from the start**
  (VERIFY report 142 corrected this claim of mine and F-23's weaker form of it together). What is
  new is narrower: **`sigreg_wm` is the first grid small enough to enumerate that then GREW past
  the cap**, so the first where a count written against the old grid went stale — which is this
  amendment's own subject. Its re-drawn sweep
  is in `results/main3_tune/PushT-2/sigreg_wm/`, twenty records (report 093 §8).

  **And re-measuring the count found the entry wrong about it from the day it was written, which is
  the third membership-versus-count fault in this one entry.** It says *eight of thirteen are under
  20*; **its own table lists nine** — `sigreg_wm` 8, `dino_wm` and `dino_wm_warmup` 6, the five
  four-point LF grids, and `lf_shoot` 1 — **a 1 and not a 0 because an absent `search_space` yields
  exactly one configuration, the empty one** (`sample_configs({}, 20, seed) -> [{}]`), which limb
  (b) above exists to establish and which VERIFY's first reconstruction of this count dropped, as
  both of us did when the entry was written. Recomputed from the config files at `160e409`, the commit
  that introduced this entry: **13 methods, 9 under 20.** Recomputed on today's `main`: **13
  methods, 8 under 20**, now
  `dino_wm, dino_wm_warmup, lf_cem, lf_gfn, lf_gfn_product, lf_joint, lf_no_partition, lf_shoot`.
  So **the sentence was wrong when written and is right today, for a reason that has nothing to do
  with why it was written** — a count that became true while nobody was looking, with a membership
  that changed under it. The table was always the trustworthy half; the prose sentence summarising
  it was not. **What the entry claims now: nine of thirteen were under 20 when this was written,
  eight are today, and `sigreg_wm` is the one that moved.**

  **Two corrections to the sentence that first stated this, both from VERIFY report 122 and both
  about membership rather than count.** (a) *"The five LF planners at 4 each"* is exact in count and
  wrong in membership: `LF_METHODS` is `(lf_gfn, lf_gfn_product, lf_joint, lf_cem, lf_shoot)`,
  identical in `scripts/run.py:121`, `scripts/wm_cache_plan.py:52` and `scripts/budget_plan.py:33`,
  so **`lf_no_partition` is not one of the five and the fifth of the five has no search space at
  all**. (b) `lf_shoot`'s row is **1 and not none** -- `search_space` is absent, and
  `sample_configs({}, 20, seed)` returns `[{}]`, the empty configuration -- which `n_configs`'
  docstring already said and both VERIFY and I wrote down wrongly. So the sweep still runs one
  `lf_shoot` cell; what it does not do is vary anything in it. **The true sentence is sharper than
  the one it replaces: the arm carrying Main-1's ten GRN-500 seeds and the whole random-plan
  comparison was tuned over exactly one configuration, the empty one -- the sweep ran a cell and
  varied nothing in it.** (That closing sentence first read "tuned over no configurations at all",
  which is the claim limb (b) three lines above exists to overturn: it slid from *no search space*
  to *no configurations*, and only the first is true. Corrected on VERIFY report 122's addendum,
  2026-12-28. **The register's own worst case -- an entry contradicting itself, so that either
  reading is citable in good faith** -- and it came from compressing a two-part correction into one
  memorable line.)
- Effect on any number or prediction: **none** -- every run already behaved this way, so no result
  moves and nothing is re-run. What moves is what the paper may **say**: "20 uniformly sampled
  configurations" is false for eight rows, and a referee reading it against a record showing 8 finds
  an unexplained gap. `PAPER_TODO` row 85 sends "up to 20, capped at the product grid" to
  `app:common` with the per-method counts.
- **CORRECTED the same day, report 099 / D-86: the clause below is true of the SUCCESS-RATE floor and
  false of the task.** PushT-2's environment reward is `exp(-||x_T - x*||^2)`, so **`mean_log_reward`
  is a recorded distance to the goal in squared form**, and `mean_log_reward_noop` reads **-0.023048
  at all twenty** of instruction 089's PLDM configurations -- one constant, the same episode set.
  Against it, **8 of the 20 beat their own no-op and 12 do not** (5 of SIGReg-WM's 8 beat it). So the
  floor instruction 089 item 1 was reaching for **exists, in continuous form, and it fails
  configurations** -- which is exactly what the success-rate version cannot do. The clause stands as
  written about `success_rate`; read with this correction, it stops short of the claim it makes about
  the task. What does not change: the **uniform random plan** control still does not exist on PushT-2,
  and a no-op floor is a weaker thing than a random-plan floor whichever quantity it is taken on.
- **PushT-2 has no floor a method can fail, and the register is where that belongs** (VERIFY report
  122; report 095 2 for the full account). Instruction 089 item 1 asked for a trivial floor and
  named a method that does not exist; the withdrawal then answered the gap with `success_rate_noop`,
  which **74 records carry and which reads 0.0 in all 74** -- and 0.0 there is **structural**, since
  a no-op leaves the block where it started and the goal is drawn independently of it. So "we beat
  the no-op" is satisfied by a single success and **no method can fail it**, which measures nothing
  about the methods. The floor that would is the **uniform random plan**: GRN-500 has it
  (report 091, #105) and PushT-2 does not -- `success_rate_random` and `success_rate_uniform` occur
  **0 times** in `results/`. Recorded here rather than ordered as a run, and `tab:twoagent`'s PushT-2
  group may not describe `success_rate_noop` as a baseline a method cleared.
- **Open and NOT answered here: `lf_shoot` has no `search_space` at all.** Whether its planner truly
  has no hyper-parameter of its own, or a block is missing, is a question for whoever owns D-5's
  grids; it is recorded rather than guessed, and it is the one row where the gap might be a defect
  rather than a description.
- **It also moves a budget row, which is the one place a count of configurations is spent rather
  than described.** `docs/BUDGET.md:11-14` prices "the **tuning** sweep, five LF methods" at **65
  runs** and its prose says "each method draws its own 20 configurations". Measured through
  `scripts/budget_plan.py`'s own `n_configs`, the five draw 4, 4, 4, 4 and **1**: **17 runs, not
  65.** The script was right all along -- `n_configs` takes the minimum and its docstring says
  "LF-Shoot has one" -- so what is stale is the table a reader opens, which is the usual direction.
  The row is corrected here rather than recomputed by hand for the other sweeps, since
  `budget_plan.py` regenerates them.
- Approved by: ORCHESTRATOR (2026-12-28), report 095. Raised by BUILD; corrected in membership, in
  `lf_shoot`'s count and in the budget row by VERIFY report 122.

## DEV-030 — HWM and LatDiff are dropped, and every planning-time record either has is a smoke record

- **The deviation.** `app:design` registers HWM and LatDiff as baselines; both are dropped from the
  15 January submission, with cost as the stated reason. Instruction 089's pass rule requires that a
  baseline dropped after its number is seen carries a deviation entry naming that number. This is it.
- **The population, counted by walking every record rather than reading `metrics`.** `plan_seconds_median`
  appears in two places: in `metrics`, and nested at `extra.projection.measured` in the GPU cost
  probes. **HWM has four records, LatDiff three, and all seven are under `results/_smoke/`:**

  | method | s / call | device | commit | record |
  |---|---|---|---|---|
  | HWM | 0.0255 | mps | `51327b5` | `_smoke/baseline-smoke/GRN-40` |
  | HWM | **0.0572** | H100 | `47893f0` | `_smoke/g1-gpu-cost-probe/grn500` |
  | HWM | **0.1031** | MI250X | `5a8bc9e` | `_smoke/lumi-gpu-cost-probe/grn500` |
  | HWM | 0.2508 | mps | `fdc81a2` | `_smoke/wm-share/GRN-60` |
  | LatDiff | 0.0214 | mps | `51327b5` | `_smoke/baseline-smoke/GRN-40` |
  | LatDiff | **0.0227** | MI250X | `5a8bc9e` | `_smoke/lumi-gpu-cost-probe/grn500` |
  | LatDiff | 0.0355 | mps | `51327b5` | `_smoke/baseline-smoke2/GRN-40` |

  **Three of the seven are on the full `grn500` task, not a reduced one.** Smoke-size and
  reduced-task are different claims and must not be collapsed into one sentence.
- **The pairing to use is the LUMI cost probe, on the task the paper is about.** Nine methods, every
  record on one MI250X, eight of nine at `5a8bc9e`: HWM 0.1031, SIGReg-WM 0.0627, LatDiff 0.0227,
  LF-CEM 0.0106, PLDM 0.0083, LF-Joint 0.0041, LF-GFN 0.0039, LF-GFN-(x) 0.0029, **LF-Shoot 0.0021**.
  So **HWM is 49.1× LF-Shoot and LatDiff 10.8×, both halves at one commit on one device on the full
  task.** The GRN-60 pairing (0.2508 against 0.0027, **92.9×**, both `mps` at `fdc81a2`) is matched
  too but on the toy graph, and it is the weaker evidence of the two.
- **The caveat that stays, in its corrected form.** Each probe cell is a **per-call median over five
  evaluation episodes at one seed, with no interval** — `projection_basis` reads "per-step cost
  measured over 500 phase-1 and 100 phase-2 steps and 5 episodes" and `measured.episodes` is 5. Thin,
  but **measured**, and not one call: `is_projection: true` is true of the record's **GPU-hour
  outputs**, which are scaled from this basis, and not of the 0.1031 itself. A caption saying
  otherwise would discount a measured 49.1× to nothing, which is the error in the direction that
  costs us the result. (My first version of this bullet said one call and cited `is_projection`;
  VERIFY raised it and then corrected its own form of it.) The ratio is attributed to that probe and
  is never stated as a property of the methods.
- **Why SIGReg-WM is kept at 29.9× while LatDiff goes at 10.8×, which the cost reason alone cannot
  explain.** Speed does not separate them and is not the criterion: SIGReg-WM is the baseline **built
  to prevent the collapse this paper measures**, so it is the one that can falsify the finding, and
  that is why it is paid for. ESC-022 is the open question about whether our implementation of it can
  do that job; the drop rule is about cost, and this row says so rather than letting it read as
  arbitrary.
- **Two figures withdrawn.** Instruction 089 §1's **146×** (1.90 s against 0.013) is in no record.
  And 0.2508 must not be paired with LF-Shoot's full-budget 0.0021 for **119×**: that crosses
  provenance, and it is the attractive error because it uses the better-sampled denominator and so
  reads as the more careful number.
- **Effect on any number or prediction: none.** No HWM or LatDiff row was ever going to be populated.
  What moves is what the paper may say about why they are absent. `PAPER_TODO` row 88 carries it.
- **This entry's first version undercounted, and the mechanism is worth keeping.** It said two records
  each, all on the 60-gene graph, and 93× as the only matched pairing. The selector read `metrics`
  alone, so the three probe records — including the best evidence, on the full task — were invisible,
  and the error pointed at the weaker claim. **A quantity can live outside `metrics` in a record that
  still carries it**; walk the record. (VERIFY report 132.)
- Approved by: ORCHESTRATOR (2026-12-28), report 101. Raised by BUILD, report 090; counts, tasks and
  the LUMI pairing corrected by VERIFY report 132.

## DEV-031 — PushT-2 records one array it already computes, so the selection's estimand is checkable

- **The deviation.** Instruction 058 §3 bars adding a field, flag or arm. This authorises exactly
  one field: the per-episode `log_reward` array on PushT-2 evaluation records, written under
  `extra.per_episode.log_reward`. Nothing else is added, and the authorisation does not extend to any
  other task, quantity or record path.
- **Why it is needed, and it is not convenience.** D-86 rules that PushT-2's selection tie-break is
  `mean_log_reward`, maximised. D-44's distance/log-reward equivalence is **the mean of −d² against
  the mean of d**, and those order differently whenever per-episode variance differs across
  configurations — on GRN-500 that never mattered; here the sweep spans **6.73e-4** across twenty
  configurations at one seed each, so it could decide the whole selection. **No committed PushT-2
  record can answer which ordering holds, at any later date, without re-running:** `extra.episodes`
  is four scalars (`n`, `noise`, `seed`, `set`) and there is no `per_episode` block at all.
- **What changes and what does not.** `latentflow/eval/pusht2.py:328` already appends `log_reward`
  for every episode and `:341` already returns it as an array; `:346`/`:351` reduce it with
  `np.mean` and the array is discarded. **So this changes what is written and not what is computed,
  and no measured quantity moves.** `latentflow/envs/pusht.py:389-391` is `-||Δ||²` exactly, so the
  per-episode distance is `sqrt(-log_reward)` — recording this one array makes **both** estimands
  derivable and is the reason no distance field is added.
- **What it does not repair.** The 48 tuning records already written are untouched and cannot be
  repaired, so **the squared-versus-unsquared question stays unanswerable for the tuning sweep and
  becomes answerable for the ten-seed finals.** Any report citing this entry says both halves; the
  tie-break's caveat in D-86 stands for the sweep that selected the configuration.
- **Pass rule.** A PushT-2 record written after the change carries one value per episode, and
  `mean_log_reward` recomputed from that array equals the recorded scalar to floating-point
  tolerance. The existing corpus is unchanged.
- Raised by: ORCHESTRATOR, instruction 104 §2, on the requester's instruction-098 report.
- Approved by: ORCHESTRATOR (2026-12-29), instruction 104 §2. **Not put to the requester**, because
  it adds no arm, changes no pre-registered quantity and moves no measured number — it records one
  array that the evaluation already computes and throws away. If a reading of E-5 makes it his call,
  it is an approval to obtain and not one to assume; nothing in this entry may be read as his.

## DEV-032 — Push-T-2 is planned closed-loop, because our open-loop protocol cannot be solved at all

- **The deviation.** `app:design`'s Push-T-2 evaluation commits to **one 16-step plan executed blind**.
  Instruction 111 replaces the planner with the one every published pipeline uses: **receding-horizon
  planning with discrete CEM** — execute 2 sub-actions, observe, replan. **The metric is untouched**
  (success at radius 0.05) and **the proposals stay blind uniform**, so no demonstration device enters
  anywhere. Settings are frozen in instruction 111 §3 on the true simulator, before any learned model
  is scored, and are identical for every method.
- **Why it is needed, and it is not convenience.** Measured by ORCHESTRATOR on 2026-12-31 in a
  container that runs the simulator, all with the **true simulator** as the scorer and blind uniform
  proposals: open-loop random best-of-128 **0.000**, best-of-1000 **0.000**, **open-loop CEM 0.000**
  at three seeds through `evaluate_pusht2`, receding horizon with a random scorer 0.020, and
  **receding horizon + CEM 0.650** (0.667 / 0.633). **Replanning is the missing ingredient, not CEM:**
  we already have CEM in LF-CEM, whose 60 records sit at zero, and open-loop CEM scores zero *with a
  perfect model*, which clears those 60 records of any model-side fault. The gain is the algorithm and
  not the budget — the light closed-loop setting spent 6,912 imagined sub-steps an episode against
  best-of-1000's 16,000.
- **What changes and what does not.** One harness addition: `evaluate_pusht2`'s
  `plan_fn(ep) -> (horizon, n_pushers)` contract **cannot express a closed-loop planner**, so a
  closed-loop entry point is added beside it and the open-loop path is left untouched. **The open-loop
  column is still produced and still reported for every arm** (RULES R7); dropping it would be choosing
  the evaluation after seeing the result. D-53(b), D-56 and D-64 are untouched and ranking usefully
  grants no eligibility.
- **What it does not repair.** The 130 existing Push-T-2 records keep their zeros, which are now
  *explained* rather than reinterpreted. **No learned model has been run under this planner**: 0.650 is
  the perfect-model figure and does not show that ours or any baseline rises above zero.
- **Supersedes this entry's own first version**, which changed the *proposal distribution* to
  perturbations of the demonstration plan (floor 0.0217, ceiling 0.380). The planner fix is better on
  three counts: 65 points of range instead of 36, blind proposals so the "ordering near-expert plans"
  caveat disappears, and a protocol the published literature uses.
- **Pass rule.** Fixed in instruction 111 §6 before any model was scored: exceed the floor at **every**
  seed, paired on episode, intervals reported, no magnitude threshold.
- Approved by: the requester, 2026-12-31 01:06 UTC, their own words — "look how other pipeline and
  article has done it and do similar but integrating in our methodology ... find out what others are
  doing and transfer to ours" — following their 2026-12-30 23:08 UTC direction to change the
  experiments. Put to them because E-5 covers a change to how a prediction is tested.

## DEV-033 — GRN-500 searches the whole action space at each step, because the width is the obstacle

- Approved by: the requester, 2026-12-31 02:40 UTC, on a decision card — question "Change the gene
  task's planner to search all 501 actions each step?", option taken **"Search all 501 each step"**,
  whose stated consequence was "The model does what the oracle does at a thousandth of the cost. Range
  becomes 0.61 instead of 0.10. Needs the LUMI hours." Put to them because E-5 covers a change to how a
  prediction is tested, and **put to them separately from DEV-032**: their 01:06 and 01:27 UTC messages
  approved instruction 111's Push-T planner change, and section 1 below shows this is a different change
  on a different cause, so those words did not carry. This entry was first filed carrying an explicit
  **NOT YET APPROVED** bullet naming those messages as the words that did *not* carry (commit
  `eb5339f`), so the DEV-031 fault was avoided here rather than committed and caught.
- **The deviation.** `app:design`'s GRN-500 evaluation scores **one whole five-step plan** chosen up
  front. Instruction 112 would replace the planner with the structure the committed greedy oracle
  already uses: at each step, score **all 501 candidate next actions** from the re-observed cell
  population, take the argmax, apply it, integrate. **The metric, reward, graph, targets and episode
  construction are untouched**, settings are frozen in instruction 112 section 3, and the open-loop
  entry point stays.
- **Why it would be needed, and why it is NOT instruction 111 repeated.** The obvious move was to copy
  Push-T's receding-horizon fix. A paired budget-matched control measured by ORCHESTRATOR on
  2026-12-31 rules that out: eight episodes, one graph, one target, the same start states, **96
  one-step integrations an arm**, blind whole-plan best-of-32 gives a ratio of **1.0906** with 0 of 8
  episodes below doing nothing, while **step-by-step with 32 candidates a step gives 1.0469** with 2 of
  8 — a gain of 0.045. The oracle's **0.6276** comes instead from searching **all 501 actions at every
  step**, at 2,505 integrations, **26 times the budget**. **So the two tasks fail for different
  reasons: Push-T's obstacle is the horizon and GRN-500's is the width of the action space.** Had this
  not been measured, cluster time would have gone to the wrong change.
- **Provenance, stated because it bounds those rows.** The three probe rows are this session's own, in
  its own container, **at horizon 3** with a held-out-profile target; the oracle figure is a committed
  median over 1,000 records **at horizon 5**. **The probe rows are paired with each other and their
  levels do not transfer**, so they establish the ordering and the attribution under a fixed budget and
  nothing about a level. Instruction 112 section 1 forbids quoting 1.0469 beside 0.6276 as though one
  instrument produced both.
- **The ladder is committed, not made for the occasion.** Floor **1.2362** (`random_plan`, n=10) and
  ceiling **0.6276** (`greedy_oracle`, n=1000), both at horizon 5, selector
  `metrics.distance_ratio_to_start` over non-smoke roots deduplicated by real path. **Range 0.61,
  against the blind ladder's 0.10 at 32 times the budget.** LF-Shoot is ours and is **not** pooled into
  the floor; pooling gives 1.2337 over 21 records and puts our own method inside the median it is
  judged against.
- **What it would not repair.** The existing gene-task records keep their numbers, now explained rather
  than reinterpreted. **No learned model has been run under this planner.** 0.6276 is the oracle's
  figure and does not show that any arm of ours or any baseline beats the floor.
- **Pass rule, TIGHTENED 2026-12-31 before any arm ran (F-31, instruction 112 section 2a).** The
  original rule was "median below the floor of 1.2362". **A constant five-gene plan consulting no state
  reaches the greedy oracle's own level at a five-hundredth of its cost** — 0.5977 at `eval_seed`
  12345 with `split=None`, and **0.6536 on the validation construction against that graph seed's own
  oracle figure of 0.6548** — so clearing 1.2362 means nothing. **An arm now passes only below the
  constant policy recomputed on its OWN construction**, never a number carried across constructions:
  those two differ by 0.056, enough that an arm at 0.62 would beat every comparator on its own
  construction and fail a hard 0.5977 bar. Changed before any arm was built, which is the only time a
  pass rule may be touched (D-89). **It is strictly harder than the 1.2362 it replaces, and section 5
  states plainly that it can let an arm pass that the stray 0.5977 would have failed** — those are not
  the same comparison and the entry should not read as though they were.
- **Do not quote the oracle's 0.5285–0.7133 as its uncertainty.** Each oracle record holds **two**
  episodes and the 1,000 records span **ten graph seeds**, 100 each, so that range is mostly
  between-environment spread over two-episode means. Per seed the figure runs 0.5742 to 0.6588 with
  each seed's own interval about ±0.004; pooled per episode it is **0.6221 over 2,000 episodes, below
  1.0 in 2,000 of 2,000** (F-31, VERIFY report 161).
