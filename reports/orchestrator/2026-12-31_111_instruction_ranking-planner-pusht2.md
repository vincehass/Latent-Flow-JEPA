# Instruction 111 — the Push-T-2 evaluation that can separate world models

Supersedes instruction 109's queue position, on the requester's decision card of 2026-12-30 23:25 UTC
("Fold 109 into 111"). 109's six variants still run; they are scored under two planners instead of one.

## 0. Why 109 is not run as written

Instruction 109 trains six variants on the main Push-T-2 task and scores them with the blind planner.
**That evaluation cannot separate a perfect world model from a collapsed one.** Measured by ORCHESTRATOR
on 2026-12-30 in its own container, which runs the simulator:

| search regime | model | success |
|---|---|---|
| blind uniform plans, best of 1000 | **true simulator** | **0.0000** |
| blind uniform plans, best of 128–500 | LF-CEM, LF-GFN, PLDM, SIGReg-WM (130 records) | **0.0000** |
| no-op | — | 0.0000 |

The mechanism is arithmetic: **the block must travel 0.100 arena widths to succeed, and the best of 200
uniform plans moves it 0.023** (max observed 0.064, in any direction). A blind search over joint
velocity commands essentially never produces reach-then-push, so the zeros measure the search space and
not the model. Any number of further blind-planner runs would add records and no information.

**The checkpoint cache key carries the git sha** (`latentflow/utils/wm_cache.py:124`), so models trained
under 109 cannot be served to a run on this instruction's commit. Running both trains the same six
variants twice, which is why they are folded.

## 1. What changes, and what deliberately does not

**The metric does not change.** Success remains "block within 0.05 of the goal", exactly as
`app:metrics` defines it. **What changes is the planner's proposal distribution**, from uniform samples
to perturbations of the analytic reference plan already in the repository
(`latentflow/envs/pusht.py:452`, `reference_plan`, epsilon 0.35 — the device the task's own calibration
uses). Every method gets the same proposal and the same budget; **only the scorer differs.**

**Every proposal is quantised before it is scored, and this is not a detail.** `evaluate_pusht2`
contracts for integer grid indices (`latentflow/eval/pusht2.py:316` checks the shape, `:322` the range)
and `reference_plan` returns a continuous `(T, n_pushers, 2)` plan, so a planner that hands it over
unquantised **stops the run on episode 0**. Beyond the crash, `scripts/gen_pusht2_data.py:70-78`
already settles which space the score lives in: the shard stores `quantise(cont)` and
`median_quantisation_block_gap` is **0.0579 against a success radius of 0.050**, so a search that
optimises the continuous plan hands its winner to a quantiser able to push it back out of the goal.
**Both the proposal and the executed plan are `quantise(reference_plan(...))`.** This is a
change to the planner, applied identically to our arms and to the baselines, not a change to what counts
as success.

**The blind-planner column is still produced and still reported.** Dropping it would be choosing which
evaluation to show after seeing the result. It is expected to read 0.0000 for every arm.

## 2. The measurement

For each trained world model, for each evaluation episode: draw **K = 32** proposals, score each by the
model's own predicted log-reward, execute the single argmax in the true simulator, record success. The
model never generates a plan; **its entire contribution is the ordering.**

Two controls, run on the same episodes and the same proposals:

- **Floor — no ranking at all:** the expected success of a single proposal. Estimated over **all 9,300
  perturbed proposals** of the ceiling pass rather than from first draws alone, which is a free ×32 in
  precision on rollouts already paid for: **0.0217, CI [0.0188, 0.0247]**. First draws alone give 0.017
  over 300 episodes, inside that interval.
- **Ceiling — the true simulator as scorer:** **0.150** (K=8) and **0.380** (K=32), over three eval seeds
  × 100 episodes (K=32 per seed: 0.330 / 0.440 / 0.370). The unperturbed reference alone reads **0.167**
  (0.160 / 0.170 / 0.170).

**The pool is the 32 perturbed draws and excludes the unperturbed reference**, deliberately: with the
reference in the pool a model could score 0.167 by always choosing candidate 0, which is not ranking.
The reference is reported beside the ladder, not inside it.

So at K = 32 the measurement has **about 36 points of range between 0.022 and 0.380**, and ranking
quality is the only thing that moves a model within it.

**The ceiling was measured twice, independently, and the earlier disagreement is settled.** VERIFY's
first quantised pass read 0.303; re-measured on the same episode construction it reads **0.360** pooled
(0.350 / 0.390 / 0.340) against this instruction's **0.380** (0.330 / 0.440 / 0.370), each over 300
episodes, which is inside the sampling error of either. The cause of the original gap was **neither the
quantisation nor the pool**: it was drawing the 100 episodes off one sequential generator instead of
`make_rng(eval_seed, EPISODE_TAG, i)` per episode — the same distribution, a different sample, worth ten
points at n = 100. **The episode set is part of the quantity**, so every figure here is measured on
`make_pusht2_episodes(env, eval_seed, 100)` at eval seeds 0, 1 and 2, and the reference column
reproduces across both instruments exactly (0.160 / 0.170 / 0.170), which is what identified the cause.
The floors agree to the third decimal: **0.0217 over 9,300 proposals, CI [0.0188, 0.0247]** here against
**0.0208 over 9,600, CI [0.0180, 0.0237]** there.

**What still differs between the two passes is the proposal draws themselves**, and nothing reconciles
that because both are valid samples of the same proposal distribution. So **the arm recomputes its own
floor and ceiling on its own draws** rather than citing either figure; the numbers above fix the design,
not the comparison.

**A convention worth stating because the repository sets the opposite one:**
`scripts/gen_pusht2_data.py:78` makes candidate 0 the *unperturbed* plan for the data generator, so a
reader of that file will expect the same here. It is deliberately not the same — the ranking pool is the
32 perturbed draws only.

## 3. The pass rule, fixed before any model is scored (D-89)

Primary quantity: **success rate under reference-proposal ranking at K = 32**, per seed, against the two
controls computed on that seed's own episodes and proposals.

- **A model ranks usefully** if its success exceeds the **floor control at every seed**. No magnitude
  threshold; report the paired differences and their interval.
- **A model beats a baseline** if its success exceeds that baseline's **at every seed, paired on
  episode**. Report the per-seed differences, never a pooled rate alone.
- **Ranking usefully is not eligibility.** D-53(b), D-56 and D-64 are untouched and nothing here grants
  selection.
- **A result at or below the floor is reported as a failure to rank**, not as a planner failure, because
  the proposal is shared and the planner is fixed.
- **The ceiling is a bound, not a target.** A model at the ceiling has matched the true simulator *on
  this proposal*, which is not the same as having learned the dynamics.
- **No sentence may say that a model plans.** `reference_plan` is the device that generated the
  behaviour data, so the proposals are near-expert by construction and every claim here is about
  **ordering near-expert plans**, nothing more. A table or caption that implies otherwise is wrong even
  if its number is right.
- **Both columns come from one commit.** `latentflow/utils/wm_cache.py:124` puts the git sha in the
  checkpoint key, so a blind-planner column and a ranking column written at different commits are not
  the same model and may not share a row.

## 4. What each outcome means, written before the run

- **Every arm at the floor:** the predictor's ordering carries no usable information on this task, which
  would make F-14's localisation a result about planning rather than only about decodability.
- **Our arms above the floor and above both baselines:** the predicted advantage, and the first
  comparison in this project with room to move. It supports the diagnosis directly: the baselines are
  encoder-side regularisers and do not charge the predictor for discarding decoder-relevant directions.
- **Baselines above our arms:** the diagnosis is wrong in its ordering, and that goes in the paper.
- **Everything at the ceiling:** the proposal is too easy and K must fall; check against the 0.190 that
  the unperturbed reference alone achieves.

## 5. Deviation

This changes the planner that `app:design` implies for Push-T-2 and therefore needs a `docs/DEVIATIONS.md`
entry with its route. The route is the requester's own words of 2026-12-30 23:08 UTC — "is it a problem
from experiments if so lets change the experiments and define experiments that likely will work ... you
choose as long as we backed them with strong theory and good performance" — together with their decision
card of 23:25 UTC. **The pass rule above was written before any model was scored under the new planner,
and the floor and ceiling were measured without reference to which method wins.**
