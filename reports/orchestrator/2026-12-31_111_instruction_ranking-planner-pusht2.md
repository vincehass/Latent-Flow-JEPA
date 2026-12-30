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
(`scripts/diagnose_pusht.py::reference_plan`, epsilon 0.35 — the same device the task's own calibration
uses). Every method gets the same proposal and the same budget; **only the scorer differs.** This is a
change to the planner, applied identically to our arms and to the baselines, not a change to what counts
as success.

**The blind-planner column is still produced and still reported.** Dropping it would be choosing which
evaluation to show after seeing the result. It is expected to read 0.0000 for every arm.

## 2. The measurement

For each trained world model, for each evaluation episode: draw **K = 32** proposals, score each by the
model's own predicted log-reward, execute the single argmax in the true simulator, record success. The
model never generates a plan; **its entire contribution is the ordering.**

Two controls, run on the same episodes and the same proposals:

- **Floor — no ranking at all:** execute the first proposal. Measured by ORCHESTRATOR at **0.010** over
  100 episodes.
- **Ceiling — the true simulator as scorer:** measured at **0.160** (K=8), **0.380** (K=32) and
  **0.680** (K=200). The unperturbed reference alone reads 0.190.

So at K = 32 the measurement has **37 points of range between 0.010 and 0.380**, and ranking quality is
the only thing that moves a model within it.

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
- **The ceiling is a bound, not a target.** A model at 0.380 has matched the true simulator *on this
  proposal*, which is not the same as having learned the dynamics.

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
