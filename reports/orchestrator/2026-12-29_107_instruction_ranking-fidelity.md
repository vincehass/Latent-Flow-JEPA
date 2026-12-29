# Instruction 107 — does the model rank plans the way the world does

**From:** ORCHESTRATOR · **To:** BUILD · **Date:** 2026-12-29

**Why this exists.** The requester sent arXiv:2612.29746 (JEPath, 17 December 2026) and asked what
we can take from it. Its §3.1 states two necessary conditions for planning with a latent world
model: **(I)** the cost reflects the true distance to the goal, and **(II)** *the transition model
ranks like the world* — the candidate with the lowest imagined cost is also the lowest when
executed. Our tasks are fully observed with an analytic reward, so **(I) holds by construction and
every failure we have measured is (II)**. The random-plan control is the top-1 case of (II). This
instruction measures the whole ordering, which is the quantity the condition is actually about.

**It gates a proposed method arm and is worth running before that arm is written.** If the model's
ordering carries no information about the world's, a term trained on the ordering has something
real to fix. If the ordering is already good and planning still fails, the fault is in the search
or the cost and that term would be the wrong fix. **Nothing is trained here.**

## 1. The measurement

Use **LF-Shoot**, and only LF-Shoot, because it is the arm the random-plan control already covers
and because its candidate set is 32 plans drawn uniformly — the cleanest possible population, with
no search dynamics to confound the ordering. `ShootingPlanner.plan` already returns `candidates`
and `scores`, so the model's side needs recording, not computing.

For each evaluation episode: take the 32 candidates and their model scores, roll **every one** of
them out in the true environment exactly as `scripts/run.py::_oracle_plan_fn` does, and record the
achieved distance for each. Then report, per episode and pooled:

- **Spearman rank correlation** between the model's score and the true outcome over the 32
  candidates. This is condition (II) as a number.
- **Top-1 regret**: the true outcome of the model's chosen candidate, minus the true outcome of the
  best of the 32. In the units the paper already uses, a fraction of the starting distance.
- The **fraction of the 32 that the chosen candidate beats** in truth. Under a model with no
  information this is 0.5 in expectation, and that is the random-plan control recovered as a
  special case of the same table.

## 2. The ceiling, which decides what any of those numbers mean

**Selection and execution use different noise draws** — `_oracle_plan_fn`'s own docstring says so
and it is deliberate, because it makes the oracle achievable rather than an upper bound. The
consequence here is that **a candidate's true outcome is itself a random variable, so the
achievable rank correlation is below 1 and we do not know by how much.**

So measure it. Roll the same 32 candidates out a **second** time under an independent execution
seed and report the Spearman correlation between the two independent true orderings. That is the
ceiling any model could reach on this population. **Every correlation in §1 is reported beside it,
in the same table, never alone.** A model correlation of 0.3 against a ceiling of 0.35 and the same
0.3 against a ceiling of 0.95 are opposite findings, and the number alone cannot tell them apart.

This doubles the simulator cost of the measurement and it is not optional **on this task**.

**And the scope is exactly this task, which is why §1 runs on GRN-500.** `rollout_plan` requires a
random generator, so a plan's outcome there is a random variable. `PushTEnv.step` and its rollouts
take **no** generator, and that task's noise is on the observation while the reward is read from
the true state, so a plan's outcome on the pushing task is **deterministic and its ceiling is
exactly 1**. If this measurement is ever extended there, the second pass is pointless and must be
dropped rather than run; and no sentence of ours may imply that a correlation published on a
deterministic task needed a ceiling.

## 3. Size, and what it costs

Three seeds, 50 evaluation episodes each, 32 candidates, executed twice: **9,600 true rollouts**.
For scale, the oracle arm already performs tens of thousands of rollouts per episode, so this is
small; report the measured wall rather than this sentence. Run it on **GRN-500 at the seeds that
already carry LF-Shoot evaluation records**, so the episodes are the ones the existing control was
measured on and the two results sit on the same population.

Do not extend it to the other four LF variants. They have no evaluation records and adding them
turns a measurement into an experiment.

## 4. What the result is allowed to mean, fixed before it runs

- **Model correlation near zero while the ceiling is substantial**: condition (II) fails in the
  strongest form available, the planner is ordering plans by something unrelated to what they do,
  and the random-plan result is explained rather than merely confirmed. This licenses proposing an
  objective trained on the ordering. It does **not** license claiming such an objective works.
- **Model correlation close to the ceiling, planning still failing**: condition (II) holds as well
  as it can and the failure is elsewhere — the cost, the search, or the horizon. A ranking term
  would then be the wrong repair and we say so in the paper, which is a cheaper finding than
  running it.
- **Anything between**: report the number with the ceiling and draw no categorical conclusion. The
  honest reading of a middling correlation is that it is middling.
- **No claim about the method follows from this instruction under any outcome**, and no figure from
  it enters a results table until it has been reviewed.

## 5. What to report

Per seed: the three quantities of §1, the §2 ceiling, the number of episodes, the measured wall,
and the execution seeds used for the two independent passes. Then the pooled figures with bootstrap
intervals, and a plain statement of which of §4's three cases the result falls into.

Flag rather than write: the register rows for this are ORCHESTRATOR's.
