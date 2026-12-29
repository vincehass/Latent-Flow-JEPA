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
  candidates, **computed per episode and then aggregated across episodes and seeds** with this
  project's own trimmed mean and a bootstrap over episodes. This is condition (II) as a number.
  **A single ρ over 32 candidates in one episode is one draw and its interval is useless**: at
  n = 32 a Fisher-z interval around ρ = 0.30 runs from −0.076 to +0.601. The planner returns scores
  on every episode, so the episodes are the sample and n rises without touching the candidate set.
  The ceiling of §2 is estimated the same way, per episode and then aggregated.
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

So measure it — and the first version of this section got the arithmetic of it wrong in the
direction that flattered us, so the corrected form is below with the error kept visible.

Roll the same 32 candidates out under **three** independent execution seeds. Each pair of passes
gives a Spearman between two independent true orderings; three passes give three pairs. Report
**ρ_xx as the mean over those pairs, with its spread.**

**The ceiling is √ρ_xx, not ρ_xx.** The model ranks *expected* outcomes and is compared against
*one* execution, so noise enters one side only; the two-execution agreement has it on both. That is
the classical attenuation relation, and VERIFY simulated it at exactly this shape — 32 candidates,
Spearman, 4,000 worlds — where a **perfect** ranker scores 0.942, 0.828, 0.675, 0.522 and 0.343
against ρ_xx of 0.895, 0.700, 0.468, 0.287 and 0.127, tracking √ρ_xx (0.946, 0.837, 0.684, 0.536,
0.356) across the range.

**So the example this section used to carry inverts.** I wrote that an observed 0.30 against a
ceiling of 0.35 was a near-optimal ranker. At a measured ρ_xx of 0.35 the achievable value is about
**0.59**, so an observed 0.30 is roughly **half** the available ordering, not 86 % of it. The error
made our model look better than it is, which is the direction nobody audits.

Report, for every correlation: **ρ_obs, ρ_xx, √ρ_xx, and the ratio ρ_obs/√ρ_xx bounded at 1.**
Print the raw two rather than the ratio alone, because the attenuation relation is exact for
additive noise and only approximate for a rank correlation, and a reader must be able to redo it.

**And three passes are a minimum, not a nicety.** At a true ρ_xx of 0.287 a single two-execution
Spearman lands anywhere in [−0.055, +0.588] across worlds, and any Spearman at n = 32 carries a
null sampling error of 0.18 — so a one-pair ceiling could be execution-seed luck rather than a
property of the task, and the whole contrast this section exists for would rest on it.

This triples the simulator cost of the measurement and it is not optional **on this task**.

**And the scope is exactly this task, which is why §1 runs on GRN-500.** `rollout_plan` requires a
random generator, so a plan's outcome there is a random variable. `PushTEnv.step` and its rollouts
take **no** generator, and that task's noise is on the observation while the reward is read from
the true state, so a plan's outcome on the pushing task is **deterministic and its ceiling is
exactly 1**. If this measurement is ever extended there, the second pass is pointless and must be
dropped rather than run; and no sentence of ours may imply that a correlation published on a
deterministic task needed a ceiling.

## 3. Size, and what it costs

Three seeds, 50 evaluation episodes each, 32 candidates, executed three times: **14,400 true rollouts**.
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

**And each reading is decided against intervals, not against point estimates, because otherwise two
of the three can be true at once.** At n = 32 the interval around ρ_obs = 0.30 contains both zero
and the corrected ceiling of 0.59, so the example §2 is built around would satisfy *near zero* and
*close to the ceiling* simultaneously and the reader would pick. So:

- *Near zero while the ceiling is substantial* requires ρ_obs's interval to **contain zero and
  exclude the ceiling**.
- *Close to the ceiling* requires it to **contain the ceiling and exclude zero**.
- **Everything else is the middle reading, including an interval containing both**, which is what an
  underpowered measurement looks like and must not be reported as either of the other two.

This is why §1 aggregates over episodes rather than enlarging the candidate set: it is what makes
the three readings decidable at all. **A reading that cannot be decided is the same defect as a
check that cannot fail**, which is PROTOCOL item 30's near relation and was its second instance
earlier today.
- **No claim about the method follows from this instruction under any outcome**, and no figure from
  it enters a results table until it has been reviewed.

## 5. What to report

Per seed: the three quantities of §1 as aggregates over episodes with their bootstrap intervals,
the §2 ceiling aggregated the same way, the number of episodes, the measured wall,
and the execution seeds used for the three independent passes, with the three pairwise ρ_xx values. Then the pooled figures with bootstrap
intervals, and a plain statement of which of §4's three cases the result falls into.

Flag rather than write: the register rows for this are ORCHESTRATOR's.
