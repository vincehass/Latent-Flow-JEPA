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

Roll the same 32 candidates out under **two** independent execution seeds, giving one pair of
independent true orderings per episode. Report **ρ_xx aggregated over episodes exactly as §1
aggregates ρ_obs**, with its bootstrap interval, **and print the number of passes beside it**,
because a ρ_xx from two passes and one from three are not comparable figures.

**Two, not the three this section first demanded, and the correction is VERIFY's against its own
earlier advice.** Three passes were recommended when the sample was 32 candidates in one episode,
where a single pair spans [−0.055, +0.588]. §1's pooling moved the sample to the episodes, and at
150 episodes the regime is different: simulated at this instruction's shape over 300 worlds, two
passes give an aggregated ρ_xx of 0.2862 with a 95 % width of **0.054** and three give 0.2861 with
**0.039**. §4's categories separate at the scale of tenths, so **the third pass buys 0.015 of width
for 4,800 rollouts** — half again the cost for precision already sufficient. **Compute ρ_obs
against each of the two executions and average**, rather than against one arbitrarily chosen pass;
that is most of what a third pass was for.

A third pass is permitted if the laptop is otherwise idle and buys a little independence. It is not
required, and **nothing §4 decides rests on it**.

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

**What is not optional is that the ceiling is estimated over episodes rather than from one.** At a
true ρ_xx of 0.287 a single episode's two-execution Spearman lands anywhere in [−0.055, +0.588],
and any Spearman at n = 32 carries a null sampling error of 0.18, so a ceiling taken from one
episode would be execution-seed luck rather than a property of the task — and the whole contrast
this section exists for would rest on it.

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
and the execution seeds used, **the number of passes**, and ρ_obs against each execution as well as their average. Then the pooled figures with bootstrap
intervals, and a plain statement of which of §4's three cases the result falls into.

Flag rather than write: the register rows for this are ORCHESTRATOR's.

---

## 6. Amendment, 29 December 21:57 UTC, on BUILD's two findings before the run

BUILD reported two facts while building the script, both before any measurement. Neither stops the
instruction and both change what it may say, so they are written in before the run rather than
noted after it.

### 6.1 The model is retrained, so the measurement is about a model and not about those records

**The LF-Shoot checkpoints are gone**, and could not have matched today in any case because the
cache key carries the commit. So phase 1 is retrained at the same seed and the same chosen
configuration, and `mps` embedding backward is nondeterministic, so the retrained weights need not
be bit-identical to the ones that produced the evaluation records.

The scientific question is unaffected: *does a model trained this way rank plans the way the world
does* is answered by a model trained this way. **What is affected is the gluing.** §1 justified the
seed choice by saying the episodes would be the ones the existing random-plan control was measured
on, so the two results would sit on the same population. The episodes still are. **The model is
not.** So:

- **No sentence may attribute this instruction's ranking number to the run that produced the
  random-plan control**, in the report or in the paper. The two are the same recipe at the same
  seed, not the same model.
- **Report a substitution check — and the fields I first named for it do not exist.** I asked for
  `val_decoder_r2_rollout`, `val_decoder_r2` and `val_effective_rank`. **No `lf_shoot` record
  carries any of the three, at any level**; the eleven GRN-500 ones carry `distance_*`,
  `log_reward_*`, `train_end_point`, `val_end_point`, `val_end_point_relative`, `wm_steps` and
  `wm_train_seconds`. Read from the key list, not from a `.get`, which would have printed three
  pairs of nothing. The fingerprint those records *do* carry is better: **`extra.wm_history_tail`'s
  final `decoder`, `end_point`, `info_nce`, `vc` and `total` at step 19,999**, with the end-point
  read-outs beside them.
- **"Close" is a rule, and the records calibrate it.** Across the ten seeds the quantities differ
  enormously in how much they discriminate: `distance_ratio_to_start` spans 1.2157–1.2907
  (**1.06×**) and the tail `decoder` 491.8–534.1, while `val_end_point` spans **3.72×**,
  `train_end_point` **4.14×** and `val_end_point_relative` **39.7×**. **So the rule goes on the
  tight quantities and the loose ones are reported beside it without a bar**: the retrained seed
  passes if its `distance_ratio_to_start` and its tail `decoder` fall inside the seed-to-seed
  spread, which is as close as two runs of this recipe ever are. If they do not, **the retrained
  model is a different model and the report says that instead** — itself worth knowing, because it
  would mean the recipe does not reproduce at a fixed seed on this hardware.

The substitution check costs nothing: every field it reads is written by the run either way.

### 6.2 Fifty of a hundred episodes, accepted, and named as what it is

The records carry **100 episodes a seed** and §3 asked for 50. Running 50 is right and BUILD should
proceed: §1's precision comes from pooling across episodes, and at 150 episodes the ceiling's
interval was already about 0.054 where §4's categories separate at the scale of tenths. Doubling
the rollouts to narrow something already ample would be spending an hour of a night that stage B is
using.

**But it is a prefix subset of the population the control was measured on, and must be called
that.** Not "the episodes the control was measured on". VERIFY checked why that wording is exactly
right rather than merely cautious: `episodes.py:136-140` builds episode *i* from
`make_rng(eval_seed, "grn-episode", i)`, **index alone**, so the first fifty are **bit-identical**
to the first fifty of the hundred.

**And one addition, free, which VERIFY found and which matters more than it sounds: recompute the
control on the same fifty.** The records carry 100-length `per_episode` arrays, so this costs no
rollouts at all. Fifty against a hundred moves the median distance ratio by up to **0.0123** at one
seed, median 0.0012 — and **the planner-versus-random advantage this whole line of work rests on is
about 0.005.** Comparing a fifty-episode number against a hundred-episode one would therefore put a
bookkeeping difference *inside* the effect. Every control figure quoted beside this measurement is
recomputed on the same fifty indices.

### 6.3 The cost figure in §3 is now the smaller half

§3 priced 9,600 true rollouts and nothing else. **Retraining three seeds of phase 1 is roughly 25
minutes and is the larger share.** Report both separately — the retraining wall and the rollout
wall — rather than one total, for the same reason every other cost in this project is reported as
components: a total cannot say which half moved.
