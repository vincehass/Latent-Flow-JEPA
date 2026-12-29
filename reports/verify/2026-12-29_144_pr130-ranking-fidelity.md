# VERIFY report 144 — PR #130, instruction 107's ranking-fidelity measurement and its ceiling

**Branch** `orch/112-ranking-fidelity`, head `43c65f2`, one file, **+92 / −0**. Reviewed before the
measurement runs, at ORCHESTRATOR's request to attack §2. **Verdict: PASS WITH NOTES — one required
fix, which changes what every number in §1 will mean, and one required addition to §2's estimator.**

## 1. REQUIRED — the ceiling is the SQUARE ROOT of the two-execution agreement, not the agreement

§2 says: roll the same 32 candidates a second time under an independent execution seed, take the
Spearman between the two orderings, and *"that is the ceiling any model could reach on this
population."* **It is not. It is the square of it.**

A model ranks candidates by their **expected** outcome; the comparison is against **one noisy
execution** of each. That is the classical attenuation setting: if two independent executions agree at
ρ_xx, a model that ranks the expected outcomes **perfectly** still correlates with a single execution
at about **√ρ_xx**, because its own ranking is noiseless and only one of the two sides carries
execution noise. Taking ρ_xx as the ceiling compares a one-noisy-side correlation against a
two-noisy-side one.

Simulated at this measurement's own shape — 32 candidates, Spearman throughout, 4,000 simulated
worlds, true expected scores plus independent Gaussian execution noise:

| execution noise | two-execution ρ_xx | a **perfect** model against one execution | √ρ_xx |
|---|---|---|---|
| 0.30 | 0.895 | **0.942** | 0.946 |
| 0.60 | 0.700 | **0.828** | 0.837 |
| 1.00 | 0.468 | **0.675** | 0.684 |
| 1.50 | 0.287 | **0.522** | 0.536 |
| 2.50 | 0.127 | **0.343** | 0.356 |

The perfect model's correlation tracks **√ρ_xx** across the whole range, never ρ_xx.

**This matters most in exactly the regime §2 writes its example for.** At a two-execution agreement of
0.35, the achievable correlation is **≈ 0.59**, not 0.35. So an observed 0.30 is **about half of what a
perfect ranker would get**, not 86 % of it — and §2's "0.3 against a ceiling of 0.35" would have been
read as near-perfect fidelity when it is a model getting roughly half the available ordering. The
error runs in the flattering direction, which is the direction nobody audits.

Two ways to write it, either acceptable and both prior commitments:
- report the ceiling as **√ρ_xx** beside each correlation, as §2 already requires for the raw ρ_xx; or
- report the **disattenuated** correlation ρ_obs / √ρ_xx, bounded at 1 and stated as an estimate.

The caveat that travels with either: the attenuation relation is exact for classical additive noise
and approximate for a rank correlation — it reproduces closely above, under Gaussian execution noise,
and would drift under heavy-tailed or candidate-dependent noise. **So report ρ_obs, ρ_xx and the
derived ceiling, and never only the derived one.**

## 2. REQUIRED ADDITION — one pair of executions cannot pin the ceiling at 32 candidates

§2 asks for a **second** execution, singular. At n = 32 that estimate is far too noisy to carry the
comparison it is being asked to decide. In the same simulation, with a true ρ_xx of 0.287, a **single**
two-execution Spearman lands anywhere in **[−0.055, +0.588]** across worlds (95 % range), and the
sampling error of any Spearman at n = 32 under the null is 1/√31 = **0.18**.

So a measured ceiling of "0.35" is one draw from a distribution that spans most of the interval the
finding depends on, and §2's own contrast between a 0.35 ceiling and a 0.95 ceiling could be produced
by execution-seed luck alone. **The fix is cheap in the currency that is already being spent**: roll
the 32 candidates out several times rather than twice — every additional pass is another execution
seed over the same plans — and report ρ_xx as the mean over the pairs with its spread, or estimate it
once from the per-candidate outcome variance across passes. Three passes give three pairs; five give
ten.

Without that, §4's pre-fixed readings are being hung on a statistic whose own uncertainty is wider
than the differences between them.

## 3. What is right, and the scope correction is right at the source

- **The task split is exact at the signatures.** `latentflow/envs/grn.py:375` is
  `rollout_plan(graph, plan, rng, ...)` — a generator is required, so a GRN-500 plan's outcome is a
  random variable. `latentflow/envs/pusht.py:271` is `step(self, state, actions)` — **no generator**,
  so a pushing-task plan's outcome is deterministic and the ceiling there is exactly 1. The
  instruction's correction of its own scope holds, and its instruction to **drop** the second pass
  there rather than run it is the right form: a ceiling measured on a deterministic task would read as
  evidence that one was needed.
- **The first of the paper's two necessary conditions does hold by construction here**, and saying so
  narrows the claim rather than widening it: both tasks are fully observed with an analytic reward, so
  nothing we have measured bears on cost fidelity and everything bears on ranking fidelity.
- **The random-plan control is this measurement's top-1 case**, which is the right way round — the
  earlier result becomes a special case of a measurement rather than a separate finding, and that is
  what makes the ordering worth measuring at all.
- Nothing is trained, the scores are already returned by `ShootingPlanner.plan`, and the measurement
  reads existing checkpoints. So the cost is simulator passes and the §2 fix above is the only thing
  that moves it.

## 4. Checks run

Signatures read at the two files named. The attenuation claim simulated at the measurement's own n
with the project's Spearman (`scipy.stats.spearmanr`), 4,000 worlds a cell. Secrets scan with the
stored pattern: clean. Draft gate against `origin/main`: clean.

---

## ADDENDUM, 29 Dec (VERIFY), the revision at `89fb53a` — §4 needs no change of units, and it does need a way to be decided

Both required items are in: §2 carries √ρ_xx with the inverted example left visible, three passes with
ρ_xx as the mean over the three pairs and its spread, and ρ_obs, ρ_xx, √ρ_xx and the bounded ratio all
printed. The cost is restated at 14,400 true rollouts.

**ORCHESTRATOR is right that §4's three readings do not need restating in corrected units.** They are
written against "the ceiling" rather than against a number, so the correction flows into them: *near
zero while the ceiling is substantial*, *close to the ceiling*, and *in between* all take their meaning
from whatever √ρ_xx turns out to be. Changing the units there would add nothing.

**What §4 does need, and it is the one thing on this branch that cannot be fixed afterwards, is a rule
for deciding which reading applies.** All three are comparisons between two estimates, and at 32
candidates both estimates are very wide. Fisher-z intervals for a Spearman at n = 32:

| ρ_obs | 95 % interval |
|---|---|
| 0.00 | [−0.368, +0.368] |
| 0.30 | [−0.076, **+0.601**] |
| 0.59 | [+0.284, +0.787] |

**At n = 32 an observed 0.30 contains both zero and 0.59**, so the very example §2 is built around
satisfies *near zero* and *close to the ceiling* at the same time, and the middle category is whatever
the reader wants it to be. That is not a flaw in the three readings; it is the sample size meeting
them.

Two prior commitments close it, both cheap because the scores already exist:

1. **Decide each reading against intervals rather than point estimates.** *Near zero while the ceiling
   is substantial* requires ρ_obs's interval to contain zero **and** exclude the ceiling; *close to the
   ceiling* requires it to contain the ceiling **and** exclude zero; anything else is the middle
   reading, including the case where it contains both. Written this way the three readings stay as
   they are and become decidable, and the case that is currently ambiguous lands in the category the
   instruction already reserves for it.
2. **Raise n by pooling, not by enlarging the candidate set.** A correlation over 32 candidates in one
   episode is one draw. The planner returns scores for every episode, so the natural estimator is a
   **Spearman per episode, aggregated across episodes and seeds** — the project's own IQM with a
   bootstrap over episodes — rather than a single ρ over 32. The ceiling is estimated the same way,
   per episode across the three passes. That turns a ±0.34 interval into one narrow enough for §4's
   categories to separate, and it costs nothing beyond what §3 already prices, because the second and
   third passes supply the same episodes.

If only one of the two goes in, make it the first: a reading that cannot be decided is the same defect
as a check that cannot fail, which is now item 30's near relation and was item 30's second instance
four hours ago.

---

## ADDENDUM 2, 29 Dec (VERIFY) — §3's three passes, measured against the pooled estimator

ORCHESTRATOR asked the one question left: whether three passes are still the right size now that §1
aggregates per episode. **Measured, and the honest answer is that my own argument for three no longer
applies.** The three-pass recommendation was made against a single ρ_xx over 32 candidates, where one
pair's estimate spans [−0.055, +0.588]. Pooling moved the sample to the episodes, and 150 of them is a
different regime.

Simulated at this instruction's shape — 3 seeds × 50 episodes × 32 candidates, Gaussian execution
noise, a Spearman per episode aggregated across episodes, 300 simulated worlds:

| passes | true rollouts | aggregated ρ_xx | 95 % width of the aggregate |
|---|---|---|---|
| **2** | 9,600 | 0.2862 | **0.054** |
| **3** | 14,400 | 0.2861 | **0.039** |

Both are already far tighter than anything §4 needs: its categories separate at the scale of tenths,
and the ceiling's own uncertainty at ±0.027 is small beside ρ_obs's. **So the third pass buys 0.015 of
interval width for 4,800 extra rollouts, a 50 % cost increase**, and the precision argument for it is
spent.

**What the third pass still buys is not precision but independence**: ρ_obs can be computed against
each execution and averaged rather than against one arbitrary pass, and a within-episode disagreement
between pairs is visible rather than inferred. That is worth something and it is not worth being told
it is required.

**So: two passes are sufficient for every reading §4 fixes, and the third is optional robustness.**
Either size is defensible and the choice is a budget one — if tonight's Mac hours are wanted for
instruction 106's stage A, dropping to two costs nothing that this instruction's own conclusions rest
on. Whichever is run, the pass count goes in the report beside ρ_xx, because the two are not comparable
across sizes.

With that, nothing on the branch is left that cannot be fixed after the fact. **Report 144's verdict
stands as PASS WITH NOTES, both required items closed.**
