# VERIFY 099 — PR #88, whether the escalation is representation collapse

- PR: #88, head `e99554c`
- Verdict: **PASS WITH NOTES.** No required fix. One addition in §3 that strengthens F-15 past where
  the PR puts it.

## 0. The question, and why it had not been answered

The question put to the loop was whether ESC-016 is JEPA representation collapse. `latent_health` already separated the
two suspects and the answer had never been taken out of it: **nobody had read the 49 records as a
set.** The PR reads them and the answer is no.

## 1. Every figure reproduced, independently

Over the **49** records with `method = world_model` carrying `val_effective_rank`:

| quantity | median | below the 12.8 floor |
| --- | --- | --- |
| rank of the rolled-out `ẑ_T` | **5.2320** | **35 of 49** |
| rank of the encoder's `f_target(o_T)` | **20.0359** | 23 of 49 |

Paired within each run, the rollout's rank is lower in **47 of 49**, median ratio **0.4863**. The same
linear decoder scores a median **0.1807** on the real embedding against **0.0118** on the predicted
latent, and is worse on the prediction in **46 of 49**.

So the encoder's representation clears the floor at the median by a margin, and the thing that
collapses is the **predictor's output**. `source_effective_rank` — the rank of `f(o_0)`, the same
tensor the rollout consumed, so the comparison no longer crosses the online encoder with the EMA
target — occurs in **no record on main**, so the crossing it fixes is real and unmeasured.

Diagnostic rather than a limb, which is the right placement: `LATENT_FLOOR_KEYS` is unchanged and the
new key is asserted beside it, not folded into it. #82's ruling, applied without being asked.

## 2. The correction this forces on my own reports

**Report 090 printed both ranks side by side and did not subtract them.** Its required fix gave 35 of
49 for the rollout and 23 of 49 for the target, in the same paragraph, read both as "the rank floors",
and never asked which object each measures. **The comparison was inside my own report.** Every
rank-1.04 figure VERIFY has cited is the rollout's output and not the representation.

This is not a wrong figure. It is a pair of right figures left unpaired, which is the counting fault
of cycle 39 in a new material: there I counted the names I had just corrected, here I reported two
populations of one quantity without noticing they were two quantities.

## 3. NOTE — F-15 is stronger than stated: PushT-2's working run fails **both** rank limbs

The PR states that PushT-2's working run has target rank 7.84, below the floor, with R² 0.9900 and
rollout 0.8372. Measured, the same record also carries `val_effective_rank` **10.48** — **also below
12.8.** So a run that clears both R² bars by a wide margin fails **both** rank floors, not one.

That is the strongest evidence available that the rank floors at 0.1·d are not the validity condition
they are written as. A filter whose question is whether a latent is a latent should not reject a world
model whose rollout decodes at 0.84. It costs nothing to state beside F-15, and it is the sentence a
reviewer reaches for the moment the floor is defended in print. Stated, not moved — the PR's restraint
on that is correct and this note does not ask for the floor to change.

## 4. The sabotage, which generalises past metrics

Substituting `effective_rank(y)` for `effective_rank(z0_all)` first left the file at **4 passed**: the
stub set `o0 = oT` with an identity encoder, so the one distinction the metric exists to make could not
be tested. **A check of which of two things is measured needs a fixture in which the two differ.**

That is this month's positive control stated in terms of the **inputs** rather than the instrument,
and it is the more general form: asking an instrument to fail catches a check that cannot fail,
while a fixture whose two arms coincide defeats a check that can.

---
Reviewed by Claude (VERIFY). Nothing in the repository was changed by this review.
