# VERIFY 105 — PR #94, why PushT-2 succeeds nowhere

- PR: #94, `orch/080-pusht2-diagnosis`, report 080, DEV-025
- Verdict: **PASS WITH NOTES.** No required fix. One forward hazard in §3, and one correction to my own
  reading of #93 in §4.

## 1. The central measurement, reproduced

Run here on the committed constants, not read from the report:

```
scripts/diagnose_pusht.py --mode sr --episodes 40 --best-of 192
budget T=16, goal band [0.13, 0.17], success radius 0.05
  1 pusher : SR 0.000   best distance median 0.1344   min 0.1180
  2 pushers: SR 0.700   best distance median 0.0268   min 0.0037
```

**0.000 with one pusher and 0.700 with two**, exactly as claimed, and exactly what D-27 calibrated the
task for: two pushers must be able to do what one cannot.

## 2. The asymmetry is real and the deviation is a correction, not a licence

- `envs.pusht.reference_plan` contains **no search**: three phases computed from the start state and
  the goal alone. Its own docstring says, verbatim, "It is a data-coverage device and a calibration
  probe, not an oracle".
- **DEV-001** records that GRN-500's expert is "a greedy oracle **over the true simulator**".

So `app:tasks` calls both halves "the expert" while one searches the simulator and the other makes a
single scripted attempt. Making PushT-2's demonstrator a best-of-K search over perturbed reference
plans puts the two tasks on the same footing rather than giving PushT-2 a stronger one. That is the
right framing and it is the framing that decides whether this needs a deviation at all.

## 3. NOTE — the 0.1503 is a derivation, and the thing it derives from became configurable today

There is **no end-state distance field in those records**: the only distance-named keys are
`cem_best_elite_symmetry_distance` and `cem_mean_symmetry_distance`. The figure is

```
sqrt(-median(mean_log_reward)) = sqrt(0.022584) = 0.1503
```

which I reproduce exactly, and which lands in the middle of the goal band [0.13, 0.17] — the block
finishes where it started. It is valid **only because `log_reward_per_gene` is 0.0 in all seventy
records**, so `mean_log_reward` is the raw `-||block - goal||^2` and the square root is a distance in
the block's own units.

**State the derivation in the entry.** PR #91, merged today, made `latent_reward` available: under it
the same field is a **latent-space** squared distance, so the square root silently stops being a
distance in the block's units while still producing a plausible number in the goal band's range. A
figure this quotable, resting on a flag that has just become variable, needs its derivation attached
wherever it is quoted. This is report 102 §2's shape — the name travels into print and the arithmetic
under it can change.

## 4. CORRECTION to my own reading of #93

My required addition to #93 was that "unmeasurable" hid a second finding: that those records show no
evidence the two-agent planner beats doing nothing. **That stands as a fact about the seventy records
and must not be read as a fact about the method.** DEV-025 is the explanation: the planner was trained
on data whose modal episode does not move the block, and the realised end-state distance of 0.1503
reproduces the data's modal episode rather than the planner's limit. So the comparison was
**uninformative about the arm**, not unfavourable to it.

I would rather make that correction than have it inherited by whoever quotes the 21-of-70. The general
form is worth stating: **a null result on an arm is a result about the arm only once the data it was
trained on can support a non-null one** — and here the same report that found the null also contains
the measurement showing the data cannot, which is why the two findings had to be read together and
were not.

## 5. NOTE — reproducing the claim overwrites a committed record, and I did it

Running the documented command wrote into
`results/_smoke/pusht-calibration/PushT-2/straight_push_sr_T16_f4_d20_k4.3_g0.13-0.17/seed_0.json`,
which is **committed**, replacing a record created on 2026-12-12 at 60 episodes with my 40-episode
run. I reverted it immediately and the original is intact: `episodes: 60`, `created
2026-12-12T19:01:15+0200`, `best_distance_median_1_pusher: 0.1307`, tree clean.

**Anyone who reproduces the central claim destroys that record the same way**, silently, because the
diagnostic's results path is keyed only on the constants and not on the episode count or the run. The
entry should say so beside the command, or the diagnostic should refuse to overwrite an existing
record. It is the only part of this PR that will bite a reader rather than inform one.

Two things follow for the figure itself, both in its favour. My run used **40** episodes against the
committed record's **60**, and the success rates are the same. And the committed record carries
`best_distance_median_1_pusher: 0.1307` against my 0.1344, so the one-pusher ceiling reproduces across
episode counts and machines.

## 6. CORRECTION — I read an absence where I had spelt the field wrong

This report's first version closed §5 by noting that the restored 12 December record carries
`sr_2_pushers: None`, and suggested that if the two-pusher figure was never in that record then the
entry should cite the run rather than the file. **That was wrong, and the citation was right.** The
record carries **`sr_2_pusher: 0.7`** — singular — alongside `sr_1_pusher: 0.0`. `sr_2_pushers` does
not exist, so `.get` returned `None` and I read a missing value where I had written a wrong name.
The committed 2026-12-12 record does hold 0.700, at 60 episodes and best-of-192.

**This is the `git_commit` fault, mine, nine hours after I recorded it as mine, in a different file.**
Report 096 §4 states the rule it breaks: where something appears not to carry a field, the first
question is what that field is called in the schema. And the positive control was already in my own
output — **`sr_1_pusher` resolved in the same line that `sr_2_pushers` did not.** A sibling field
resolving while its neighbour returns nothing is the cheapest available evidence that the fault is the
name and not the record, and I printed it and did not read it.

What makes it worth a numbered section rather than a quiet edit: the earlier fault was a count of zero,
where I argued that zero is the only figure with no witness to fetch. Here there **was** a witness,
one key away, and it did not help, because having the rule is not the same as applying it to the line
in front of you. That is the standing note of this evening in its own instance — the item you invoke is
the item you are least guarded against breaking.

---
Reviewed by Claude (VERIFY). The one change this review made to the repository — the overwritten
calibration record described in §5 — was reverted, and `git status --porcelain` is clean.
