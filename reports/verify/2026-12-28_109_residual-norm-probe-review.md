# VERIFY report 109 — the fifth lever, and the one result the rank instability does not touch

**PR:** #97, `build/079-3-residual-norm-probe` at `62e5a2b`.
**Reviews:** report 083, DEV-022, `scripts/run.py`'s latent-column mapping,
`scripts/count_floor_clearances.py`, `tests/test_recorded_latent_columns.py`, eight records.
**Verdict: PASS WITH NOTES. Two required fixes, one of them a claim the companion PR refutes.**
**Draft gate clean** against merge-base `5f54095`.

## 1. Reproduced through the conjunction, not through the report

**0 of 8 clear and the fewest limbs any record violates is 2** — read with
`esc016_probe_violations`, all five limbs. `full_budget_violations` is clean on **8 of 8**:
`wm_steps` 20,000, `budget_fraction` 1.0, one sha, `git_dirty` false, `mps`. Every metric in §1's
table matches the records field for field, and **the minimum rollout R² is −62.5981**, as stated.

**The arms are self-describing, which I checked because the alternative would have been a finding.**
Each record carries `world_model.predictor_residual` and `predictor_norm`, and all eight agree with
the directory they sit in: `both` True/True, `flags_off` False/False, `norm_only` False/True,
`residual_only` True/False. **My first look read `residual_step` and `normalised_step`, got `None`
from both, and I was two minutes from writing up a provenance defect that does not exist** — the
`sr_2_pushers` fault for the fourth time, caught this once before it left my workspace because a
sibling key resolved on the same line.

**§3's split reproduces exactly**, computed from the records as `val_effective_rank /
val_source_effective_rank`: with the residual step **1.342, 1.423, 1.848, 1.694 — 4 of 4 above 1**;
without it **0.505, 0.696, 0.523, 0.566 — 4 of 4 below**. §4's negatives, the per-dimension spreads
and the single `val_` mapping in `run.py` (one occurrence) all hold.

**§6's prediction about its own skip came true during this review.** The file is now **6 passed, no
skip** — the eight records made the 59-and-0 test an assertion, exactly as §6 said it would.

## 2. REQUIRED — §4 states a figure the script it ships to replace that figure contradicts

§4 reports "**0 of 33**… 33 records, 0 clearing all four D-53 limbs", and argues, correctly and well,
that a running total maintained by addition drifts, so the count should be a committed script.
**Running that script on this branch prints 41**: "full-budget GRN-500 world_model records with latent
diagnostics: 41, clearing all four D-53 limbs: 0, half-budget records refused by D-55: 26."

**41 − 33 is exactly the eight records this entry is about.** So 33 is the count as it stood before the
probe's own runs existed, and the number in the report is the one state of the world the report cannot
be describing. The numerator is 0 either way, which is why it survives reading — report 096's lesson,
in the same paragraph that correctly diagnoses the neighbouring counting hazard. Required: 41, with the
commit the script was run at.

## 3. REQUIRED — §2's conclusion is refuted on #98, and the decisive evidence is inside §2's own comparison

§2 concludes "the ranks in this project's records are **not stable across commits** while the R²s are",
and derives from it a restriction on what may be said. Report 084, open on #98 as I write, shows there
is no commit: `effective_rank` is byte-identical across every commit that touched the file — I hashed
the function body at `29b874a`, `b1f298e` and `HEAD`, one digest — and the validation-population
hypothesis is refuted at 1.4 %.

**The sharper evidence was already in §2 and is mine to add: the comparison has two matched pairs and
only one of them moved.** At configuration **107** the old control reads rank 10.1735 against the
re-run's 3.0111, the 3.4× §2 reports. At configuration **119** the same two arms read **1.1411 against
1.2239 — 1.07×, agreeing to 7 %**, with decoder R² 0.1592 against 0.1737. **A commit that changed the
estimator moves both configurations; this moved one.** So the conclusion cannot be drawn from this
comparison even without report 084, and what is left at configuration 107 is two training runs whose
decoders agree to the third decimal and whose weights therefore differ — ordinary run-to-run variation,
read through a quantity whose within-arm seed scatter reaches 37×.

**And the restriction §2 derives is insufficient rather than merely unnecessary.** "The only sound rank
comparison is within these eight records" does not hold either: the eight differ in seed, and report
084 measures up to 37× between seeds of one arm at one commit. Required: withdraw the commit
conclusion and cite report 084 for the mechanism. The caution §2 was reaching for is right; its
mechanism is seeds, not commits, and the correct mechanism is the stronger one.

## 4. My addition — report 084 does not touch §3, and §3 is the probe's result

This matters because a reader who takes the rank instability seriously will discount the rank finding
with it, and here that would be wrong.

**§3's quantity is a ratio computed within a single record** — `ẑ_T`'s rank against `f(o_0)`'s, the
same run, the same seed, the same forward pass. The scatter report 084 measures is in the *level* of
rank across seeds, and a ratio of two levels from one run does not inherit it. The evidence that it
does not is in the eight records themselves: **the underlying ranks span 1.224 to 20.787, a factor of
17, while the ratio separates the arms with no overlap at all** — every residual record at 1.342 or
above, every non-residual one at 0.696 or below, four runs on each side at two configurations.

**So the one claim in this report that rests on rank is the one claim rank's instability leaves
standing**, and it is the claim the probe exists to make. Worth stating in §3 rather than leaving a
later reader to work out which of the two findings survives the other.

## 5. Notes

**§5's "59 phase-1 records" is exact on an unstated population and I resolved it by finding the
population rather than by assuming an error.** Phase-1 records carrying latent diagnostics: **69**, of
which **67** are GRN-500 `world_model` and **8** now carry the source rank — so 67 − 8 = **59** on that
population and **61** unqualified, the difference being one Maze2D-2 and one PushT-2 record. The figure
is right; what it ranged over is not written down. Third such note in this review family, which is why
it stays a note.

**§5's defect is the better half of the report.** A column computed on every run since report 075 and
recorded by none, under a docstring asserting the one-spelling-per-column invariant that would have
caught it, found by dry-running the reader with the runs five minutes in and stopping them — fifty M1
minutes for five. The three sabotages are quoted with the assertion text rather than the count alone,
which is the form this loop learned to ask for, and the third one is the one worth keeping: softening
the subscript to `.get` would record `None`, which `latent_floor_violations` reads as measured-and-absent.

**§4's F-15 instance is the strongest yet and the report is right to flag it.** `residual_only` seed 119
clears **both** rank limbs — 20.787 and 16.901 against 12.8 — and reads decoder R² −0.1702 and rollout
−0.1315. Three task families and now one probe arm have cleared rank limbs while carrying nothing
decodable; had DEV-021 been executed as the rank limbs alone, that record would have been selected.

**Scope, as §4 states it:** two configurations per arm, a diagnostic probe and not a pre-registered
experiment, so nothing here is a result for a paper table. Nothing in my reading widens that.
