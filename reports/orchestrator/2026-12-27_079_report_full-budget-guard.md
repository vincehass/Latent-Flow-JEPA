# ORCHESTRATOR report 079 — the budget limb nothing was checking, and the corrected probe command

**Date:** 2026-12-27 · **Item:** ESC-016, DEV-021's adoption rule · **Branch:** `orch/079-full-budget-guard`
Based on `origin/main` (`b4c41ca`), independent of the #88 / #90 / #91 stack.

## 1. What happened

BUILD's first six rollout-decoder probe runs trained **10,000 steps, not 20,000**, and said so
itself. `configs/base.yaml` sets `protocol.tuning_budget_fraction: 0.5`, and `scripts/run.py:1038-42`
applies that fraction **after** any `--wm-steps` override — deliberately, *"so that a pilot's budget
is halved too rather than ignored."* So the obvious command line for a probe at a sampled
configuration halves it silently, and **no flag on the runner changes that.** DEV-021 requires all
four limbs **at full budget**, which is D-55, so a half-budget record cannot be read against the rule
at all.

**Verified in the code before writing any of this**, not taken from the report: the fraction is read
at `scripts/run.py:898`, `configs/base.yaml:9` is `0.5`, and the scaling at `:1038-1042` sits after
the override with the reason in a comment above it.

## 2. Why the record would not have told either of us

| | `extra.tune.budget_fraction` | `extra.tune.wm_steps` | `config.train.steps` | last step trained |
|---|---|---|---|---|
| report 041's probe (9 records) | 1.0 | 20,000 | **20000** | 19,999 |
| this probe's first six | 0.5 | 10,000 | **20000** | 9,999 |

**`config.train.steps` reads 20000 in both.** It is the budget *configured*; what ran is
`extra.tune.wm_steps`, and the evidence it ran is the last `step` in `wm_history_tail`. A reader
comparing `train.steps` across the two sets — the obvious comparison — sees one budget where there
are two. **This is item 15 a register up: a record states the budget it was configured with beside
metrics produced at the budget it ran, and nothing in the record says they differ.**

BUILD caught it from **wall time**, not from the record: 266 s a run against GRN-500's measured
23.628 s per thousand steps is 13.3 s, and **a run twice as fast as its own task's measured rate has
not found a speed-up.** That is the right instrument and it is worth naming — the line
`phase 1: 10000 steps` was in the run's own output throughout.

**And the budget is not a detail on this measurement.** Report 035 §2 re-ran three configurations at
full budget with nothing else changed: rank(`z_T`) moved **2.03 → 14.54** at configuration 7 and
3.66 → 4.17 at 19, decoder R² 0.2383 → 0.2800, rollout R² 0.0156 → 0.0584. Two of those crossings are
across a floor limb. So a half-budget probe does not even err in a known direction.

## 3. The corrected probe command — what BUILD must run

Report 076 §5 specifies the residual/normalised probe as six runs at configurations **107 and 119**
and **gives no command line**, so it would be launched the same way and halved the same way. It is
corrected here rather than in that report, because a merged report is a record of what was true when
it was filed (§5.18's neighbour) while a probe specification has to be runnable.

**Every run of the residual/normalised probe adds `protocol.tuning_budget_fraction=1.0`.** That is
the only difference from the sweep, and it is exactly what report 041's `decode_online` probe and
report 035's full-budget re-run did at these same configurations. `--wm-steps 20000` alone does
**not** do it and never has.

Everything else in report 076 §5 stands unchanged: three arms (residual only, norm only, both) at
configurations 107 and 119, judged on `esc016_probe_violations` — which now has a fifth limb, below.

## 4. The guard

`full_budget_violations(record)`, and `esc016_probe_violations` is now **budget + floor + bar**.

- A record whose `extra.tune.budget_fraction` is not 1.0 is refused, with the steps that ran, the
  reason that `config.train.steps` is not the field to check, and the fix in the message.
- **Absence is refused in its own right, ahead of the comparison** — `one_device`'s ordering, for its
  reason: defaulting a missing `budget_fraction` to full budget would make the function agree with
  exactly the records it cannot see.
- A record with **no** `tune` block is a final run, full budget by construction, and that is stated
  rather than inferred from a missing key.
- **The selection floor is untouched.** `latent_floor_violations` returns `[]` on a half-budget
  record, because the floor governs every caller of `select_world_model` and a half-budget run is
  still a run; the budget is a condition on *reading a record against DEV-021*, not on being a latent.

**The shape, and it is the one this project keeps finding: DEV-021 stated four limbs at full budget,
`esc016_probe_violations` executed the four, and the "at full budget" was prose enforced by nothing.**
Report 069 §4 found the rollout bar in the same state — written in three registers and absent from
`tuning.py`. **A conjunction's qualifier is the part that gets executed last, because the limbs look
like the rule and the qualifier looks like context.**

## 5. Checks

- `tests/test_rollout_bar.py`, 23 tests (was 15), `tests/test_wm_selection_floor.py` 33 — **56 passed**.
- **The test that went red when the limb was added is the one that was supposed to:**
  `test_the_conjunction_is_the_floor_plus_the_bar_and_nothing_else` asserts the composition as an
  **exact equality**, so a fifth limb cannot be appended without a reader being told. Renamed and its
  right-hand side changed deliberately.
- **Four sabotages, each asserted to have landed:** budget limb dropped from the conjunction
  **2 failed**; absence defaulted to full budget **1**; the guard pointed at `config.train.steps`
  **3**; a no-`tune` record refused rather than passed **8**.
- `ruff check` and `--select E501` clean. Draft gate clean.

## 6. What this does not decide

The half-budget records stay where they landed. They are honest records of a half-budget run, and
**deleting a record because it answered a different question than intended is how a results tree stops
being a history** — BUILD's wording, and it is right. They are now refused by name if anything tries
to read them against DEV-021, which is the correct outcome: visible and inert.

**One ruling the next report needs, stated now so it is not made after the numbers land.** If the
fourth lever misses, DEV-021 returns the choice between a caveated selection and the null to the principal.
**The residual/normalised probe runs first**: it is already approved, costs about 50 M1 minutes, and
its result changes what that choice is between — putting that choice up while an approved, cheap,
pending measurement bears on it would be asking the wrong question. The card goes up after both.

## 7. VERIFY's note on #92, taken with its bound

**The no-`tune` branch is an assumption, not a measurement.** VERIFY measured it: **1,258 of 1,326
records carry no `extra.tune`, and only 36 of those carry `wm_history_tail`** — for 1,222 there is no
executed-step evidence in the record at all. So the branch is **forced rather than lazy**, and VERIFY
explicitly did not ask for a check on what is not there. What it asked for, and what is now in the
docstring, is that the branch **say** so: a final run launched with `--wm-steps` below its configured
budget satisfies this function while leaving no trace, so **a clean budget limb on a final run must
never be read as having measured one.** Harmless for the probe, which is a tuning run and carries
the field.

**Why this earns a paragraph rather than a word.** The whole fault this report closes is a qualifier
that read as checked because the limbs beside it were. A branch returning `[]` for *no evidence
either way* sits one step from a branch returning `[]` for *evidence of compliance*, and nothing in
the return value distinguishes them. The distinction now lives where the next reader of the function
will be.

VERIFY also verified that the limb reads `extra.tune.wm_steps` — what ran — rather than
`config.train.steps`, and that `run.py` is not the defect: the scaling at `:1035-1042` is deliberate
and documented. **DEV-021's "at full budget" was the qualifier with no executable counterpart**,
which is report 069 §4's shape exactly.
