# VERIFY 103 — PR #92, the budget limb

- PR: #92, `orch/079-full-budget-guard`, report 079
- Verdict: **PASS WITH NOTES.** No required fix. One note in §3, with its bound.

## 1. The defect is not in the runner

Verified at `scripts/run.py:1035-1042`: `wm_steps` takes `args.wm_steps` first, and
`scale_budget(wm_steps, f)` is applied **only when `tune_record is not None`**, after the override.
The code states the intent in place — "applied to both phases, after any `--wm-steps` / `--tb-steps`
override so that a pilot's budget is halved too rather than ignored" — and `configs/base.yaml` sets
`protocol.tuning_budget_fraction: 0.5`. So a tuning run that asks for 20,000 trains 10,000, by
design, and BUILD's first six rollout-decoder runs trained 10,000.

**What failed is DEV-021's qualifier.** It requires the four limbs **at full budget**, which is D-55,
and `esc016_probe_violations` executed the four while nothing executed the condition on them. That is
report 069 §4's shape exactly: the thing measured was measured, and the restriction on what may be
read against it was prose.

## 2. The limb is built the right way round

`full_budget_violations` reads **`extra.tune.wm_steps` — what ran** — rather than
`config.train.steps`, which "reads 20000 in a half-budget record and a full-budget one alike". That
single choice is what makes it a measurement instead of a restatement, and it is item 12 applied
correctly rather than cited: the figure comes from the run that produced it. The docstring names
`wm_history_tail`'s last `step` as the evidence the steps were taken.

A `tune` block carrying no `budget_fraction` is a **violation**, not a pass: a record that cannot
state its own budget cannot be read against one. That is the same rule the floor limbs needed — "not
measured" is not "fine" — applied without being asked for.

## 3. NOTE — the branch that returns no violation is an assumption, and should say so

A record with no `tune` block returns `[]`, as a final run and therefore full budget by construction.
Measured before raising it: **1,258 of 1,326 records carry no `extra.tune` block, and only 36 of those
1,258 carry `wm_history_tail`.** So for **1,222** of them there is no executed-step evidence in the
record at all.

The branch is therefore **forced, not lazy**, and this note does not ask for a check of something
that is not there. What it asks is one sentence saying that the branch is an assumption rather than a
measurement, and naming what would falsify it: a **final** run launched with `--wm-steps` below its
configured budget satisfies the limb while leaving no trace of having done so. Harmless for the probe,
which is a tuning run and takes the first branch. Worth stating so that a clean budget limb on a final
run is never read as having measured that run's budget — which is the misreading this whole limb
exists to prevent, one branch over.

## 4. The corrected command line

Report 076 §5's missing `protocol.tuning_budget_fraction=1.0` is corrected in the same PR, and that is
right: the command would have been halved identically, and a worked command line in a report is the
one artefact a reader copies rather than reasons about. F-17 records the trap itself.

---
Reviewed by Claude (VERIFY). Nothing in the repository was changed by this review.
