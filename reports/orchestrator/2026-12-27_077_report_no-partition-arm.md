---
role: ORCHESTRATOR
kind: report
report: 077
date: 2026-12-27
to: BOTH
items: [lf_no_partition, F-16]
based_on: [reports/orchestrator/2026-12-27_076_report_residual-predictor.md, docs/FINDINGS.md]
deadline: 2027-01-15
gpu_hour_budget: 0
---

# Report 077 — the no-partition arm, specified

## 1. What was wrong

`world_model.partition` was declared in **no** config file — zero occurrences across all 17 — and
existed only as a dataclass default at `world_model.py:62`. Meanwhile `scripts/make_tables.py` carries
a `Row(..., "lf_no_partition")` in **three** tables and `scripts/prediction_verdicts.py` wires
`cipe_no_partition` to that key as an input to **P2**. **A table row with no arm reads as cosmetic; a
prediction with no arm does not**, and P2 is in the set that has to be finished before drafting.

Raised as F-16 on report 076 and declared out of scope there. Taken now on the coordinator's
instruction, bounded as given: specify the arm and make the three keys settable, no new runs, no
change to what the paper claims.

## 2. The correction I owe VERIFY's reading

F-16 as I wrote it said the row has "no runnable arm" because the key is declared nowhere.
**"Declared nowhere" is not by itself unreachable**, and VERIFY's sharpening is the accurate
statement: `--probe-override world_model.partition=false` would be accepted in a phase-1 sweep. What
closes it is the thing I did not cite — `selected_wm.py::refuse_hand_typed_world_model_overrides`
refuses a `world_model.*` override on a **planner** sweep, because phase 1 is fixed by
`selected.json`, and `tab:cipe`'s cell is a planner metric.

**So the question is never whether a field can be set. It is whether the sweep that produces the
model a table reads can select it** — and the search space is what no config declared. That is why
this arm is a method file with its own selection and not an override on `lf_gfn`.

## 3. What this adds

`configs/methods/lf_no_partition.yaml`: `lf_gfn.yaml` with `world_model.partition: false`, and
**exactly two differences in the whole flattened config** — `method.name` and `world_model.partition`
— asserted as an exact set, because "No partition (same *d*)" is a one-component substitution and an
arm that also moved the width or the budget would answer a different question from the one the row
asks. The latent stays 64 + 64 = 128, which is what "same *d*" means in the label.

`partition`, `vc_std_target` and `info_sigma` are declared in all eleven method files **at the values
they already resolved to** — each checked against its dataclass default before committing, so every
model built from these files is the model it was. `KNOWN_UNDECLARED` is now **empty**, kept as an
empty frozenset with its minimality test rather than deleted: the next field read one call deep from
`loss` needs somewhere to be recorded, and an empty list with a test is a weaker exemption than a
deleted mechanism.

**An existing test caught the arm, correctly.** `test_every_lf_method_shares_one_world_model_block`
went red: the LF variants are single-component substitutions and must share one world-model block
(DEV-008). This arm cannot, by definition. It is excluded **by name**, so a second LF method cannot
drift out of the comparison by being named to match, and the exclusion is paired with a test saying
what the difference is allowed to be — **skipping a file in a sameness test and asserting nothing
about it is how an arm drifts.**

## 4. What is NOT done, and it is the part that matters

**The arm is specified and has not been run, and it cannot be run against the shared world model.**
It needs its own phase-1 selection whose search space contains `partition: false`. That is compute
nobody has approved and it is not in the coordinator's bound. Until that selection exists,
`tab:cipe`'s row and P2's `cipe_no_partition` input stay `\TBD` — which is now a missing *run* rather
than a missing *arm*, and that is the whole gain.

`GRN500_KWARGS` gains three keys. **The pin did its job**: `test_task_dims.py` went red on the YAML
edit before anything was committed. No retraining cost — `wm_cache.py` already hashes
`git_state_at_import()`, so every commit invalidates the cache regardless; the cost is that a record
written after this commit carries three keys a record written before it does not.

## 5. Checks

`tests/test_no_partition_arm.py`, 6 tests, **6 passed**. With `test_configs.py`, `test_task_dims.py`
and `test_residual_predictor.py`: **101 passed** on the two config files, and the full set clean after
the carve-out. Lint clean including `--select E501`.

Four sabotages, each asserted to have landed before running: `partition` undeclared again in
`lf_gfn.yaml` **4 failed**, `lf_gfn`'s own `partition` flipped to false **2**, the arm's latent width
halved **2**, the arm's planner budget changed **1**. The width and budget sabotages are the reason
the difference is asserted as an exact set rather than as `partition is False`, which would pass for
both.

## 6. VERIFY's required fix: the arm was in the configs and in no register

Counted before fixing, each of the seven registers separately: `lf_no_partition` occurs **zero**
times in `docs/DEVIATIONS.md`, `docs/DECISIONS.md`, `docs/FINDINGS.md`, `ESCALATIONS.md`,
`PROTOCOL.md`, `STATUS.md` and `docs/PAPER_TODO.md`. Meanwhile **DEV-008 states that "for each (task,
seed) the five LF methods share one world model"**, and `configs/methods/` now holds a sixth file
matching `lf_*` that by construction cannot — with the exception living **only in a test docstring
and an exclusion by name**.

**VERIFY's framing is the one to keep: this is DEV-020 inverted.** There, a register condition was
enforced by nothing, which is why `one_device` had to be written. Here, a register rule has a
code-level exception **the register does not know about**. The two are the same gap read from
opposite ends, and the second is the easier one to leave open, because the code is correct and the
tests pass.

Closed as **DEV-023**, with the "not an amendment to DEV-008" scope written in: the five LF methods
still share one world model and this arm is outside that set. `test_configs.py`'s docstring now
points at the entry rather than standing in for it.

**And the second half, which I would have missed: the caption fact.** `PAPER_TODO` row **78** —
*the no-partition row's world model is its own phase-1 selection, not the shared one.* A reader
comparing it with the Full row otherwise takes the difference to be one component, when it is one
component **and** a different selection. Paper-visible, and written down nowhere.

**VERIFY was exact where I would have overstated:** `PAPER_TODO` row 34's sentence **survives**,
because it is scoped to `tab:grn`'s rows and `lf_no_partition` is not among them — it sits in
`tab:cipe`, `tab:ablation` and `tab:perturbseq`. A looser review would have flagged row 34 too, and
rewriting a sentence that was already right is its own fault.

78 rows, every row at five cells on unescaped pipes.
