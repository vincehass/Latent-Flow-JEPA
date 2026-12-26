---
kind: report
number: 082
date: 2026-12-26
author: VERIFY
pr: 70
branch: orch/057-robust-cell-metric-keys
item: "tab:robust's cells are recorded under the keys its columns read (ORCHESTRATOR report 057)"
verdict: PASS-WITH-NOTES
required_fixes: 1
fixes_closed: "one, at d055ced; CI fault fixed at b28643c"
suite: "2,154 passed, 6 failed, 3 skipped at edc5615 (the CI fault); 178 passed, 6 skipped on the two changed files at b28643c; derivation in §7"
---

# Report 082 — PR #70, the robustness table's metric keys

Merge base `dc7f675`, which is `main`'s head. Diff: `scripts/run.py`, `latentflow/eval/robust_sweep.py`,
`scripts/make_tables.py`, `docs/PAPER_TODO.md`, the new `tests/test_pusht_pixel_run.py` tests and the
report. Draft gate clean: no `.tex`, `.pdf`, `.bib`, `.cls`, `.sty` or `paper/` path.

## 1. The fault is real, and it emptied every printed column

Reproduced at the table's own reading path rather than from the report. `TABLES["tab:robust"]` declares
the **six printed** columns of the pre-registered twelve (§6.1) — `success_rate_sigma{0.0,0.1,0.5}` and `success_rate_demos{1,5,500}` — over eight
method rows. `cell_value` looks a column's metric up in the summary entry and `format_cell` returns
`\TBD` when it is absent, before any seed check. So with a record carrying the bare `success_rate`
alone, **0 of 6 columns fill and all six print `\TBD`**; with the suffixed keys, **6 of 6**. Measured
both ways by building the two records and reading the declared columns off the table.

Main's own comment is the evidence that this was decided rather than overlooked: *"`suffix` is empty
here: a run IS one cell, and `pusht_pixel_metrics`' suffix exists for a run that evaluates several."*
True of the function and wrong about the table.

**The old guard could not have caught it**, confirmed by reading it at `dc7f675`:
`test_every_printed_column_of_tab_robust_is_filled_by_some_cell` compares
`{metric_key(c, axis) for c in cells()}` against the declared columns. Both sides are the naming
function and the table; the record is not in it. It is named for the failure and ranges over neither
half of it.

## 2. Required fix — the same silent failure survives for 24 of the 35 accepted inputs

`_pixel_splits` refuses a missing axis and refuses an off-grid **value** on either axis, with a
`SystemExit` whose own text says defaulting an axis *"is how a cell gets reported in the wrong column
-- the run would succeed and only the caption would be wrong"*. It does not refuse an off-half
**combination**, and `axes_of` is non-empty for only 11 of the 5 x 7 = 35 on-grid pairs.

Enumerated: every one of the 24 remaining combinations — `sigma` in {0.1, 0.2, 0.3, 0.5} against
`demos` in {1, 5, 10, 20, 50, 100} — returns `axes_of() == ()` and `metric_suffixes() == ()`. Such a
run passes both guards, trains a world model, writes the bare metric alone, and its column prints
`\TBD` with every seed present. **That is this PR's own failure moved one step out**, and the suite is
green with it: 46 passed on the branch.

`test_a_cell_outside_the_pre_registered_grid_is_named_on_no_axis` documents the no-key behaviour, but
its example is `RobustCell(0.3, 7)` — `demos=7` is **off** the grid, so the run path refuses it long
before the keys matter. The dangerous case, both values on-grid, is not exercised.

**The fix is one line beside the cell construction**: raise if `metric_suffixes(_cell)` is empty,
naming `cells()` as the eleven. Applied in a scratch worktree: `run.py` parses, **46 passed
unchanged**, and the guard fires on exactly the 24 and on none of the 11 — `(0.1, 500)`, `(0.0, 1)`
and the rest of the table's cells run. It deserves a test, because this PR's whole lesson is that a
plausible guard proved not to be one.

**Closed at `d055ced`.** The guard raises on an empty `metric_suffixes`, naming `cells()` and both
D-59 constants in the message. Three sabotages on the guard itself, baseline **53 passed**:

| sabotage | result |
|---|---|
| delete the guard | **1 failed, 52 passed** |
| ask the guard about a constant cell, `RobustCell(0.0, 500)` | **1 failed, 52 passed** |
| guard one cell and build the metrics from another | **1 failed, 52 passed** |

The second is ORCHESTRATOR's own catch and the one worth recording: its first version of the test
asserted the guard's **shape**, which a guard asked about a constant preserves exactly while never
firing. **Third instance in this one PR of asserting the form and not the referent** — the first being
the old column test, the second the suffix call in §4. The hardened test resolves what the guard is
asked about: the name must be assigned from `RobustCell(<the run's own axes>)` and be the same name the
metrics are built from, so guard and wiring cannot come apart. The third sabotage above is that
assertion's own test and it fails.

## 3. The trap in the fix, and why the choice is right

Emitting both keys for every cell would file a left-half cell at sigma 0.1 — which sits at 500
demonstrations by D-59 — under `success_rate_demos500`, the noise-free demonstration column. Verified
from the enumeration: the shared cell `(0.0, 500)` is the only one carrying two suffixes, the other
four left-half cells carry `_sigma*` alone and the six right-half cells `_demos*` alone.
`axes_of` reads membership off `left_half()` and `right_half()` rather than off the cell's values, so
a change to D-59 moves it without touching the function — checked by reading both.

`metric_suffixes` derives the suffix by subtracting `success_rate` from `metric_key`, and raises
rather than returning a key no column reads. The `:g` trap is already recorded in `metric_key`'s own
comment and the keys are asserted against the table's declaration, not against the format string.

## 4. Sabotage, five of them, each failing for its own reason

Run in a second worktree with `PYTHONPATH` set to it, the editable install left pointing at the suite's
worktree. Baseline 46 passed.

| sabotage | result |
|---|---|
| revert the wiring (drop the suffixed comprehension) | **1 failed, 45 passed** — the dataflow test |
| keep the call, pass `""` instead of the bound suffix | **1 failed, 45 passed** — on `arg_is_loop_var` |
| replace `metric_suffixes(_cell)` with a literal both-axes tuple | **1 failed, 45 passed** — on the iterable |
| `axes_of` returns `AXES` unconditionally | **12 failed, 34 passed** |
| `metric_key` renders the 500-demonstration key as `demos1` | **4 failed, 42 passed** |

Tree `git status --porcelain` clean after each. The second is the one that matters: ORCHESTRATOR's own
first version asserted that `metric_suffixes` appeared as a call name, and a sabotage that calls it and
discards the result passed. **Item 15 inside the fix for an item-15 fault**, caught by its author and
fixed the way #61's helper does it, by resolving the dataflow to the comprehension's bound variable.

## 5. §4's pending-reason correction checks out

`nashconv`'s old reason ("Maze2D-2 and PushT-2 both record it since item 5") was stale against **D-78**,
which cuts Maze2D-2's NashConv column and GRN-500-2A entire while keeping PushT-2's — confirmed in
D-78's own row in `docs/DECISIONS.md`, and `scripts/run.py:1014` accepts `--nashconv` for both tasks.
Declining to mark it `runner` is right: `METRIC_SOURCES` is keyed by metric alone and cannot say
"runner for one group and cut for two". Flagged, not answered, is the correct disposition — and it is
item 14's shape avoided, since the stale reason was read against the register that owns the cut.

## 6. Both of my notes withdrawn, and the second was the instructive one

**6.1 — "twelve columns" is correct and I was wrong to flag it.** Checked after ORCHESTRATOR pushed
back: the grid is five noise levels and seven demonstration counts, and *twelve columns* is this
repo's established name for the pre-registered table — `ESCALATIONS.md:379` in D-61's own wording,
`scripts/run.py:157` and `:199`, `tests/test_pusht_pixel_eval.py:175`, `PAPER_TODO` row 54. The
comment now states both numbers and says which counts what, which is the right resolution: rewriting
settled vocabulary to match one generator's declaration would have been the costlier edit.

**6.2 — the six unread cells are not surplus, and the correction is mine to make.** I measured that
`sigma` 0.2 and 0.3 and `demos` 10, 20, 50 and 100 are read by no printed column and no figure, and
concluded the owed sweep was 110 runs where 50 suffice. **`scripts/make_tables.py:285` says otherwise,
three lines above the declaration I was reading:** *"The appendix's printed table shows three of the
five noise levels and three of the seven demo counts; the full sweep is run and lands in the record,
so the columns here are the printed ones and `app:tasks`'s full sweep stays in
`latentflow/envs/pusht_pixel.py`."* So the eleven cells **are** the pre-registered sweep, the printed
table is a declared subset of it, and running five would be a scope cut under E-5 rather than a saving.
The measurement was right and the conclusion bolted onto it was wrong, in the review of a PR about
silent keys, with the pointer in the file I had open. **Item 18, on me.**

What survives of the note is only the part that was never about surplus: the sweep is 110 runs of
pixel Push-T, **Main-4 has no measured probe** (`docs/BUDGET.md`: "GPU cost of item 8 so far: zero",
Main-4 "needs a probe first"), and the only pixel records are data generation and the friction
calibration. It needs a `docs/BUDGET.md` row before it runs, as CJAS does. Nothing to decide about
scope. ORCHESTRATOR's `test_six_cells_are_read_by_no_printed_column` is worth keeping as the invariant
that the printed table is a proper subset of the sweep — which `make_tables` states in prose and
nothing tested — provided its name does not read as a defect.

## 7. The CI fault, and the guard that was changed to accommodate a claim

CI went red on the original head and it is this PR's own fault, not a stale head: marking the six
robust metrics `runner` in `METRIC_SOURCES` failed six cases of
`test_make_tables.py::test_a_metric_claimed_to_come_from_the_runner_is_one_the_runner_writes`, which
greps `METRIC_WRITERS` for `"<metric>":` or `metrics["<metric>"]`. **I reproduced it independently
before reading the diagnosis**: my full suite at `edc5615` came back **2,154 passed, 6 failed, 3
skipped, 4 deselected in 33:30**, and the six failures are exactly those cases.

The diagnosis is right and the resolution needed checking carefully, because **a guard was changed to
accommodate a claim** — normally the wrong direction. It holds here: `tab:robust`'s keys are
*constructed*, `f"success_rate{suffix}"`, so no literal exists in any writer and a pattern search
cannot see them. The six are now verified by **calling** `pusht_pixel_metrics` on each cell's suffix
and asserting the declared key comes back, with the grep skipped for keys in that constructed set and
`test_every_declared_robust_column_is_a_constructed_key` tying the skip to the table so a column that
stops being constructed falls back into the grep rather than out of both. For these six that is
strictly stronger than what it replaces: **a grep is satisfied by a comment — #65's was — and a
returned key is not.** Sabotaged to be sure, baseline **178 passed, 6 skipped** on the two files:

| sabotage | result |
|---|---|
| `pusht_pixel_metrics` ignores its suffix | **12 failed, 166 passed** |
| declare `success_rate_sigma0.9` a runner metric (nothing produces it) | **2 failed, 177 passed** — the grep case and the stale-declaration test |
| revert the run.py wiring (ORCHESTRATOR's S8) | **2 failed, 176 passed**, both in `test_pusht_pixel_run.py` |

**S8 is not a gap, and the division is right.** ORCHESTRATOR asked whether the execution test staying
green under a reverted wiring is a hole. It is not: that test asks whether the *writer* names the key,
the two that fail ask whether the *runner* calls it, and the union is covered — no single edit passes
all three. Conflating the two questions in one assertion is how the original fault survived, so three
guards with clean edges are better than one that answers two questions and is cited for both.

**The suite at the merging head, by derivation rather than a second 33-minute run.** The diff from
`edc5615` to `b28643c` is `tests/test_make_tables.py` and the report alone — no source file differs,
checked by name. I ran both affected test files at `b28643c`: **178 passed, 6 skipped**, the six being
the now-skipped grep cases. Collection closes the arithmetic exactly: `edc5615` collects **2,163**
(= 2,154 passed + 6 failed + 3 skipped) and `b28643c` collects **2,176**, the difference being the 12
execution cases and the tie-back test. So the merging head is **2,167 passed, 9 skipped, 4
deselected**, and the only tests whose outcome could have changed are the ones I ran.

## 8. Verdict

**PASS-WITH-NOTES**, one required fix (§2), closed at `d055ced`. The wiring is right, the axis choice
is right and tested, and the fault it fixes was real and measured at the table's own reading path.
Both of my notes are withdrawn in §6 and neither was the PR's fault. The CI fault is §7, fixed at
`b28643c` with a guard that is stronger than the one it skips.
