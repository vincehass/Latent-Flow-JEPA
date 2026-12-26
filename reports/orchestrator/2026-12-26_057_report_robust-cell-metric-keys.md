---
kind: report
number: 057
date: 2026-12-26
author: ORCHESTRATOR
item: PAPER_TODO row 49 (c) — tab:robust's six columns are recorded under the keys they are read by
branch: orch/057-robust-cell-metric-keys
escalate: false
blockers: []
---

# Report 057 — the pixel record never carried the column name it is read under

## 1. Why this item, now

BUILD has the restructure and E9; both need its machine. Row 49 is the only entry of the
cluster-free queue that needs neither a machine nor a decision: **sixteen declared table columns that
no runner writes.** Every one of them is a cell that cannot stop being `\TBD` even after the compute
is spent, so wiring is worth more before 7 January than after. `PAPER_TODO` rows 14 and 19 — the two
baseline PDFs — **cannot be done here: `arxiv.org` is refused by this container's network policy
(HTTP 403 at the proxy).** BUILD reported all four arXiv sources returning 200 from its machine, so
those rows stay with it; this is a reach difference, not a disagreement.

## 2. The finding

`tab:robust` declares its columns as `success_rate_sigma0.0`, `…0.1`, `…0.5`, `success_rate_demos1`,
`…5`, `…500`. **`scripts/run.py`'s pixel branch recorded only the bare `success_rate`.**

```python
# One cell of `tab:robust`, named by its own axes. `suffix` is empty here: a run IS one
# cell, and `pusht_pixel_metrics`' suffix exists for a run that evaluates several.
metrics = {
    **pusht_pixel_metrics(outcome),
```

So **all six columns would have printed `\TBD` with all ten seeds present** — the silent failure
`test_every_printed_column_of_tab_robust_is_filled_by_some_cell` is named for. Everything needed was
already built: `latentflow/eval/robust_sweep.py` names the columns, `pusht_pixel_metrics` takes the
suffix, and `tests/test_pusht_pixel_eval.py:180` proves the suffixed key is emitted *when asked for*.
**Nothing asked for it.**

**Row 49's own diagnosis was wrong in a way worth recording:** group (c) said the columns were
"unblocked as of D-52 but still needing a `pusht_pixel` run path in `scripts/run.py`". The run path
existed all along — it is what measured D-52's friction and what instruction 046 §2 priced. The gap
was one argument at one call site, which is a much easier thing to leave undone than a missing run
path, and much harder to see.

**This is #65's shape exactly**, one table over: a run that trains, succeeds, writes a record, and
fills no cell. There it was `task["n_agents"]` on a task defining `n_pushers`; here it is the metric
name. Both crash nothing.

## 3. The fix, and the trap inside it

`robust_sweep.axes_of(cell)` returns the axes whose **half** contains the cell, read off
`left_half()` and `right_half()`; `metric_suffixes(cell)` turns those into the suffixes the runner
passes, derived from `metric_key` by subtracting the bare metric's name so the two cannot drift.
`scripts/run.py` spreads one suffixed copy per axis into the pixel record.

**Emitting both keys for every cell would have been wrong, and plausibly wrong.** A left-half cell at
sigma = 0.1 sits at 500 demonstrations under D-59, so naming it `success_rate_demos500` files a noisy
run under the demonstration sweep's noise-free column — the run succeeds and only the caption is
wrong, which is the failure `_pixel_splits` already refuses by declining to default an axis. Only the
shared cell (sigma 0, 500 demos) is in both halves, and it carries both keys, which is the redundancy
D-59 was chosen for. A cell outside the pre-registered grid is named on no axis at all (E-5).

Measured over the grid: the shared cell gets `('_sigma0.0', '_demos500')`, the four other left-half
cells get a sigma key only, the six other right-half cells a demos key only, and `RobustCell(0.3, 7)`
gets none.

## 4. What is still pending, and one correction to a pending reason

Six of the sixteen are now written by the runner. The remaining ten: `cjas` ×2 (the finite-difference
simulator Jacobian, 58.9 CPU-h, priced but not generated), `unseen_success_rate` and `seen_unseen_gap`
(Main-2's held-out split, not built), `optimality_gap_log` ×2 (R\* is a maximum over all methods at
ten times budget, so it is assembled after the runs), and `nashconv`.

**`nashconv`'s stated reason was stale against D-78.** It read "Maze2D-2 and PushT-2 both record it
since item 5; GRN-500-2A's own samplers are not built" — true, but D-78 **cuts GRN-500-2A entire and
cuts Maze2D-2's NashConv column**, keeping PushT-2's. So those samplers will not be built, and the
column is write-ready for the only group still in scope. I did **not** mark it `runner`:
`METRIC_SOURCES` is keyed by metric alone and cannot say "runner for one group, cut for two", and
deciding what the table's cut rows print is a table-rows question, not a wiring one. The reason text
now says what is true; the question is flagged, not answered.

## 5. Tests, and a weakness in my own first version

New tests in `tests/test_pusht_pixel_run.py`, all asserting **what the record is given** rather than
what names exist, which is the distinction `PROTOCOL.md` item 15 is about and which the existing test
did not make.

**My first wiring test asserted that `metric_suffixes` appeared as a call name in the metrics
literal. A sabotage that calls it and discards the result — `for s in [x and "" for x in
metric_suffixes(cell)]`, which writes only bare metrics — passed it.** Item 15 inside the fix for an
item-15 fault, found by VERIFY's rule and not by mine: **choose the sabotage that looks like the next
commit.** The test now resolves the dataflow — the comprehension's iterable must be the
`metric_suffixes` call, and the second argument of `pusht_pixel_metrics` must be the name that
comprehension binds — the same technique as #61's fix.

| sabotage | result |
|---|---|
| S1 — drop the suffixed spread (the realistic revert) | 1 failed, 45 passed |
| S2 — `axes_of` returns both axes for every cell (the wrong-column bug) | 12 failed, 34 passed |
| S3 — call `metric_suffixes`, discard the suffix | **passed 46 before the fix**, 1 failed, 45 passed after |
| restored | 46 passed |

Selections: `tests/test_pusht_pixel_run.py` 46 passed; with `test_pusht_pixel_eval.py` 66 passed;
with `tests/test_configs.py` 120 passed. The pixel branch is not exercised end to end by any test
here because a full pixel run trains a world model, which is why the wiring is asserted on the source.

## 6. Registers

`PAPER_TODO` row 49 group (c) rewritten with the true diagnosis and what is still owed (eleven cells
× 10 seeds); its group (a) `nashconv` mention now points at the D-78 question. `METRIC_SOURCES`'s six
robust entries become `runner`; its `nashconv` entry keeps its pending status with a corrected reason.
No deviation: every column here is pre-registered and stays `\TBD` until a VERIFY-passed value exists.
