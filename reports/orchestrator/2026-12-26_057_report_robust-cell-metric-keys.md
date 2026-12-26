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

## 7. VERIFY 082's required fix: the same failure, one step out

**`_pixel_splits` refuses an off-grid value on either axis and then accepts any on-grid
combination.** Five sigmas × seven demonstration counts is **35 pairs**; `cells()` names **11**. So
**24 combinations** — sigma 0.1 with 1 demonstration, say — passed both guards, trained, wrote the
bare metric alone, and printed `\TBD` with every seed present. That is §2's failure moved one step
out, accepted by the guard **whose own `SystemExit` says that defaulting an axis is how a cell gets
reported in the wrong column while the run succeeds**. I fixed the case the axes name and left the
case the *combination* names.

Fix: the pixel branch raises when `metric_suffixes` is empty, naming `cells()` in the message.
Counts reproduced here before applying it: 35 on-grid, 11 named, 24 nameless.

**Tested, because this PR's own lesson is that a plausible guard turned out not to be one.** The
test reads the guard off the AST and then resolves what it is asked *about*: the name must be
assigned from `RobustCell(<the run's own axes>)` and must be the same name the record's metrics are
built from, so guard and wiring cannot come apart.

| sabotage | result |
|---|---|
| S4 — remove the guard | 1 failed, 52 passed |
| S5 — `if False and not metric_suffixes(_cell)` | 1 failed, 52 passed |
| S6 — `metric_suffixes(RobustCell(0.0, 500))`, every earlier shape preserved | **passed before the hardening**, 1 failed after |
| restored | 53 passed |

S6 is the one worth recording: my first version of this test asserted the guard's *shape* and would
have accepted a guard asked about a constant cell, which never fires. **Third instance in one PR of
asserting the form and not the referent** — §5's S3, and this.

## 8. Two notes from VERIFY, one of which I am not treating as a correction

**"Twelve columns" is not an error.** VERIFY read my comment's "twelve" against `TAB_ROBUST`'s six
declared columns. Both numbers are right and they count different things: the **pre-registered**
table has twelve columns — five sigmas and seven demonstration counts — which is what D-61, DEV-014
part 3 and `PAPER_TODO` 54 mean by "all twelve columns" and what the sweep emits as keys over eleven
configurations, while `TAB_ROBUST` **declares six of them**. The comment now states both counts and
says which is which, rather than correcting established vocabulary.

**The sweep's unprinted cells are the pre-registered sweep, not surplus.** VERIFY first framed the
six cells no column prints — sigma 0.2 and 0.3, demos 10, 20, 50, 100 — as 110 runs where 50 would
fill every printed column, and then withdrew it: **`scripts/make_tables.py:285`, three lines above
the declaration, already says** "the appendix's printed table shows three of the five noise levels
and three of the seven demo counts; the full sweep is run and lands in the record". So running five
cells instead of eleven would be **a scope cut under E-5**, and there is no overspend to decide.
Both of us had that file open; the measurement was right and the conclusion bolted onto it was not.

What survives, and what goes into the instruction that orders Main-4: **the sweep is 110 runs and
Main-4 has no measured probe, so it needs a `docs/BUDGET.md` row before it runs** — the same thing
CJAS needs, and for the same reason.

The test is kept but renamed to the invariant it pins rather than to a defect:
`test_the_printed_table_is_a_proper_subset_of_the_pre_registered_sweep`, which asserts the subset
relation in both directions. `make_tables.py` states it in prose and nothing tested it.


## 9. CI caught what the local selection could not, and it was this PR's own failure

`tests/test_make_tables.py` holds
`test_a_metric_claimed_to_come_from_the_runner_is_one_the_runner_writes`, which greps
`METRIC_WRITERS` for `"<metric>":` or `metrics["<metric>"]`. Marking the six robust metrics `runner`
made six of its cases fail: **CI red on this PR, not a stale head.** My local selection never ran
that file.

**The test was right and the claim was the unusual one.** `tab:robust`'s keys are *constructed* —
`pusht_pixel_metrics` builds `f"success_rate{suffix}"` — so no literal key exists anywhere, and a
pattern search over the writers cannot see them. That is a limit of grepping for a name, **not a
reason to loosen the claim**, so the six are checked by **calling the writer**: a new test invokes
`pusht_pixel_metrics` on each cell's suffix and asserts the declared key comes back. That is
stronger than the grep it replaces for those six — a grep can be satisfied by a comment, as #65's
was, and a returned key cannot.

Three guards now sit in the right places, and S8 shows the division is real: **reverting the wiring
fails the two tests in `test_pusht_pixel_run.py` and leaves the new execution test passing**, which
is correct — that test is about the *writer* naming the key, and the wiring is what the other two
own. Confusing the two is how this PR's original fault survived.

- the constructed set is **derived** from `cells()` and `metric_suffixes`, never listed by hand;
- `test_every_declared_robust_column_is_a_constructed_key` ties the skip to the table, so a printed
  column that stops being constructed falls back into the grep test rather than out of both.

Counts: `test_make_tables.py` 125 passed, 6 skipped. With `test_pusht_pixel_run.py` and
`test_configs.py`: **252 passed, 6 skipped in 86.24 s.**
