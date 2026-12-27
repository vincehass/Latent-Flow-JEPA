---
kind: report
number: 064
date: 2026-12-27
agent: orchestrator
item: "instruction 063 §6 — the one table convention the target has and we lack"
branch: orch/064-table-boldface
---

## 1. What this is

Instruction 063 §6 said `scripts/make_tables.py` already emits the target paper's cell format and
that the gap is a single convention: which cells are bold. VERIFY confirmed the first half at
`make_tables.py:634` and `aggregate.py:5`. This closes the second half.

## 2. The rule, and why it is not the target's rule verbatim

The target bolds "at or above 95 % of the best value in the column". That is a statement about a
**ratio**, and it is well defined there because every column it applies to is a success rate in
[0, 1] with up as better.

Ours are not. `decoder_r2` and `optimality_gap_log` take negative values, and several columns are
best at zero. On a column whose best cell is −0.10, "95 % of the best" is −0.095, which is *above*
the best — so a literal reading bolds nothing at all, the best cell included. The ratio is standing
in for something, and the thing it stands in for is **not distinguishable from the best**.

So the rule here is interval overlap: in each column, bold every cell whose 95 % interval overlaps
the best cell's. The numbers are the ones the cell already prints, no second statistic is
introduced, it is direction-aware through `Column.better`, which already existed, and on a
non-negative up-is-better column it marks very nearly the cells the ratio would. `better = "none"`
opts a column out; a column with fewer than two numbers is left alone, because bolding the only
value in a column says nothing.

The caption then says what boldface means, and says it **only when something is bold** — emitted
from `_has_boldface(cells)` rather than from the fact that the pass ran, so a wholly `\TBD` table
does not carry a sentence explaining a convention its reader cannot see.

## 3. `format_cell` now returns its stats

The pass needs three floats per cell. `format_cell` already holds them, so it returns
`(text, stats | None)` rather than having the pass parse `0.900 [0.85, 0.95]` back apart: a parser
would re-derive numbers that were in scope one function up, and a change to the format would stop
the boldface working without failing anything.

## 4. Checks

`tests/test_table_boldface.py`, 14 tests. **158 passed, 6 skipped** on
`test_table_boldface + test_make_tables + test_prediction_verdicts` in 1:42.

Every committed table is **byte-identical** after the change — `diff -rq` against a regenerated
`paper/tables/` is empty but for `.gitkeep`, and every generated file holds **zero** `\textbf`.
That is not a demonstration that the pass works; it is a demonstration that it is **inert on main
today**, because every cell is `\TBD` until a VERIFY-passed result exists. The tests are the only
evidence the rule is right, which is worth saying plainly rather than reporting an unchanged
regeneration as a pass.

Sabotages, each chosen to look like a plausible next edit:

| | edit | result |
|---|---|---|
| S1b | overlap tightened to a strict `<` | 2 failed |
| S2 | point estimates compared instead of intervals | 2 failed |
| S3 | `better = "none"` no longer opts out | 1 failed |
| S4 | a one-value column allowed to bold itself | 1 failed |
| S5 | the caption's sentence emitted unconditionally | 1 failed |
| S6 | `max` taken on a down-is-better column | 2 failed |

Restored: 14 passed.

## 5. What the sabotages caught in my own code, which is the part worth reading

The first sabotage I ran was **dropping an `i == best` disjunct** I had written into the condition,
guarded by a test called
`test_the_best_cell_is_bold_even_when_its_interval_is_degenerate`. **All 14 tests passed with the
disjunct deleted.**

The disjunct is dead code. `ci_low <= ci_high` holds for anything `latentflow.stats.aggregate`
produces, so the best cell's interval overlaps **itself** and the ordinary test already bolds it —
including the degenerate case the test was named for. I had written a special case for a situation
that cannot arise and then written a test whose stated reason was false, in the same hour as
applying VERIFY's fix on #75 for precisely that shape. It is `PROTOCOL.md` item 13's lesson, and I
walked into it writing the code the lesson was filed under.

Both are fixed rather than papered over: the disjunct is removed, the condition's docstring records
that the best cell needs no special case **and that the comparison must stay non-strict for that to
hold**, and the test is rewritten to say what it actually guards — the non-strict inequality, which
S1b confirms it catches. **The general form: a special case whose removal breaks nothing was never
load-bearing, and a test named after it inherits its emptiness.**

## 6. `tab:robust` was silently opted out — VERIFY's required fix

`apply_boldface` skips a column on `better not in ("up","down")`, and **all six `tab:robust` columns
declare `"none"`, on main, before this PR.** My diff changes no `Column`, so the effect is entirely
mine anyway: the one robustness table §9 puts in the **body** got no boldface and no caption
sentence, and **nobody decided that**. It fell out of a typographic choice.

The six are `success_rate_sigma0.0`, `_sigma0.1`, `_sigma0.5`, `_demos1`, `_demos5`, `_demos500` —
every one a success rate, where up plainly is better. They were set to `"none"` for the only reason
that field had before this PR: `rendered_header` reads it to pick the arrow, and a header that is a
σ value or a demonstration count must not carry one, because `$0.1 \uparrow$` reads as a claim about
0.1. **One field was answering two questions and the answers differ.**

So the field is split rather than flipped — flipping the six to `"up"` would have put six arrows back
into headers where their absence was deliberate. `better` now means *which way is better*, for
boldface; **`arrow: bool = True`** means *print the arrow*. The six read `better="up", arrow=False`.
A column that genuinely has no direction still says `better="none"`, so the opt-out keeps somewhere
to live, and `tab:robust` is not opted out by accident — if it should be, that wants an argued
reason rather than an arrow decision.

**Every generated table is byte-identical before and after**, `diff -rq` empty, so no arrow moved.
Four tests pin the separation, including both halves: `tab:robust` is in the convention, and its
headers print no arrows. Three further sabotages:

| | edit | result |
|---|---|---|
| V1 | `arrow` folded back into `better` (the plausible "simplification") | 2 failed |
| V2 | the six columns reverted to `better="none"` (the original defect) | 2 failed |
| V3 | `apply_boldface` reading `arrow` in place of `better` | 3 failed |

Restored: **18 passed**; **143 passed, 6 skipped** with `test_make_tables.py`.

**What this is an instance of, and it is not a coding slip.** The defect was on main and invisible
until a *second* consumer read the field. One field with two readers, where the first reader's
answer was recorded as the field's meaning — so the second reader inherited a typographic decision as
a statistical one. Nothing was wrong until the boldface pass arrived, and then it was wrong silently,
in the direction of doing less. **Before reading an existing field, check who else reads it and what
their answer was for.**

## 7. One question for the draft, not for this PR

VERIFY measured something this convention cannot settle: with our own `iqm` and `welch_t`, ten seeds
and a real gap, **177 of 600 draws (30 %) overlap while Welch rejects at 0.05**. Boldface-by-overlap
is the conservative side of that disagreement and the caption says exactly what it marks, so nothing
here is wrong. But a reviewer checking boldface against a reported test will find a third of the near
cases disagreeing. **The draft therefore owes one sentence saying which comparison is authoritative**
— recorded as a directive for Part B rather than acted on here, since it is prose and not code.

## 8. Lint

`ruff check` and `ruff check --select E501` both pass on `tests/test_table_boldface.py`. On
`scripts/make_tables.py`, `--select E501` reports **four** long lines at `:83`, `:110`, `:266` and
`:271` — **all four are on `main`**, counted against `git show main:scripts/make_tables.py`, and
none is in this diff. Nothing I added exceeds 110 characters (`awk 'length>110'` is empty on both
files). Stated this way because of #74: `ruff check` alone does **not** see E501, since
`[tool.ruff]` sets `line-length` and no `select`, so the default rule set applies and E501 is not
in it.

## 9. Escalations

None.
