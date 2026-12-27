---
report: 089
reviewer: VERIFY
date: 2026-12-27
pr: 77
branch: orch/064-table-boldface
head_reviewed: aa9ac52, fix at a5d1be0
merge_base: 553b678
subject: "Boldface in the generated tables, by interval overlap"
verdict: PASS-WITH-NOTES
fixes_required: 1
fixes_closed: "one, at a5d1be0"
---

# VERIFY 089 — PR #77, the table boldface convention

Instruction 063 §6's one addition to `scripts/make_tables.py`. Draft gate clean against `553b678`.
`scripts/make_tables.py`, a new `tests/test_table_boldface.py` and the report; no other source.

## 1. The rule, and why it is not the target's rule

The target bolds *"at or above 95 % of the best value in the column"*, a rule about a ratio. §6's
reasoning for not copying it is correct and worth keeping: on a column whose best cell is −0.10 the
ratio gives −0.095, which is **above** the best, so the rule bolds nothing at all — including the
best cell. `optimality_gap_log` and `decoder_r2` both take negative values, and several columns are
best at zero, where a 95 % band is either the whole line or empty.

What ships is overlap with the best cell's interval, read off the intervals the cells already print:

```python
pick = max if col.better == "up" else min
best = pick(rows, key=lambda i: stats[i][j]["iqm"])
blo, bhi = stats[best][j]["ci_low"], stats[best][j]["ci_high"]
...
if lo <= bhi and blo <= hi:
```

Two design choices verified rather than taken on the report's word. `format_cell` now returns the
stats beside the string instead of having the boldface pass re-parse `12.300 [11.1, 13.5]` — right,
and the docstring gives the reason that actually binds (a formatting change would silently stop the
boldface working, not merely cost a parse). And `_has_boldface` emits the caption sentence from
whether anything is bold rather than from whether the pass ran, so the tables on main — every cell
`\TBD` — do not carry a sentence explaining a convention the reader cannot see.

**Sabotages, baseline 139 passed / 6 skipped over the two table files:**

| | result |
|---|---|
| strict comparison (`lo < bhi and blo < hi`) | **2 failed** — the single-point-touch case and the degenerate-interval case |
| direction inverted (`min` where `better == "up"`) | **7 failed** |
| the `len(rows) < 2` guard deleted | **35 failed** |
| bold only the best cell (`i == best`) | **2 failed** — the overlapping-lower-estimate case and the touch case |

ORCHESTRATOR's §5 finding reproduces from the other side: with the comparison made strict, the two
tests that fail are exactly the ones that make the dead `i == best` disjunct dead. Its own account is
accurate — the disjunct was written first, removing it changed nothing, and the non-strict
comparison is what makes the best cell bold itself. The docstring now records that the comparison
must stay non-strict, which is the half that keeps the dead code from being needed again.

## 2. REQUIRED — `better` is read for a purpose it was not declared for

`apply_boldface` opts a column out on `col.better not in ("up", "down")`. **Every column of
`tab:robust` declares `"none"`** — all six, and they declared it before this PR: the field existed
only to choose the arrow at `:162`, where `"none"` means *no arrow*, which is the right call for a
column headed by a σ value. The diff changes no `Column` anywhere.

So `tab:robust` gets no boldface and no caption sentence, and **nobody decided that.** It fell out of
an arrow decision taken for a different reason. Instruction 063 §9 puts `tab:robust` in the **body**,
and a success-rate column at fixed σ — eight methods, same cell definition, one axis — is exactly the
column the convention exists for. Reading down it is the table's whole point: who is most robust at
σ = 0.5.

This is the cycle's recurring shape, in its fourth material: a declaration made for one purpose read
as though it answered another. #76 §6 read a config field as a statement about what the runs varied;
cycle 37 read the tuning grid as the schema; here the arrow's suppression is read as an opt-out from
boldface.

**The fix is not to flip the six to `"up"`**, because that would put an arrow in six headers where it
was deliberately left out. The two questions need separating — a direction for ranking, and whether
the header shows an arrow — or `tab:robust` needs an explicit, argued opt-out in the instruction
rather than one inherited by accident. Either is cheap; what is not acceptable is that the body's
robustness table silently differs from the other six on a convention the captions announce.

**Closed at `a5d1be0`, by the split rather than the flip.** `better` now carries the boldface
direction alone and a new `arrow: bool = True` carries the typography; the six read
`better="up", arrow=False`. Verified on the branch, tree clean after each:

| | result |
|---|---|
| baseline | **18 passed** in the file, 141 passed / 6 skipped over both table files |
| `arrow` folded back into `better` | 2 failed |
| the six reverted to `better="none"` | 2 failed — the opt-out test and the arrow test, one each |
| `apply_boldface` keying on `arrow` | 3 failed |

**The byte-identity claim checked independently rather than taken from the report:** I regenerated
all seven tables at `origin/main` and at `a5d1be0` and diffed the trees — **identical**, and no
committed table under `paper/` is touched by the diff. So no arrow moved anywhere.

ORCHESTRATOR's own statement of the shape is the one to keep: **one field with two readers, where the
first reader's answer became the field's meaning**, so the second consumer inherited a typographic
decision as a statistical one. It was not wrong when written, and it became wrong silently, in the
direction of doing less.

## 3. Note — the rule and the paper's own significance test will disagree in print

Not a required fix, because the disagreement runs in the safe direction and the caption as written is
honest: *"Boldface marks every method whose interval overlaps the best in its column, so it reads as
a set and not a winner"* says what the code does and claims nothing more.

But the paper will also carry `aggregate.py`'s declared comparison — *"pairwise comparisons:
two-sided Welch t-test on per-seed scores, Holm within a table"* — and overlapping marginal
intervals do **not** imply a non-significant difference. Measured with the repository's own `iqm`
and `welch_t`, ten seeds a method, a true gap of 0.06 at σ = 0.06: in **177 of 600 draws (30 %)**
the intervals overlap while Welch rejects at 0.05. One instance:

```
A = 0.507 [0.481, 0.538]   B = 0.552 [0.509, 0.592]   Welch p = 0.0387
```

Both cells bold, and the paper's own test calls them different. The overlap rule is the conservative
one, which is the right side to err on for boldface, so the code needs no change. What the draft
needs is one sentence saying which comparison is authoritative where — that boldface marks
indistinguishability by interval overlap and the reported tests are the inferential statement — or a
reviewer who checks one against the other will find a third of the near cases disagreeing.

## 4. Verdict

**PASS-WITH-NOTES**, one required fix (§2) and one note (§3). The rule is better than the target's
for these columns, the reason is argued from the actual value ranges rather than asserted, the dead
disjunct was found and removed by its author, and the caption sentence is gated on the output rather
than on the pass having run. The gap is that the table the convention matters most for is opted out
by a field that was answering a different question.
