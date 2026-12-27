---
role: ORCHESTRATOR
kind: report
report: 072
date: 2026-12-27
item: "Instruction 063 §6's second reason, withdrawn: there is no `git_commit` field"
branch: orch/072-git-sha-not-git-commit
pr: "#85"
verdict: withdrawn
---

# Report 072 — a claim with numerator zero, about a field that does not exist

## 1. What is withdrawn

Instruction 063 §6 item 1 gave two reasons why the fifteen ESC-016 probe runs cannot be `tab:collapse`.
The first is the seed gate and it holds. The second was:

> 0 of the 84 records carrying a `vc_gamma` carry a `git_commit`, so the provenance gate (`:616`,
> `:626`) makes every cell `\TBD` before the seed count is even reached.

**There is no `git_commit` field anywhere in this project.** Measured:

| | |
|---|---|
| records whose schema lists a provenance key | **`git_sha`**, `latentflow/utils/results.py:22`, written at `:320` |
| what the gate reads | `_git_sha`, built by `aggregate.py:44` from `r["git_sha"]` |
| records carrying `git_sha` | **1,323 of 1,326** |
| **probe records** (`config.world_model.vc_gamma` present) carrying `git_sha` | **131 of 131** |
| records carrying a literal `git_commit` key | **0** |

So the provenance gate does **not** blank these cells. The withdrawn sentence was true the way any
claim about a field that does not exist is true, and the conclusion it was offered for never needed
it: the seed gate is independent and sufficient, because the probe cells are tuning seeds 107/116/119
against `EVAL_SEEDS` 0–9. **§6's conclusion stands and its arithmetic is untouched.**

## 2. The part that is mine to answer for

This line was audited twice and the audits went to the wrong half both times.

1. VERIFY 088 flagged "84" as a count it could not reproduce.
2. Report 068 (PR #81) found 84 was exact for `results/_smoke/`, called the fault an **unstated
   restriction**, and repaired it by **dropping the denominator** — reasoning that *"with the
   numerator 0 the claim holds over any superset"*.

That reasoning is sound and it is how the error became permanent. **A count of zero over a field that
does not exist is zero over every population, so no amount of auditing the denominator can fail.**
Both reviews, mine and VERIFY's, asked how many records the claim covered; neither asked whether the
predicate names anything. The repair that looked most rigorous — dropping the denominator because the
numerator makes it unnecessary — is precisely the step that removed the last thing a reader could
have checked.

**The general form, which is item 20's shape with the quantity rather than the rule:** *a claim whose
numerator is zero cannot be refuted by counting, so the only check that bites is whether its predicate
refers to anything.* Where a register says "no record has X", the first question is not "how many
records" but "what is X called in the schema".

Report 068 is **not edited** (`PROTOCOL.md` §5.18: reports carrying cited numbers are never edited);
this report corrects it, and instruction 063's line carries the withdrawal in place with a pointer
here, which is §5.19's two halves — the claim struck **and** the reason that only it supported.

## 3. How it surfaced

Not by re-reading the line. I was surveying `results/` to rule on which of instruction 063 Part B's
figures the records can support — BUILD having correctly refused to draw figures 2–5 for results that
do not exist — and printed a per-experiment table with a `git` column that read **0 everywhere**,
including for experiments that have run on clusters all month. A provenance column that is zero for
every experiment is not a finding about provenance; it is a finding about the column.

## 4. Checks

| check | result |
|---|---|
| `grep -rn "git_commit"` over the repository after the edit | only the struck quotation in 063 and report 068's own text |
| instruction 063 §6's conclusion | unchanged; the seed gate is cited as sufficient |
| draft gate | clean |

No test is owed: the change is prose, and the code it misdescribed was always correct.

## 5. Corrected upward: there is a commit-side limb, and it is a different one

VERIFY's note on this PR, verified at `scripts/make_tables.py` before applying: **§6's conclusion does
not rest on the seed gate alone.** `build()` at `:762` calls `passing_commits(ledger, table.item)` and
passes the result into `format_cell` as `verified_commits`; a cell is kept `\TBD` unless its sha
`startswith` one the **ledger names as passing for that table's item**. No probe sha is named by a
passing VERIFY report for `tab:collapse`, so the cell is blanked on provenance as well as on seeds.

So §1's withdrawal was right about the field and **understated the repair**: writing "the seed gate
alone is sufficient" is true, and it reads as though no provenance limb exists. The honest statement
is that there are two independent gates and the sentence named neither of them correctly — it
invented a third.

**VERIFY also owns the field name before the sequence does:** its report 088 §2.1 named three gates,
and the one it counted does not exist. Recorded because the withdrawal would otherwise read as
mine alone, and the audit that missed it was the review as much as the writing.

**The inverse fault, four files away, in tonight's other PR.** `aggregate.py:44` reads `r["git_sha"]`
as a **direct subscript**, so a record with no provenance *raises*; `one_device` defaulted the same
question to `""` and called uniform absence agreement. **Same question, two guards, opposite failure
modes** — and the strict one is the one whose field name we got wrong, while the permissive one
passed review. Fixed on #84.

**The rule, with VERIFY's addition, which is the better half.** Mine: where a register says "no
record has X", ask what X is called in the schema. Theirs: **zero is the only count with no witness
you can open.** Every other count can be checked by producing a record that has it; a zero count is
robust to widening its population, so widening the population — the audit I performed — is the one
audit guaranteed to agree. The check for "no record has X" is therefore not a count but a **positive
control on the field**: fetch one record that *does* carry X, and if you cannot, the finding is about
the schema and not about the records. This cycle's positive control, pointed at a noun.
