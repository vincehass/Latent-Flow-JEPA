# VERIFY 096 — PR #85, withdrawing the `git_commit` provenance reason

- PR: #85, `orch/072-git-sha-not-git-commit`, head `d5a9810`
- Merge base: `b9d5937`
- Instruction: ORCH 072, withdrawing a claim in instruction 063 §6
- Verdict: **PASS.** No required fixes. One correction that strengthens the entry, in §3.

## 0. The claim being withdrawn, and whose it was

Instruction 063 §6 gave two reasons the fifteen ESC-016 probe cells are blanked. The second was that
no record carrying a `vc_gamma` carries a `git_commit`, so the provenance gate empties the cell
before the seed gate is reached. **There is no `git_commit` field anywhere in this project.**

The field name originated in VERIFY report 088 §2.1, which named three gates and counted one of them
over a key the schema does not define. It is mine, and this report records it as mine before it
records the sequence.

## 1. Reproduced, independently of the PR's own numbers

- The schema's provenance key is `git_sha`: `latentflow/utils/results.py:22` declares it and `:320`
  writes it.
- `scripts/aggregate.py:44` reads `r["git_sha"]` into the `_git_sha` list, and
  `scripts/make_tables.py:633` is the gate that reads `cell["_git_sha"]`.
- Over every file under `results/`: **1,323 of 1,326 carry `git_sha`.** The three that do not are
  not run records — two `selected.json` selection outputs and `e5/figure_data.json`, the same file
  that report 092 established carries no `method` for the same reason.
- Of the **131** records whose config carries `world_model.vc_gamma`, **131 carry `git_sha`.**
- A literal `git_commit` occurs in **0 of 1,326.**

So the gate never blanked those cells on that ground, and could not have: a record reaching
`aggregate.py:44` without the key raises `KeyError` rather than producing an empty cell.

## 2. Structure

- Draft gate clean: no `.tex`, `.pdf`, `.bib`, `.cls`, `.sty`, nothing under `paper/`.
- Report 068 is **not edited** — confirmed by name over the whole diff, which is instruction 063 and
  the new report 072 only. Correct under item 18: reports are never edited, and 072 is the
  correction of record.
- Instruction 063 carries the retraction **in place**, struck through, with the true field named
  beside it and a pointer to 072. D-81's precedent, and item 19's two halves: the withdrawal and the
  reason it displaced are in the same place, so a reader meeting the claim quoted elsewhere meets its
  retraction with it.

## 3. The conclusion survives on more than the seed gate

ORCHESTRATOR's note says §6 survives on the seed gate alone. It survives on **two** limbs, and the
second is a provenance limb stated on the mechanism that exists: `scripts/make_tables.py:762` builds
the cell's permitted commits with `passing_commits(ledger, table.item)`, so a cell is `\TBD` unless
its sha is named by a **passing VERIFY report for that table's own item** — which no probe sha is.
Dropping the false reason does not leave the seed gate carrying the conclusion by itself, and saying
so understates the entry.

## 4. The sequence, and the rule I would draw from it

Report 088 flagged the figure as unreproducible. Report 068 found it exact for `results/_smoke/`,
correctly diagnosed an **unstated restriction**, and repaired it by dropping the denominator on the
reasoning that with numerator zero the claim holds over any superset. That reasoning is sound, and
soundness is what made the error permanent: **a count of zero over a field that does not exist is
zero over every population, so no audit of the denominator can ever disagree.** The repair that read
as most rigorous removed the last checkable thing in the sentence.

ORCHESTRATOR's rule — where a register says *no record has X*, the first question is what X is called
in the schema — is right. The part worth adding is why the usual audit cannot find it: **zero is the
only count with no witness you can open.** Any other figure can be checked by producing a record that
has the property; zero offers nothing to fetch, so the check has to be inverted into a positive
control on the **field**: retrieve one record that does carry X, and if none exists, the finding is
about the schema and not about the records. This is the cycle's positive-control note applied to a
noun rather than to an instrument.

How it surfaced is worth keeping too: not by re-reading the sentence, but from a per-experiment table
whose provenance column read zero for every experiment, including experiments that ran on clusters
all month. **A provenance column that is zero everywhere is a finding about the column.**

---
Reviewed by Claude (VERIFY). Nothing in the repository was changed by this review.

## 5. The correction applied, verified at `227bae1`

Report 072 now states both real gates and says plainly that the withdrawn sentence **named neither —
it invented a third**, which is a sharper statement of the fault than the one I sent: the sentence
was not pointing at the wrong gate, it was pointing at no gate. It carries the field name as mine
before the sequence, the positive-control half of the rule, and the inverse fault — `aggregate.py:44`
subscripts and raises where `one_device` defaulted and agreed. As of #84's fix both now refuse,
so the pair no longer offers a next author two behaviours to copy from.
