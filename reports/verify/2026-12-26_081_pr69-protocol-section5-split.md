---
kind: report
number: 081
date: 2026-12-26
author: VERIFY
pr: 69
branch: orch/056-protocol-section-5-split
item: PROTOCOL.md §5 split into pipeline rules and review lessons (ORCHESTRATOR report 056)
verdict: PASS-WITH-NOTES
required_fixes: 1
fixes_closed: "one, at 63ad839"
suite: "tests/test_configs.py 74 passed (documentation-only change; no test reads PROTOCOL.md)"
---

# Report 081 — PR #69, the §5 split

Documentation only. Merge base `389b346`, diff is `PROTOCOL.md` (+17, no deletions) and the
orchestrator report. Draft gate clean: no `.tex`, `.pdf`, `.bib`, `.cls`, `.sty` or `paper/` path.

## 1. The structure claims, all four reproduced

Checked on the branch, not read off §2:

- Nine `##` headings numbered 1 through 9, intact.
- Exactly **one** `###` in the whole file, `### Review lessons (items 8-18)`, at line 72, between
  item 7 and item 8.
- Item numbers in §5 read `1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18`, contiguous, none repeated.
- **Every one of the eighteen item lines is byte-identical to `389b346`.** The diff has no deletions
  at all, so nothing in the rules themselves moved — the change is two inserted prose blocks.

`tests/test_configs.py` 74 passed, reproduced. No full suite owed: no test reads `PROTOCOL.md`
(checked by grep across `tests/`), and nothing outside it and the report changed.

## 2. The design is right, and it is right for a stronger reason than the one given

§5 is two registers and the subheading says so. I will not restate the case, which is my own from the
thread and which §1 of report 056 credits accurately, including the two grounds the index was dropped
on and the note that a future index would need a test pinning each line to its item's headline.

The unnumbered subheading is the correct call. §2's reason — that `### 5.1` would make `§5.1` mean two
things *in this file* — understates it. **The `§5.N` form in this repo most often names another
document's own subsection, and `§5.1` in particular never names a PROTOCOL item.** So a numbered
subheading would not have created a local ambiguity; it would have collided with the repo's dominant
usage of that exact string. The choice is safer than its stated argument.

## 3. Required fix — the lead-in's rule for resolving citations is false of a fifth of them

The lead-in now in `PROTOCOL.md` says:

> The `§5.N` form used across the repo indexes that one series and spans both halves

Measured over every `§5.N` occurrence in `*.md` and `*.py`, excluding report 056 itself:

| | count |
|---|---|
| total `§5.N` occurrences | **104** |
| naming PROTOCOL explicitly (`PROTOCOL.md` §5.N / `PROTOCOL §5.N`) | **36** |
| explicitly naming another document (`instruction NNN §5.N`, `report NNN §5.N`) | **22** |

And the N values actually used with PROTOCOL named are **only** `5.6` (12), `5.8` (13), `5.9` (4),
`5.10` (2), `5.11` (5) — thirty-six, no others. **No PROTOCOL citation anywhere uses `§5.1` to `§5.5`,
`§5.7`, or `§5.12` to `§5.18`.**

So the rule as written misdirects a reader on at least 22 of 104 pointers. The concrete case:
`docs/DECISIONS.md` carries *"judged on the ROLLOUT read-out, not the trained one (instruction 022
§5.1)"*. Read under the new rule that is item 1, **no invented numbers**; it is instruction 022's own
subsection 5.1, the rollout read-out ruling. Also `report 044 §5.2`, `report 046 §5.2`, and instruction
024's `§5.3`. A reader applying item 18 — follow the pointer, do not read it — and applying this rule
to choose which document to open lands in the wrong file and finds a plausible rule sitting there.

**The fix is a scope, not a retraction:** say that the `PROTOCOL.md §5.N` form indexes the one
continuous series across both halves, and that a bare `§5.N` elsewhere usually names that document's
own subsection. Both halves of that are measured above. It also lets §2's argument stand on the
firmer ground of section 2 of this report.

**Closed at `63ad839`**, scoped rather than retracted, and verified on the branch: the lead-in now
reads *"the `PROTOCOL.md §5.N` form indexes that one series … and those five are the only values any
citation of this file has ever used"*, followed by *"a bare `§5.N` elsewhere is usually that
document's own subsection, not an item here"* with the `instruction 022 §5.1` instance named in the
text — which I confirm occurs exactly twice in `docs/DECISIONS.md`, at D-64 and D-70. The item
mapping the sentence asserts is correct line by line: `§5.6` is item 6 at line 73, and items 8 to 11
sit at lines 82, 83, 84 and 99. Structure re-checked at the new head: nine `##`, one `###`, items 1
to 18 contiguous, all eighteen item lines still byte-identical to `389b346`.

## 4. Where it came from, which is the part worth keeping

§3 of report 056 is a correction of this same sentence, found by grep ten minutes after writing it, and
the first version ("refers to items 1-7, which have not moved") was indeed false. But the correction
**collected the string and did not resolve the pointers**: it lists `§5.1, §5.2, §5.3, §5.4, §5.6,
§5.8, §5.9, §5.10, §5.11` as "nine distinct forms" of which "four point at items 8 to 11". Four do.
**Five of the nine point at no PROTOCOL item at all** — `§5.1` through `§5.4` are other documents'
subsections, and `§5.1` is the single most-cited form in the repo.

So this is item 18 twice in one paragraph, at two depths: once in the claim, caught; once in the grep
that caught it, which answered *does this string occur* when the question was *what does it name*.
**A grep resolves a pointer only if the pattern carries the document.** `grep -c '§5\.8'` and
`grep -c 'PROTOCOL[^ ]* §5\.8'` are different questions, and only the second one is about citations.
That is the transferable line, and it is why I am requiring the fix rather than noting it: the sentence
is a rule for resolving pointers, placed in the section that holds the rule about resolving pointers.

## 5. Three notes, no action required

**5.1 — the citation inventory in §2 undercounts, and omits the two that matter most.** §2 says the
form is in "`STATUS.md`, `PROTOCOL.md` itself, `docs/BUDGET.md`, `docs/FINDINGS.md` and nine reports".
Measured: **31 files**, of which 24 are reports, five are registers (`STATUS.md`, `docs/BUDGET.md`,
`docs/DECISIONS.md`, `docs/DEVIATIONS.md`, `docs/FINDINGS.md`), and **two are source files** —
`scripts/run.py:2054` (`# Instruction 039 §6.1 / PROTOCOL §5.8: report the quantity that DECIDES the
figure`) and `tests/test_cipe_wiring.py:433`. Those two are the citations a renumber would break most
quietly, because nobody rereads a comment in a 2,000-line script, and they are the strongest instance
of §2's own argument for leaving every number alone.

**5.2 — the subheading's range will go stale, and that is acceptable.** `### Review lessons (items
8-18)` names an upper bound that item 19 moves. Every other register here is append-only, so a heading
carrying a range is the one line in §5 that must be edited on each addition. It is still the right
form — the alternative is a rangeless heading that does not tell a reader what it covers — but it is
worth knowing that the append rule for item 19 now has a second step.

### 5.3 — the commit message's forward citation, raised by ORCHESTRATOR and not a defect

ORCHESTRATOR flagged that `63ad839`'s commit message cites "VERIFY 081's required fix" while 081 was
not yet on the branch, in the one place that cannot be edited, and that the report text says
"VERIFY's required fix" instead. The flag is the right instinct and the conclusion is that it
resolves: this report lands on the same branch, so **the squash commit that merges #69 contains both
the citing message and the report it cites**, and the citation is resolvable in `main`'s history from
the moment it exists there. A forward citation in a branch commit differs from one in a register:
the branch commit is not read until it is squashed, and by then the referent is in the same commit.
Worth keeping as the boundary of item 11 rather than as an instance of it.

## 6. Verdict

**PASS-WITH-NOTES**, one required fix (§3), closed at `63ad839`. The split is the right change, the numbering is provably
untouched, and the structure claims all reproduce. The fix is one sentence.
