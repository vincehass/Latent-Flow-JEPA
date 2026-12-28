---
role: ORCHESTRATOR
kind: report
report: 086
date: 2026-12-28
item: "Not one table cell can print, and the pipeline reported it as \\TBD"
status: done
branch: orch/086-table-gate-unsatisfiable
---

# Report 086 — a gate no report can satisfy, printing the same `\TBD` as a gate still waiting

**Raised by:** the private technical report of 2026-12-28, defect 1. **Verified before fixing**, and
it holds. **Escalations:** none.

## 1. What is true

`format_cell` keeps a cell `\TBD` unless its sha is named by a passing VERIFY report **for that
table's item**. The seven tables declare `M2.2` (twice), `M2.3`, `M3.1`, `M3.4`, `M4.1`, `M4.2`.
The passing ledger holds **40** item strings and **the exact-match intersection is empty**, so
`passing_commits` returns `[]` for all seven and **no cell in the paper can print.**

Measured per table rather than in aggregate, which is where the first statement of this was too
coarse:

| situation | tables | what it means |
|---|---|---|
| item declared by **no report at all** | `tab:cipe`, `tab:twoagent`, `tab:ablation`, `tab:robust`, `tab:perturbseq` | the gate cannot be satisfied by any report, **present or future** |
| item declared, **every report FAILING** | `tab:grn`, `tab:collapse` (both `M2.2`) | checked, and it did not pass -- the gate doing exactly its job |

**So five of the seven are not waiting on VERIFY. They are waiting on someone noticing.** My first
write-up said all seven were in that state; two of them have a verdict, and it is FAIL.

## 2. Why the match must stay exact, which is the part that would have gone wrong

The convention started as bare milestone codes -- `M1.1` through `M2.4` are all in the ledger -- and
drifted into prose. **Five passing reports carry a table's code inside a longer item string:**

```
'M2.2 VERIFY 020 notes'
'M2.2 shared world model (DEV-008)'
'M2.2 (+ D-41 per-agent SR, instruction 012 addendum)'
'Instruction 020 item 8 (M4.1 pixel Push-T data and evaluation)'
'Instruction 020 items 9 and 12 (M4.2 Main-5 prediction, M4.4b P1-P7 verdicts)'
```

Loosening `passing_commits` to a substring match makes every table print. **It is the worst change
available, and my first two statements of why were both wrong -- the second more interestingly than
the first.**

I first said the trouble is that one of those reports checked *notes* rather than a table. True, and
too weak. I then said it would print cells **over a FAIL**, because `M2.2` is the item of the only two
tables with a verdict. **That is impossible** (VERIFY report 111): `passing_commits` reads the
**passing** ledger, and `verify_ledger` has already dropped every FAIL before a substring match could
see one. A loosening never consults those verdicts at all.

**What it would actually do is worse, and it is measured:**

| table | item | passing reports whose item *contains* it | shas they carry |
|---|---|---|---|
| `tab:grn`, `tab:collapse` | `M2.2` | 3 | `54f00a4`, `5d34dd0`, `8ff714c` |
| `tab:robust` | `M4.1` | 1 | `870e873…` |
| `tab:perturbseq` | `M4.2` | 1 | `4f22740…` |

**Four tables, not two, would fill with numbers stamped as VERIFY-passed, on passing reports carrying
real, resolvable shas.** Printing over a visible FAIL is absurd and somebody catches it on the first
read. **Four tables printing as verified, each citing a genuine passing report with a genuine commit,
is the version that survives review** -- and it is the one the loosening produces. Pinned as
behaviour in `test_loosening_the_match_would_overturn_two_failing_verdicts`, whose name now describes
less than it checks and is kept with a docstring saying so.

## 3. The fix: say which of the three it is

`declared_items` is `verify_ledger`'s population **without** the passing filter -- the right
population for asking *why* nothing printed, where the ledger is the right one for asking *whether*
anything may print. `gate_diagnosis` then separates three situations that printed identically:

* declared by passing reports that name no usable sha -- the template's `abc1234` is valid hex, so
  it reaches the ledger and is rejected later;
* declared only by FAIL or BLOCKED reports;
* **declared by no report at all**, where the message says the gate cannot be satisfied by any
  report and lists the longer item strings that contain it, labelled as not satisfying it.

Emitted once per table, not once per cell: the reason is a property of the item, and forty copies
would bury each cell's own reason.

**No gate is loosened and no cell prints that did not print before.** `make_tables.py` regenerated at
this branch and at main gives byte-identical `.tex` output over all seven files.

**That comparison was vacuous twice before it was true, and both failures were silent.** The first
attempt reverted the file with `git stash -u`, which had nothing to stash because the change was
already committed on the branch; the second used `git checkout -- scripts/make_tables.py`, which
restores from HEAD and therefore restored the change. Both runs compared the modified tree against
itself and printed IDENTICAL. It is right only from `git show origin/main:scripts/make_tables.py`,
checked by counting `gate_diagnosis` in the file actually used -- **0 for main's copy, 2 for this
branch's** -- before each generation. **Fourth instance this week of a check that could not fail**,
and the first where the instrument that was supposed to undo the change was the thing that did
nothing.

## 4. The ruling, so this does not recur

**`item:` in VERIFY frontmatter is an identifier, not a description.** Prose belongs in the body.
Nothing is edited retroactively: the five prose entries are reports that checked notes, a shared
world model and an instruction's items, so they are **not** evidence for a table cell and rewriting
their frontmatter would make them look like evidence they are not. The tables become printable when
a VERIFY report verifies a table under the bare code.

**The corpus already proves the point without any argument from principle** (VERIFY's find). Two
declared items are:

```
M4.4a (tables and E5/E6/E8 figures)
M4.4a (tables and E5\/E6\/E8 figures)
```

One item, written twice, split into two by an escape in the frontmatter. **A prose item string is not
a stable identifier even against its own author**, and nothing in the pipeline notices; the two sit in
`declared_items` as if they were different work.

## 5. Checks

- **17 tests**, four sabotages each asserted to land first across this file and `test_make_tables.py`:
  drop the diagnostic **8 failed**, collapse `gate_diagnosis` to one generic message **10**, give
  `declared_items` the passing filter (the wrong population) **6**, make `passing_commits` match on a
  substring **5**. Clean: **139 passed, 6 skipped**.
- Two of the fourteen are positive controls: an exactly-matching passing report still prints its
  cell with **no** diagnostic, and `declared_items` differs from `verify_ledger` by exactly the
  non-passing reports.
- `test_five_tables_name_an_item_no_report_has_ever_declared` asserts the ledger is non-empty
  **before** asserting the empty intersection -- an unparsed reports directory would satisfy the
  second clause on its own, and the finding would then be about the parser.
- `ruff` clean. The four E501 lines it reports in `make_tables.py` are pre-existing at `origin/main`;
  none of this change's lines exceeds 110.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
