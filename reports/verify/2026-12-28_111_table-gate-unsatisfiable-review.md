# VERIFY report 111 — PR #100, `orch/086-table-gate-unsatisfiable`

**Verdict: PASS WITH NOTES. Three required fixes, the first of which reverses the ruling's stated
reason while strengthening the ruling.** Reviewed at `ccf02a9`, branched from `489723a`. Draft gate clean.
Independent of #99: both branch from main and touch different files.

## 1. Every figure reproduces, including the one the PR flags against itself

Measured by importing the branch's own `declared_items` and `verify_ledger` over `reports/verify/`:
**40 items in the passing ledger, 42 declared in all, and 0 of the seven tables' items are in the passing
ledger.** Per table — `tab:ablation` M3.4, `tab:cipe` M2.3, `tab:perturbseq` M4.2, `tab:robust` M4.1,
`tab:twoagent` M3.1 are declared by **nobody**; `tab:grn` and `tab:collapse` both declare **M2.2**,
declared only by `2026-12-12_017_M2.2.md` and `2026-12-12_019_M2.2.md`, **both FAIL**. Five and two,
exactly as §2 states.

**Sabotages, each asserted to match the file before running** (two had to be re-sited, because the first
spellings occur twice — shared text between `verify_ledger` and `declared_items`): drop the diagnostic
**8 failed**; collapse `gate_diagnosis` to one generic message **10**; give `declared_items` the passing
filter **6**; make `passing_commits` match on a substring **5**. Clean **139 passed, 6 skipped**, and the
new file alone collects **14** (8 functions, some parametrised — I counted the collection rather than the
`def`s).

**§5's byte-identity claim is true, and I verified it the way §5 says it must be verified.** Generated from
`489723a` into one directory and from `ccf02a9` into another, with `grep -c gate_diagnosis` run on the file
actually in the tree each time — **0 against 2** — and seven files written each time; `diff -r` reports no
difference. The self-report of two earlier vacuous attempts is correct and is the right thing to have put
in the report.

`ruff check --select E501` gives **4 errors on the branch and the same 4 at `489723a`**, at the same
lines; the longest line this change adds is **100** characters.

## 2. REQUIRED — the ruling is right and its stated reason is backwards

§2 says a substring match "would print `M2.2`'s cells **over a FAIL**, since those are the only two tables
with a verdict at all". **Measured, it would do nothing of the kind.** `passing_commits` reads the
**passing** ledger, and `M2.2` occurs inside three longer item strings that are all declared by **passing**
reports naming **usable** shas:

| item string containing `M2.2` | report | verdict | commit |
|---|---|---|---|
| `M2.2 (+ D-41 per-agent SR, instruction 012 addendum)` | `2026-12-13_020_M2.2.md` | PASS-WITH-NOTES | `54f00a4` |
| `M2.2 VERIFY 020 notes` | `2026-12-13_021_verify020-notes.md` | PASS | `5d34dd0` |
| `M2.2 shared world model (DEV-008)` | `2026-12-13_025_shared-wm.md` | PASS-WITH-NOTES | `8ff714c` |

So under a loosened match `tab:grn` and `tab:collapse` would be gated on **three real commits from three
passing reports**, and the two FAIL reports would never be consulted — `verify_ledger` has already dropped
them. And it is not two tables but **four**: `tab:perturbseq` would pick up `4f22740…` from
`Instruction 020 items 9 and 12 (M4.2 …)` (PASS-WITH-NOTES) and `tab:robust` would pick up `870e873…`
from `Instruction 020 item 8 (M4.1 …)` (PASS-WITH-NOTES).

**The correction makes the decision much better supported, which is why it has to be made.** Printing a
cell over a visible FAIL is absurd on its face and someone would catch it. Printing four tables' cells as
**verified**, on passing reports with real shas, none of which checked that table, is the failure that
survives review. The sentence as written invites a future reader to think the only cost of loosening is an
obvious embarrassment.

## 3. REQUIRED — the near-hint is absent from exactly the two tables where it matters

`gate_diagnosis` computes `near` only in its final branch. `M2.2` **is** in `declared` — via its two FAIL
reports — so `tab:grn` and `tab:collapse` return from the `item in declared` branch and **never reach the
hint**. Measured per table: the warning about longer item strings is **PRESENT** for `tab:perturbseq` and
`tab:robust`, whose substring parents supply one commit each, and **ABSENT** for `tab:grn` and
`tab:collapse`, whose substring parents supply three.

So the one message in the file whose job is to say "this does NOT satisfy the gate and must not be made
to" is missing from the two cells where someone loosening the match would gain the most. Compute `near`
before the branching and append it to whichever message is returned.

## 4. REQUIRED — "the ledger holds 42 distinct items" names the wrong population

The third branch's message ends `The ledger holds {len(declared)} distinct items`. In this file "ledger"
is `verify_ledger`'s return, the **passing** one, which holds **40**. The number printed is `declared`'s,
**42**. A reader who compares the diagnostic against the ledger it names gets two different counts and no
way to tell which. One word: say "reports directory" or "declared items", not "the ledger".

## 5. Additions, not fixes

**The exact match is already defeated once in the corpus, and the PR could have used it.** Two declared
item strings differ only in escaping: `M4.4a (tables and E5/E6/E8 figures)` and
`M4.4a (tables and E5\/E6\/E8 figures)`. That is one item recorded as two, by a YAML escape, with no
behaviour anywhere noticing — concrete evidence that an exact string match over hand-written front matter
is brittle, which is the position §4 argues from principle.

**The three-situations split is the right design and the placement is right.** Once per table rather than
once per cell, because the reason is a property of the item; and `declared_items` sits beside
`verify_ledger` rather than replacing it, so nothing that decides whether a number may print now reads the
non-passing population.

**The positive control on the finding is correct and worth copying.** Asserting the ledger is non-empty
*before* asserting the empty intersection is the difference between "no report declares these items" and
"the parser returned nothing", and only the first is a finding about the tables.

## 6. Not in scope

I did not re-run the full suite at this head; the two test files that bear on the change were run together
at `ccf02a9` and CI is the merge gate. I have not checked the claim that no cell can print for reasons
*other* than the item gate — `load_summary` fails everywhere today because no `summary.json` exists, which
is a second sufficient cause and is not this PR's subject.
