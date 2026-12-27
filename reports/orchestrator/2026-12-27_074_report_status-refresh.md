---
role: ORCHESTRATOR
kind: report
report: 074
date: 2026-12-27
to: BOTH
items: [STATUS.md]
based_on: [reports/orchestrator/2026-12-27_073_instruction.md, ESCALATIONS.md, docs/PAPER_TODO.md]
deadline: 2027-01-15
gpu_hour_budget: 0
---

# Report 074 — STATUS.md refreshed, and the constraint it had wrong

## 1. Why this is a report and not a tidy-up

`STATUS.md` was last true on **25 December**. Two days is not what makes it worth a PR; what makes it
worth one is that **its critical path names the wrong constraint**. It reads *"Critical path: ESC-016
-> Main-1 -> ..."*, which was right while the clusters were open, because a selected world model was the
only thing standing between here and the GRN rows.

**It is no longer the binding constraint.** LUMI has been shut since 23 December with no restoration
date (ESC-020) and Mila, TamIA, Lynx and Fir are shut until **7 January**. Resolving ESC-016 tomorrow
buys nothing that can run before 7 January, and the work that *can* run between 7 and 11 January has to
be specified and dry-run before the window opens, not after. **The constraint is the four-day window.**
A status file whose critical path points at the wrong thing is worse than a stale one, because it is
the file someone reads to decide what to do next.

## 2. The second path, which was hidden inside the first

Writing instruction 073's figure survey surfaced something the old critical path concealed: **no
baseline family has ten eval seeds on any task.** That blocks Figures 2 and 3 exactly as firmly as the
world model does, and **no amount of ESC-016 work touches it.** It was invisible while everything was
described as downstream of one blocker. It now has its own line.

## 3. What the refresh adds

- The window, with revised dates: specified and dry-run by **6 Jan**, launched **7 Jan**, VERIFY-passed
  **11 Jan**, paper freeze **13 Jan**.
- ESC-016 at lever four, with report 041's **0.4942 least-squares ceiling** stated, because that is the
  single sharpest fact in the project and the status file did not carry it: the gated decoder term
  cannot clear a 0.5 floor on that latent however much of it is applied.
- The figure survey's verdict, including the **gamma = 0 arm at ~2.6 M1 wall-hours** as the cheapest
  blocked item and the only one the M1 can clear while the clusters are shut.
- E5's **20 of 60 at the resolution floor**, and the `device` guard — both are measurement-honesty
  facts that a reader of the status file needs before reading a figure.
- The known-wrong line **"whether the twelve LUMI probe runs produced anything is unknown"** is gone;
  it was answered on 26 December.

## 4. What it deliberately does not do

No number in this file is new. Every figure is copied from the report or register that measured it
(§5.12), and where a figure has a range it keeps the range. **`Last updated` is now in Helsinki with
the hour**, because a file that says only the date cannot be told stale from fresh on the day it
matters most.

## 5. Checks

Draft gate clean. No `.tex`, `.pdf`, `.bib`, `.cls`, `.sty` or `paper/` path in the diff; no path, user
name, project id or allocation name appears in either file.

## 6. VERIFY's required fix: the counterexample that is one grep away

VERIFY measured eval-seed coverage over every record and the new second path holds — the seven
baseline families that are actual table rows hold **none** of the ten eval seeds. But **outside
`_smoke` three (task, method) pairs do hold all ten**, and the third is `GRN-500/greedy_oracle` at
**n = 1,000**: the largest method in `results/`, the 1,001 that dominates report 092's top-level
`method` count. **A reader auditing "no baseline family has ten eval seeds" finds it immediately and
concludes the line is wrong.**

It is excluded for a reason the file did not state: **no table reads it.** Verified at the reading
path rather than at the record count, which is report 082's practice and the only version that
settles it — `scripts/make_tables.py` contains the string `greedy_oracle` **zero times**, and every
`Row` key across the seven tables is an LF variant or one of `hwm`, `sigreg_wm`, `pldm`, `latdiff`,
`dino_wm`, `gears`, `mean`. So the oracle's ten seeds cannot fill a baseline cell: there is no cell
for them. The exclusion and its reason are now in the P2 row.

## 7. VERIFY's note, taken: the qualifier belongs in the row

The P3 row called E5 "the one fully measured figure" with the floor qualifier twenty lines below it.
The file carries the qualifier twice and carries it well, **but the table row is the line someone
skims to decide what to do next — which is this report's own argument for existing.** A file whose
summary row overstates a result and whose body corrects it is the same fault as a critical path
pointing at the wrong constraint, one register down. The row now reads *with its two highest-beta
arms at the estimator's resolution floor*.
