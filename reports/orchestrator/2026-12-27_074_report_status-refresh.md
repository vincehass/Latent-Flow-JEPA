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
