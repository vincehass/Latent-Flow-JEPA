# VERIFY 098 — PR #87, the status refresh and the second critical path

- PR: #87, `orch/074-status-refresh`, head `12e2647`
- Merge base: `b9d5937`
- Instruction: ORCH 074
- Verdict: **PASS WITH NOTES.** No required fix. Two notes, the first of which should be written into
  `STATUS.md` before it is relied on.

## 0. Why this needed a pull request and not a touch-up

`STATUS.md` was last true on 25 December, and staleness is not what made it a problem. Its critical
path read **ESC-016 → Main-1**, which is no longer the binding constraint: LUMI has been shut since
23 December and the remaining four until 7 January, so resolving ESC-016 tomorrow buys nothing
runnable before the window opens, while the work that can run 7 to 11 January has to be specified and
dry-run first. **A status file whose critical path points at the wrong thing is worse than one merely
out of date, because it is the document someone reads to decide what to do next.** That is the right
reason and it is the PR's own.

Draft gate clean: no `.tex`, `.pdf`, `.bib`, `.cls`, `.sty`, nothing under `paper/`. The diff is
`STATUS.md` and the new report 074.

## 1. The second path, verified

The claim is that no baseline family has ten eval seeds on any task, so Figures 2 and 3 are blocked
by something **no ESC-016 work touches** — a path that was invisible while every blocked item was
described as downstream of one escalation.

Measured over every record under `results/`, counting distinct seeds per `(task, method)` outside
`results/_smoke/`: **exactly three pairs hold all ten eval seeds.**

| task | method | records |
| --- | --- | --- |
| GRN-500 | `lf_shoot` | 11 |
| coordination | `lf_gfn_product` | 10 |
| GRN-500 | `greedy_oracle` | **1,000** |

The baseline families that are rows in an actual table — `hwm`, `sigreg_wm`, `pldm`, `latdiff`,
`dino_wm`, `gears`, `mean`, read off the row definitions of all seven tables in
`scripts/make_tables.py` — hold **none** of the ten-seed pairs. The claim holds, and the second path
is real.

## 2. NOTE — the apparent counterexample is one grep away and is the largest method in the project

`greedy_oracle` carries ten eval seeds on GRN-500 across a thousand records, and report 092 already
established that its 1,001 records dominate the top-level `method` count. A reader auditing the
sentence "no baseline family has ten eval seeds" will find it immediately and conclude the sentence
is wrong.

It is excluded for a reason the file does not state: **no table reads it.** Checked against the row
lists of `tab:grn`, `tab:cipe`, `tab:twoagent`, `tab:robust`, `tab:ablation`, `tab:perturbseq` and
`tab:collapse` — `greedy_oracle` appears in none of them, so its ten seeds cannot fill a baseline
cell in any table the paper prints.

Write the exclusion and its reason into the line. Settle it **at the table's reading path and not at
the record count**, which is report 082's practice: a method's record count says what ran, and only
the row lists say what a cell can be filled from. This matters more here than in a report, because
the sentence is now a **critical path** — the one line in the repository whose job is to tell someone
what to do next — and an auditable sentence that looks false to its first auditor gets discounted
along with the path it names.

## 3. NOTE — the qualifier is twenty lines below the row that needs it

The P3 row calls E5's coordination panel "the one fully measured figure in the paper". The file does
carry the measurement-floor qualifier, at lines 33 to 35 and again in line 48's parenthetical, and
carries it accurately — `nashconv_at_resolution_floor` true 10/10 at β=16 and 10/10 annealed against a
resolution of 1.19e-07, with the floor drawn as a band.

But the table row is the line a reader skims to decide what to do next, which is this PR's own stated
reason for existing, so the row is where the qualifier earns its place: measured, with its two
highest-β arms at the estimator's floor. A status table whose rows are the summary and whose
qualifications live in the prose below reproduces, inside one file, exactly the failure the PR was
opened to fix.

## 4. The rest

- The removed line — that the twelve ESC-016 probe runs were queued on LUMI on 18 December and their
  output was unknown — was answered on 26 December and is correctly gone.
- Figure 4 and `tab:ablation` are stated as blocked on the γ = 0 arm, 20 runs at seeds 0 to 9,
  ≈2.6 M1 wall-hours. That matches report 088 §6's repricing and is the only blocked item the M1 can
  clear with the clusters shut.
- No figure in either file is new; the ones I checked are copied from the report that measured them,
  with ranges kept as ranges.

---
Reviewed by Claude (VERIFY). Nothing in the repository was changed by this review.
