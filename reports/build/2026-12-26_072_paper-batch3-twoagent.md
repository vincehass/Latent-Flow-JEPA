---
role: BUILD
report: 072
date: 2026-12-26
item: "Instruction 042 §3, batch 3 — `tab:twoagent` restructured, with E4 and E6; and three generated tables have no home in the source"
status: done
branch: build/042-paper-batches
pr: ""
commit: 19e29d0
instruction: reports/orchestrator/2026-12-25_042_instruction.md
tests: "not run — no repo source changed on this branch; sabotage E for the new tabular check is in §2"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: ""
results_written: []
decisions_used: [D-18, D-25, D-26, D-27, D-40, D-41, D-76, D-78]
deviations: [DEV-007, DEV-019]
escalate: false
blockers: []
---

# Report 072 — batch 3

Thirteen rows: **10, 12, 22, 28, 32, 33, 39, 62, 65, 66, 67, 73, 74**, applied to `main.tex`
(`tab:twoagent`) and `appendix.tex` (the E4 and E6 paragraphs). **Nothing from `paper/` is
committed.** Report 070 §1 still stands: no compile is possible.

## 1. A finding: three generated tables have no home in the paper

Batch 3 was supposed to be `tab:twoagent` (13 rows) plus `tab:collapse` (2). **`tab:collapse` does
not exist.** Comparing what each side has:

```
labels defined in paper/latent-flow-v2/:  tab:cipe tab:grn tab:hparams tab:predictions tab:robust tab:twoagent
tables scripts/make_tables.py generates:  tab:ablation tab:cipe tab:collapse tab:grn tab:perturbseq tab:robust tab:twoagent
```

So `make_tables.py` generates **`tab:ablation`, `tab:collapse` and `tab:perturbseq`, and the source
defines no environment or label for any of the three.** (`tab:predictions` is the other way round —
hand-written in the source, not generated.) Row 44 already reported this for `tab:ablation`; it is
not one table's problem but three, and `docs/PAPER_TODO.md` has five rows (44, 47, 55, 61, 63) whose
target is a caption on a table that cannot be captioned yet.

**Rows 61 and 63 are therefore not applied here.** They ask for caption wording on `tab:collapse`;
writing it would be `PROTOCOL.md` §5.11's defect again. They join 44, 47 and 55 in a batch that
creates the three environments first. That is a larger change than a caption edit — it adds tables to
a paper — so it is stated here rather than slipped into a batch.

## 2. `tab:twoagent` is restructured, not merely recaptioned

Two rows required changing the table itself:

- **Row 74** — the NashConv column is **PushT-2 only**. Maze2D-2's NashConv column is removed,
  including its preliminary values, because that estimator is near-vacuous on the task: the baseline
  reward is dominated by `exp(−19.36) ≈ 3.9e-09` and the −1 collision branch, so almost every
  per-episode gain is exactly 0 or exactly 2/64. The caption states which task the column covers and
  that the other was not measured.
- **Rows 32 and 33** — Maze2D-2 gains `SR_agent` and a **collision-rate** column beside the joint
  rate, since the per-agent rate carries no collision term and alone reads as better coordination
  than it is.

Net: Maze2D-2 goes from 4 columns to 5, PushT-2 keeps 3, and the preamble goes from
`{lccccccc}` to `{lcccccccc}`. The new cells are `\TBD` — there are no VERIFY-passed values for
either rate, and rule 1 says the cell stays `\TBD`.

**This is the batch where a miscounted column would have been a compile error I cannot see**, so I
added a tabular-width check to the checker: it reads each `tabular` preamble, counts its columns, and
flags any row with more cells, skipping rows whose width is set by `\multicolumn` or a rule. Before
the edit the seven data rows were 8 cells wide; after, all seven are 9, against a 9-column preamble.
Sabotaged once, per instruction 031/032 §5:

```
=== SABOTAGE E: one data row given a ninth alignment tab ===
1 finding(s):
  - sab_E/main.tex:~421: tabular declares 9 columns, a row has 10 cells
```

That is the "Extra alignment tab" error, caught without a compiler.

## 3. What the caption now carries

Row 74's scope sentence and its reason; row 22's warning that under PushT-2's friction **both pushers
idling is a Nash equilibrium**, so a NashConv of 0 does not distinguish coordination from joint
paralysis, and that NashConv is printed next to Success for that reason; row 65's argument, which is
the same one, now appearing as the justification for cutting the Maze2D-2 column rather than as a
caveat on a column that is still there; rows 62 and 67's bands — Maze2D-2's demonstrator at
**ε = 0.1** reaching `SR_agent` 0.060–0.125 against a no-op floor of 0.015, with ε = 0's higher
0.140–0.180 explicitly *not* the comparison, and PushT-2's **0.000–0.220** with the block moved in
every episode by the reference and a method at 0.000 sitting at the uniform floor; row 67's
measurement that the 5×5 grid is not the limit (0.23301 continuous against 0.22330 quantised, 95.8 %
retained), which the paper must quote before explaining any low PushT-2 number by the
discretisation; row 66's note that PushT-2's counts and mixture are ours; row 12's note that
log-reward columns report a different estimand with nothing converted; and rows 10 and 73's statement
that GRN-500-2A was not run.

## 4. E4 and E6

**E6** (row 62, and rows 28/32/33's text half): the analysis item now says the curve against N is read
off the per-agent rate with the joint rate beside it, that the joint rate is 0.000 from N = 4 up and
bound there by the collision rule and not the noise (0.000 at a 0.755 collision rate with no noise at
N = 8), and that `SR_agent` is nearly flat (0.225 / 0.147 / 0.158 / 0.149) — so **if P5 predicts
degradation, a flat curve is evidence against it and is reported as such.** A new item gives what the
task can express, with the ε = 0.1 and ε = 0 bands, the 50/50 training mixture's 0.040–0.073, the
no-op's 0.015, and the floor's one quirk: no *episode* starts inside the 1.0 tolerance (0 of 100) but
one agent *slot* does (minimum 0.7286, 1 of 200), so one of the no-op's three slots was already home
at t = 0. It closes with the general rule, that any figure measured off a scripted demonstrator names
the ε it was planned at.

**E4** (rows 32 and 73): GRN-500-2A dropped from the setup with an explicit not-run clause, and the
metrics item now says which SR is meant on Maze2D-2 and that NashConv is PushT-2 only.

## 5. Still owed

- **12** and **39** owe `tab:grn`'s caption, and 39 also the contributions list — batch 5 and a
  main-text pass.
- **28, 32, 33** owe E6's **figure** caption, and 32 owes P5's verdict. Both are generated or
  results-dependent and cannot resolve now; the text halves are done.
- **61, 63** are moved, as §1 explains.

Rows 10, 22, 62, 65, 66, 67, 73 and 74 are complete.
