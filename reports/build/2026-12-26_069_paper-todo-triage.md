---
role: BUILD
report: 069
date: 2026-12-26
item: "Instruction 042 §2 — triage of all 76 PAPER_TODO rows into applies-now, needs-a-number, needs-Vincent"
status: done
branch: build/042-paper-triage
pr: ""
commit: f9436ab
instruction: reports/orchestrator/2026-12-25_042_instruction.md
tests: "not run — no repo source changed on this branch"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: ""
results_written: []
decisions_used: [D-1, D-47]
deviations: []
escalate: false
blockers: []
---

# Report 069 — the triage, before any edit

Instruction 042 §2 asks for the split before the batches, because *"'most of them' is my reading of
the register and not a measurement, and if bucket (a) is small the plan changes."*

**It is not small. 66 of 76 rows apply now.** The register is overwhelmingly made of edits whose
evidence is already committed; only 8 rows wait on a number and 2 on Vincent. So §3's plan stands as
written, and the rest of this report is the row-by-row warrant for that claim plus two findings about
the register itself.

| bucket | rows | count |
|---|---|---|
| **(a) applies now** | 1 2 4 5 6 8 9 10 11 12 15 16 17 18 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 42 43 44 46 47 48 50 51 52 53 54 55 56 57 58 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 76 | **66** |
| **(b) needs a number we do not have** | 3 13 14 19 41 49 59 75 | **8** |
| **(c) needs Vincent** | 7 45 | **2** |

66 + 8 + 2 = 76, and rows 41 and 59 are counted once each in (b) while carrying a half that applies
now — named below so neither half is lost.

## 1. Bucket (b), row by row — why each is blocked and on what

**3 — the hardware line.** Blocked *and* stale, which is why instruction 042 §4 singles it out. The
row names an H100; instruction 017 §3 superseded that with the MI250X, and D-1 fixes one GPU type for
the paper. The number cannot be settled while both machines are closed, and whichever GPU the final
timing runs use decides it. **Applied last, per §4.**

**13 — how close the measured success rates sit to 1.0.** Wants Main-1's SR per method.
`results/main1/` holds 10 records and all ten are `GRN-500/lf_shoot` — one method of nine. The
sentence compares across methods, so one method's column cannot write it.

**14 — the baseline search ranges** marked "table (unverified)". These want the *source PDFs* of the
baseline papers, not a run of ours. A reading task, and it needs no machine; it is in (b) rather than
(a) only because the numbers are not ours to measure and nobody has read them yet.

**19 — PLDM's coefficients.** Same shape as 14: nobody has read `sobal2025pldm` App. J.2 as source
text. A source, not a run.

**41 — SPLIT.** The τ half **applies now**: τ = 18.657539297044025 and `tau_median_per_seed` sit in
the committed `results/grn500-oracle/GRN-500/calibration/seed_0.json`. The SR-closeness half is
row 13's blocker — Main-1's other eight methods. I will apply the τ half in §3's batches and leave
the SR clause `\TBD`, marking the row half-applied rather than done.

**49 — sixteen declared metrics that no runner writes.** This is a wiring task, not a measurement:
until a runner emits them the cells stay `\TBD`, which is rule 1's correct outcome, not a gap to fill.

**59 — SPLIT.** The text half **applies now**. The figure half wants the effective-rank metric
from *final* ablation runs. Thirty-two committed records carry it, under the names
`val_effective_rank` and `val_target_effective_rank`, and the census is:

| count | root | experiment | `wm_steps` | `git_dirty` |
|---|---|---|---|---|
| 20 | `results/main1_tune/` | `main1_tune` | 10000 | false |
| 3 | `results/_smoke/` | `main1_tune` | 20000 | false |
| 3 | `results/_smoke/` | `decode_online_eta0.1` | 20000 | false |
| 3 | `results/_smoke/` | `decode_online_eta1.0` | 20000 | false |
| 3 | `results/_smoke/` | `decode_online_eta10.0` | 20000 | false |

Neither block can source the figure, and for two different reasons. The 20 are **tuning** runs at
half the phase-1 budget (10,000 of D-21's 20,000) on D-37's single tuning graph, selected on
validation — not final runs. The 12 are at full budget on a clean tree, and nine of them are a real
`decode_online_eta` ablation; their only disqualification is the root they were written to, and
rule 7 says `results/_smoke/` is never aggregated. So the figure waits on queue item 7 (M3.4), not on
a paper edit.

**75 — conditional** on whether E8 and E11 land before the 11 Jan freeze. Both are currently out of
scope, so the row's own condition is unresolved rather than its number missing.

## 2. Bucket (c) — the two that are Vincent's

**7 — ESC-004.** The row says so itself: *"Pending Vincent's answer in ESC-004."* The GRN-500
optimality gap is 0.000 for every method as literally specified, because `R = exp(-‖x_T-x*‖²)` is
numerically zero on this task (the best achievable plan reaches ‖x_T-x*‖² = 282, so R = 4e-123).
What units to report it in is a protocol question, not an edit.

**45 — adopt the generated tables?** Whether to drop the grey orientation numbers and the
hand-written captions in favour of `paper/tables/`'s generated output changes what the paper shows a
reader. Mine to prepare, not to decide.

## 3. Two findings about the register itself

### 3.1 Instruction 042 §5's register does not exist — §5 cannot be executed as written

§5 asks me to fold A1–A8, P1–P7 and C1–C7 in as rows. Checked:

- `docs/PAPER_APPROVALS.md` is on **no branch**, has **0 commits in all-branch history**, and is not
  gitignored — it has never existed.
- No `A1`–`A8` or `C1`–`C7` items appear anywhere in `docs/`, `reports/` or any remote branch.
- P1–P7 exist, but only as the pre-registered predictions in `docs/EXPERIMENTS.md` and
  `latentflow/stats/predictions.py`. Those are predictions awaiting verdicts, not answered paper
  edits, so folding them in as PAPER_TODO rows would mix two registers.

Instruction 020 item 13 schedules `PAPER_APPROVALS.md` to be **created from 3 Jan**. So §5 points at
a file that is correctly scheduled but not yet written — exactly the defect `PROTOCOL.md` §5.11 names,
*"a pointer written before the thing it points at exists."* I have not created the file to satisfy
the pointer: inventing a register so that an instruction resolves would make up its contents.
**§5 is deferred until the file exists; nothing else in 042 depends on it.**

### 3.2 A correction to my own earlier malformed-row count

Before this report I recorded six malformed `PAPER_TODO` rows on main — 7, 38, 39, 40, 41, 65 — and
noted that "row 65 is repaired nowhere." **Both halves of that are wrong, and the second is wrong in
a way worth stating.** I had counted raw `|` characters. Rows 7, 40 and 65 contain *escaped* pipes
inside maths — `exp(-\|\|x_T-x*\|\|^2)` — which render as literal pipes and do not open a cell.

Counting unescaped pipes only:

```
main (working tree) distribution: {6: 76} mode: 6
  rows off the mode: []
  n rows: 76
pre-#51 distribution: {6: 71, 14: 1, 5: 3, 7: 1} mode: 6
  rows off the mode: [7, 38, 39, 40, 41]
```

So: five rows were genuinely malformed, PR #51 repaired all five, and **every one of main's 76 rows
now renders with exactly six fields**. Row 65 was never malformed and needed no repair — my
"repaired nowhere" was an artifact of the counter, not a fact about the register. Nothing is
outstanding here, and no report is edited for this: the earlier figure is quoted above so the
correction travels with it.

## 4. What bucket (a) touches, and the batch order §3 will follow

Grouping the 66 rows by the paper target named in their third column (rows naming more than one
target are counted under each):

| target | rows touching it | target | rows touching it |
|---|---|---|---|
| `app:tasks` | 19 | `tab:cipe` | 4 |
| `app:metrics` | 15 | `app:extra` | 4 |
| `tab:twoagent` | 13 | `app:baselines` | 3 |
| `app:impl` | 9 | `tab:predictions` | 3 |
| `tab:grn` | 9 | `app:design` | 2 |
| `app:common` | 7 | `tab:ablation` | 2 |
| `tab:robust` | 6 | `tab:perturbseq` | 2 |
| `tab:hparams` | 5 | `tab:collapse` | 2 |

plus one row each for `app:experiments`, `app:notation`, `main.tex` and `sec:experiments`, and three
whose target column names no `app:`/`tab:` key.

So the batches §3 asks for fall out of the register rather than out of my ordering. Proposed, largest
coherent unit first so that a recompile exercises the most text per pass:

1. `app:tasks` (19) — task definitions, where D-47's set-vs-sequence corrections concentrate.
2. `app:metrics` (15) + `tab:predictions` (3) — metric definitions and the prediction discussion.
3. `tab:twoagent` (13) + `tab:collapse` (2) — the two-agent tables, including row 65's caption.
4. `app:impl` (9) + `app:common` (7) + `tab:hparams` (5) — implementation and protocol text.
5. `tab:grn` (9) + `tab:cipe` (4) + `tab:robust` (6) + the remaining tables.
6. `app:extra` (4) + `app:baselines` (3) + `app:design` (2) + the four singletons.
7. **Row 3 last**, per §4.

Each batch recompiles before the next, new LaTeX warnings reported, old text quoted row by row, and
rows marked applied with this report's successor number. **Nothing from `paper/` is committed** —
rule 8 and §3 both say so, and the only thing that lands in git is the row markings in
`docs/PAPER_TODO.md` and the reports.

## 5. Status of the other chain

Instruction 045's generation is running as I write: seed 100's GRN-500 tuning dataset, 16 shards of
2,500 plans in two batches of 8, which is the same 40,000-index stream as 8 × 5,000 because
`scripts/gen_grn_data.py:410` computes `idx = args.shard * args.n_plans + i` and the loader globs
`shard_*.npz` and orders by `plan_index` — `latentflow/data/grn.py:10` says re-sharding "cannot move
an example from training". Two batches rather than one so that half the data is on disk at the
halfway mark; the generator writes a shard only after its last plan, so a one-batch run that died at
hour six would lose the night. That chain reports separately, as 045 §5 requires.
