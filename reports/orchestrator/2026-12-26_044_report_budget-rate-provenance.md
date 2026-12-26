---
role: ORCHESTRATOR
kind: report
report: 044
date: 2026-12-26
item: "Instruction 043 §3 — BUDGET's phase-1 rate and run.py's help present a 60-step projection as a measurement"
status: done
branch: orch/043-projected-rate-provenance
pr: ""
instruction: reports/orchestrator/2026-12-26_043_instruction.md
tests: "tests/test_budget_plan.py tests/test_configs.py -> 85 passed (re-run after VERIFY 065's required fix)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "M1.5"
results_written: []
decisions_used: [D-1]
deviations: []
escalate: false
blockers: []
---

# A projection that reads as a measurement, in a register everything else is planned from

The first item I take under instruction 043, and the first report in the orchestrator series that is
a report rather than an instruction — `kind: report` in the front matter tells the two apart; the
number series is shared so that nothing is cited twice.

## 1. The finding is BUILD's, not mine

Build report 068 §3. I am fixing it, not discovering it, and the credit matters for the same reason
every other attribution in this project does.

## 2. What was wrong, precisely

`docs/BUDGET.md`'s GRN-500 rate table is built from
`results/_smoke/g1-gpu-cost-probe/grn500/lf_gfn/seed_0.json`, whose own fields say what it is:
`is_projection: true`, every projected field named `projected_*`, and

```
projection_basis: "per-step cost measured over 60 phase-1 and 20 phase-2 steps and 1 episodes,
                   scaled to the configured 20000/2000 steps and 100 episodes."
wall_time_s: 128.40804243087769
```

The whole job ran 128 seconds and never trained a full phase 1. **The record is scrupulous.** Three
places downstream of it dropped the qualifier:

- the section heading, "The GRN-500 GPU rate, **measured**";
- the table's first column header, `measured`, and a prose line calling the job "the first phase-1
  training ever timed on Fir";
- `scripts/run.py`'s `--checkpoint-every` help, quoting `0.2044 s a phase-1 step` as flat fact.

The caveat paragraph at the end of that section *did* name the 60-step basis and said the rate is
"biased **high** (the safe direction for a budget)". That is where the real defect is: the basis was
disclosed and its **magnitude** was guessed at, in the reassuring direction. A full-budget run now
measures the error at **8×**, which "amortised over few steps" does not prepare a reader for.

## 3. What I changed

- Heading → "The GRN-500 GPU rate, **projected from a 60-step probe**".
- Table header → "per-step cost, **projected** from 60 phase-1 / 20 phase-2 steps"; the phase-1 row
  carries "(projected; … measured against a full run it is ~8× too high)".
- The "safe direction for a budget" clause → "biased **high** — by far more than 'amortised over few
  steps' suggests".
- A new subsection, *What a full-budget run says about this table*, carrying report 068's measurement
  (24.93 s per 1,000 steps, 498.6 s for the full 20,000 on the M1 under `mps`), the record's own
  `is_projection` fields quoted, and what is and is not corrected.
- `scripts/run.py`'s help now says "at the PROJECTED 0.2044 s a phase-1 step (`docs/BUDGET.md`, a
  figure scaled from 60 steps)".
- The checkpoint bullet keeps its ~41 s and adds what the same 200 steps cost at the one full-budget
  rate this project has (~5 s).

## 3a. VERIFY report 065's required fix: my §4 claim was false

**"No H100 or MI250X steady-state rate is measured or asserted anywhere in this project" is wrong.**
`docs/BUDGET.md` carries, four sections below the one I was fixing, *The full-budget probe that
answered it* (instruction 021 §1, report 035): three configurations at the full 20,000 steps on LUMI,
jobs **24566384 / 24566385 / 24566386**. I checked the records rather than the prose —
`results/_smoke/main1_tune/GRN-500/world_model/seed_1{07,16,19}.json`, each with
`extra.phase1_only: true`, `extra.tune.wm_steps: 20000`, `device: cuda:AMD Instinct MI250X` — and
they give **264.09 / 269.03 / 267.63 s**, mean **266.92 s**, i.e. **0.013346 s a step**.

So:

- the projection is **15.3× too high**, not ~8×, and since `wall_time_s` is the whole in-process run
  rather than the phase-1 window alone, **15.3× is a floor**;
- **the replacement does not wait on a closed machine.** It is already in this file, on the machine
  the paper will quote, and was there before I wrote that it did not exist;
- the ~8× figure came from comparing against the M1, which is itself slower than a GCD. On the
  measured rates the M1 is **1.87×** one MI250X GCD, not the **1.98×** build report 068 computed
  against the superseded 4.2 GCD-min prediction. The conclusion is unchanged — a laptop at twice a
  GCD is an ordinary result — and report 068 keeps its text, a report recording what was true when
  filed.

**How I got it wrong, since that is the useful part.** I read the section I was fixing and took its
"first phase-1 training ever timed" framing at face value as the only timing in the file. The whole
defect I was fixing is a figure that was never re-checked against a later measurement, and I repeated
it one register up by not searching the file for a later measurement. The method VERIFY used — grep
the register for every statement of the same quantity before declaring one unreplaceable — is the
one I should have used.

The row is now marked **superseded** rather than merely "projected", with the three jobs, the three
wall times, the mean and the 15.3× named, and `--checkpoint-every`'s help quotes the measured MI250X
rate (200 steps ≈ 2.7 s) instead of the projection. **No budget is re-derived in this edit**, and the
projection is kept beside the measurement with its provenance, because it is cited elsewhere and a
labelled superseded figure serves a later reader better than a hole.

## 4. What I deliberately did NOT change

- **No figure is deleted and no budget is re-derived.** Every phase-1 projection on this basis is
  overstated by an unknown but large factor; the direction is known — the real cost is **lower** — so
  the budgets are pessimistic, and a pessimistic budget blocks no work. Report 068 is right that this
  is not an E-4: E-4 triggers on measured GPU-hours **exceeding** 125 % of a budget.
- **No H100 or MI250X steady-state rate is asserted.** BUILD measured an M1. I have measured nothing.
  Replacing the row wants a steady-state measurement from the machine the paper will quote — one
  MI250X GCD, under D-1's rule that all timing numbers come from one GPU type — and that machine is
  closed (ESC-020). The row therefore keeps its figure **with** its provenance rather than being
  blanked, because a blank row is not more honest than a labelled projection.
- **`docs/PAPER_TODO.md` row 3 is untouched**: it already makes the paper's hardware line wait on the
  final timing runs, which is the right place for this to land in the paper.
- **No test asserts the new wording.** There is no new behaviour to deletion-check; the suite is run
  to show the edit broke nothing (`test_budget_plan.py` parses this file).

## 5. The rule it instances

`PROTOCOL.md` §5.8 — a figure measured off a sample states its n. The n here is 60 steps, and a
per-step *training* cost carries warm-up, cache and batch-shape terms that make 60 the wrong n. That
is precisely why instruction 041 §2 forbade extrapolating from a smoke run before asking for the
measurement, and the register was already carrying the fault the instruction warned against.

## 6. Tests

```
tests/test_budget_plan.py tests/test_configs.py -> 85 passed in 36.80s
```

`scripts/run.py` parses (`ast.parse`). No source behaviour changed: the diff is one help string and
`docs/BUDGET.md`.
