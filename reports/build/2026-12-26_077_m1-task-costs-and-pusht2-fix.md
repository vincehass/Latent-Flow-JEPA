---
role: BUILD
report: 077
date: 2026-12-26
item: "046-§2 / 046-§3"
status: done
branch: build/046-m1-task-cost-measurement
pr: ""
commit: c71259b
instruction: reports/orchestrator/2026-12-26_046_instruction.md
tests: "92 passed (test_run_cell_axes, test_maze2d_run, test_configs); ruff clean on both changed files"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written:
  - results/_smoke/m1_cost_maze2d/Maze2D-2/world_model/seed_0.json
  - results/_smoke/m1_cost_pusht2/PushT-2/world_model/seed_0.json
  - results/_smoke/m1_full_maze2d/Maze2D-2/lf_gfn/seed_0.json
  - results/_smoke/m1_full_pusht2/PushT-2/lf_gfn/seed_0.json
  - results/_smoke/m1_cost_e9/cem_mean_pop{512,32}/PushT-2/lf_cem/seed_0.json
deviations: [DEV-020]
decisions_used: [D-21, D-76, D-78]
escalate: false
blockers: []
---

# BUILD report 077 — instruction 046 §2/§3: what the M1 costs per task, and the bug the measurement found

## 1. Outcome (two lines max)

Measured, not extrapolated: **E9 fits the M1 at 2.08 wall-hours** and runs there (DEV-020);
**E5's Maze2D panel (84.73 h) and E6 (42.55 h cached, 93.59 h not) do not** and stay for the
cluster. The measurement also found that **no PushT-2 run had ever been able to write a record**.

## 2. The bug first, because instruction 047 §3 is right about the order

Instruction 047 §3: *"Whatever bug §2's measurement surfaced, report it before running anything on
top of it. A cost number measured on a path with a known defect is a cost number for the defective
path."*

PushT-2's first measurement exited 1 after 494 s with `KeyError: 'n_agents'` at `scripts/run.py:1299`
— **after phase 1 had trained and before anything was written.** `run.py` built each record's `cell`
per task and, for every non-GRN, non-pixel task, read `task["n_agents"]`. Only
`configs/tasks/maze2d.yaml` defines `n_agents`; `configs/tasks/pusht2.yaml` defines **`n_pushers`**
(and `pusht_pixel.yaml` likewise).

**What that cost, beyond one measurement.** The branch keys off the *task*, not the method, so it
hit every PushT-2 run whatever method it ran. **All 70 of E9's runs are PushT-2**, so P7's sweep
would have trained seventy world models and written nothing. The defect survived because the crash
lands after training and before any file appears: there is no partial record whose absence invites a
look. All 65 committed PushT records are calibration and data runs, and every one carries
`cell: null`, so none of them exercised this line.

Fixed in `c71259b` by dispatching `pusht2` to its own axis **before** the `n_agents` fallback, with
the reason at the site. `tests/test_run_cell_axes.py` reads the configs and the dispatch *together*,
so a renamed axis or a new task config fails there rather than at the end of a trained run. All
three of its distinct checks were sabotaged once:

```
A  removed run.py's pusht2 branch
   E  AssertionError: run.py has no pusht2 branch in the cell dispatch
   E  assert -1 != -1

B  renamed n_pushers in pusht2.yaml
   E  AssertionError: configs/tasks/pusht2.yaml defines no 'n_pushers', but scripts/run.py reads
      task['n_pushers'] to build the record's cell; the run would raise KeyError after phase 1 and
      write nothing

C  added a task config with no branch
   E  AssertionError: task config(s) ['newtask'] have no branch in run.py's cell dispatch and no
      entry here; a record write would read task['n_agents'] and raise
```

The fix was committed **before** the E9 arm measurements, so those two records carry
`git_dirty: false`. The earlier four do not, and §3 says which.

## 3. The measurements

All on the M1 under `mps`, D-21's budget (20,000 phase-1 steps, 2,000 phase-2), `--no-wm-cache`
except where stated, under `results/_smoke/` and never aggregated.

### 3.1 Phase 1 alone, `--phase1-only`

| task | whole run | phase 1 | s / 1000 steps | horizon | `git_dirty` |
|---|---|---|---|---|---|
| Maze2D-2 | 984.82 s | 984.30 s | **49.215** | 50 | false |
| PushT-2 | 500.12 s | 499.77 s | **24.989** | 16 | true |
| *GRN-500 (report 076)* | — | — | *23.628* | *5* | *false* |

**Maze2D is the most expensive per step, not the cheapest, and this is the row most likely to be
got wrong.** `docs/BUDGET.md:267` measured all 36,000 Maze2D-N data episodes at **52.3 CPU-seconds**
and warns that writing GRN-500's 9.3 s per episode into a Maze2D row "would overstate E6 by four
orders of magnitude". The symmetric error is now measured and points the other way: phase 1 trains
on pre-generated data, so the simulator is not in the loop; the latent rollout is, once per action,
and the rate tracks the **horizon** (50 / 16 / 5). Maze2D's cheap data says nothing about its
expensive training.

### 3.2 Whole runs, LF-GFN, seed 0

§2 asks for "wall seconds for the whole in-process run, the phase-1 window separately", which
presupposes a run with more than phase 1 in it. `--phase1-only` truncated exactly the part §3 needs
to price, so both tasks were re-run complete.

| task | whole run | phase 1 | phase 2 | eval | `plan_seconds_median` |
|---|---|---|---|---|---|
| Maze2D-2 | **1403.78 s** | 1020.78 (72.7 %) | 349.81 (24.9 %) | 3.14 | 0.0288 |
| PushT-2 | **655.03 s** | 511.64 (78.1 %) | 130.27 (19.9 %) | 1.72 | 0.0106 |

### 3.3 E9's own arms, from `run_e9_mirror.py`'s emitted commands

Run as E9 emits them, which means **without** `--no-wm-cache`: that is production behaviour and it
is what §3's total depends on.

| arm | whole run | phase 1 | phase 2 | eval | `plan_seconds_median` |
|---|---|---|---|---|---|
| `cem_mean_pop512`, seed 0 | **573.42 s** | 522.61 | 0.0006 | 5.11 | 0.0421 |
| `cem_mean_pop32`, seed 0 | **26.65 s** | **0.259** | 0.0006 | 2.80 | 0.0212 |

Two measured facts the LF-GFN rate would have hidden:

- **LF-CEM trains no phase 2 at all** — 0.0006 s against LF-GFN's 130.27 s on the same task. Pricing
  E9 from LF-GFN's run would have charged it 130 s a run for a loop it never enters.
- **The world-model cache works and dominates.** The second arm's phase 1 was 0.259 s, reusing the
  first's model: 26.65 s against 573.42 s for the same work. All seven arms share one
  `world_model` block (`tests/test_configs.py` pins that), so there are **10 models, not 70**.

Both arms recorded `episode_set: mirror-symmetric (E9)`, confirming `task.symmetric=true` reached
the record, and both returned `success_rate: 0.0` at seed 0. That is one seed of a 10-seed paired
design and **not** a verdict: P7's verdict is served by `latentflow/stats/predictions.py` and by
nothing else (046 §4).

## 4. §3's arithmetic, and the decision it makes

Run counts taken from the scripts, not assumed (046 §3 asks for E9's explicitly):
E6 **240** = 4 arms x 6 agent counts x 10 seeds (`run_e6_scaling.py`: `ARMS`, `N_VALUES`, `--seeds`);
E9 **70** = 7 arms x 10 seeds (`run_e9_mirror.py::arms`, 3 populations x 2 executions + the LF-GFN
reference); E5's Maze2D panel **60** = 6 points (beta in {1,2,4,8,16} + the 1->16 anneal) x 10 seeds,
LF-GFN-(x) only.

| experiment | basis | total | §3's ~20 h bar |
|---|---|---|---|
| **E9** | 10 world models + 60 cached runs | **2.08 h** | **UNDER** — and under it even uncached (11.15 h) |
| E6 | 60 models + 240 planner/eval passes | 42.55 h | OVER (93.59 h with no cache) |
| **E5 Maze2D panel** | 23.40 h of ordinary runs **+ 61.33 h of NashConv** | **84.73 h** | **OVER, by 4x** |

**E5's panel is the one 046 §3 hoped would clear, and it is the furthest over.** Its runs carry
`--nashconv`, which is the dominant term and which `docs/BUDGET.md:256` already measured: a 29.3 s
rollout floor plus 264 planning calls at 0.0284 s, i.e. **36.8 s an episode**, 61.33 h across
60 runs x 100 episodes. My measurement supplies the other term. I did not re-measure NashConv
because BUDGET's figure is a measurement and re-measuring it would have cost an hour to confirm a
number already in the repo; if ORCHESTRATOR wants it re-measured on this machine, one run settles it.

**A second reason to stop on E5, which is not a cost question and not mine to settle.**
`docs/BUDGET.md:254` records Maze2D-2 NashConv as **out of scope under D-78 / DEV-019, "not run for
the 15 Jan submission"**, and `PAPER_TODO` row 74 — applied to the paper in batch 3, report 072 —
removed Maze2D-2's NashConv column because the estimator there is near-vacuous: the baseline is
dominated by `exp(-19.36) ~ 3.9e-9` and the -1 collision branch, so per-episode gains come out
exactly 0 or exactly 2/64. Even at 20 h this would be 20 h spent on a lower-bound panel whose column
the paper has just dropped. Flagged, not decided.

**So, acting on §3 without further instruction: E9 runs on the M1 now.** It is the only experiment
that clears, so "longest-first" selects it by default. **DEV-020 is filed** for the change of
machine, as 046 §4 requires, and it is filed **unapproved**: the records may be produced, and may
not be read into a table or a verdict until ORCHESTRATOR or Vincent approves it.

## 5. What is not claimed here

- The four records in §3.1-3.2 were written from a **dirty tree** in two cases (`m1_cost_pusht2`,
  and both `m1_full_*`), because they ran between the fix and its commit. They are cost
  measurements under `results/_smoke/`, which rule 7 permits and which are never aggregated. The two
  E9 arm records are clean. No experimental result is claimed from any of the six.
- The E9 arm measurements are **cost measurements, not E9 records**: they were written under
  `--results-root results/_smoke` and `--experiment m1_cost_e9/...`, not E9's own experiment path.
  E9's 70 records will be produced by `run_e9_mirror.py`'s own commands.
- Maze2D's rate was measured at **N = 2 only**. E6 sweeps N in {1,2,3,4,6,8} and the observation
  width grows with N, so 42.55 h is a lower bound built on the N = 2 rate. It is already over the
  bar, so a tighter figure would not change the decision.
- `mps` has no deterministic `embedding_dense_backward_mps` and warned on every run here.
  **ROCm's determinism question (instruction 017 §3) is untouched by any of it.**
