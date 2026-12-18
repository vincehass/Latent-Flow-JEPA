---
role: BUILD
report: 047
date: 2026-12-18
item: M3.1
status: blocked
branch: build/020-5-maze-twoagent
pr: ""
commit: b37e044
instruction: reports/orchestrator/2026-12-17_026_instruction.md
tests: "1670 passed, 4 deselected (full suite re-run after §4a)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
cpu_hours_used: 0.012
budget_item: "Main-3"
results_written: []
deviations: []
decisions_used: [D-24 default, D-40 default, D-41 default, D-39 default, D-58 default]
escalate: false
blockers: [ESC-019]
---

# BUILD report 047 — M3.1: Maze2D-2's run path, and ESC-019 turning out to be wider than its title

## 1. Outcome (two lines max)
Maze2D-N's phase 1 runs end to end through `scripts/run.py` and its records land where
`tab:twoagent` reads them; the planners now take their action space from the task, so every method
plans for both agents. **Phase 2 is blocked on ESC-019, which I found also covers Maze2D-N and not
only pixel Push-T** — no answer invented, nothing half-run, and no measurement has to be redone
under any resolution.

## 2. What was built

Two commits on `build/020-5-maze-twoagent`, off `build/020-8-main4-pixel-pusht` so that `run.py`'s
multi-task dispatch is generalised once rather than twice in conflict. **Merge order: item 8 before
item 5.**

| commit | what |
|---|---|
| (earlier) | `latentflow/eval/maze2d.py` + 17 tests, `task_dims._maze2d`, `configs/tasks/maze2d.yaml`, the `eval/__init__.py` note |
| `7d52a67` | `run.py`'s maze arm, `MazeEndPointDataset.provenance`, `task_label` → `Maze2D-<N>` |
| `b37e044` | `action_sizes` from `task_dims` in both planner entry points; `check_agent_count`; ESC-019 extended |

### 2.1 The evaluator
`latentflow/eval/maze2d.py` is built on `pusht_pixel.py`'s shape: episodes are a function of
`eval_seed` alone, a smoke run is a prefix of the full hundred, the execution noise belongs to the
episode and not to the method, and the no-op reference is drawn under the **same** rng tag. It
returns the joint success rate, the per-agent rate (D-41, which E6 reads), the collision-gated
per-agent rate, the collision rate and the mean log reward. 17 tests; a sabotage that gives the two
methods one shared rng fails `test_two_methods_are_scored_on_identical_noise`.

One idiom is written out rather than borrowed: `scripts/diagnose_maze_noise.py` gates the per-agent
flags with `flags & ~bool(collided)`, which is correct only because `~True` is `-2` and its low bit
is 0. That is fine in a diagnostic whose numbers are already published; it is not something to put
under a paper table, so the library form is explicit.

### 2.2 The cell key — the one defect here that would not have announced itself
`scripts/make_tables.py` reads cells as `summary[task][method][metric]`, and `tab:twoagent`'s
columns carry `task="Maze2D-2"`. `task_label(cfg)` returned `"maze2d"`. Every record would have been
filed one directory away from where the table looks: **the whole Maze2D-2 group would have stayed
`\TBD` with all ten seeds finished, and nothing anywhere would have failed.** Three spellings were in
play — `maze2d` (`task_label`), `maze2d-2` (`gen_maze_data.py`'s own hand-written f-string) and
`Maze2D-2` (the table). `task_label` now returns `Maze2D-<N>`, for the same reason GRN-500 carries
its gene count: N=2 and N=8 are different tasks and must not share a directory. The test asserts it
against `tab:twoagent`'s own column spec rather than a literal, so the two cannot drift apart again.

Verified by running it: N=2 and N=8 file under `Maze2D-2/` and `Maze2D-8/`, obs_dim 8 and 32,
horizon 50, distinct world-model cache keys (`9e73133…` / `4c2c668…`), `graph_cache` correctly
absent, `extra.cell` carrying `n_agents`. `GRN-500` and `pusht_pixel` labels unchanged.

### 2.3 The action space (needed under every resolution of ESC-019, so done now)
`make_plan_fn` derived `action_sizes = (n_genes + 1,)` and wrote `n_agents=1` into the CEM and
shooting configs. Both now come from `task_dims(cfg).action_sizes`. Maze2D-N is the first task with
more than one agent; all five LF methods now return `(50, 2)` plans inside the five-move space.

That surfaced a quieter defect. Four of the five planner configs carry `n_agents` as a **field**
defaulting to 1 — `CEMConfig`, `ShootingConfig`, `HWMPlanConfig`, `MPPIConfig` — while only
`PlannerConfig` derives it from `len(action_sizes)`. `baseline_plan_fn` built all of them without
it, with `"n_agents": 1` written into the CEM branch as a literal, **so every baseline planned for
one agent whatever the task** — and `tab:twoagent` lists four of them as rows. PLDM's MPPI happened
to fail loudly (an `IndexError` two frames down); the other three would have returned a one-column
plan, which is the failure that does not announce itself. All three call sites now pass the task's
count, and `task_dims.check_agent_count` refuses a config claiming fewer agents than it has sizes
for, in all four classes. MPPI's documented shorthand — `(5,)` with `n_agents=2`, cycled — stays
legal, because that one cannot be a disagreement. GRN-500's defaults are unmoved and pinned.

Sabotage: restoring `"n_agents": 1` in the CEM branch is caught by the guard, not discovered later.

## 3. The blocker: ESC-019 is wider than its title said

Found by wiring phase 2, not by reading it. Both of the escalation's facts hold on Maze2D-N.

**(1) Per-episode goals.** `sample_episode` draws `(state, goals)` per episode under D-24, so the
100 test episodes carry **100 distinct goal vectors**: per-coordinate range [1.15, 6.80], mean
pairwise distance **4.67** against a `GOAL_TOLERANCE` of **1.0**. One bound `x*` is not an
approximation of the other 99. The goal is not in the observation either — `o_0` is
`[positions, velocities]`, `4N` floats, no goal channel.

**(2) One `x*` per planner.** Task-independent and unchanged.

**The second question lands here too, and this time it is measured.** `x*` must be `4N` wide; a goal
is `2N`; the velocity half therefore has no stated value and **is inside the norm**. On the 5,000
shipped Maze2D-2 end-points with `x* = [goals, 0]`:

| | mean | median |
|---|---|---|
| position half of ‖·‖² | 26.6228 | 24.7390 |
| velocity half of ‖·‖² | 0.0649 | 0.0437 |
| velocity share of the norm | **0.39 %** | |
| …on end-points with every agent inside tolerance (34 of 5,000) | **7.23 %** | |

Negligible on average; **7.2 % of the reward exactly where planners discriminate**, among the
near-successful plans, which is the regime the table is about. Zeros ask for "at rest on the goal",
which `success()` and `log_reward()` do not score. A masked norm removes it; zeros do not.

### 3.1 I had this wrong in writing, and corrected it
`7d52a67`'s message and a comment in `task_dims.py` both said Maze2D did **not** have the `x*`
problem, on the grounds that `latentflow/data/maze.py` keeps `goals` as a separate `2N` array. That
is wrong. `maze.py` settles the **dataset** — the decoder target is the whole observation, the goal
is not folded into `x_T` — and says nothing about what goes in `x*`. The comment is corrected in
place and says so explicitly.

### 3.2 What it changes about the answer
Not the three resolutions — (a) re-fit per episode, (b) condition the policy on `x*`, (c) one goal
per run — but their weight:

* **The blast radius is not one table.** `tab:robust` (48 cells) **plus** `tab:twoagent` (Main-3,
  E4) **plus** E5, E6, E7, E9. Maze2D-N is the x-axis of E6's scaling claim and the task E5's β
  sweep is read on, so (c) would make the slope `c1` and the NashConv-vs-β curve statements about
  one goal per seed rather than about the task family.
* **(b) now amortises across two tasks and five experiments**, not one table.
* **Maze2D is the better task to settle it on**: a clean `2N` mask of a `4N` space, against Push-T's
  9 floats with 7 unstated slots.

Recommendation unchanged — **(b) plus a masked norm** — and it now applies to both tasks. ESC-019 is
extended in place rather than duplicated; no answer is invented and `[OPEN]` is untouched.

## 4. What is NOT blocked, and what I propose to do next

`scripts/run.py`'s guard refuses any maze run that would reach phase 2 and now **says why** — that
this is ESC-019 and open, not merely unfinished.

Main-3 is three tasks, and **GRN-500-2A is not blocked by ESC-019**: `make_grn_target` draws **one**
target per run and the 100 episodes differ only in their start cells, which is the exact property
pixel Push-T and Maze2D lack. It is a two-agent task (`envs/grn.py`: agent *i* draws from its own
half of the genes), it is in Main-3, E4 and E5, and the single thing that blocked it — single-agent
planners — is fixed above. DEV-002 and D-30 already settle its NashConv units.

Two things I will **not** decide for it, and will ask about rather than guess:
1. **Its action space.** `envs/grn.py::sample_uniform_plan` partitions the genes but emits **global**
   indices (agent 0 → {no-op, 1…250}, agent 1 → {no-op, 251…500}), which reads as
   `action_sizes=(501, 501)` with agent 1 confined to the upper half — and that is what
   `scripts/fig_e5.py:64` assumes. `(251, 251)` is the other reading. These give different
   world-model cache keys and different plan embeddings, so it is not a detail.
2. **Whether it is a column or text.** `scripts/make_tables.py:236` says "GRN-500-2A is reported in
   the text, not here"; `docs/DEVIATIONS.md:154` calls it "Main-3's GRN-500-2A **column**
   (`tab:twoagent`)". One of those is wrong and I have not touched either.

Also unblocked and M1-only: **E5's coordination game**, whose NashConv is exact and needs no task.

## 4a. GRN-500-2A, measured rather than assumed (added after §4 was written)

§4 said I would ask about GRN-500-2A rather than guess. Two of the three things I would have asked
turned out to be answerable by measurement, so I measured them; the third is now a priced go/no-go
rather than an open question.

**One horn of the action-space question falls away.** `scripts/fig_e5.py:64`'s `[501, 501]` is
inside its `--self-test` generator, which the docstring marks "**This is not data**" and whose figure
carries a SYNTHETIC stamp. It is a plausible-looking number for a synthetic figure and carries no
authority on the task spec. The appendix sentence is the authority: "GRN-500-2A splits the genes
1-250 / 251-500 between two agents", i.e. **no-op plus 250 genes = 251 choices per agent**, which is
also exactly what `sample_uniform_plan` draws. What is left is a representation question —
`(251, 251)` with a local→global map, versus `(501, 501)` with the partition enforced by a mask —
and only the first makes an out-of-partition action *unrepresentable*. I have not implemented either:
it sets the world-model cache key, so a reversal costs phase 1 for 10 seeds × 9 methods, and it is
cheap to settle before that and expensive after.

**The dynamics need no ruling at all.** `rollout_plan` flattens its plan, so a two-agent plan of
horizon 5 applies the two moves at step *t* in sequence with a full 1,000-micro-step relaxation
between them — **10 `integrate()` calls, not 5** (counted, not inferred). That could have been a
specification gap: it makes the game sequential rather than simultaneous, and NashConv is defined for
simultaneous moves. It is not one, because D-47 already ruled on exactly this property. Measured at
the real settings (500 genes, 1,000 micro-steps, 32 cells, 3 plans, common graph and start pool):

| | |
|---|---|
| ‖flattened − simultaneous‖ | 17.27, 16.26, 16.48 |
| CLE noise floor, same schedule twice | 17.34, 16.81, 17.48 |
| ratio | 0.996, 0.967, 0.943 — **mean 0.97, max 1.00** |

The schedule effect is **not separable from the noise**: re-drawing the CLE noise moves `x_T` as far
as changing the schedule does. Stated honestly, this bounds the effect above by about one noise
floor rather than showing it is zero — which is all that is needed, and is what ESC-010's "order
effect is 0.1–1.2 % of the noise floor" already implied. **The existing `rollout_plan` is correct for
GRN-500-2A and no new environment code is needed.** Two tests pin the exact half of this (the 5-vs-10
integration count, and that flattening loses no intervention because knockouts are a persisting set).

**What it costs, which was in no table.** The 2× integration count is the whole of 2A's data cost, and
nobody had priced it. From the measured single-agent basis — 3.6054 CPU-s per plan over 200 array
tasks at 5 integrations, so 0.72108 per integration, with the 39.33 CPU-s per-task graph and
start-state pool counted separately and **not** doubling:

| | |
|---|---|
| per 2A plan | **7.2108 CPU-s** |
| per seed (1,750 × 20) | **70.32 CPU-h** |
| 10 seeds + tuning seed 100 (D-37) | **773.6 CPU-h**, no compositional top-up assumed |

GRN-500-2A needs its own shards: `docs/DATA.md` re-uses the same **graphs**, but the shipped shards'
plans are `(horizon, 1)` and a 2A world model needs `(horizon, 2)`.

**This is not an E-4.** Ruling 002 §3's go-ahead is 2,000 CPU-h and GRN-500 uniform has spent 413.3,
so the projected total of **1,186.9** stays inside it. But the line is **48.8 % of what remains**, and
`scripts/make_tables.py:236` says GRN-500-2A is "reported in the text, not here" — so about half the
remaining CPU go-ahead would buy a task that is not a column of `tab:twoagent`. Recorded as a row in
`docs/BUDGET.md` **before any call site**, per PAPER_TODO 49's pattern, and flagged here as a go/no-go
rather than acted on.

A second inconsistency I did not touch: `make_tables.py:236` calls GRN-500-2A text-only while
`docs/DEVIATIONS.md:154` calls it "Main-3's GRN-500-2A **column** (`tab:twoagent`)". One is wrong,
and which one it is changes whether the 773.6 CPU-h buys a table column or a sentence.

## 5. Bookkeeping fault of my own
I ran `ruff check latentflow/ --fix`, which rewrote `latentflow/stats/aggregate.py` — the one file
BUILD must never rewrite. I caught it on the next check, reverted it with `git checkout`, and
confirmed it is byte-identical to HEAD and that ruff is back to exactly the four pre-existing errors
(`aggregate.py:12` UP035, `aggregate.py:96` RUF046, `test_rho_batch_pairing.py:300` I001,
`test_stats.py:1` I001). Nothing was committed. Per-file `--fix` only from here.

I also started a full-suite run and then edited two source files while it was in flight, which makes
its result mixed-state. I stopped it and re-ran on a settled tree rather than report the number it
would have produced.

## 6. Tests
`1668 passed, 4 deselected in 518.73s` on `b37e044`, clean tree. ruff: the four pre-existing errors.
Secret scan clean before both commits.

## 7. Costs
No GPU. ~0.004 CPU-h locally (two 20-step smoke runs at N=2 and N=8, plus the measurements in §3).
No records were written to `results/`; the smoke runs went to a scratch results root.
