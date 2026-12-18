---
role: BUILD
report: 051
date: 2026-12-18
item: M3.5 (instruction 020 item 8)
status: done
branch: build/034-1-esc016-probe
pr: ""
commit: c6ba34f
instruction: reports/orchestrator/2026-12-18_034_instruction.md
tests: "1833 passed, 4 deselected (full suite, 648.40s)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: [D-58, D-60, D-61, D-72, D-73]
escalate: false
blockers: []
---

# BUILD report 051 — pixel Push-T's phase 2, and D-72 reaching every method

## 1. Outcome (two lines max)

Pixel Push-T has a phase 2: episodes, a goal-conditioned planner, every method scored by one
per-episode masked reward, evaluation and a `tab:robust` cell written. **No results are committed** —
the only runs were smokes on generated toy data. Maze2D-N is next and still refuses by name, per
instruction 034 §6.3's order.

## 2. What ESC-019 was blocking, and what unblocked it

`scripts/run.py` refused this task's phase 2 and said why: *"both tasks draw a NEW GOAL EVERY EPISODE
while every planner binds one `x*` at construction, which is ESC-019 and is open. Phase 2 has no
specified form until it is answered, so there is nothing here to finish yet."* That was right, and it
is now answered — D-72 conditions the policy on the goal, D-73 fixes which slots the reward scores —
so the refusal is narrowed to Maze2D-N and its message names what that task still needs
(`reward_slots(cfg["task"])`'s 2N slots and `maze_config_from` for the task block).

## 3. The path, and the three decisions inside it

| step | what it does | why it is that way |
|---|---|---|
| episodes | `make_pusht_pixel_episodes` at `eval_seed`, or `validation_seed` under tuning | ESC-008: a tuning run is never scored on the test episodes |
| goal pool | the **training** split's goals, row for row with the start frames | taking them from the episodes being scored is training on the test set |
| reward | `goal_conditioned_log_reward(model, reward_slots(task), model.cfg.x_dim)` | D-73; the width is the **measure** (9, D-58), not the 12,288-wide frame |
| planners | `make_plan_fn(..., goals=, goal_log_r=)`, passed or omitted together | either half alone is a silent wrong measurement (§5) |
| evaluation | `evaluate_pusht_pixel(..., plan_kind="grid")` | passed, not inferred: VERIFY 042 note 4's `(T, 2)` ambiguity is then unreachable rather than merely unreached |
| record | one `tab:robust` cell, axes in `extra.cell` | a run **is** one cell (D-59) |

**`x_star` on this path is a zero vector and is not the target.** Every planner scores through
`goal_log_r`. It is passed because the builders take it positionally and still construct
`model_log_reward` internally; nothing reads its value here. A real `x*` in that argument would be
precisely the ESC-019 bug, so it is named `x_star_unused` and the comment says so.

## 4. D-72 reaches every method, not only the amortised one

`prompts/BUILD.md` §4: equal treatment is about the reward every method is given. LF-GFN needed the
goal in its **policy**; CEM, random shooting and the four external baselines re-plan per episode and
need it only in their **reward**. All of them now take `goal_log_r`.

HWM was the one that needed thought: its high level proposes macro-actions and rolls them out itself,
so it scores a **latent**, not a plan. Rather than a second factory,
`goal_conditioned_log_reward` carries `.of_latent`, built from the same `slots` as the plan form — two
entry points, one definition of what is scored. A test pins that the two agree on the same end
latent, because `tab:robust`'s HWM column and its LF columns have to be the same reward, and two
factories reading one `slots` argument is two chances for that to drift.

## 5. Two mistakes of mine, both caught by sabotage

**A shared generator made a goal test vacuous.** `test_two_goals_give_two_plans` first built the plan
function once and called it twice. Under a sabotage that stopped the goal reaching the reward it
still **passed** for `cem` and `latdiff`: the second call continued the random stream and returned a
different plan for that reason alone. Reseeding per call makes the goal the only difference, and the
same sabotage now fails **5** tests instead of 3.

**A budget raised in the wrong place.** The same test passed `{}` as `baseline_plan_fn`'s `cfg` while
raising the CEM budget only in the model-building config, so the planner kept its defaults and the
budget looked ineffective. `latdiff`'s reward had ranked the 16 plans differently for the two goals
the whole time (best plan 9 against best plan 1, spreads 1347 and 1507) — it was the search that
converged to one plan, not the plumbing.

Also recorded while chasing that: **`latdiff`'s reward is genuinely stochastic** — two calls on
identical inputs returned −25.698 and −1.367, because its rollout samples. Every test here reseeds.

## 6. A measurement the smoke produced, which is worth keeping

Over **200** test episodes at σ = 0, at the `eval_seed` the protocol uses:

| plan | block moves | SR | median displacement |
|---|---|---|---|
| the continuous reference (the demonstrator) | **100.0 %** | 0.410 | 0.1191 |
| the **same plan** quantised to the pre-registered 5×5 grid | **91.0 %** | 0.340 | 0.0990 |
| a uniform random grid plan | **31.0 %** | — | **0.0000** |

So the grid action space keeps **83 %** of the demonstrator's success (0.340 / 0.410) and is not the
bottleneck — but a run's search **starts** from a reward that is flat on about two thirds of
episodes, because a random plan usually never makes contact with the block. That is a real
exploration difficulty for phase 2 to overcome, and it is the clearest argument in this task for why
ε-uniform mixing and the β anneal are in the method at all. **It is not a defect and nothing is
escalated.**

I first read it as one. On a 4-episode smoke no random plan moved the block and every method tied the
no-op bit for bit, and I said that was "a real finding, not a smoke artifact". At 69 % per episode,
four such episodes is a 23 % coincidence — so the 200-episode measurement above is what the claim
rests on, and the 4-episode version should not have been stated as strongly as it was.

## 7. The smoke runs, which are not results

On 1,500 locally generated episodes (σ = 0, 10 demonstrations, 200 phase-1 steps, 100 TB steps,
4 episodes): `lf_gfn`, `lf_cem`, `lf_shoot` and `pldm` all complete, write a `check_record`-clean
record, and return rewards that differ from each other. The numbers are meaningless at that budget
and **nothing is committed** — `results/` holds no pixel phase-2 record from this work.

One thing the smoke caught that would have mattered: generating the toy data overwrote the committed
record `results/_smoke/pusht-pixel-data/sigma_0/seed_0/.../seed_0.json`, because I set `SCRATCH_DIR`
for the run but not for the generator. Reverted with `git checkout` before committing, and the diff
showed the known `anonymise_path` hazard again — the local `/private/tmp/...` path survived verbatim
into `extra.shard_path`, since that function only substitutes prefixes it recognises as cluster roots.

## 8. Sabotages (instruction 032 §5)

| sabotage | result |
|---|---|
| `_episode_scorer` ignores the goal | **5 failed** (`cem`, `shoot`, `sigreg_wm`, `latdiff`, and the refusal test) |
| `hwm` and `pldm` ignore the goal in their own branches | **2 failed**, exactly those two |
| the `goals`/`goal_log_r` pairing guard made a no-op | **2 failed** |
| the adapter's scaling replaced with `/127.5 − 1` | **1 failed**, naming the array |
| the adapter's scaling **duplicated** as its own `/255` | **passes** — an honest limit, recorded in the test's docstring: a duplicate with the same constant is indistinguishable from `_as_float` |

## 9. What is left

1. **Maze2D-N's phase 2** (item 5), the same wiring with `reward_slots`' 2N slots, `maze_config_from`
   for the task block, and `evaluate_maze`. `make_maze_episodes` and the evaluator are ready.
2. The ESC-016 probe is still **PENDING** (24608084, 24608085), now behind 1,460 jobs on `small-g`,
   ~7 h after submission. Nothing resubmitted; the shared LUMI tree is untouched at `0bfe483`.
3. `tab:robust` needs real runs, which wait on an eligible world model — i.e. on the probe.
