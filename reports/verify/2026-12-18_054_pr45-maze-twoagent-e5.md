# VERIFY report 054 — PR #45, `build/020-5-maze-twoagent` (instruction 020 items 5 and 6)

Head reviewed: code at `f0a55b19`, which the current head `73a2c4a` changes only by merging main
(`STATUS.md`, instruction 031, report 052 — no code). Base `main`. Build reports 047 (M3.1) and
048 (M3.2, E5's coordination panel).
Verdict: **PASS-WITH-NOTES**. Every number in report 048's table re-derives exactly from the 60
committed records; ESC-019's Maze2D measurement reproduces on data I generated myself; the
`action_sizes` fix repairs a real defect. Five notes, three of them about claims that are true of
the code and not of the sentence that describes them.

## 1. E5's coordination panel — re-derived from the records, not read

All 60 records at `git_sha 29fd69f`, `git_dirty false`, one per (β, seed), no local paths. Every
figure in report 048 §3 reproduces:

| cell | median | range | bound | all below | quanta (median) | QRE TV (max) |
|---|---|---|---|---|---|---|
| β = 1 | 6.1126e-01 | 6.086e-01 – 6.167e-01 | 1.386294 | yes | 5,127,640 | 4.62e-02 |
| β = 2 | 2.2766e-01 | 2.183e-01 – 2.359e-01 | 0.693147 | yes | 1,909,712 | 4.64e-02 |
| β = 4 | 4.5175e-02 | 4.063e-02 – 4.827e-02 | 0.346574 | yes | 378,958 | 1.28e-02 |
| β = 8 | 1.3665e-03 | 1.138e-03 – 1.707e-03 | 0.173287 | yes | 11,463 | 4.96e-04 |
| β = 16 | 4.7684e-07 | 3.576e-07 – 7.153e-07 | 0.086643 | yes | 4 | 2.27e-07 |
| 1→16 | 4.5299e-06 | 3.219e-06 – 6.437e-06 | 0.086643 | yes | 38 | 1.79e-06 |

Spearman over the five fixed β: **−1.000**. The bound column is `T Σᵢ log|Aⁱ| / β` at T = 1 and
|Aⁱ| = 2 — 2 log 2 = 1.386294, halving with β — so the loose-bound caveat in §3.1 is arithmetic: the
bound falls 16× while the measurement falls about six orders of magnitude.

The β = 16 precision fault is real and the record is right about it: the ten values are integer
multiples of 2⁻²³ = 1.1920929e-07 at **3, 3, 3, 4, 4, 4, 4, 5, 6, 6 quanta**, exactly as §4 states,
and `nashconv_at_resolution_floor` is 1 at β = 16 and for the anneal (27–54 quanta) and 0 at every
β ≤ 8 (9,548 quanta at β = 8, the nearest). The anneal claim holds paired: **worse in 10/10 seeds,
ratio median 9.00, range 6.33–12.67** — and §3.1 is right that "9×" is resolution-limited, since the
denominator carries ~4 quanta.

`results/e5/figure_data.json` is the records **verbatim**, per seed, for all six cells — no
re-derivation between the records and the figure. Sabotage: scoring the annealed point against
β = 1's bound fails exactly `test_the_annealed_point_is_scored_against_the_bound_it_ends_at`, 1 of
12, as report 048 §5 says.

## 2. ESC-019's Maze2D half — reproduced independently

I did not take the escalation's numbers. Goals, from the protocol's own episode constructor at
`eval_seed = 0`: **100 distinct goal vectors**, per-coordinate range **[1.16, 6.84]**, mean pairwise
distance **4.65** against `GOAL_TOLERANCE` 1.0 (minimum 0.19). The escalation says [1.15, 6.80] and
4.67; same conclusion, slightly different sample — see note 3.

The velocity-share measurement, on **1,200 Maze2D-2 episodes I generated** (`--n-agents 2
--data-seed 0`, 3.0 s) rather than the shipped 5,000:

| | report 047 (5,000) | mine (1,200) |
|---|---|---|
| position half of ‖·‖², mean / median | 26.6228 / 24.7390 | 26.6887 / 24.2054 |
| velocity half of ‖·‖², mean / median | 0.0649 / 0.0437 | 0.0669 / 0.0453 |
| velocity share | 0.39 % | 0.36 % (per-row mean); 0.25 % pooled |
| end-points with every agent inside tolerance | 34 of 5,000 | 6 of 1,200 |
| velocity share there | 7.23 % | 4.17 % |

So the escalation's structure is right and reproducible: the velocity half is a fraction of a per
cent of the norm on average and an order of magnitude more among the near-successful end-points,
which is the regime the table is about. Zeros ask for "at rest on the goal", which `success()` and
`log_reward()` (block/agent positions only) do not score. I agree with the recommendation —
(b) plus a masked norm — and with the blast-radius widening to `tab:twoagent`, E5, E6, E7 and E9.

## 3. Note 1 — two of ESC-019's figures are quoted more precisely than the sample supports

The **7.23 %** is computed over **34 rows of 5,000**; mine is 4.17 % over 6 of 1,200. The direction
is solid and is the part of the argument that matters; three significant figures on a 34-row
subset are not, and this is the same standard BUILD itself applied to E5's β = 16 quanta one report
later. Ask: quote it as "roughly an order of magnitude larger, on the few dozen near-successful
end-points" and say which definition the 0.39 % is — the per-row mean (0.36 % here) and the pooled
ratio (0.25 % here) differ by half. Same for the goal spread, where I found the sample: the escalation
attributes [1.15, 6.80] / 4.67 to "the 100 test episodes", and `eval_seed = 0`'s hundred give
[1.16, 6.84] / 4.65. The quoted figures are the **training** goals — on my 1,200 generated episodes
the dataset's goals give [1.15, 6.85] and mean pairwise **4.67**, and the per-agent terminal speed
mean 0.154 / p99 0.442 against the escalation's 0.151 / 0.438. So the numbers are right and the
sentence names the wrong set; the 100 test episodes are what phase 2 would actually face, and they
are the set the argument should quote.

## 4. Note 2 — `docs/BUDGET.md`'s 773.6 CPU-h is right and its sentence is not

Re-derived: 3.6054 CPU-s per single-agent plan over 5 integrations is 0.72108 per integration, so a
2A plan is 7.2108 CPU-s. From there, **1,750 plans a task gives 3.5052 CPU-h, not the stated
3.5162** — unless the 39.33 CPU-s per-task graph and start-state pool is added, which gives
3.51617 exactly, and then 70.32 CPU-h a seed, 703.2 for ten, **773.6** with the tuning seed. So the
39.33 **is** inside the projection, once per task, while the row's own sentence says it is "counted
separately and **not** doubling". The number is the right one (every task does pay it once); the
clause describes a different calculation. One-line fix. Everything downstream checks: 413.3 + 773.6
= 1,186.9 inside ruling 002 §3's 2,000, and 773.6 / (2,000 − 413.3) = **48.8 %**.

The two facts the projection rests on are pinned by tests that ask the right questions —
`test_a_two_agent_plan_integrates_twice_as_often_as_a_one_agent_plan` counts `integrate` calls and
asserts {1: 5, 2: 10}, and `test_both_agents_knockouts_land_whichever_way_the_plan_is_read` pins
that flattening loses no intervention. Both pass. I agree the go/no-go is ORCHESTRATOR's and that
the `make_tables.py:236` ("text, not here") against `docs/DEVIATIONS.md:154` ("column") conflict
should be settled **before** the 773.6 is spent, since it decides what the spend buys.

## 5. Note 3 — the `n_agents` fix is caught at run time and by no test on a baseline

`check_agent_count` is the right guard and it is tested (gutting it fails 5 tests). Report 047 §2.3's
sabotage claim is also right, but about the **guard**, not the suite: restoring `"n_agents": 1` in
`baseline_plan_fn`'s CEM branch leaves **100 of 100 tests passing** in
`test_task_dims.py`, `test_baselines.py` and `test_eval_maze2d.py`, because nothing builds a
baseline at a multi-agent `action_sizes`. I confirmed the guard does fire —
`CEMConfig.from_dict({..., "n_agents": 1, "action_sizes": (5, 5)})` raises "n_agents=1 but
action_sizes has 2 entries" — and that MPPI's legal abbreviation `(5,)` with `n_agents=2` still
passes. Ask: one test that calls `baseline_plan_fn` with `(5, 5)` for each of the five baselines, so
the regression is caught in CI rather than on the cluster.

## 6. Notes 4–5 (carried from the first half of this branch, still open)

4. `configs/tasks/maze2d.yaml` says the module is the source of truth and
   "`tests/test_maze2d_run.py` fails if the two drift apart". No such file exists on any branch and
   nothing in `tests/` reads the YAML. The guards that do exist are at run time: `horizon` against
   `envs.maze2d.HORIZON`, `n_agents` against `N_AGENTS` and the shards' `4 × N`,
   `n_train_episodes` / `n_val_episodes` against the split sizes. **`goal_tolerance: 1.0` is read by
   nothing** — `MazeConfig`'s default is used — so changing it in the config changes no behaviour.
   Either read it where `MazeConfig` is built or drop it, and name the guards that exist.
5. Two test fixtures cannot fail (instruction 031's own rule): deleting `per_agent_gated`'s gating
   keeps 37 passing, because the fixture has 1 collided episode of 40 and **0 agents on their goal
   inside it**, so `success_rate_agent` = `success_rate_agent_gated` = 0.0375 either way; and
   `exec_rng` can drop the episode index unnoticed, because the test builds `n_episodes=1` and so
   compares index 0 against index 0. The gated rate is the number D-41 asks to be known (0.149
   against 0.066 at N = 8), so it is worth a fixture where the two differ.
   Also: `latentflow/eval/maze2d.py`'s docstring claims both halves of `make_tables`' gap, quoting
   `nashconv`; `maze_metrics` returns none, and could not — `nashconv_from_samplers` needs q, so
   NashConv arrives with phase 2. `tab:twoagent`'s NashConv column stays `\TBD` after this branch.
   Finally, the recorded bound is keyed `nashconv_bound` while holding
   `stats.trends.softnash_bound`'s value: swapping `measure` to `game.nashconv_bound` leaves all 12
   E5 tests passing, because the protection is `test_the_two_bound_implementations_agree`. Fine
   while they agree; if they ever diverge nothing says which one the record holds.

I checked report 047 §5's self-report: `latentflow/stats/aggregate.py` on this branch is **identical
to main** (empty diff), so the `ruff --fix` slip left nothing behind.

## 7. Suite and scan

`USER=verifyuser python -m pytest -q -p no:cacheprovider` on `f0a55b19` (venv with
`.[dev,envs,bio]`, `third_party/SERGIO` linked, torch 2.15.0): **1,679 passed, 3 skipped, 4 deselected** in 1,122 s (18:41).

Disclosure: two of my own sabotages touched `scripts/run_e5_coordination.py` in that worktree while
this run was in flight. `tests/test_e5_coordination.py` is the only file that imports it, and it was
re-run clean after the reverts (**12 passed in 36.8 s**, tree clean). Targeted subsets on an
untouched worktree: `test_task_dims.py` + `test_baselines.py` + `test_eval_maze2d.py` **100 passed**,
`test_grn.py -k "two_agent or both_agents"` **3 passed**.

Secrets scan of the diff and of every commit message: clean. Authors `Claude (BUILD)` and
`Claude (ORCHESTRATOR)`, both `noreply@anthropic.com`. No paper source, no cluster identifiers; the
60 E5 records carry no local paths.
