---
role: VERIFY
report: 030
date: 2026-12-13
item: ESC-009 (D-44, D-45, D-46), DE-F1 real controls, Main-2 set
build_report: reports/build/2026-12-14_025, _026
pr: "#24"
commit_checked: b8f78b8
attempt: 1
verdict: PASS-WITH-NOTES
escalate: false
blocking_issues: 0
---

# VERIFY report 030 — greedy oracle and τ/R̄*, selected-world-model wiring, expert source, DE-F1 on real controls, Main-2 set, H100 rate (attempt 1): PASS-WITH-NOTES

## 1. Verdict
PASS-WITH-NOTES. The three items ORCHESTRATOR asked me to check all hold:
- **The planner-sweep cache key uses the selected seed, not 100+j.** `selected_wm.py` builds the key from the selection record's seed. `test_every_planner_configuration_hits_the_selected_world_models_cache_key` runs a phase-1 sweep and then planner configurations 1 and 2 at seeds 101 and 102, and asserts one key, two hits, and `spec.seed == 100`. A missing selection, a selection for another task, another method's selection, a seed that contradicts its own index, a hand-typed `world_model.*` override, and a cache miss on a planner sweep are all refused.
- **τ is the smallest threshold with 100% success.** `tau_from_distances` returns `nextafter(max(distance), +inf)`. `grn_metrics` scores `distance < τ`, so this is the least float at which every validation episode succeeds. The infimum itself would fail the worst episode.
- **The (k+1) costing is right.** 37.9554 s a plan ÷ 11 rollouts = 3.4505 s, and 17,500 × 11 seeds × 3.4505 s = 184.5 CPU-h per rollout-unit. That gives 554 at k = 2 and 2,030 at k = 10, so the D-46 "not generated" branch follows.

I re-checked the greedy oracle against D-29 and found these points hold:
- the beam width is 1, as ESC-003 proposed;
- all 501 actions are scored on the true simulator with common random numbers;
- the commit draw is separate from the selection draw;
- the plan is re-executed under the episode's own noise.

## 2. Checks run
| Check | Result |
|---|---|
| Full suite with SERGIO and `envs`, at 4e3efd3 (b8f78b8 adds one test only) | 573 passed, 4 skipped |
| `latentflow/eval/calibration.py` | τ and R̄* pooled over all seeds' validation episodes, with per-seed τ also recorded; refuses records without per-episode arrays; `load_calibration` returns `None` rather than a default |
| `latentflow/eval/greedy_oracle.py` | single-agent only (refuses `n_agents > 1`); knockouts accumulate across steps; CRN per step via `make_rng(eval_seed, "greedy-oracle-select", index, t)` |
| Costs (`results/grn500-oracle-cost/GRN-500/greedy_oracle/seed_0.json`, `results/_smoke/pilot-grn-cost/GRN-500/expert_graph0/shard_0.json`) | greedy 1,755.30 s a plan (0.488 CPU-h); uniform 3.432 s; expert canary 37.9554 s a plan at k = 10; all `git_dirty: false`, with shas reachable from the branch |
| τ calibration budget | 2,000 episodes × 0.488 = 975 CPU-h. Running CPU total ≈ 413 + 24 + 975 ≈ 1,410, plus the D-37 data, which is inside ruling 002 §3's 2,000 |
| H100 rate | `seconds_per_world_model_step` 0.2044056 and `seconds_per_planner_step` 0.1519 in `results/_smoke/g1-gpu-cost-probe/grn500/lf_gfn/seed_0.json`; projection 1.373 GPU-h per seed and 13.7 for 10 seeds, flagged `is_projection: true` |
| DE-F1 on real controls | graph 0/1 records present (control sd median about 3.0; thresholds 0.98 to 0.54 sd from 1 to 500 responding genes; saturation 2.85 / 2.1 sd); the synthetic record was re-run after a bug fix (thresholds changed from report 024's 1.125… to 1.061…, and SUPERSEDED notes it) |
| `make_grn_target` docstring | now says the target is the end state of a uniformly drawn target plan, as instruction 015 §4 asked |
| Secrets/anonymity scan | clean. `anonymise_path` now masks `$PROJECT_ID`; the only numeric project id is the dummy `1234567` in a test |

## 3. Blocking issues
None.

## 4. Non-blocking notes
1. **The world-model cache key includes the git sha and dirty flag.** A planner sweep therefore hits
   the selected world model only if it runs from the **same commit** as the `--phase1-only` sweep.
   Any commit in between turns all 20 configurations into refused misses. That is safe, because a
   miss is refused, but it can stall a sweep. Either pin both sweeps to one tagged commit, or record
   in `slurm/README.md` that the planner arrays must be submitted from the world-model sweep's
   commit.
2. **The pooled τ is set by the hardest graph.** It is the maximum over 2,000 episodes from 10
   different graphs with different `x*`, as `app:metrics` defines it. Report the per-seed τ
   (already in the record) beside the pooled one wherever SR is printed, so a reader can see how
   much one graph drives it.
3. **The oracle cost record sits under `results/`, not `results/_smoke/`.** It is a cost
   measurement, not an experiment, so move it to `_smoke`, as the other cost probes are. Otherwise
   an aggregation glob over `results/` will pick it up.
4. **The greedy oracle is one-step lookahead.** τ is achievable by construction, but it is looser
   than an optimal expert's. Report 010 note on DEV-001 (PAPER_TODO #13, saturation) applies in full
   now that τ exists. Print how close each method's SR is to 1.000.
5. **ESC-010** (the GRN end state is insensitive to the start state and to order) is with Vincent.
   If it holds, `lem:openloop`-style ordering effects and the start-state-conditioned parts of E-x
   on GRN-500 have nothing to measure. I have not re-derived it here. It deserves its own VERIFY
   check once a PR carries its measurement.

## 5. Numbers confirmed
| Number | Source |
|---|---|
| Greedy oracle 1,755.30 CPU-s a plan; uniform 3.432 | `results/grn500-oracle-cost/GRN-500/greedy_oracle/seed_0.json` |
| Expert canary 37.9554 CPU-s a plan at k = 10 | `results/_smoke/pilot-grn-cost/GRN-500/expert_graph0/shard_0.json` |
| H100 0.2044 s a phase-1 step, 0.1519 a planner step | `results/_smoke/g1-gpu-cost-probe/grn500/lf_gfn/seed_0.json` |
| (k+1) × 184.5 CPU-h | arithmetic above |

## 6. Recommendation
Merge. Pin the two tuning sweeps to one commit (note 1). The τ array (975 CPU-h) is already
submitted, and its record is checked on the PR that commits it.
