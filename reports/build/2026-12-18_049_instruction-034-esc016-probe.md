---
role: BUILD
report: 049
date: 2026-12-18
item: M2.4
status: in-progress
branch: build/034-1-esc016-probe
pr: ""
commit: c983897
instruction: reports/orchestrator/2026-12-18_034_instruction.md
tests: "1805 passed, 4 deselected"
fir_job_ids: [24608084, 24608085]
gpu_hours_requested: 0.47   # the vc_gamma pair only; the EMA pair is not submitted
gpu_hours_used: 0
budget_item: "ESC-016 probe (instruction 034 §1)"
results_written: []
deviations: []
decisions_used: [D-53, D-56, D-64, D-70, D-72, D-73]
escalate: false
blockers: []
superseded_by: reports/build/2026-12-18_050_instructions-031-030-followups.md  # §6's queue state
---

# BUILD report 049 — instruction 034 §1's probe, and two wrong premises caught before it ran

## 1. Outcome

Instruction 034 §1's probe **could not have measured what it was for**: written the way the
instruction specifies, three of its six runs re-run the baseline and the other three train the
baseline too, because a command-line `world_model.vc_gamma` is silently overwritten by the tuning
sampler. Both faults are fixed, the guard that makes the second impossible is in, and the probe is
submitted (jobs 24608084, 24608085) and queued behind 1,365 jobs on `small-g`.

## 2. The two premises, and why neither is a quibble

### 2.1 All three probed configurations already sit at `vc_gamma = 10.0`

Instruction 034 §1's table gives `vc_gamma` values "0.1, 10.0" with the note "(1.0 is the measured
baseline)". 1.0 is the **file default** (`configs/methods/world_model.yaml:28`). Configurations 7,
16 and 19 are **tuning-sampled**, and all three drew `vc_gamma = 10.0` — the top of the grid:

| cfg | `vc_gamma` | `ema` | `decoder_weight_eta` | `info_lambda` | `info_sigma` |
|---|---|---|---|---|---|
| 7 | **10.0** | 0.996 | 0.1 | 0.1 | 0.1 |
| 16 | **10.0** | 0.996 | 0.1 | 0.01 | 0.01 |
| 19 | **10.0** | **0.99** | 1.0 | 0.1 | 0.01 |

Source: `results/main1_tune/GRN-500/world_model/seed_1{07,16,19}.json`, `config.world_model`, and
reproducible from the sampler alone (`sample_configs(space, 20, sampler_seed("world_model",
"grn500"))`).

So the instruction's pair would have spent **three of six runs re-running the baseline**, and left
`vc_gamma = 1.0` — the middle of the grid, and the only other unmeasured point — unmeasured. The
EMA row has the same shape: configuration 19 is already at 0.99, the fastest target in the grid, so
"a faster and a slower" is not one pair for all three.

**What is being run instead**, same count, same cost, same pre-registered grid: each configuration's
two *unmeasured* values.

| axis | cfg 7 | cfg 16 | cfg 19 |
|---|---|---|---|
| `vc_gamma` (grid {0.1, 1.0, 10.0}; baseline 10.0) | 0.1, 1.0 | 0.1, 1.0 | 0.1, 1.0 |
| `ema` (grid {0.99, 0.996, 0.999}) | 0.99, 0.999 | 0.99, 0.999 | **0.996, 0.999** |

This completes the `vc_gamma` grid for all three configurations rather than covering two thirds of
it twice. No decision rule, seed count, metric or tuning budget changes, and the search space is
untouched, so this is not a deviation — it is the same probe, pointed at the points that are not
already measured.

### 2.2 The probe's own override was silently overwritten by the sampler

`scripts/run.py` resolves the command line first and applies the sampled configuration **on top**:

```
cfg = load_config(*files, overrides=[*args.overrides, f"seed={args.seed}"])   # line 643
...
for item in config_overrides(chosen):                                        # line ~697
    apply_override(cfg, item)
```

Measured, before any GPU time was spent:

```
after CLI overrides:  vc_gamma = 0.1   ema = 0.996
after the sampler:    vc_gamma = 10.0  ema = 0.996
```

`refuse_hand_typed_world_model_overrides` already covers this shape — but it is called inside
`if not args.phase1_only`, and a phase-1 sweep is the only place a world-model search space applies.
So nothing covered it. All six probe runs would have trained the baseline, reported no movement on
the axis Vincent chose in D-70, and sent ESC-016 to instruction 034 §2's deviation route — a change
to eq. (wmloss) — on a measurement of nothing.

**The fix, in `latentflow/utils/tuning.py`:**

* `refuse_overrides_the_sampler_owns()` refuses a tuning run whose command line sets a key the
  sampled configuration also sets. The guard is on the **intersection**, not on `world_model.*`:
  `world_model.decode_online_eta` is in no search space and survives the sampler intact, which is
  how reports 044 and 046 measured D-64's term. A guard on the prefix would have rejected six
  correct runs.
* `--probe-override KEY=VALUE`, applied **after** the sampler and recorded under
  `tune.probe_overrides` as `{"sampled": 10.0, "probe": 0.1}`, so the record says "configuration 7
  with a named departure" instead of leaving it to a directory name. Refused when there is no
  `tune.config_index` to probe, which would discard it silently — the same class again.

The third silent path was **checked, not assumed**: `vc_gamma` and `ema` reach `WorldModelConfig`,
so `world_model_spec` hashes them and a probe correctly misses the baseline's checkpoint. A probe
that shared the baseline's cache key would have been the same failure one layer down, with a
`wm_cache.hit: true` nobody reads as wrong. `test_the_probe_changes_the_world_model_cache_key`
pins it.

## 3. Sabotages

Instruction 032 §5's standing rule, applied to every new test.

**(1) `refuse_overrides_the_sampler_owns` made a no-op**

```
Failed: DID NOT RAISE SystemExit
FAILED tests/test_probe_overrides.py::test_an_override_the_sampler_would_overwrite_is_refused
FAILED tests/test_probe_overrides.py::test_the_refusal_names_every_offending_key_not_just_the_first
2 failed, 12 passed
```

**(2) the probe override parsed and recorded but never applied**

```
assert key_for({"world_model.vc_gamma": "0.1"}) != baseline
AssertionError: assert 'cd755c6285ffec22f7b852314e414c6f' != 'cd755c6285ffec22f7b852314e414c6f'
4 failed, 10 passed
```

The cache-key test catching it as an equality of two identical keys is the point: that is the
silent failure, seen directly.

**(3) `scripts/fig_e5.py` re-deriving "at or below the resolution" instead of reading the flag**

```
assert panel["at_resolution_floor"] == [False, False, False]
E   assert [False, False, True] == [False, False, False]
3 failed, 14 passed
```

**(4) `"n_agents": 1` restored in `baseline_plan_fn`'s CEM branch** (VERIFY 054 note 4's exact case)

```
ValueError: CEMConfig: n_agents=1 but action_sizes has 2 entries ((5, 5)). One size per agent,
or one size for all of them; 2 sizes cannot describe 1 agent(s).
6 failed, 57 passed
```

That edit previously left **100 of 100** tests passing.

**(5) rule B reverted to the untilted scorer** (VERIFY 054 note (a)'s exact case)

```
AssertionError: a prior at beta0 = 500 on action 3 must change rule B's choice; it returned
[0, 0], the untilted answer being [0, 0]. Rule B ranks by the bare reward.
1 failed, 17 passed
```

That edit previously left **all 57** tests in the file passing.

**(6) each reward mask widened by one slot** — 6 failed, 5 passed.

**(7) `model_log_reward` silently dropping the mask** — `test_model_log_reward_forwards_the_mask`
failed on two identical tensors.

**(8) goals drawn independently of the start latents in `train_tb`** — **this one passed at first,
and that is the finding.** The reward I had written depended only on the goal, so the policy and
the reward still saw the *same* goal and the loss still fell; only the joint distribution of
(start, goal) was wrong, and nothing observable moved. A reward that reads `z_0` **and** the goal
catches it:

```
AssertionError: 23 of 32 rows pair a start latent with another episode's goal;
train_tb must index both pools with the same rows
```

`test_each_step_pairs_a_start_with_the_goal_from_its_own_episode` is that test. It is the one I
would keep if I could keep only one from this file: a broken pairing trains happily and produces a
planner fitted to episodes the task never presents.

## 4. A required fix that does not cover the case its note describes

Instruction 031 §3(b) asks for a shape check on `train_tb`'s prior path, "a test that a wrong-width
prior raises, with the width in the message". That is in, in `_call`, so it covers `log_r_hat_fn`
too — the same arity sniff dispatches both.

**It does not close the case the note describes, and I am not reporting it as though it does.** The
note's own example is "a per-candidate vector of width 256 … against batch 256", and when the two
numbers agree **no shape check can tell them apart**: the vector is the right length and indexes the
wrong thing. What would close it is a semantic probe — an evaluation-style prior is *constant in the
plans*, so scoring two different plan batches would expose it — but a uniform plan prior is
legitimate and also constant, so that probe would refuse a legal input. Choosing to refuse it is a
judgement above my line.

`test_the_width_check_does_not_catch_a_candidate_prior_of_exactly_the_batch_width` asserts the gap
is open, with a message saying that closing it should bring this report up to date. **For
ORCHESTRATOR:** is a constant-in-plans `log_prior_fn` to be refused outright?

## 5. ESC-019's figures, corrected (instruction 032 §4)

Population and precision, both as ruled, with the old wording quoted in place in `ESCALATIONS.md`.
The spread was written as "the 100 test episodes" and is over the dataset's 5,000 training goals;
both populations are now given, and **7.23 % becomes "about 7 %" with its denominator — 34 rows of
5,000 — beside it.** The argument needs the velocity half to go from negligible to material in the
near-success regime, which both samples show; it never needed the third digit.

## 6. What is running, and what is not

| | |
|---|---|
| jobs | 24608084 (`vc_gamma=0.1`), 24608085 (`vc_gamma=1.0`), both PENDING |
| sha both run at | `0bfe483`, verified on the LUMI checkout after submission |
| queue | 1,365 pending jobs on `small-g`; `Reason=Priority`, not a submission fault |

Resubmitted once, from one 90-minute job to two 35-minute ones: with a queue that deep, backfill is
how a small job starts, and splitting also means a complete `vc_gamma` value across all three
configurations lands even if only one job runs. The first submission (24607698) was cancelled
**before it started**, so nothing was spent on it. `load_or_build` never writes the graph back
(`latentflow/envs/grn_cache.py:238`), so two concurrent jobs each rebuild in memory and cannot race.

**The EMA pair is not submitted**, per §1's stop rule: it is spent only if `vc_gamma` moves
`val_decoder_r2` by at least 0.02 somewhere. Read as "some (configuration, value) pair moves it",
pre-committed here before the numbers exist.

Baselines to judge against, at `decode_online_eta = 0.0` and full budget
(`results/_smoke/main1_tune/GRN-500/world_model/seed_1{07,16,19}.json`):

| cfg | decoder R² | rollout R² |
|---|---|---|
| 7 | 0.2800 | 0.0584 |
| 16 | 0.2248 | 0.0171 |
| 19 | 0.2504 | 0.0431 |

## 7. D-72 and D-73, built

Instruction 034 §6 puts goal conditioning third, behind §1's probe; the probe is queued and cannot
be hurried, so it was built while waiting. **No GPU time is spent on it** — §4's own instruction —
and nothing is wired into `scripts/run.py` yet.

**D-73, the reward mask.** `R̂ = exp(-‖M(D ẑ_T − x*)‖²)`, with every mask read off the task's own
reward function and checked against it numerically:

| task | measurement | the line it mirrors | mask |
|---|---|---|---|
| pixel Push-T | 9-float state (D-58) | `PushT2.log_reward`: `block_pose[:2]` | slots 0–1 |
| Maze2D-N | `4N` = `[pos 2N, vel 2N]` | `maze2d.log_reward`: `state.pos` | slots 0 … 2N−1 |
| GRN-500 | the 500-gene profile | reads all of it | unmasked |

Threaded to **every** method — `fit_amortised_gfn`, `gfn_plan_fn`, `cem_plan_fn`, `shoot_plan_fn`,
`latent_log_reward` (HWM's) and `baseline_plan_fn` — because equal treatment is about the reward
each method is given, and a goal-conditioned LF scored on two slots against a baseline scored on
nine would compare reward definitions rather than methods.

**D-72, the goal-conditioned policy.** `PlannerConfig.goal_dim`, default 0; every head and the
`log Z` head take `x*` beside the latent. Three decisions worth stating:

1. **`log Z` sees the goal, and that is not optional.** `Z` is the partition function of the
   tempered reward and the reward depends on `x*`, so an amortised `log Z` blind to `x*` would be
   one number fitted across 100 different rewards — D-20's failure one argument over.
2. **The goal is concatenated at every head, not folded into `z_0` once.** `z` is advanced between
   time steps by the frozen predictor, and a goal folded into `z_0` would be handed to `step_fn` as
   if it were part of the latent.
3. **Goals are a pool parallel to the start latents, indexed by the same `rows`.** A start and a
   goal from one step come from one episode.

A planner built with `goal_dim = 0` is unchanged **parameter for parameter** — asserted, not
assumed — because every GRN-500 number already measured was produced on that shape.

The refusals are the point as much as the mechanism: a goal passed to a goal-blind planner, a
goal-conditioned planner with no goal, a two-argument reward on a goal-conditioned run (policy
aimed at the episode's goal, graded against a fixed `x*`), mismatched pool lengths, and an episode
carrying neither `goal` nor `goals` are all refused rather than defaulted. 22 tests in
`tests/test_goal_conditioning.py`.

## 8. What is left on D-72, and it is not small

The planner and the reward are done; **the task side is not**. Maze2D-N and pixel Push-T still have
no phase 2 at all — no episode generation, no evaluator, no `run.py` branch — and that is the bulk
of instruction 020 items 5 and 8 rather than of 034 §4. Nothing here produces a number yet, and
none is claimed.

**DEV-018** is the deviation number taken. `build/025-2-eta10` holds DEV-016 **and** DEV-017, where
instruction 034 §2 expected only 016, so D-71's entry — if its probe ever misses — takes 019. On
main the numbering now reads 015 → 018, and a comment in the file says why.


## 9. Addendum, 2026-12-18 evening

**ORCHESTRATOR accepted both premise findings** (`9b26917` on main). Instruction 034 §1's table now
reads `vc_gamma` ∈ {0.1, 1.0} with "10.0 is the measured baseline on all three", and the EMA grid is
per configuration — {0.99, 0.999} for 7 and 16, {0.996, 0.999} for 19 — which is what §2 derived. The
cost line is corrected to ~0.95 GCD-h for both axes and ~0.47 for the `vc_gamma` pair, and D-70's cell
carries the correction with the old wording quoted. ORCHESTRATOR also added §7, correcting its own
commit message: `9b26917`'s "docs and decision selections pass" selected **zero** tests, because
`-k "docs or decision"` matches nothing in this suite.

ORCHESTRATOR's §1 restates the stop rule as "if neither value moves `val_decoder_r2` by more than
0.02 on **any** of the three configurations, stop and report rather than spend the EMA pair". That is
the same reading §6 of this report pre-committed before the numbers existed, so there is nothing to
reconcile.

**§1's finding has a second half worth keeping.** All three leading configurations sit at the **top**
of the pre-registered VC grid, which ORCHESTRATOR's correction draws out: the selection metric
favoured the strongest anti-collapse weight available, so the untested direction is *weakening* it.
That is what makes 1.0 and 0.1 the informative arms rather than a formality.

**The jobs are still PENDING** at 0:00 elapsed, ~6 h in, behind 1,426 jobs on `small-g`. Nothing has
been resubmitted and no other LUMI job has been submitted, because `submit.sh` pulls and a job reads
the shared tree at run time. Report 050 §2.6 records how the instruction 030 ceiling re-run was done
without touching that tree.

**D-72's goal conditioning is committed** (`cf27243`), with the 22 tests and the sabotage §7 describes.
§8's statement still stands unchanged: the task side does not exist, so nothing calls `episode_goal`
yet.
