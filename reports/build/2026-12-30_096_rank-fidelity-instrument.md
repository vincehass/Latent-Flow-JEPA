---
role: BUILD
report: 096
date: 2026-12-30
item: M5.5
status: measured-middle-reading
branch: build/108-ranking-seeds
pr: ""
commit: 52a9a33
instruction: reports/orchestrator/2026-12-30_108_instruction_ranking-seeds.md
tests: "2535 passed, 7 skipped, 4 deselected in 799.99s (full suite, on this branch off 915ab86)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "Instruction 107/108 ranking measurement: 1.113 h wall, 5.34 core-h, 3,300 true rollouts; docs/BUDGET.md row added"
results_written:
  - results/i108_rank_fidelity/GRN-500/lf_shoot/seed_100.json
deviations: []
decisions_used: [D-13, D-37, D-43, D-53, D-64, D-71, D-88, D-93, DEV-031]
escalate: false
blockers: []
---

# BUILD report 096 — M5.5: does the model rank plans the way the world does, measured where instruction 108 put it

## 1. Outcome

**The model's ordering of plans is real and it is about a quarter of the ordering that is there to
be had, and this is §4's middle case, so no categorical conclusion follows from it.** At the tuning
graph, over 50 episodes of 32 candidates each executed twice, Spearman ρ between the model's score
and the true log reward is **0.229585 [0.175289, 0.275113]**, against an attenuation ceiling of
**0.936943 [0.929987, 0.942629]** — a ratio of available ordering of **0.245036**. §4 decides the
three readings against intervals, and this interval **excludes zero and excludes the ceiling**, which
is the middle reading by construction: *the honest reading of a middling correlation is that it is
middling*. It licenses no claim about the method and no repair.

**Two limits sit in this paragraph rather than in a limitations section, because §4.3 puts them
here.** This is **one environment** — `seed_100`'s graph, pool, target and start states — and
`seed_100` is the graph every configuration was tuned on (D-37), so a failure here would be the
strongest negative evidence available to us while a success here is not the result. And the premise
under both halves of that asymmetry is unmeasured by construction: the selection pressure at
`seed_100` was applied on **D-53's criterion**, and ranking fidelity has never been part of it, which
is what this measurement is the first thing in the project able to test.

Three further results, each measured here for the first time:

* **The ordering is detectable in the bulk and absent at the top of the list.** The plan the model
  picks beats **0.522333 [0.429280, 0.607940]** of its 32 candidates under one execution and
  **0.554591 [0.449132, 0.647643]** under the other — **both intervals contain 0.5**, which is what
  picking at random among the 32 gives. A ρ that excludes zero and a top-1 choice that cannot be
  told from a coin toss are not in tension: a weak monotone trend across a list does not put its
  first element right, and the first element is the only one a planner executes.
* **On this graph the planner does not beat one uniform plan either.** The paired difference of
  per-episode distance ratios is **+0.008838 [−0.018440, +0.037673]** under the first execution and
  **+0.000612 [−0.026457, +0.028576]** under the second: both contain zero, and both point the wrong
  way. The uniform plan ends closer in **27 of 50** episodes and **22 of 50**. This control is the
  one instruction 108 §2 asks for — same model, same episodes, same environment — and §2 also
  forbids reading it as confirming the published random-plan number, which it is not comparable with.
* **The retrained model is the published kind of model.** §6.1's substitution check passes on both
  quantities that can carry a bar: `distance_ratio_to_start` **1.241759** inside the ten published
  seeds' [1.215690, 1.290745], and the tail decoder loss **494.606201** inside their
  [491.752563, 534.138306]. So the retraining §6.1 insisted on did not produce a different animal.

## 2. One model seed, not three, and the reason is a guard rather than a cost

**Instruction 108 §4.2 asks for three model seeds at `seed_100`. The repository can express one, and
adding the knob that would express three is what instruction 058 §3 forbids.** The chain, every
link citable:

1. **LF-Shoot has no search space.** `configs/methods/lf_shoot.yaml` says so in its own comment —
   *"No search space: tab:hparams gives this method no tuned setting of its own, and the world model
   it shares is tuned once for LF"* — and the run confirms it: `run.py` printed `tuning
   configuration 0 of 1: {}`. So the method's grid holds **one** point, and `tune.config_index` can
   only ever be 0 for it.
2. **A tuning index pins the seed.** `scripts/run.py:931` refuses any run where
   `args.seed != tuning_seed(tune_index)`, and `tuning_seed(j) = 100 + j`. With the only index being
   0, the only seed the tuning path admits for LF-Shoot at `seed_100` is **100**.
3. **A tuning run of a planner needs a selected world model, and GRN-500 has no selection file.**
   The first attempt stopped at `latentflow/utils/selected_wm.py:75` — *"a planner sweep needs the
   world model the --phase1-only sweep selected"* — and `results/main1_tune/GRN-500/world_model/`
   holds twenty `seed_*.json` records and **no `selected.json`**. (The only GRN-500 selection file
   is LF-Shoot's own, and its `chosen` is `{}`.)
4. **The final-run path ties the graph to the seed.** `scripts/run.py:905` is `data_seed = args.seed`
   — *"a final run's data and graph are its own seed's"* — so a second model seed means a second
   graph, and `graph_spec(data_seed, ...)` builds that graph from the seed rather than from the
   shards, so no arrangement of the data on disk can decouple them. **It should not be able to**:
   pairing graph 101's environment with graph 100's plans would be a silently wrong measurement
   rather than an error.

So at `seed_100` the quantity is measured on **one model**, and the three-model-seed version is not
a cheaper or a slower version of this one — it does not exist without either a new flag or a
world-model selection at `seed_100`, which is a different experiment. §3's transfer remains the
route to replication, and it is the route this report leaves open.

### 2.1 Which model, exactly

Not the base configuration. All ten published LF-Shoot finals share **one** world-model
configuration — `ema 0.999`, `info_lambda 1.0`, `info_sigma 0.01`, `vc_gamma 0.1`,
`decoder_weight_eta 1.0` — and it is tuning configuration **3** of the GRN-500 world-model sweep
(`results/main1_tune/GRN-500/world_model/seed_103.json`, `config_index` 3). Those four values are
passed as overrides here, so the model measured is the published recipe at the tuning graph and not
`configs/methods/lf_shoot.yaml`'s defaults, which differ in all four.

This matters for §6.1's substitution check and not only for tidiness: a model trained under
different hyperparameters would sit outside the ten-seed fingerprint spread for a reason that has
nothing to do with retraining, and the check would report a true fact about the wrong question.

`decode_online_eta` and `decode_rollout_eta` are **absent** from the published records' configs —
D-64 and D-71 added them afterwards — and today's defaults set both to 0.0, which is the behaviour
those records were trained under. Equal treatment survives the two later keys.

## 3. The two limits that travel with the number

Instruction 108 §2 and §3 fix these, and §4.3 requires them in the same paragraph as the headline
rather than in a limitations section, so they are here before the numbers:

* **One environment.** Each GRN-500 seed is its own graph, pool, target and start-state pool. This
  is **one** of them. Three model seeds would not have fixed that either; only §3's transfer does.
* **The tuning-graph asymmetry, and its own unmeasured premise.** `seed_100` is the graph every
  configuration was tuned on (D-37), so whatever selection pressure exists was applied in this
  model's favour here: **a failure here is the strongest negative evidence available to us and a
  success here is not the result.** And the premise under both halves is unmeasured by construction
  — selection pressure at `seed_100` was applied on **D-53's criterion**, and ranking fidelity has
  never been part of that criterion. How far the two correlate is exactly what this instruction is
  the first thing in the project able to measure, so "a failure here is conclusive" is a statement
  about the strength of the evidence and not a proof.
* **The control here is not the published control.** The published random-plan number is ten
  LF-Shoot models over 100 episodes on graphs 0–9. This is one model, one graph, fifty episodes. The
  record says so of itself (`extra.live_control.comparable_with_the_published_control: false`),
  because a caveat that lives only in a report does not travel with the number (PROTOCOL item 27).

## 4. The measurement

One model, 50 episodes, 32 candidates, two execution passes, **3,200 true rollouts**, from a clean
tree at `52a9a33` (`git_dirty` false), host `dyn36-74`, device `mps`. The alignment guard passed at
**all 50 episodes**: the argmax candidate was the executed plan every time, so no episode's scores
are paired with another's outcomes.

| quantity | pass a | pass b | mean of passes |
|---|---|---|---|
| ρ_obs | 0.225553 [0.176388, 0.270852] | 0.229712 [0.172060, 0.278622] | **0.229585 [0.175289, 0.275113]** |
| top-1 regret, as a fraction of the start distance | 0.128349 [0.109849, 0.151289] | 0.139177 [0.119007, 0.163167] | — |
| top-1 regret, as a fraction of the candidate spread | 0.438837 [0.382608, 0.498703] | 0.451149 [0.395609, 0.515502] | — |
| fraction of candidates the chosen plan beats | 0.522333 [0.429280, 0.607940] | 0.554591 [0.449132, 0.647643] | — |

ρ_xx, the agreement between the two executions and the only input to the ceiling, is
**0.877862 [0.864876, 0.888549]**, so the ceiling is **0.936943**, with
**[0.929987, 0.942629]** from the square root of ρ_xx's percentile interval — a monotone transform
of that interval and **not a second bootstrap**.

Every interval is 10,000-resample over the **50 episodes** with the project's 25 % trimmed mean, from
`latentflow.stats.aggregate`. The execution seeds are `make_rng(12345, "i107-exec-a" | "i107-exec-b",
episode_index, candidate)`; `eval_seed` is 12345, as in every committed record.

**The two normalisers of regret are different numbers and both are named**, because they answer
different questions: 0.44 of the spread between the best and worst candidate is given up, which is
0.13 of the distance the episode started at. Quoting one under the other's name would be wrong by
roughly 3.4×.

### 4.1 What the two passes buy

ρ_obs is 0.225553 and 0.229712 — the passes agree to 0.004. That agreement is **not** independent
corroboration of the ρ value (PROTOCOL item 30): both passes score the same model against the same
candidate set and differ only in execution noise, so the input on which one could move while the
other stayed is exactly the noise, which is what ρ_xx measures and reports as 0.878. The passes exist
to measure the ceiling, not to confirm the number beneath it.

## 5. The control, run under this model

Instruction 108 §2's addition, and the reason it is worth its 97 seconds: **the control here shares
the model, the fifty episodes and the environment with the measurement**, so §6.1's caveat —
no sentence may attribute the ranking number to the run that produced the published control — has
nothing left to apply to. There is no second run.

| | pass a | pass b |
|---|---|---|
| planner, ratio of means | 1.238960 [1.217773, 1.261564] | 1.239722 [1.219885, 1.260684] |
| random plan, ratio of means | 1.229827 [1.210710, 1.249571] | 1.238667 [1.219675, 1.258391] |
| planner, median of ratios | 1.238325 [1.213942, 1.256386] | 1.234453 [1.224248, 1.253406] |
| random plan, median of ratios | 1.221592 [1.202328, 1.244356] | 1.239302 [1.211163, 1.260802] |
| paired difference of per-episode ratios | **+0.008838 [−0.018440, +0.037673]** | **+0.000612 [−0.026457, +0.028576]** |
| episodes where the uniform plan ends closer | 27 of 50 | 22 of 50 |

A value above 1 means the episode ended **farther** from the target than it started, which both arms
do. The paired difference is positive at both passes, so the point estimate has the planner slightly
worse than one uniform draw, and both intervals contain zero, so the honest statement is that **no
difference is established in either direction** — not that the planner is worse.

**Why two statistics.** `mean(d)/mean(d_start)` is what the committed records carry
(`latentflow/eval/episodes.py:207`, a ratio of means) and `median(d/d_start)` is what VERIFY's report
145 §4 calibrated the prefix shift on. They are not interchangeable, and this project has already
been bitten by the difference: both are here, each named, with intervals from `ratio_ci` and
`stratified_bootstrap_ci` respectively. **No bootstrap is written in this file** (rule 3).

**The control is one uniform plan per episode**, drawn from `make_rng(eval_seed, "oracle-plans",
episode.index)` — `scripts/run.py::_oracle_plan_fn`'s own stream at k = 1, so this is that control on
this graph rather than an imitation of it. Its rollouts use an execution index past every
candidate's, so no candidate's noise stream is reused.

**It is not comparable with the published random-plan control**, which is ten LF-Shoot models over
100 episodes on graphs 0–9. The record says so of itself rather than leaving it to this report.

## 6. Cost, in components

Reported apart, never as one total, because a total cannot say which half moved (§6.3):

| component | measured |
|---|---|
| phase 1 retraining | **419.8 s** (7.00 min) |
| the whole `run.py` call, retraining included | 786.2 s |
| 3,200 true rollouts, six workers | **3,107.5 s** wall (0.863 h) |
| 100 control rollouts, six workers | **97.3 s** wall |
| the whole measurement | 4,007.6 s (1.113 h wall) |

**§6.3 said the retraining is the larger share. On this machine it is not: the rollouts are 7.40× the
retraining** (3,107.5 s against 419.8 s), and 7.63× with the control's 97.3 s added. §6.3's "roughly 25 minutes" was for three seeds, so about 8 minutes a seed, and the
measured 7.00 minutes agrees with it closely; what moved is the other half, and it moved down.

### 6.1 My own 9.2-second figure was high, in the direction D-93 warns about

Instruction 108 §4.4 asks me to record "the 9.2 s per true rollout and the 24.5 core-hours" in
`docs/BUDGET.md`. **This run supersedes both, and the correction goes in instead of the figure.**

| | per rollout | 9,600 rollouts |
|---|---|---|
| my estimate, from the committed LUMI records | 9.2 s | 24.5 core-h |
| measured here | **5.8265 core-s** | **15.54 core-h** |

High by **1.579×** per rollout — an eighth of D-93's 12.3× and in the same direction, which is the
direction that discourages work. The error has the same shape as D-93's too: the 9.2 s was
`eval_seconds / n_episodes` from the committed LF-Shoot records, which prices **an episode's whole
evaluation** — its rollout plus planning plus metrics — **on LUMI's MI250X nodes**, and it was then
quoted as the price of **one rollout on this Mac**. Two qualifiers dropped at once, the level the
value was read at and the machine (PROTOCOL item 27).

Quoted with its own qualifiers so the next reader does not repeat the trick: **5.8265 core-seconds a
rollout** is six `spawn` workers on this machine's six performance cores, GRN-500 at
`micro_steps` 1000 and `n_cells` 32, horizon 5, measured over 3,200 rollouts; the control's 100
rollouts independently give **5.8353**, which is the same number and is what gives it a second
decimal place worth printing. The wall figure, **0.9711 s a rollout**, is that divided by six and is
not a cost — it is this machine's throughput at this worker count.

## 7. The instrument, and the three seams

The measurement is a standalone script, `scripts/i107_rank_fidelity.py`, and not a `run.py` flag,
because **instruction 058 §3 says do not add a field, a flag or an arm** and instruction 105
restated it. It wraps three seams that call straight through and consume no randomness:

| seam | what is taken | why it is safe |
|---|---|---|
| `ShootingPlanner.plan` | the `candidates` and `scores` it already builds | they are returned and then discarded by `shoot_plan_fn`; nothing is recomputed |
| `run_mod.shoot_plan_fn` | the episode index, and the **first** call per index only | the timing harness re-plans episode 0 a thousand times afterwards, and a later call would overwrite the stash with a repeat |
| `run_mod.evaluate_grn` | the episodes, graph, target, `micro_steps`, `n_cells` | read, never modified; the run's own evaluation is untouched |

**Nothing in the file aggregates on its own.** The trimmed mean and every interval come from
`latentflow.stats.aggregate` (`stratified_bootstrap_ci`, `ratio_ci`, `paired_difference_ci`) and the
ceiling arithmetic and the three readings from `latentflow.eval.rank_ceiling`. Rule 3 forbids a
second implementation of the statistics and none is written here — including for the control, where
the ratio of means needed an interval and `ratio_ci` already resamples episodes and recomputes the
ratio.

**Why the rollouts are pooled.** Each rollout's generator is derived from `(eval_seed, label,
episode_index, execution_index)` alone, so which worker runs it, and in what order, cannot move a
number. The control's execution index sits at `n_candidates` rather than 0, so it draws a stream no
candidate used while staying under the same two labels; candidates already draw independent
execution noise from one another, so there is no common-random-number pairing to preserve and
reusing candidate 0's stream would only have made a collision possible.

**The alignment check is the instrument's own guard.** The highest-scoring candidate must be the
plan the run executed, at every episode, or the capture is off by an episode and every correlation
below would be between one episode's scores and another's outcomes — a fault that produces a
plausible number rather than an error. The run stops rather than reports if it fails.

## 8. Tests, and the five sabotages

Sixteen tests in `tests/test_i107_rank_fidelity.py`, all passing. The five added for instruction
108's control were **each sabotaged once**, one at a time, and each reds only its own test. The
failures, pasted rather than described:

**the control plan is drawn from a label of its own**

```
E   assert False
     +  where False = <function array_equal at 0x10b68e530>(array([[302],\n       [295],\n       [264],\n       [ 88],\n       [272]]), array([[303],\n       [208],\n       [ 55],\n       [467],\n       [328]]))
     +    where <function array_equal at 0x10b68e530> = np.array_equal
FAILED tests/test_i107_rank_fidelity.py::test_the_control_plan_is_drawn_from_run_pys_own_stream_and_not_a_new_one
1 failed, 11 passed in 8.29s
```

**the worker ignores the execution offset**

```
E   IndexError: index -32 is out of bounds for axis 0 with size 1
FAILED tests/test_i107_rank_fidelity.py::test_the_control_execution_stream_is_one_no_candidate_used
1 failed, 12 passed in 8.16s
```

**the paired difference is taken the other way round**

```
E   assert 0.30000000000000004 < 0
FAILED tests/test_i107_rank_fidelity.py::test_a_planner_that_ends_closer_than_the_uniform_plan_reads_negative_and_counts_zero
1 failed, 13 passed in 8.51s
```

**the median of ratios is secretly the ratio of means**

```
E   assert 1.4 != 1.4000000000000001 ± 1.0e-06
     +  where 1.4000000000000001 ± 1.0e-06 = <function approx at 0x109fb3f60>(1.4000000000000001, abs=1e-06)
     +    where <function approx at 0x109fb3f60> = pytest.approx
FAILED tests/test_i107_rank_fidelity.py::test_the_live_controls_two_statistics_are_different_numbers_and_both_are_named
1 failed, 14 passed in 8.69s
```

**the record claims the published control confirms it**

```
E   assert True is False
FAILED tests/test_i107_rank_fidelity.py::test_the_live_control_refuses_to_be_read_as_confirming_the_published_one
1 failed, 15 passed in 9.38s
```

**A sixth run, because the second sabotage reds its test the wrong way.** Removing the offset from
the generator alone leaves `d[j - j0]` writing at index −32, so that test fails with an `IndexError`
and its own assertion never runs — which proves the file is inconsistent, not that the stream is
checked. Removing it from **both** the generator and the indexing is the silent version: no crash,
every array the right shape, and the control quietly rolled out on candidate 0's noise. That is the
one the test exists for, and it is the generator-state assertion that catches it:

```
      Differing items:
      {'state': {'state': 170301861222443706463316329705895630793, 'inc': 240640856848777643537361137923407477713}} != {'state': {'state': 182731283384119097009517537601079246374, 'inc': 38322676854597433640069802221288051925}}
tests/test_i107_rank_fidelity.py:242: AssertionError: assert {'bit_generat...'uinteger': 0} == {'bit_generat...'uinteger': 0}
FAILED tests/test_i107_rank_fidelity.py::test_the_control_execution_stream_is_one_no_candidate_used
1 failed, 15 passed in 9.63s
```

The script was restored from a pre-sabotage copy after each run and `diff` against it is empty.


## 9. Registers, flagged not written

* **ESC-023 is ruled but has no row.** Instruction 108 and D-93 both rule it and name BUILD as having
  raised it, and `ESCALATIONS.md` carries no ESC-023 entry. BUILD raises escalations and does not
  write their answers or set their state, so the row is flagged here rather than written: the register
  that records the question is missing the question while the register that records the decision has
  the decision. Both halves are ORCHESTRATOR's.
* **`docs/BUDGET.md`** gains the row §4.4 asks for, with §6.1's correction rather than the superseded
  figure. It still has no row for instruction 105's or 106's runs — flagged in reports 094 and 095
  and still true.
* **`docs/PAPER_TODO.md` row 89** and instruction 107's register rows are ORCHESTRATOR's, per §5.
* **`docs/DATA.md`'s 547 CPU-h** now carries D-93's pointer. Nothing further is owed there, and §6.1
  above is the same family one level down: a figure measured at one level and quoted at another.

## 10. What is not done

* **Three model seeds.** §2 explains why one is what the repository can express. §3's transfer is the
  route to replication and needs the Roihu archive and the requester's hands.
* **Seeds 0–2.** §3 runs them on either the middle or the near-ceiling reading, stopping only on
  near-zero. **The reading is the middle one, so by §3's own rule the transfer is on**, and this
  report is the trigger for it rather than the end of the question.
* **No figure or table cell is written from this.** §4's last bullet: no claim about the method
  follows under any outcome, and nothing enters a results table until it has been reviewed.
* **The 32-candidate set is the method's own**, not a parameter of this measurement; a wider set
  would change both the ceiling and the fraction beaten, and it is not in scope.
* **The smoke run** at `results/_smoke/i108_smoke/` validated the instrument end to end before the
  real one, and is excluded from aggregation by its path whatever produced it (D-88).
