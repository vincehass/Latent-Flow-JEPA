---
role: BUILD
report: 090
date: 2026-12-28
item: "instruction 089 items 2 and 3 — PLDM and SIGReg-WM on PushT-2"
status: blocked
branch: build/089-pusht2-baselines
pr: ""
commit: f31c501
instruction: reports/orchestrator/2026-12-28_089_instruction.md
tests: "2405 passed, 6 skipped, 4 deselected"
fir_job_ids: []
gpu_hours_requested: 11
gpu_hours_used: 4.014
budget_item: "PushT-2 baseline comparison (instruction 089)"
results_written: [results/main3_tune/PushT-2/world_model/, results/main3_tune/PushT-2/pldm/, results/main3_tune/PushT-2/sigreg_wm/, results/main3_tune/PushT-2/world_model/selected.json]
deviations: []
decisions_used: [D-21, D-29, D-37, D-43, D-44, D-45, D-53(b), D-55, D-56, D-67, D-72, DEV-008, DEV-025, DEV-029, ESC-008, ESC-013]
escalate: true
blockers: [ESC-021]
corrected_by: reports/build/2026-12-28_091_papers-and-pusht2-steps.md  # 3's inference withdrawn 2026-12-29
---

# BUILD report 090 — instruction 089 items 2 and 3: two baselines tuned, and the selection that cannot be made

Both tuning sweeps ran in full. Neither can be selected, and the ten-seed finals — the expensive
half of instruction 089 — are **not runnable**, because there is no configuration to run them with.
The blocker is **ESC-021**, raised on this branch, and it is neither tau nor anything about
baselines: it is that PushT-2's success rate is identically 0.0 at every configuration while D-43's
tie-break is a quantity the task does not record. The same obstruction will block our own five LF
methods' PushT-2 sweep whenever that is scheduled.

What follows is in the order it was found, because the order is the finding: a prerequisite nobody
had run, two sweeps that came out clean, and a selection that refused for a reason the refusal
itself named wrongly.

## 1. The prerequisite: PushT-2's world model had never been selected

Instruction 089 §2 limb 2 anticipates a world-model cache miss and rules it correct. That is not
what the first dry run hit:

    FileNotFoundError: a planner sweep needs the world model the --phase1-only sweep selected, and
    results/main3_tune/PushT-2/world_model/selected.json does not exist.

This is a real prerequisite and not the D-45 misreading limb 2 warns against. A baseline does train
its own phase 1 (D-67) and keeps its own cache seed —
`if args.method not in BASELINES: wm_spec_seed = wm_selection.for_spec` — but it *also* inherits a
scoped subset of keys from the phase-1 selection under ESC-013 option (c). The dry run says which:

    [run] pldm inherits ['decoder_weight_eta']; withheld ['world_model.ema=0.999',
          'world_model.info_lambda=0.001', 'world_model.info_sigma=0.01',
          'world_model.vc_gamma=1.0'] (ESC-013 option (c))

One key inherited, four withheld. So `selected.json` gates every PushT-2 planner run, and **PushT-2's
world-model sweep had never been run** — there was no `main3` or `main3_tune` directory anywhere in
`results/`, and the only `selected.json` files in the repository were `main1_tune/GRN-500/lf_shoot`
and one smoke harness.

It was run here: 20 configurations, seed 100+j, `--phase1-only`, half budget.

| | |
|---|---|
| records | 20 of 20, exit 0 |
| `git_sha` | `4bdc7f4` in 20/20 — one commit |
| `git_dirty` | `false` in 20/20 |
| `budget_fraction` | 0.5 in 20/20 (D-21: 10,000 of 20,000 steps) |
| corpus | `data/pusht2` in 20/20; **`pusht2_k192` zero times** |
| wall | 4761.4 s = **1.323 h**, median 237.9 s (235.9–239.8) |

### 1.1 PushT-2 clears D-53(b), and that makes ESC-016 GRN-500-specific

**Four of twenty configurations are eligible.** The winner carries effective rank **21.291**, EMA
target rank **18.185**, decoder R² **0.9785** — against a floor of 12.8 at d = 128.

This is the first phase-1 sweep in the project that does not refuse. GRN-500's has never had an
eligible configuration: 0 of 12 on the four-point probe grid, 0 of 3 at gamma = 0, 0 of 7 across
report 084's session. `scripts/select_config.py:183` applies the floor to **any** phase-1 selection
on `WORLD_MODEL_SELECTION_METRIC`, PushT-2 included, so the two tasks were screened by the identical
rule and came out opposite. **ESC-016's refusal is therefore a fact about GRN-500 and not about the
floor.** Instruction 089 §1 item 3 said SIGReg-WM exists to answer the generalisation question; this
answers half of it before any baseline ran. ~~and §3 below answers the other half~~ — **§3's half is
withdrawn, see the note there: the baseline's penalty was measurably inert at every configuration
the sweep could reach, so it answers nothing** (report 091 §4).

Two details that matter more than the headline:

**The floor inverts the ranking.** The selected configuration is **10th of 20** on the metric
(`val_end_point_relative` 0.3184). The best scorer, config 19 at 0.1847, is rejected — rank 11.2,
just under 12.8. The floor is not a tie-break here; it overturns the ranking wholesale, which is
what it is for.

**Only the rank limb binds.** All 16 rejections fail on *both* rank limbs, z_T and the EMA target.
**None fails on R²**, which runs 0.879–0.985 across the whole sweep. So on PushT-2 D-53(b)'s decoder
half is inert and the rank half decides everything — the reverse of what a reader of GRN-500's
refusals would expect.

## 2. PLDM: 20 configurations, clean, and a planner-cost figure that was missing

Twenty tuning runs, exit 0 each, `data/pusht2` in 20/20 and `pusht2_k192` in none. Wall 5489.8 s =
**1.525 h**. `grid_size` 2304, drawing 20 (DEV-029's figure for `pldm`, which ORCHESTRATOR records
and this report does not restate).

`phase2_steps` is **0.0 in 20/20**, and that is correct rather than a dead planner — checked in the
code before reporting it. `scripts/run.py:511-518`: "The external baselines have no phase 2: each
paper's planner reads the frozen world model directly, so there is no amortised policy to train."
PLDM's MPPI runs at plan time. For contrast, E9's `lf_gfn` records carry `phase2_steps` 2000.0 at
~129 s.

### 2.1 `plan_seconds_median`, which §3 asked for and no PushT-2 run had produced

| planner | task | `plan_seconds_median` | vs LF-GFN |
|---|---|---|---|
| LF-GFN | PushT-2 (E9, 10 records) | 0.010445 | 1.00× |
| LF-CEM | PushT-2 (E9, 60 records) | 0.024796 | 2.37× |
| **PLDM** | **PushT-2 (20 configs)** | **0.033563** (0.033238–0.033999) | **3.21×** |
| **SIGReg-WM** | **PushT-2 (8 configs)** | **0.188046** | **18.00×** |

This is the first same-task, same-corpus planner-cost comparison in the repository. Instruction 089
§1 item 4's corrected pair — `plan_seconds_median` 0.2508 against 0.0027, 93× — is a different
measurement and worth one flag: **both values come from `results/_smoke/wm-share/GRN-60/`**, a smoke
directory on a 60-gene toy graph, and PROTOCOL rule 7 says smoke runs are never aggregated. The
instruction says that figure "goes into the paper". Nothing turns on it now that HWM is cancelled,
and the ordering it supports is not in doubt, but a paper figure sourced from `_smoke` on a
different task is not the same object as a figure from a run.

## 3. SIGReg-WM collapses — and its penalty turns out to have been inert

*The inference this
section first drew is withdrawn; the measurements stand. See the note at the end of the section.*

Eight configurations — the grid, not a cut: `sigreg_weight` 4 × `n_projections` 2 = 8, and
`sample_configs` returns `min(20, |grid|)` drawing without replacement. Per the amendment this is
recorded in DEV-029 by ORCHESTRATOR and **no deviation entry is written here**. Exit 0 each,
`data/pusht2` in 8/8, wall 4200.4 s = **1.167 h**.

Instruction 089 §1 item 3: *"the one baseline that can falsify our story… if it fails on the same
task the finding generalises, and if it succeeds the problem is ours specifically."*

| | effective rank of z_T | `val_decoder_r2` | `success_rate` |
|---|---|---|---|
| LF, selected config 7 | **21.291** | 0.9785 | — |
| SIGReg-WM, all 8 | **1.3702 – 1.4691** | **−0.0007 – −0.0006** | 0.0 |

**It fails, and not narrowly.** Effective rank 1.4 against our 21.3 — a latent on roughly one
dimension of 128 — and a decoder R² that is *negative*, meaning the linear decoder predicts gene
space worse than the validation mean does. All eight would fail D-53(b) by an order of magnitude on
rank and by three orders on R². The validity floor is not applied to a planner sweep
(`select_config.py` gates it on `rule.metric == WORLD_MODEL_SELECTION_METRIC`, and a planner sweep
shares one frozen world model), so these configurations were never screened by it; the diagnostics
are recorded regardless and they are unambiguous.

It is reported here as measured and **nothing was re-tuned or re-run on the strength of it**
(PROTOCOL §5.6).

> **WITHDRAWN 2026-12-29, by BUILD, in report 091 §4.** This section originally continued: *"So the
> finding generalises to the method carrying an explicit anti-collapse penalty. That is the answer
> §1 item 3 asked for, in the direction that does not let the problem be ours alone."* **That
> inference does not follow and is withdrawn.** The measurements above are unaffected.
>
> Instruction 098 §1b sent me to the paper and the authors' code, and the answer bears directly on
> this cell. `configs/methods/sigreg_wm.yaml`'s `search_space` sweeps `baseline.sigreg_weight` and
> `baseline.n_projections` — 4 × 2 = 8, exactly the eight configurations above — and
> **`baseline.bandwidth` is not in it.** So all eight ran at `bandwidth = 0.1`, where 96.1 % of the
> quadrature weight sits on the first node. Measured at the latent scale these very runs reached
> (`val_per_dim_std_median` median 1.217e-4) and at the baseline's real N = 512: the statistic reads
> 5.03994e-06, which is its closed-form plateau for a point mass and is flat across four orders of
> magnitude of collapse, and the gradient norm is **2.177e-11** against **1.537e-07** on a healthy
> latent — about **7,000× weaker exactly where it is needed**.
>
> So SIGReg-WM did not fail to prevent collapse: at the only bandwidth this sweep could reach, it
> exerted no force against collapse at all. Reading a null result off an inert treatment is the
> `below_bound` shape from #86. **Instruction 089 §1 item 3's question is open again** and waits on
> ESC-022.
>
> What this section still supports: SIGReg-WM *as currently implemented* collapses on PushT-2 at all
> eight swept configurations, and its `plan_seconds_median` of 0.188 is a real measurement.

## 4. The selection cannot be made — ESC-021

### 4.1 What the selector said first, and why that message was wrong

    these records are a planner sweep, so the protocol selects them on 'val_episode_success_rate'
    (ESC-008, instruction 014) -- and that metric is absent, because `success_rate` needs tau and
    tau needs D-29's greedy oracle calibrated on 200 validation episodes per seed, which has not
    been run (ESC-003 is closed on the method, not on the number).

Every clause of that is true of GRN-500 and the second half is false of PushT-2. **PushT-2 never
needed tau**: it succeeds on a geometric `success_radius`, and its `success_rate` is present in all
20 PLDM records and all 8 SIGReg-WM records. `val_episode_success_rate` was absent for an unrelated
reason wearing tau's explanation.

### 4.2 The unrelated reason: four of five save paths never wrote the selection keys

`scripts/run.py` wrote records from five places — the `--phase1-only` writer, two `pusht_pixel`
branches, `pusht2`, and the GRN-500 fall-through — and **only the fall-through wrote D-43's
selection keys.** The other task branches wrote `extra["tune"] = tune_record` and stopped.

The PushT-2 records prove the measurement was right all along and only the naming was missing:
`"episodes": {"seed": 54321, "n": 50, "set": "validation"}` in 20 of 20, which is
`protocol.validation_seed` exactly as D-43 requires. The numbers were correct, on the correct
episodes, under a name the selector cannot read.

Consequence, stated plainly: **no planner sweep has ever been selectable on PushT-2, Maze2D or pixel
Push-T**, and every refusal on those tasks was attributed to tau. One blocker hid behind another.

The guard that should have caught it exists and has never been given a task that can fail it.
`tests/test_run_end_to_end.py:293` asserts
`("val_episode_success_rate" in m) == ("success_rate" in m)` — exactly the right property. It passes
on GRN-500 because both sides are false while tau is absent. On PushT-2 the left is false and the
right is true, so it would fail. **Every `run.py` invocation in that entire file is `--task
grn500`**, all 14 of them. PROTOCOL item 16: a guard is not known to cover a key it has
never been given.

### 4.3 Fixing it does not unblock the selection

Proved before the fix was written, by applying the rename to copies of the 20 records in a scratch
root and running the real selector against them:

    all 20 configurations have the identical val_episode_success_rate (0.0), so this sweep
    distinguishes none of them and selecting would return whichever sorts first. The search space
    varies keys the metric cannot see: a planner block selected on a phase-1 metric. See ESC-008;
    fix the metric or the search space, do not select.

So the existing degeneracy guard catches the tie and refuses rather than handing back configuration
0. The fix makes the refusal name the real limb; it does not remove it.

One flaw in that message, recorded rather than fixed: it diagnoses the cause as *"a planner block
selected on a phase-1 metric"*, which is ESC-008's situation and not this one. Here the metric **is**
the planner's own, and it reads 0.0 because neither baseline solves a single episode at any
configuration. The guard fires rightly and explains wrongly. Not changed on this branch — the
message is load-bearing for ESC-008 and rewording it is not this item's scope.

### 4.4 Why this is E-5 and not a bug BUILD can fix

Two independent limbs, either sufficient:

1. **A 20-way and an 8-way tie at SR 0.0.** The tie-break therefore decides the entire selection,
   not an edge case.
2. **D-43's tie-break cannot be written for this task.** It is `val_episode_distance_mean`, and
   PushT-2 records no distance to goal — no `distance_mean`, and no `extra.per_episode` block at
   all. This retires D-44's safety net, *"every tuning record already stores the per-episode
   validation distances, so selection on SR can be recomputed for any tau after the fact"*: true of
   GRN-500, false here.

Naming a tie-break for PushT-2, or changing its primary metric, changes a pre-registered decision
rule. **BUILD has selected nothing and proposed nothing.**

And the substitution that suggests itself must not be made. `median_block_displacement` would crown
**config 14 at exactly 0.000000**, whose `fraction_block_moved` is the **lowest of the twenty, 0.46**.
On a task whose goal is pushing a block to a target, least displacement rewards the planner that
leaves the block alone. That is the fault instruction 089's own `mean` withdrawal exists to correct —
*"one quantity substituted for a missing one is the fault this withdrawal exists to correct, and I
committed it inside the correction"* — and committing it inside the work that withdrawal authorised
would repeat it one level down.

## 5. The recording fix, and the test that holds it

One writer. `scripts/run.py` now reaches `save_result` through `_write_record` and nowhere else;
`latentflow/utils/tuning.py::record_selection_keys` applies the keys, guarding each independently so
the two absences stay legible — GRN-500 without tau has the tie-break and not the primary key,
PushT-2 has the primary key and not the tie-break. The 12-line inline block in the GRN-500 branch is
gone, superseded.

`episode_seed=None` marks the one caller with no episode set at all — the `--phase1-only` sweep,
selected on `val_end_point_relative`, which is already in `metrics`. It says so by passing None
rather than by being a branch that forgot.

Verified end-to-end on a real record, not only in unit tests — a `--smoke` run, which rule 7 permits
from a dirty tree and keeps out of the corpus (`results/_smoke/selkeys-smoke/PushT-2/pldm/seed_100.json`):

| field | value |
|---|---|
| `val_episode_success_rate` | **0.0, present** |
| `val_episode_distance_mean` | **absent** — PushT-2 records no `distance_mean` |
| `median_block_displacement` | 0.0008744 — untouched, not renamed into the tie-break |
| `tune.episode_set` / `episode_seed` / `n_episodes` | `validation` / 54321 / 4 |

### 5.1 The sabotages

`tests/test_selection_keys_every_task.py`, 8 cases. Sabotaged four ways, once each, every one caught
by the test that claims the property:

**1 — write the tie-break from `median_block_displacement`:**

    >       assert PLANNER_SELECTION_TIEBREAK not in metrics
    E       AssertionError: assert 'val_episode_distance_mean' not in {'success_rate': 0.0,
            'median_block_displacement': 0.002075, 'val_episode_success_rate': 0.0,
            'val_episode_distance_mean': 0.002075}
    FAILED test_pusht2_gets_the_primary_key_and_no_tiebreak_because_it_records_no_distance
    1 failed, 7 passed

**2 — write the primary key even when no success rate was measured:** `2 failed, 6 passed`, the
GRN-500-without-tau case and the PushT-2 case.

**3 — drop the final-run guard, so a test-set record gets a validation key:** `1 failed, 7 passed`,
`test_a_final_run_gets_no_validation_key_at_all`.

**4 — restore one direct `save_result` call in a task branch:**

    E       AssertionError: main() calls save_result directly at line(s) [1571]; every record must
            go through the one writer that applies D-43's selection keys, or a task branch can omit
            them and its tuning sweep becomes unselectable without anything failing
    FAILED test_main_reaches_save_result_through_no_direct_call
    1 failed, 7 passed

The structural half is parsed off the syntax tree rather than grepped, for the reason
`tests/test_run_cell_axes.py` gives at length: the first version of that guard passed on a comment
carrying the branch's text.

> **A fifth sabotage, which these four missed. Added 2026-12-29 after VERIFY report 127 §3.**
> VERIFY emptied `_write_record`'s body of its `record_selection_keys` call — the fix itself — and
> got **30 passed**. The four sabotages above test the helper in isolation and test that nothing
> bypasses the writer; neither observes the writer *using* the helper, so the one line this pull
> request exists to add was the one line no test covered. Reproduced here before fixing: 30 passed.
>
> Closed on this branch by two cases that call `_write_record` and read the record back off disk —
> the only form of the claim whose removal can fail. VERIFY's exact sabotage now gives
> **1 failed, 31 passed**:
>
>     E       KeyError: 'val_episode_success_rate'
>     FAILED test_the_writer_puts_the_selection_keys_in_the_file_it_writes
>
> The lesson is the file's own docstring one level up: a test of the parts and a test of the
> boundary do not add up to a test of the join.

## 6. What instruction 089 §3 asked to record

| asked | delivered |
|---|---|
| each baseline's `selected.json` overrides | **cannot** — no selection exists (ESC-021). The *world model's* overrides are recorded: `decoder_weight_eta=1.0 ema=0.999 info_lambda=0.001 info_sigma=0.01 vc_gamma=1.0`, winner hash `130eaf7b49e3` |
| the config hash shared by the ten seeds | **cannot** — the ten-seed finals are not runnable |
| `plan_seconds_median` | **delivered**, §2.1, on PushT-2 rather than on smoke |

## 7. The 28 records predate the fix, and re-running them would change no number

The 20 PLDM and 8 SIGReg-WM records were written at `4bdc7f4` by committed code and therefore lack
`val_episode_success_rate`. Re-running them under the fix would add a renamed copy of
`success_rate` and change **no measured quantity** — and the selection would still refuse, on limb 1.
So they were not re-run: 2.7 h of compute for a renamed field and an unchanged conclusion. Every
number in this report comes from those records as written.

## 8. Carried forward for ORCHESTRATOR

- **`tab:twoagent` has no rows at all.** Its 70 existing PushT-2 records are E9's, under E9's own
  mirror-symmetry protocol, and every one is untuned. There are no tuned PushT-2 rows for any method.
  So the equal-treatment question is not "tuned baselines against untuned LF rows" — it is that the
  table is empty and whatever fills it must be tuned from one selection. **Our five LF methods'
  PushT-2 planner sweep is not scheduled anywhere**, and it will hit ESC-021 identically.
- **No PushT-2 record names its corpus.** `config.data` is `null` in 20/20 of the new world-model
  records, as it was in E9's 70 (report 085 §4.2). With two PushT-2 corpora now on disk and the
  amendment turning on which is used, this is the provenance hole most worth closing; it is a change
  to what `save_result` writes and so is not BUILD's to slip in mid-campaign.
- **PushT-2's success rate is 0.0 everywhere measured so far**: 70 E9 records, 20 PLDM
  configurations, 8 SIGReg-WM configurations, across both corpora. Report 085 established that a
  calibrating corpus does not move it. `tab:twoagent`'s SR column is zeros regardless of tuning, and
  that is a result about the task, not a gap to be filled.
- The degeneracy guard's message misattributes its own cause on this task (§4.3).
- Still open from reports 084 and 085: none of `tab:ablation`'s eight `abl_*` arms has a method
  config; the nine December probe records are not a usable baseline for anything measured today; a
  single run cannot resolve D-53(b)'s rank floor.

## 9. Checks

| check | result |
|---|---|
| all three sweeps exit 0 | 20/20, 20/20, 8/8 |
| one commit across all 48 records | `4bdc7f4` |
| `git_dirty` | `false` in 48/48 |
| corpus | `data/pusht2` in 48/48; `pusht2_k192` **0 times** |
| episode set | `validation_seed` 54321, 50 episodes, 28/28 planner records |
| `budget_fraction` | 0.5 in 48/48 |
| measured cost against §1's ~11 Mac-hours | **4.014 h, 36.5 %** — not E-4 |
| new test | 8 cases, 4 sabotages, all caught |
| ruff | 1 error in `scripts/run.py:1419`, **pre-existing** — same block at `:1394` before this branch, confirmed by stashing |
| full suite | **2405 passed, 6 skipped, 4 deselected in 759.66 s**, pytest exit 0, read from the file and not through a pipe |
| full suite after VERIFY 127's fix and §5.1's fifth sabotage | **2412 passed, 6 skipped, 4 deselected in 809.02 s**, exit 0 (2405 at the reviewed head `874fb25`, plus VERIFY's five cases and this branch's two) |
| VERIFY 127's required fix | applied on this branch at `25c057c`, `data_identity` a **required** keyword on `_write_record` |
| VERIFY 127 §3's sabotage | was **30 passed**; now **1 failed, 31 passed** |
| the count against report 084's 2406 | 2406 includes the 9 cases of `test_probe_override_gamma_zero.py`, which lives on the unmerged `build/090-1-gamma0-probe`; 2406 − 9 + this branch's 8 = **2405**, so no test was lost |
