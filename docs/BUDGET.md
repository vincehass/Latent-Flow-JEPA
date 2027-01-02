# Compute budget (maintained by BUILD, checked by ORCHESTRATOR)

**Allocation on Fir:** default allocation on the group's `_gpu` and `_cpu` accounts (account name is in git-ignored `slurm/fir.env.local`, not here: public repo). GPUs are H100 80GB (D-1). · **Total plan cap:** `<FILL after pilot M1.5>` GPU-h

The appendix figures are *upper bounds* from the preliminary per-run budgets (5 h GRN-500, 1–2 h single-agent robotics, 3 h two-agent; V100), assuming no sharing of trained world models. The pilot (item M1.5) measures the real per-run cost on Fir and this table is then re-planned. Sharing one LF world model across LF-GFN / LF-GFN-⊗ / LF-Joint / LF-CEM / LF-Shoot per seed (as Main-1 specifies) is the main saving.

**Implemented and counted, 2026-12-13** (`latentflow/utils/wm_cache.py`, `scripts/wm_cache_plan.py`). Phase 1 is 20,000 steps against phase 2's 2,000, so a world model is about nine tenths of a run, and the cache key covers everything phase 1 reads and nothing the planner touches. Counted on the real configs:

| sweep | runs | distinct world models | phase-1 trainings saved |
|---|---|---|---|
| the ten-seed **final** runs, five LF methods | 50 | **10** | **40** |
| the **tuning** sweep, five LF methods | **17** | **4** | **13** |

**The LF tuning row read 65 runs until 2026-12-28 and the figure was never produced by the script.**
`app:common` asks for 20 configurations per (method, task) and the row multiplied that out; but
`sample_configs` draws **without replacement from the product grid**, so `budget_plan.py`'s own
`n_configs` returns `min(20, |grid|)` -- and on GRN-500 the five LF methods draw **4, 4, 4, 4 and 1**
(`lf_shoot` has no `search_space`, and the sampler returns the empty configuration), which is
**17 runs**. The script has always been right and its docstring has always said so; the table was
the stale copy, which is the usual direction. Reproduce with
`python scripts/wm_cache_plan.py --task grn500`, which prints the runs, the distinct keys and the
saving; or, for the configuration counts alone, `n_configs(task, method)` over `LF_METHODS`.
DEV-029 holds the per-method grid sizes for all thirteen methods and the sentence `app:common` now
owes.

**And correcting the count refuted the prose beside it, which is the half that matters here.** The
row's third and fourth columns read 63 distinct of 65 and 2 saved, under the stated reason that *a
tuning sweep shares essentially nothing, by construction* -- each method drawing its own
configurations at its own seed. Recomputed: **17 runs need 4 distinct world models and save 13
phase-1 trainings**, a sharing rate of better than four to one, and `wm_cache_plan.py`'s own output
shows why -- all five methods land on tuning seeds 100 to 103 with **identical** `world_model`
blocks, because DEV-008 makes each LF grid planner-only. The sweep shares almost everything. The
"shares essentially nothing" sentence was true of a sweep in which each method draws twenty
configurations of its own, which is the sweep the 65 described and not the sweep the code runs:
**the wrong count and the wrong reason were one mistake, and fixing the number alone would have left
the explanation standing.** `scripts/wm_cache_plan.py`'s closing NOTE says the same thing and is
wrong for the same reason; it is corrected there too.

Two things follow, and the second is a correction to the sentence above. (a) In the final runs the saving is the 80 % the plan assumes — one world model per seed, five methods reading it. (b) **The tuning sweep's saving is real but is not the final runs' saving**: the four distinct keys are the four tuning seeds, so phase 1 is trained once per seed and read by five planners, while the final-run figure assumes the five methods end up tuned to the **same** `world_model` block — which the protocol does not guarantee, since each tunes its own. `scripts/wm_cache_plan.py --final --selected-root …` recomputes it from the real `selected.json` files once the tuning cells finish, and that is the number to re-plan against. Whether the five LF methods should share **one** tuned world model (LF's selection, as BUILD report 017 §6 item 2 raises for LF-Shoot) is a protocol question for ORCHESTRATOR: if they do, the 40 stands; if they do not, it falls towards 0 and the GRN-500 main-run budget rises by up to 4× the phase-1 cost per seed.

## The GRN-500 GPU rate, projected from a 60-step probe (instruction 015 §3)

**Job 10489063, 2026-12-14, H100 80GB, record `results/_smoke/g1-gpu-cost-probe/grn500/lf_gfn/seed_0.json`, `git_dirty: false` at `3b07e5e`.** The first GPU job of this project to run since 2026-12-11 (ESC-011), and the first phase-1 training ever timed on Fir.

| what | per-step cost, **projected** from 60 phase-1 / 20 phase-2 steps | × the pre-registered budget | projected |
|---|---|---|---|
| phase-1 (world-model) step | **0.2044 s** (projected; superseded -- the measured MI250X rate is **0.01335 s**, see below) | 20,000 steps | **4,088 s = 1.136 GPU-h** (measured: **267 s = 0.0741 GPU-h**) |
| phase-2 (planner) step | 0.1519 s | 2,000 steps | 304 s = 0.084 GPU-h |
| evaluation episode | 4.770 s | 100 episodes | 477 s = 0.133 GPU-h |
| fixed overhead (data load, graph, start pool) | 75.0 s | once per run | 0.021 GPU-h |
| **one seed, world model trained** | | | **1.373 GPU-h** |
| **one seed, world model from the cache** | | | **0.238 GPU-h** |
| **ten seeds of one method, sharing a world model** | | | **13.73 GPU-h** |

Against the appendix's 5 h per GRN-500 run on a V100, an H100 run that trains its own world model is **1.37 h** — 3.6× under the bound, which is the direction D-1 expected from the GPU change. Two caveats the number carries and the record states: the per-step cost is measured over **60** phase-1 and **20** phase-2 steps, so warm-up is amortised over few steps and the rate is biased **high** -- by far more than "amortised over few steps" suggests, see the note below; and `phase2_scales_with_the_budget: true` means the planner cost was confirmed proportional to its step count rather than assumed.

The 75 s of fixed overhead is CPU work — loading plans, building the SERGIO graph, integrating the start pool — done while holding an H100 idle. At 1.37 GPU-h a run it is 1.5 %, but on a cache hit it is 9 % of the run, and for the planner sweeps it is the one piece of a run that could be moved off the GPU.

### What the chain costs on top (instruction 016 §3)

A run is now spread over short jobs, because short jobs are the only ones the queue starts (`slurm/README.md` has the measured waits). Three lines of cost, all small, all deliberate:

* **The graph and the start pool move to a CPU job** (`scripts/prepare_graph.py`, `latentflow/envs/grn_cache.py`): most of the 75 s above leaves the GPU and is paid once per seed on a queue that starts in minutes. It is per *seed*, not per link, so a nine-link chain that used to pay it nine times now pays it zero times on the GPU.
* **Every link re-imports torch and re-loads the plans.** That is the part of the 75 s not yet moved: it is not a function of the seed alone and is not cached. Its size is not separately measured — the probe reports the 75 s as one number — so the chain's real per-link overhead is the honest open figure here, to be read off the first chained run's logs rather than guessed.
* **Checkpoint writes.** One `training_state.pt` every 200 steps: the world model, the optimiser state and the RNG states, written to scratch and renamed over the previous one. At the projected 0.2044 s a step that is one write per ~41 s of training; at the **measured** MI250X rate (0.013346 s a step, jobs 24566384/85/86) the same 200 steps are **~2.7 s**, and on the M1 (0.02493 s, report 068) ~5 s.

None of this changes a projection in the table above: 1.373 GPU-h a seed is the work, and the chain is how the work is bought.


### This table's phase-1 rate is superseded by a full-budget measurement in this same file

**The replacement exists and is four sections below** (*The full-budget probe that answered it*,
instruction 021 §1, report 035). Three configurations at the full 20,000 steps on LUMI, jobs
**24566384 / 24566385 / 24566386**, records
`results/_smoke/main1_tune/GRN-500/world_model/seed_1{07,16,19}.json`, each carrying
`extra.phase1_only: true`, `extra.tune.wm_steps: 20000` and `device: cuda:AMD Instinct MI250X`:

| | wall | per step |
|---|---|---|
| job 24566384 (configuration 7) | 264.09 s | |
| job 24566385 (configuration 16) | 269.03 s | |
| job 24566386 (configuration 19) | 267.63 s | |
| **mean over the three** | **266.92 s for 20,000 steps** | **0.013346 s** |

So a full phase 1 is **267 s = 0.0741 GPU-h**, against this table's projected **4,088 s = 1.136
GPU-h**: the projection is **15.3x too high**, and because `wall_time_s` is the whole in-process run
rather than the phase-1 window alone, **15.3x is a floor**. The earlier version of this note said
"~8x" and said the replacement waited on a closed machine; both were wrong, and VERIFY report 065
caught them. The 8x came from comparing against the M1, which is itself slower than a GCD — on the
measured rates the M1 is **1.87x** one MI250X GCD, not the 1.98x build report 068 computed against
the superseded 4.2 GCD-min prediction (conclusion unchanged either way: a laptop twice a GCD is an
ordinary result).

**Why the projection is kept rather than deleted.** It is cited by `scripts/run.py` and by earlier
reports, and a figure with its provenance is more useful to a later reader than a hole. It is marked
superseded, not removed.

### Where the 0.2044 s came from (build report 068, 2026-12-25)

The M1 measurement that started this — **24.93 s per 1,000 steps, 498.6 s for the full budget** —
made a laptop come out faster per step than the H100 row, which sent BUILD to the record rather than
the arithmetic. The record it is built from (`results/_smoke/g1-gpu-cost-probe/grn500/lf_gfn/seed_0.json`) carries
`is_projection: true`, names every projected field `projected_*`, and states
`projection_basis: "per-step cost measured over 60 phase-1 and 20 phase-2 steps and 1 episodes,
scaled to the configured 20000/2000 steps and 100 episodes."` **The whole job ran for 128 seconds and
never trained a full phase 1.** The record was scrupulous; this register dropped the qualifier, and
`scripts/run.py`'s `--checkpoint-every` help quoted the rate as flat fact.

**What is and is not corrected here.** The figures stay, with their provenance, and **no budget is
re-derived in this edit**: every phase-1 projection resting on the 60-step basis is overstated by
15.3x or more, and the direction is known -- the real cost is **lower**, so those budgets are
pessimistic. A pessimistic budget blocks no work, which is why report 068 correctly declines to call
this an E-4 (E-4 triggers on measured GPU-hours *exceeding* 125 % of a budget). **No H100 rate is
measured or asserted anywhere in this project**; the MI250X rate is measured, above, and is what any
re-derivation should use. `docs/PAPER_TODO.md` row 3 already makes the paper's hardware line wait on
the final timing runs, which is where D-1's one-GPU-type rule binds.

**The rule this is an instance of (`PROTOCOL.md` §5.8):** a figure measured off a sample states its n.
60 steps is the n here, and a per-step training cost has warm-up, cache and batch-shape terms that
make it the wrong n -- which is exactly why instruction 041 §2 forbade extrapolating from a smoke run
before asking for this measurement.

## The GRN-500 GPU rate on LUMI, measured (instruction 017 §3)

**D-1 moved the timing GPU** from Fir's H100 to **one AMD MI250X GCD on LUMI**, so this is the rate
the budget is planned against and the H100 section above is the cross-check D-1 keeps. Allocation:
`project_<id>` (git-ignored `slurm/lumi.env.local`), **100,000 GPU-h, 166 used (0.2 %)** as of 2026-12-16 19:42 (`lumi-allocations`). It was 0 used on 2026-12-14; the 166 is the LF-Shoot finals, the Main-1/Main-2 world-model work and the four world-model tuning arrays of report 032. The three full-budget probes of report 035 add **0.118 GPU-h**, which lands after that snapshot and does not move the rounded figure. Storage 4 of 300,000 TB-h.

Four clean LF-GFN records at `9480c43`: `results/_smoke/lumi-gpu-cost-probe/grn500/lf_gfn/seed_0.json`
and `…-probe-r3/-r4/-r5/…`. Four and not one because the first two disagreed by half on the phase-1
step, and a budget for the whole project rests on that number.

| what | × the pre-registered budget | min | median | max | spread |
|---|---|---|---|---|---|
| phase-1 (world-model) step | 20,000 steps | 0.01777 | 0.02997 | **0.03203** | 1.803× |
| phase-2 (planner) step | 2,000 steps | 0.02180 | 0.03558 | **0.03694** | 1.694× |
| evaluation episode | 100 episodes | 9.1972 | 9.2492 | **9.3055** | 1.012× |
| fixed overhead (data, graph, start pool) | once per run | 76.9785 | 77.0575 | **77.1389** | 1.002× |
| **one seed, world model trained** |  | 0.39073 | 0.46506 | **0.47445** | 1.214× |
| **one seed, world model from the cache** |  | 0.29202 | 0.29752 | **0.29855** | 1.022× |

**Planning uses the maximum**, and the spread column is why there is a spread column. The two
quantities that barely move are the two that dominate: evaluation is 919 of a 1,642-second seed and
is bound by the true simulator on the CPU, and the overhead is torch's import plus loading 35,000
plans. The variance is all in phase 1, which the probe measures over 500 steps — ten seconds of GPU
work, so a second of ROCm autotuning is a fifth of the measurement — and one of eight GCDs on a node
shares its package with whatever else is on it. Either reading makes the maximum the honest figure
and makes it an **upper bound rather than a rate**. It also explains why the cached-world-model row
is stable to 2 %: D-42 means most runs never pay for phase 1, and phase 1 is where the variance is.

**The H100 figure is not comparable and must not be quoted as a speed-up.** Per seed it reads 1.373
GPU-h against the GCD's 0.474, but 1.136 of the H100's 1.373 is a phase-1 cost measured over **60**
steps against the GCD's 500, so the H100 number is warm-up and the GCD number is not. The two
measurements that *are* comparable say the opposite thing: the GCD's evaluation episode is **9.31 s
against the H100's 4.77**, roughly 2× dearer, and that is the part of a run no cache removes. What
would settle phase 1 is a 500-step H100 probe, which is a GPU job on the queue ESC-011 moved this
project off; until there is one, "the MI250X GCD costs 0.474 GPU-h a seed" is a measurement and
"LUMI is 2.9× cheaper" is not.

**ROCm phase 1 is bit-exact run to run on one GCD**, which is instruction 017 §3's tolerance
question answered rather than assumed: the same record's `determinism` block reports 24 of 24
tensors bit-identical, `max_abs_diff` 0.0, and the training end-point loss reproduced to every
digit (`0.00423187627646087` both times). So a world-model cache hit on LUMI can be verified at the
same 1e-5 relative tolerance the CUDA path uses, with room to spare.

### Every method's rate, and what Main-1 therefore costs (instruction 017 §3, last bullet)

`tab:grn` has nine method rows and for a day this project had one measured rate. All nine are now
measured on the GCD, clean at `5a8bc9e` (LF-GFN at `9480c43`), in
`results/_smoke/lumi-gpu-cost-probe/grn500/<method>/seed_0.json`. **The per-method spread is larger
than most of what the budget is being planned around**, and not in one direction: the baselines
train cheaper per phase-1 step and LF-Shoot evaluates dearest per episode (10.27 s against
LF-Joint's 9.12), so projecting nine rows from LF-GFN's rate would have been wrong both ways.

| method | GPU-h, own world model | GPU-h, cached | GPU-h, one tuning config | tuning configs |
|---|---|---|---|---|
| `lf_gfn` | 0.4784 | 0.3004 | 0.1609 | 4 |
| `lf_gfn_product` | 0.4324 | 0.2920 | 0.1564 | 4 |
| `lf_joint` | 0.3921 | 0.2933 | 0.1567 | 4 |
| `lf_cem` | 0.3925 | 0.2774 | 0.1489 | 4 |
| `lf_shoot` | 0.4376 | 0.3063 | 0.1636 | 1 |
| `hwm` | 0.4100 | 0.2887 | 0.2157 | 20 |
| `sigreg_wm` | 0.3861 | 0.2823 | 0.2038 | 8 |
| `pldm` | 0.3978 | 0.2961 | 0.2100 | 20 |
| `latdiff` | 0.3509 | 0.2797 | 0.1857 | 20 |

Projected by `scripts/budget_plan.py`, which reads those records, takes the run counts from the
same code `slurm/submit.sh` sizes its arrays with, and the budget shape (20,000 / 2,000 / 100, and
half of each with 50 validation episodes) from `configs/base.yaml`. It refuses a method or a task it
has no probe for, and refuses a `git_dirty` record, rather than substituting a neighbour's rate:

```
$ python scripts/budget_plan.py --task grn500
[budget] final runs: 90 runs, 50 world models -> 31.9225 GPU-h (LF 16.4735, baselines 15.449)
[budget] tuning: 105 runs (20 world-model + 85 per-method) -> 18.7205 GPU-h
[budget] TOTAL 50.643 GPU-h
```

LF-GFN's row is its **worst** probe of four, not its first: each term is the maximum over
`lumi-gpu-cost-probe` and `-r3`/`-r4`/`-r5`, which is what makes "planning uses the maximum" above
true of the arithmetic and not only of the prose (VERIFY report 032 note 3). That is +0.43 GPU-h on
the total. The note estimated +1.2; it charged all 50 world models at LF-GFN's step time, but only
the 10 LF ones and the 20-model sweep are LF-GFN's -- the other 40 are baselines with measured
rates of their own, and those rates did not move.

| Main-1 on one MI250X GCD | runs | world models trained | GPU-h |
|---|---|---|---|
| final runs, 5 LF methods (one shared world model a seed, D-42) | 50 | 10 | 16.47 |
| final runs, 4 external baselines (each trains its own) | 40 | 40 | 15.45 |
| the world-model sweep, `--phase1-only` (DEV-008) | 20 | 20 | 2.21 |
| the five LF planner sweeps, world model frozen | 17 | 0 | 2.65 |
| the four baselines' sweeps, half budget | 68 | 68 | 13.86 |
| **Main-1 total** | **195** | **138** | **50.64** |

**Against the appendix's 900 GPU-h for Main-1, the measured projection is 50.6 — 17.8× under.**
**This figure is GRN-500 Main-1 only** (VERIFY report 032 note 5): Main-3, Main-4, Main-5 and
E5-E9 run on tasks that have no probe on this hardware, and `scripts/budget_plan.py` refuses to
project them rather than reuse a GRN-500 rate. See "What is NOT projected" below. The
90 final runs and 50 world models are `scripts/wm_cache_plan.py`'s numbers, and they reconcile with
the appendix from the other direction: 450 GPU-h ÷ the appendix's 5 h per GRN-500 run = 90 runs, and
450 ÷ 2.5 h at half budget = 180 tuning runs. The run counts agree; the per-run cost is what moved.

Two honest asymmetries in that table, both already approved and both pointing the same way:

* **The tuning sweeps are not equal in size.** HWM, PLDM and LatDiff get 20 configurations; the LF
  methods get 4 and LF-Shoot gets 1, because a grid with fewer than 20 points is enumerated whole
  (DEV-008 §1, PAPER_TODO 29). That is a departure from `app:common`'s "20 uniformly sampled
  configurations per (method, task)" and it **favours the baselines**, so it is conservative for
  this paper's claims — but it is unequal and the paper has to say so, which DEV-008 does.
* **The baselines' tuning is 13.86 of the 18.51 tuning hours**, three quarters of it, for four of
  the nine rows. That is what equal treatment costs here and it is the right bill to pay.

### What is NOT projected, and why not

A rate is per (method, task, platform). These nine are GRN-500's, and the eval term is 919 of a
1,642-second seed, so they say nothing about a task whose episodes are a different simulator. The
remaining experiments therefore divide cleanly, and the table below is marked accordingly:

* **Projectable now** — Main-2, E10's GRN-500 half, E11 and the ablations are GRN-500 and reuse the
  rates above. Main-2 and the ablations still need their own **run counts**, which come from the
  appendix and not from a probe.
* **Needs a probe first** — Main-3 (Maze2D-2, PushT-2, GRN-500-2A), Main-4 (pixel Push-T), Main-5
  (Perturb-seq), E5, E6, E7, E9. Each needs one `slurm/lumi_gpu_probe.sbatch` run per method on its
  own task, which is ~2.5 minutes and ~0.04 GPU-h apiece. A Maze2D episode is a 2-D point mass and
  costs 0.42–1.97 **milliseconds** of CPU; writing GRN-500's 9.3 seconds into a Maze2D row would
  overstate E6 by four orders of magnitude. Those cells stay `\TBD` until their tasks exist
  (M3.5 and M2.4 are the blockers, not the probe).

**The allocation is not the constraint.** 100,000 GPU-h, **166 used (0.2 %)** as of 2026-12-16.
Main-1 at 50.2 GPU-h is 0.05 % of it, and even the appendix's 3,240-GPU-h stated subtotal would be
3.2 %. The constraint on this
project was never the size of the allocation — it was Fir's queue, which is what ESC-011 moved.

The `Planned on the GCD` column is the measured projection. A cell is a number only where a probe
for that task exists; everywhere else it names what is missing, because GRN-500's rate is not a
stand-in for a task with a different simulator.

| Exp | Stated upper bound | Derived (not in paper) | Planned on the GCD (measured) | Used | Status |
|---|---|---|---|---|---|
| Main-1 | 900 | 450 ÷ 5 h = 90 final runs; 450 ÷ 2.5 h = 180 tuning (the sampler gives 105) | **50.64** (`scripts/budget_plan.py`; 31.92 final + 18.72 tuning) | 0 | **projected, 17.8× under the bound** |
| Main-2 | 200 | world models only; run count from `app:design`, not yet counted here. **Plus the control condition** `tab:cipe`'s DE-gene F1 tests both populations against (`--source control`, build report 062): one per seed, projected **≈0.12 CPU-h for all ten** at the 4.037 CPU-s per condition measured on the evaluation set below, plus its per-task graph and pool. Not generated yet; no number of its own is measured. | GRN-500 rates apply; `\TBD` pending the run count | 0 | rates ready, count needed |
| Main-3 | 900 + tuning | tuning by Main-1 rule: 10 methods × 3 tasks × 20 × 1.5 h = 900 | `\TBD` — needs Maze2D-2 / PushT-2 / GRN-500-2A probes (M2.4) | 0 | blocked on the tasks, not the probe |
| Main-4 | TODO (paper) | measure in pilot | `\TBD` — the GPU side still needs a probe; the CPU side is measured: **14 ms per episode** on BUILD's machine, so all 50 (σ, seed) demonstration sets are ≈ 18 CPU-minutes (report 036). VERIFY measured **5.9 ms** on theirs (VERIFY report 042 note 3), so the 18 minutes is conservative by about 2× and which machine generates them matters more than the line suggests. No defect: MuJoCo contact timing is machine-dependent, and the conservative figure is the one to plan with. | 0 | ESC-017 CLOSED by instruction 022 §2; now blocked only on the run path |
| Main-5 | TODO (paper) | measure in pilot | `\TBD` — needs a Perturb-seq probe (M3.5) | 0 | blocked on M3.5 |
| E1, E2, E11 | not stated | CPU / < 10 | E11 reuses the GRN-500 rates; E1 and E2 are M1 work | 0 | |
| E3 | not stated | blocked on D-3 | `\TBD` | 0 | blocked on D-3 |
| E4 | shares Main-3 | 0 extra | 0 extra | 0 | |
| E5 | not stated | | `\TBD` — needs Maze2D-2 / GRN-500-2A probes | 0 | |
| E6 | 540 | — | `\TBD` — needs Maze2D-N probes. A Maze2D episode is 0.42–1.97 **ms** of CPU, so GRN-500's 9.3 s would overstate this row by ~4 orders | 0 | the clearest case for not reusing a rate. **The sweep's shape is now fixed** (`scripts/run_e6_scaling.py`, build report 057): **240 runs** = 4 arms × 6 agent counts × 10 seeds, so the appendix's 540 is 2.25 GPU-h a run. The cell stays `\TBD`: a probe measures the run, and this only says how many runs there are. |
| E7, E8, E9 | not stated | | `\TBD` — pixel Push-T / Maze2D-2 / PushT-2 | 0 | |
| E10 | not stated | ≈ world-model share of Main-1 + Main-3 | its GRN-500 half reuses the rates above | 0 | |
| Ablations | 500 | — | GRN-500 rates apply; `\TBD` pending the run count | 0 | rates ready, count needed |
| **Stated subtotal** | **≥ 3,240** (+ unstated items) | | **50.64 projected for GRN-500 Main-1**, of a 100,000 GPU-h allocation | **0** | |

## CPU-hours (separate account; the appendix budgets no CPU time at all)

| Item | Measured basis | Planned | Used | Status |
|---|---|---|---|---|
| **Maze2D-2 NashConv, `tab:twoagent`'s column (NEW — not previously priced)** — **OUT OF SCOPE (D-78, DEV-019): not run for the 15 Jan submission. The figures below are measured work and are kept as the record.** | **Derived from two measured bases, not estimated.** The appendix fixes 64 opponents and 200 candidates (100 from `q^i`, 100 uniform) per agent per episode, which is **25,664 true-environment rollouts** and **264 planning calls** an episode. (a) A 50-step two-agent `rollout` plus `reward` is **1.1412 ms** on BUILD's machine over 200 plans, so the rollout floor is **29.3 s an episode** whatever the method. (b) The planning share is 264 × the method's own `plan_seconds_median`, read from the five committed smoke records rather than guessed: LF-Shoot 0.0130 s → 3.4 s, LF-GFN 0.0284 → 7.5, LF-CEM 0.0638 → 16.9, PLDM 0.0841 → 22.2, and **HWM 1.9048 → 502.9**, because its two-level CEM rolls macro-actions out per call. Totals an episode: 32.7 s (LF-Shoot) to **532.2 s (HWM)**. | **≈ 240 CPU-h** for nine methods × 10 seeds × 100 episodes, of which **HWM alone is ≈ 148 (62 %)** | 0 | **not submitted.** Opt-in behind `scripts/run.py --nashconv`, so no run pays for it unless asked. Two things for ORCHESTRATOR before Main-3 submits it. **The basis is a smoke-budget world model on BUILD's laptop (mps)**: the rollout floor is pure CPU and transfers, the planning share does not, so the 240 is an order-of-magnitude figure from a measured basis and not a measured total — the first full-budget Maze2D run should re-measure it, the way the GRN-500 generation row was corrected from 316.7 to 355.7. And **HWM's 62 % buys one row of one column**: dropping HWM from the NashConv column alone would cost ≈ 92 CPU-h for the other eight, but a column with a hole in it is a scope call (E-5), not BUILD's. Inside ruling 002 §3's 2,000 CPU-h either way: GRN-500 uniform has spent 413.3. |
| **PushT-2 NashConv, `tab:twoagent`'s second column (NEW — not previously priced)** — **IN SCOPE (D-78): this is the NashConv column that is run.** | **Same derivation, re-measured on this task; nothing is carried over from the Maze2D row.** The appendix's 64 opponents and 200 candidates per agent per episode are again **25,664 true-environment rollouts** and **264 planning calls** an episode. (a) One 16-step two-pusher `rollout_discrete` plus `reward` is **3.2644 ms** on BUILD's machine over 200 plans — about 2.9x the maze's 1.1412 ms, because MuJoCo integrates `frame_skip` sub-steps per action where the maze does one — so the rollout floor is **83.8 s an episode** whatever the method. That floor was then **confirmed end to end**: a 3-episode `--nashconv` run took 253.5 s, i.e. 84.5 s an episode. (b) The planning share is 264 x the method's own `plan_seconds_median`, read from the five smoke records this item wrote: LF-Shoot 0.0071 s -> 1.9 s, LF-GFN 0.0132 -> 3.5, PLDM 0.0370 -> 9.8, LF-CEM 0.0392 -> 10.3, **HWM 0.6382 -> 168.5**. Totals an episode: 85.7 s (LF-Shoot) to **252.3 s (HWM)**. | **≈ 271 CPU-h** for nine methods x 10 seeds x 100 episodes, of which **HWM is ≈ 70 (26 %)** | 0 | **not submitted.** Opt-in behind `scripts/run.py --nashconv`, as Maze2D-N's is. Three things for ORCHESTRATOR. **The two columns together are ≈ 511 CPU-h**, a quarter of ruling 002 §3's 2,000, for two columns of one table; neither was priced when that ruling was written. **The cost profile is the opposite of the maze's**: here the simulator dominates (the floor is 83.8 of HWM's 252.3 s and of LF-Shoot's 85.7) rather than HWM's planner, so dropping any one method saves little and the column is close to all-or-nothing — 201 CPU-h for the other eight. **But the estimator is far better conditioned here**, which is the argument for paying it: PushT-2's reward is `exp(-d^2)` with `d` in the calibrated 0.13–0.17 band, so a measured baseline is ≈ 0.975 and every per-agent gain in the smoke was small and non-zero (2.80e-03 to 3.92e-03 across 3 episodes x 2 agents). Maze2D-2's baseline is dominated by `exp(-19.36) ≈ 3.9e-09` and the −1.0 collision branch, so most of its per-episode gains were exactly 0.0 or exactly 2/64 (build report 053 §4). A NashConv that is mostly zeros and quantised collision counts is a weaker column than one that varies, whatever it cost. As with the maze row, the basis is a smoke-budget world model on mps: the rollout floor is pure CPU and transfers, the planning share does not. |
| **E5's Maze2D-2 panel (NEW — `docs/EXPERIMENTS.md` says "not stated" for E5)** | Six points — `beta in {1,2,4,8,16}` and the linear 1->16 anneal — x 10 seeds x 100 episodes, LF-GFN-(x) only. Each episode is the Maze2D-2 NashConv episode priced two rows up: a **29.3 s** rollout floor plus 264 planning calls at LF-GFN's measured `plan_seconds_median` of **0.0284 s** (build report 053 §4), i.e. **36.8 s an episode**. The sweep adds no new kind of work: every point is an ordinary `scripts/run.py --task maze2d --method lf_gfn_product --nashconv` run with `planner.beta.start/end` overridden, so phase 1 and phase 2 are already in Main-3's line. | **≈ 61 CPU-h** for the NashConv part, on top of 60 ordinary Maze2D-2 runs | 0 | **not submitted**, and E5's own budget line in `docs/EXPERIMENTS.md` reads "not stated", so this is the first time the panel has a number. Two notes. It is **additive to the 240 CPU-h Maze2D-2 NashConv row**, not inside it: that row prices `tab:twoagent`'s nine methods at the protocol's beta, this one prices one method at six betas. And the panel's NashConv is a **lower bound** where the coordination panel's is exact, which `scripts/fig_e5.py` now marks and `docs/PAPER_TODO.md` row 69 carries — it bears on what P4's "below bound" conjunct can be read to show, which is ORCHESTRATOR's call and not a budget question. |
| **GRN-500-2A data generation (NEW — not in this table, and not previously priced)** — **OUT OF SCOPE (D-78, DEV-019): not run for the 15 Jan submission. The figures below are measured work and are kept as the record.** | **Derived from the measured single-agent basis, not estimated.** `rollout_plan` flattens a plan, so a two-agent plan of horizon 5 makes **10** `integrate()` calls, not 5 — verified by counting them. The row above measures **3.6054 CPU-s per plan** over 200 array tasks at 5 calls, i.e. **0.72108 CPU-s per integration**; the cost is dominated by integration (the per-task graph and start-state pool cost **39.33 CPU-s once per array task**, not once per plan, and the per-task figure below includes that one 39.33 — ORCHESTRATOR 2026-12-18, instruction 032 §2. The clause first read "are counted separately, at 39.33 CPU-s, and do **not** double", which reads as excluded: 1,750 x 7.2108 CPU-s alone is 3.5052 CPU-h, and only 1,750 x 7.2108 + 39.33 gives the 3.5162 CPU-h stated here. The number was right; the clause described it wrongly). So a 2A plan is **7.2108 CPU-s**, 1,750 plans per task is **3.5162 CPU-h**, and 20 tasks per seed is **70.32 CPU-h per seed**. GRN-500-2A needs its own shards: `docs/DATA.md` re-uses the same **graphs**, but the shipped shards' plans are `(horizon, 1)` single-agent and a 2A world model needs `(horizon, 2)` | **703.2 CPU-h** (10 seeds) **+ 70.3** (tuning seed 100, D-37) = **773.6 CPU-h**, no compositional top-up assumed | 0 | **not submitted; needs a go/no-go before anything is generated.** Not an E-4: ruling 002 §3's go-ahead is 2,000 CPU-h and GRN-500 uniform has spent 413.3, so the projected total of **1,186.9** stays inside it. But this one line is **48.8 % of what remains**, and `TAB_TWOAGENT`'s `notes` in `scripts/make_tables.py` say GRN-500-2A is "reported in the text, not here" — so roughly half the remaining CPU go-ahead would buy a task that is not a column of `tab:twoagent`. That trade is ORCHESTRATOR's, not BUILD's, which is why the row is written before any call site rather than after. **The dynamics do not need a ruling**: BUILD measured the flattened (sequential) rollout against a simultaneous one on 500 genes at the real 1,000 micro-steps and the difference is **0.97× the CLE noise floor** (3 plans, max 1.00×), i.e. not separable from noise — exactly what D-47's ESC-010 finding predicts, so the existing `rollout_plan` is correct for 2A and no new environment code is needed |
| **GRN-500 CJAS simulator Jacobian, `tab:grn` and `tab:ablation`'s column (NEW — report 033 said this row was missing before CJAS can run)** | **Composed from two measured quantities, not estimated.** D-16 fixes the construction: one row per sub-action slot, the alternative being the no-op for a knockout slot and a knockout of gene 0 for a no-op slot, so a GRN-500 plan of shape (5, 1) costs **6 simulator rollouts per start state** — the base plus one per slot, under common random numbers. Counted, not assumed: `finite_difference_jacobian` makes exactly 6 `rollout` calls on that shape (build report 063). `app:metrics` fixes 1,000 test start states. The per-rollout cost is the **3.5358 CPU-s measured over 61,297 plans** on Fir in the D-22 top-up, two rows below. | 1,000 x 6 x 3.5358 CPU-s = **5.89 CPU-h per seed**, **58.9 CPU-h for all 10 seeds**. D-16's own estimate was ~5.4 and ~54 at the earlier per-rollout figure; this is the same arithmetic re-costed. Inside ruling 002 §3's 2,000 CPU-h. | 0 | **not generated, and not blocked.** D-16 settles the construction and makes the base plans method-independent, so the Jacobian is computed **once per seed and shared by all method rows** — recomputing it per row would be **1,238 CPU-h** for the same column, and is what this row exists to rule out. Still needs its generating script and the read-back in `scripts/run.py`; see build report 063 §3. |
| GRN-500 data generation, uniform plans | **measured on the finished run: 3.6054 CPU-s per plan** (mean over all **200** array tasks, median 3.4681, min 3.2369, max 4.6204), plus 38.01 CPU-s for the start-state pool (D-17) and 1.32 CPU-s for the graph, per task. 1,750 plans per task x 20 tasks per seed = **35.3 CPU-h per seed**, so **352.7 CPU-h** for 10 seeds by in-process `process_time`, and **355.7 core-hours** by `sacct` elapsed time x 1 allocated CPU: 112 % of the 316.7 planned, inside the 125 % E-4 trigger. The pilot's 3.258 CPU-s basis was measured before D-17's pool, which VERIFY report 006 note 5 predicted would be missing. Jobs 10162070, 10162075-10162083, 200/200 COMPLETED, 350,000 plans, 1.2 GB | **352.7 CPU-h** (10 seeds) | **355.7** (`sacct`) | **used**, from the per-task records printed in `slurm/logs/lf-grn-gen-1016*.out` on Fir. Those records' committed copies collide in `results/_smoke/pilot-grn-cost/GRN-500/uniform/shard_<s>.json`, which carries no graph seed, so 20 of the 200 survive; the path is fixed on `build/M1.1-grn-env` before the top-up runs (build report 013 §8) |
| ~~GRN-500 data generation (pilot estimate)~~ | 3.258 CPU-s per plan and 1.346 CPU-s per graph, measured on **Fir** compute nodes by the M1.1 pilot (500 genes, 32 cells, 5 × 1,000 micro-steps, 700 plans in 10 array tasks) → 35,000 plans per seed = 31.67 CPU-h per seed | **316.7 CPU-h** (10 seeds) | 1.35 (the pilot itself) | **measured**, `results/_smoke/pilot-grn-cost/GRN-500/uniform/seed_*.json`. Under the 2,000 CPU-h go-ahead in ruling 002 §3, so BUILD proceeds without an E-4. Peak RSS 132 MB, so 1 GB per task is enough |
| GRN-500 data, compositional top-up (D-22) | at the measured 3.6054 CPU-s per plan: **70.5 CPU-h** for 4 extra shards x 10 seeds. Counted exactly, not estimated (`scripts/count_admissible.py`, `results/_smoke/grn500-admissible/GRN-500/`): of each seed's 35,000 generated plans **30,610 to 30,748 are admissible** (12.15-12.54 % knock out a held-out pair; seed 0: 4,378 of 35,000), so every seed is **4,252 to 4,390 short** of the 35,000 `app:tasks` asks for. With 4 extra shards (24 x 1,750 = 42,000 raw) the thinnest seed has **36,732** admissible plans, so 4 is enough and 3 would not be | **60.6 CPU-h** (10 seeds), measured | **60.6** | **DONE and verified, 2026-12-12.** Jobs 10187534, 10187549, 10187551-58, **40/40 COMPLETED**, 1:28-1:29 elapsed each. 61,297 plans rolled out at a mean **3.5358 CPU-s per plan** (median 3.5152, min 3.3832, max 3.6715), so **60.62 CPU-h** against the 70.5 estimated -- the estimate used the 3.6054 CPU-s of the first generation run, and the top-up skips an inadmissible plan before paying for it, so fewer plans were rolled out per task than the 1,750 budgeted. Every seed now has **24 shards**, and the acceptance criterion VERIFY report 009 note 1 set (>= 35,000 admissible plans per seed) is met with the **thinnest seed at 36,732, margin +1,732**: counted from the stored plans by `scripts/count_admissible.py --from-disk`, recorded in `results/_smoke/grn500-admissible/GRN-500/compositional_split_on_disk/seed_0.json`. The 36,732 is exactly the figure this row projected before the run. GRN-500 uniform data generation total: **413.3 CPU-h** (352.7 + 60.6), inside ruling 002 3's 2,000 |
| GRN-500 **tuning** dataset, graph seed 100 (D-37) | The tuning runs need a graph and dataset of their own: all 20 configurations must train on **one** graph, or the selection compares configurations across different problem instances. At the measured 3.6054 CPU-s per plan, one seed is **35.3 CPU-h**, plus its share of the D-22 top-up (4 shards, 7.05), = **≈42.4 CPU-h** for the full 30,000/5,000 admissible split. One seed, not ten: the same tuning dataset serves every method and both execution rules. | **≈42.4 CPU-h** | 0 | **not submitted, and needed before Mon 21 Dec**, when M2.2 tuning starts. Two open questions for ORCHESTRATOR, both in D-37: whether to pay this for a clean seed 100, or set `tune.data_seed=0` and tune on evaluation seed 0 for nothing, accepting that one of the ten final seeds is the one its configuration was selected on. Inside ruling 002 §3's 2,000 CPU-h either way. The Fir clone is pinned to `build/M1.5-pilot` for the queued pilot, so submitting it has the same branch hazard as the Main-2 evaluation set below. |
| GRN-500 **τ calibration** (200 validation episodes × 10 seeds) | **measured on Fir, 2026-12-14**: one greedy-oracle episode is 5 × 501 candidate rollouts of 1,000 micro-steps = **1,755.30 CPU-s = 0.488 CPU-h**, so 2,000 episodes = **975 CPU-h**. Under instruction 015 §1's 2,000-CPU-h threshold, so the 50-episode fallback is **not** triggered and the pre-registered 200 stands. The projection it replaces was 0.72 CPU-h per episode (≈1,440), taken from ESC-003's own table; Fir is 1.45× faster per candidate than the machine that was measured on | **975 CPU-h** | 0 | **submitted 2026-12-14** as `slurm/fir_tau_array.sbatch`: 10 seeds × 100 chunks of 2 episodes, **one CPU per task**, canary `--array=0-1` first (job 10485307). Single-core on purpose — the 10-worker canary (job 10475095) was charged 0.634 core-h an episode against 0.488 of CPU, a 77 % parallel efficiency, so a worker-parallel array would cost ~1,270 core-h for the same 975 CPU-h of work. Released by instruction 015 §1 (option a, D-44). Cost record: `results/_smoke/grn500-oracle-cost/GRN-500/greedy_oracle/seed_0.json`, job 10475801, `git_dirty: false` |
| GRN-500 **expert half of the training data** (ESC-009 part 3) | **measured on Fir, 2026-12-14**, same record, for 17,500 expert plans × 11 seeds = 192,500 plans: the **greedy oracle** costs 1,755.30 CPU-s a plan = **93,860 CPU-h**, which is **47× the whole 2,000-CPU-h go-ahead** of ruling 002 §3 and ≈23× everything GRN-500 data has cost so far. The cheaper **best-of-k shooting expert** at k = 10 costs 34.45 CPU-s a plan = **1,842 CPU-h**, and k = 10 is **10.04×** a uniform plan — exactly the "no more than about 10×" instruction 015 §2 specified. A uniform plan is 3.43 CPU-s, so the same 192,500 plans cost **184 CPU-h** as uniform | **(k + 1) × 184.5 CPU-h**: 554 at k = 2, **2,030 at k = 10, measured end to end**; greedy **93,860**, *unaffordable* | **0, and it stays 0** | **CLOSED, not generated.** Instruction 015 §5 (D-46) capped the cheap expert at **300 CPU-h**. The canary (job 10485767) ran the real generator at k = 10: 37.9554 CPU-s a plan, 3.4505 per rollout across **eleven** — k candidates scored plus the chosen plan re-rolled under fresh noise, the rollout BUILD's first projection missed. The cap admits k + 1 ≤ 1.63, i.e. no k at all; even k = 1, which is a uniform plan rolled twice, costs 369. GRN-500 trains on 100 % uniform plans against a pre-registered 50/50: **DEV-010**, PAPER_TODO 38. The existing shards are kept, and the final 10-seed world-model training is unblocked. `--source expert` is built and tested, so k = 2 is one go-ahead away |
| M1.5 local pilot (M1, 60 genes) | the whole `scripts/run.py` path on a reduced task: 2,300 plans generated, three methods trained and evaluated | ≈0.5 CPU-h | 0.5 | **used**, on the M1, not on the allocation. Under `results/_smoke/`, never aggregated |
| **GRN-500 Main-2 evaluation set (NEW — was not budgeted at all)** | **measured on the finished run, 2026-12-14: 24.11 CPU-h**, 70/70 tasks COMPLETED (jobs 10469361, 10474601), mean 1,239.8 s a task, min 612 s (the singles shard that holds 170 conditions, not 330), max 1,653 s. **4.037 CPU-s per condition** against the 3.6054 this row was estimated from, +12 %: the per-task graph and start-state pool is 39.3 CPU-s and there are 70 tasks (0.76 CPU-h, 3 % of the total), and every condition here stores a 32 × 500 cell population that a training plan does not. The set on disk is **1.21 GB** against the 1.38 GB estimated | 21.6 | **24.11** (`sacct`) | **DONE and verified, 2026-12-14.** 111.6 % of the estimate, inside the 125 % E-4 trigger. Complete and checked on disk: 10 seeds × 1,650 held-out pairs and 10 seeds × 500 singles = **21,500 conditions**, every shard carrying `cells_T`. The canary's shard was checked condition by condition against the split — every plan is the held-out pair at its own index at steps 0 and 1 (D-35), `is_train` false throughout, split fingerprint matching, and **0 of 330 admissible in training**, which is the defining property of the set. **Charged 48.2 core-hours**, not 24.11: each task asked for 2 CPUs and the work is single-threaded, so half the allocation paid for nothing. Earlier rows in this table count `sacct` elapsed × **1** CPU and so under-state what the allocation was charged; future templates should ask for 1 CPU unless the work threads |
| Maze2D-N data (5k+1k per N, 6 values of N) | **measured on the finished run, 2026-12-13**: 0.42 / 1.30 / 1.50 / 1.66 / 1.86 / 1.97 ms CPU per episode at N = 1 / 2 / 3 / 4 / 6 / 8, so all **36,000 episodes cost 52.3 CPU-seconds = 0.0145 CPU-h** and 6.6 MB on disk. Three orders of magnitude cheaper than any other data row: it is a 2-D point mass in NumPy, not a 500-gene Langevin integration. Released by ORCHESTRATOR instruction 011 once ESC-005 was answered, and generated under D-40's constants (sd 0.05, damping 0.8, burst schedule `(3,2)`) | **0.0145 CPU-h** | 0.0145 (on the M1, not the allocation) | **DONE, 2026-12-13.** Local, deterministic from `--data-seed`, so the Fir copy is regenerated in under a minute whenever a Maze2D run needs it and nothing has to be transferred; `data/maze2d/` is git-ignored. Per-N records in `results/_smoke/maze-data/`. The **data success rate falls to 0 at N >= 4** (0.0795 / 0.0058 / 0.0003 / 0.0000 / 0.0000 / 0.0000), which is **ESC-007**, not a generation fault |
| Perturb-seq preprocessing | not yet measured (M3.5) | | 0 | |

**Correction to the B0.3 estimate.** The first GRN row here read 5,469 CPU-h, from
`scripts/bench_sergio.py`: 11.25 s per 1,000 micro-steps, i.e. 56.2 s per plan. That measured
SERGIO's own `simulate()`, which advances **one gene at a time in Python**. The environment does
not and cannot use it (D-13: `simulate()` samples a stationary distribution and cannot express an
intervention followed by 1,000 micro-steps), so M1.1 integrates the same equations vectorised over
genes and cells. The measured result is 3.258 CPU-s per plan **with 32 cells per condition** —
17× cheaper than the B0.3 figure while simulating 32× more cells, i.e. ≈ 550× cheaper per
cell-plan. The B0.3 number was not wrong about SERGIO; it was the wrong basis for the budget, and
`scripts/bench_sergio.py` is kept because it is what pins SERGIO's own cost in `docs/DATA.md`.

**Micro-step count.** The M1.1 pilot also answers whether the appendix's 1,000 integration
micro-steps are needed: a knockout's relaxation completes inside the first 1,000 (three-window
probe, window 1 at 0.0610 against a noise yardstick of 0.0489 — report 006 §4), so fewer would
work. At 317 CPU-h that would save at most ~300 CPU-h while changing an appendix value (E-5), so
it is **not proposed**.

The appendix gives per-run *GPU* budgets but no data-generation cost, so this whole section is a
new line item with no appendix figure to compare against. At 502 CPU-h the uniform half of
GRN-500 is no longer a planning risk, and the expert half (ESC-003) is not generated at all:
D-46 priced it at (k + 1) x 184.5 CPU-h against a 300-CPU-h cap and took the "do not generate" branch,
recorded as DEV-010. The number left to watch in this section is the 975-CPU-h tau calibration.

Rule (PROTOCOL §7 E-4): item > 125% of plan, or projected total > allocation → escalate.


## The Main-2 evaluation set was missing from this file (found 2026-12-12, M2.1)

`tab:cipe` is evaluated on the compositional split's **held-out pairs**, which by construction
never appear in training (D-22). They therefore cannot come from the training stream, and until
now nothing generated them: `scripts/gen_grn_data.py` sampled uniform plans only, and the 240
committed shards hold **mean profiles**, averaged over 32 cells by `envs/grn.profile`.

Two consequences, both of which would have surfaced on Sat 26 rather than today:

* `tab:cipe`'s **CIPE column had no evaluation data**, because the conditions it averages over
  are exactly the ones the training generator skips.
* `tab:cipe`'s **DE-gene F1 column was not computable at all**. `app:metrics` finds DE genes by
  "Wilcoxon rank-sum test with Benjamini--Hochberg FDR 0.05", which is a test over *cells*; a
  mean profile cannot supply one. The `--save-cells` flag existed and was unused.

`--source held_out_pairs` and `--source singles` now enumerate those conditions from the split
file, and the row above costs them. 21.6 CPU-h is 6 % of the 352.7 CPU-h already spent on the
training stream, so the fix is cheap -- it was the omission that was expensive.


### Why the Main-2 evaluation set is not submitted yet (a scheduling constraint, not a blocker)

`slurm/submit.sh` runs `git pull --ff-only` in the Fir clone, and a queued job runs whatever code
that clone holds **when the job starts**, not when it was submitted. The clone is on
`build/M1.5-pilot` at `51327b5`, which is the code the queued LF-GFN pilot (job 10189796) will
run. Checking out `build/M2.1-baselines` to get `--source held_out_pairs` would silently change
the pilot's code and its recorded commit.

So the evaluation set waits for one of: the pilot having started, `build/M2.1-baselines` being
merged to `main`, or a second clone. Nothing is lost -- it is 21.6 CPU-h of CPU-only work due
Sat 26 -- but it must not be started by switching the clone's branch underneath a queued GPU job.

## World-model tuning, Main-1 / GRN-500: what the re-selection actually cost (report 032)

Four LUMI arrays, 2026-12-15 and 2026-12-16, 20 configurations of `world_model` on GRN-500 at the
half tuning budget (10,000 phase-1 steps). Charged against the 100,000 GPU-h allocation.

| array | tasks | GCD-h | what it bought |
|---|---|---|---|
| 24558922 | 20, all FAILED | 0.083 | nothing: no prepared graph for seed 100 at the new commit's cache key (D-48(b)). Fixed by preparing it on Fir (job 11136836, 00:01:24 CPU) and copying it over |
| 24559623 | 20 COMPLETED | 0.838 | the sweep, written to `main1_tune_tune` — `slurm/lumi_tune_array.sbatch` appends `_tune` to `EXP` itself. Not reusable as records; `experiment` is a field inside each one |
| 24563433 | 18 COMPLETED, 2 FAILED | 0.121 | 18 of the 20 kept records. The 2 failures are D-54 |
| 24563555 | 2 COMPLETED | 0.013 | the last 2 records, re-run from a clean tree |
| **total** | | **1.055** | 20 records at `863edce` |

**The second array is the only real waste, and it is 0.838 GCD-h.** Arrays 3 and 4 cost a tenth of
that between them because phase 1 came from the world-model cache — 13 to 29 s a task against 124 to
138 s — which is also the measurement that says the cache works across arrays at one commit.

Two rate notes for anyone re-planning from `sacct`:

* `AllocTRES` reports `billing=14,cpu=14` against the templates' `--cpus-per-task=7`. That is **not**
  a doubled allocation: LUMI counts hardware threads and 7 physical cores is 14 threads, one eighth
  of the node's 56 allocatable cores. D-49(b) holds. `ReqTRES` shows the 7.
* A phase-1-only tuning task at 10,000 steps is **124–138 s** on one MI250X GCD when it trains, and
  **13–29 s** when the cache serves it. The full 20,000-step phase 1 a final run needs is therefore
  about **4.2 GCD-min**, so re-running this sweep at full budget would cost **≈ 1.4 GCD-h** — the
  figure ESC-016 quotes for option 1.

### The full-budget probe that answered it (instruction 021 §1, report 035)

Three configurations (7, 16, 19) at 20,000 steps, LUMI jobs 24566384/85/86, **4:37–4:42 each** —
**0.235 GCD-h = 0.118 GPU-h** in total, plus two ~85-second CPU graph preparations (24566369 seed 0,
24566383 seed 100), which are core-hours and not GPU-hours. The estimate above is now measured
rather than extrapolated: a full-budget phase-1 task is **4.7 GCD-min**, against the 4.2 predicted
from the half-budget timings, so the 1.4 GCD-h figure for a 20-configuration full-budget sweep
should read **≈ 1.6 GCD-h**. That sweep was **not** run — none of the three probes cleared the
decoder floor, so D-55 step 3 applies and ESC-016 went back to Vincent instead.

## D-57's achievable-ceiling measurement (report 041)

Three LUMI jobs on 2026-12-16 and 2026-12-17, on `small-g` through the new `gpu1` kind
(`slurm/lumi_gpu_one.sbatch`). A diagnostic: it trains no world model and its records live under
`results/_smoke/`.

| job | what | GCD-h |
|---|---|---|
| 24570176 | the two ridge references | 0.013 |
| 24570177 | the two MLP references, 20,000 steps each | 0.077 |
| 24570385 | all four re-run at a clean commit, after the path-anonymisation fix | 0.090 |
| **total** | | **0.180** |

**0.18 GCD-h to answer the question ESC-016 had been blocked on for two days**, against the 1.055
GCD-h the re-selection sweep itself cost. Both MLP fits took 73 s and 61 s, so the 10 GCD-min D-57
budgeted was never the binding constraint — overfitting was, and more compute makes that worse.

The third job is the honest cost of a mistake: the first two wrote a shared-cluster path into their
records, which the pre-push secret scan caught, so all four were regenerated once
`compare_number` ran the path through `anonymise_path`. 0.09 GCD-h, and worth it — the alternative
was editing committed records so that they no longer matched the code that wrote them.

Running total on the GPU allocation at 2026-12-16 22:43: **174 / 100,000 GPU-h (0.2 %)**, CPU
1 / 200,000 core-h, storage 6 / 300,000 TB-h. These three jobs post after that snapshot.

## D-64's decode-online probes (report 044)

Instruction 023 §3's six probes, 2026-12-17, on `small-g` through the `gpu1` kind. A diagnostic:
full budget (D-55) but under `results/_smoke/`, and branch (c) selected nothing.

| job(s) | what | GCD-h |
|---|---|---|
| 24571595–24571601 (six) | configs 7, 16, 19 × `decode_online_eta` ∈ {0.1, 1.0}, 20,000 steps | **0.484** |
| 24571228–24571233 (six) | died at argument parsing: `decode_online_eta` undeclared in any YAML | 0.018 |
| 24571418–24571423 (six) | died at data loading: `data_seed` resolved to the run seed, not D-37's tuning graph | 0.022 |
| **total GPU** | | **0.524** |
| 24571320, 24571359 | graph preparation for the commit, CPU partition (0 GCD-h) | — |

**0.484 GCD-h against instruction 023 §3's estimate of "about 0.5"** — the estimate was right, and
the six runs each took 4m46s–4m54s for the full 20,000 steps, a graph-cache hit throughout.

**0.040 GCD-h was spent on two failed submissions**, both calling-convention errors rather than
anything in the objective: see report 044 §9. Twelve jobs, none past 16 seconds. Cheap, and the
reason to record it is that the third error found — six runs sharing three result paths — would
*not* have failed. It would have produced three records, no error, and a report claiming six.

Job 24571320 is also a mistake's cost, at zero GCD-h: `slurm/submit.sh --cluster lumi cpu` takes
the seed as the **array index** (`lumi_cpu_array.sbatch` ends in `exec $CMD "$TASK_ID"`), so passing
`--seed 100` inside the command gave ten tasks each running `--seed 100 <id>`. Resubmitted as
24571359, which built the graph in 00:01:23.

Running total on the GPU allocation at 2026-12-16 23:43: **200 / 100,000 GPU-h (0.2 %)**, CPU
2 / 200,000 core-h, storage 7 / 300,000 TB-h. These jobs post after that snapshot.

## The η = 10 chain and the rank-k ceiling (instruction 025 §2, §2.1; report 046)

**0.2364 GCD-h** for D-65's three full-budget η = 10 runs on LUMI — jobs `24584873/4/5`, 284.6 /
280.6 / 285.8 s of wall time, 20,000 phase-1 steps each on one MI250X GCD — plus **0.0219 CPU-h**
for the seed-100 graph prep (`24584869_100`, 79 s). Instruction 026 §2 budgeted ~0.24 GCD-h; it cost
0.2364. That closes the η grid, so **this line does not recur**.

**0.0014 CPU-h** for §2.1's rank-k ceiling, which needs no world model and no GPU: `--data-root`,
`load_grn_dataset`, a 5,000 × 500 SVD. **The committed figure comes from the LUMI login node `uan02`
alone** — the record says so (`host: uan02`, `slurm_job_id: null`), and build report 046 §7 says the
LUMI array job `24595325_[100]` **completed before the `scancel`** rather than being stopped by it.
*Provenance corrected by ORCHESTRATOR 2026-12-18 on VERIFY report 056's note (instruction 036 §3). This
passage first read: "for §2.1's rank-k ceiling on Fir (job `11432177`, 4.9 s, `device: cpu`) … A
duplicate submitted on LUMI's CPU partition (`24595325_[100]`) was **cancelled** once Fir's returned, so
the shared allocation was charged once for one answer." The cost is right and does not move; what was
wrong is which machine produced the committed number and what became of the other job. Fir's job
`11432177` did run and did agree, which is why the error was invisible — an agreeing duplicate is the
easiest provenance to get wrong.*

Worth recording for planning rather than for billing: **Fir's CPU queue started this job while
LUMI's was still `(Priority)`**. ESC-011 is about Fir's *GPU* queue; it says nothing about its CPU
queue, and instruction 028 §5 is right that CPU-only diagnostics should not be queued behind GPU
work on LUMI when Fir can take them.

### The whole ESC-016 investigation, totalled

| stage | GPU-h | CPU-h |
|---|---|---|
| report 035's three full-budget probes (η = 0) | 0.118 | — |
| report 044's six runs (η = 0.1, 1.0) | 0.472 | 0.044 |
| report 046's three runs (η = 10) | 0.2364 | 0.0219 |
| report 046's rank-k ceiling | — | 0.0014 |
| **total** | **0.826** | **0.067** |

Under one GPU-hour, against a 100,000 GPU-h allocation, for the measurement that decides whether the
headline world model is eligible at all. Instruction 026 §4's reading — "the whole ESC-016
investigation cost under one [GPU-hour]" — holds at 0.826.
## Pixel Push-T demonstration data (report 045)

**Correcting a planning assumption: this is not cluster work.** Generating pixel Push-T's
demonstrations was being treated as a cluster item. Measured with `scripts/gen_pusht_pixel_data.py`
on a laptop (mujoco 4.1.0, torch 2.15.0, no GPU):

Every figure below is the median over the **50 committed records** in
`results/_smoke/pusht-pixel-data/`, one per `(σ, data_seed)`, generated from a clean tree
(`git_dirty=false`, sha `3299516`) — not an estimate:

| | measured (median of 50) | spread |
|---|---|---|
| per episode | **3.85 ms** CPU | 3.59–4.01 ms |
| one σ, 1,500 episodes (500 training + 1,000 validation) | **6.0 s**, 591 kB on disk | — |
| five σ, one data seed | 30 s, 3.0 MB on disk | — |
| **five σ × ten seeds — the whole of `tab:robust`'s data** | **5.0 min wall, 30 MB on disk** | 299 s total |

Report 036's budget line of 14 ms an episode **stays**. It is machine-dependent and conservative,
which is the right direction for a budget, and this machine being 3.5× faster is not a reason to
lower it — the same note VERIFY 042 made about the 5.9 ms measurement.

The disk figure is small for two compounding reasons, both worth stating so nobody reads it as a
mistake: `np.savez_compressed`, and renders that contain only **5 unique pixel values**. In memory
one σ is **37.6 MB** of `uint8` frames (2 × 1,500 × 64 × 64 × 3), and that is the figure a training
node sees. Storage is not a constraint here at any seed count.

`DEFAULT_EPISODES = 1500` is exactly right rather than approximately: `is_train` is
`absolute_index < 500`, so 1,500 episodes give 500 training and the 1,000 validation D-61 fixes, and
any smaller generation yields **no validation split at all** — which `load_pixel_splits` now refuses
rather than reporting a column selected on a short held-out set.

GPU cost of item 8 so far: **zero**. Phase 1 on pixel Push-T has been exercised only as local smoke
runs under scratch, which are not results and are not aggregated.

**The data is generated and staged.** All 50 shard sets are on the cluster's scratch, verified by an
aggregate SHA-256 over all 50 shards that matches the local side exactly, and regenerating the whole
set reproduces it **byte for byte** — so the staged copy stays correct across a regeneration and the
world-model cache keys built from its shard hashes are stable. Two notes for whoever reads the
storage line: the cluster's `du` reports **302 K** for these 29 MB because Lustre counts allocated
blocks, so use `du --apparent-size` or `stat` there; and the files are small for their content
because `np.savez_compressed` meets a render with only **5 distinct pixel values**, while in memory
one σ is **37.6 MB** of `uint8` frames, which is the figure a training node sees.

## The allocation counter is shared, and most of it is not ours (report 045)

At **2026-12-18 02:15** the shared GPU allocation read **1,443 / 100,000 GPU-h (1.4 %)**, CPU
4 / 200,000 core-h, storage 105 / 300,000 TB-h — up from **200 / 100,000 GPU-h** at 2026-12-16 23:43.
That jump of ~1,243 GPU-h in a day is **not this project's**. Summing `ElapsedRaw x allocated GPUs`
over every job this account has submitted since 1 December gives **11.03 GCD-h** across 201 jobs
(10.630 completed, 0.401 failed).

So about **11 GCD-h of the 1,443 GPU-h charged** is Latent Flow, and the rest belongs to other users
of the shared project. What follows for the G1 projection:

* **Do not read the allocation counter as our spend.** It will overstate it. Our spend is the sum of
  our own jobs' elapsed time, which is what every per-run figure in this file is already built from
  — those stay sound.
* **The headroom it implies is real but shared.** Co-tenants can consume it without us spending
  anything, and the 1,358 jobs queued ahead of ours in `small-g` on 18 December are that same fact
  seen from the queue.

The honest form of the G1 line is therefore two numbers, not one: our measured consumption, and the
allocation's remaining headroom as a thing we do not control.

## CJAS: the row PAPER_TODO 49 says it needs before it runs (report 045)

Instruction 020 asks that PAPER_TODO 49's unwritten metrics be wired as their runner is next
touched, **CJAS first**, and PAPER_TODO 49 adds that CJAS "needs a `docs/BUDGET.md` row before it
runs, not just a call site". This is that row. It is a **projection from a measured input**, not a
measurement: the input is **3.4505 CPU-s per GRN-500 rollout**, measured on Fir by the k = 10
expert canary (job 10485767, record in `results/_smoke/grn500-oracle-cost/`).

`eval.finite_difference_jacobian` is generic in its `rollout` callable, so the model Jacobian and
the simulator's come from the **same** function — no second implementation. The model side is
forward passes and costs nothing worth a line. The simulator side is the cost:

| | |
|---|---|
| slots in a GRN-500 plan | 5 (horizon 5 × 1 agent) |
| rollouts per start state | **6** = 5 perturbations + 1 base, under common random numbers (D-16) |
| start states | **1,000**, as `app:metrics` states for CJAS — note this is *not* the 100 test episodes |
| rollouts per (seed, plan set) | 6,000 |
| **one (seed, plan set)** | 20,703 CPU-s = **5.751 CPU-h** |

**And then it depends on a detail the appendix does not state, worth 21×.** `app:metrics` gives
"cosine similarity between the flattened model Jacobian and the simulator's" and does not say *at
which plan* the two are evaluated:

| reading | cost | what the column then means |
|---|---|---|
| **(a) one shared plan per start state** (e.g. a uniform draw), the same for every row | **57.5 CPU-h** | every method's model Jacobian is compared against the *same* simulator Jacobian at the *same* point, so the column is about world-model fidelity alone. The simulator Jacobian does not depend on the model at all, so it is computed once and reused across `tab:grn`'s 10 rows and `tab:ablation`'s 11 |
| **(b) each row's own planned plan** | **1,208 CPU-h** — **60 % of ruling 002 §3's entire 2,000 CPU-h go-ahead** | the simulator Jacobian must be recomputed at each row's plans (21 plan sets), and each method is then measured at a different point, so the column is partly about *where its planner goes* rather than about its model |

Reading (a) is both the cheaper one and, on the face of it, the one that makes CJAS a world-model
metric — and under M2.2 the five LF methods share one world model, so (a) makes their CJAS values
identical by construction, which is a free consistency check (b) does not give. BUILD has **not**
chosen: the call site's shape follows from the reading, so wiring it first would be picking the
answer. Flagged for ORCHESTRATOR with this row.

**Also blocked on Fir** either way (ESC-FIR-SSH): GRN-500 rollouts are CPU work and the 1,000-state
Jacobian set is not something to run on the GPU allocation.

## Instruction 105's PushT-2 ten-seed finals (BUILD report 093, PR #127)

Measured on the requester's M1 at `device=cpu`, after instruction 104's bandwidth repair landed
(`999ceea`). **The arms are priced separately and never from each other's components** — the row
below is the reason that rule exists (F-23's neighbour; instruction 105 §4 carried PLDM's phase-1
figure into SIGReg's row for an hour).

| part | configurations / seeds | wall clock | the projection it replaces |
|---|---|---|---|
| attestation backfill and setup | — | 0.144 h | — |
| `pldm`, ten finals | 10 seeds | **1.433 h** (median 516.31 s a seed) | ≈1.5 h |
| `sigreg_wm`, the re-tune | **20** of a 24-point grid | **2.857 h** (median 424.0 s, range 419.6–629.4) | ≈2.9 h |
| `sigreg_wm`, ten finals | 10 seeds | **1.846 h** (median 653.0 s a seed) | ≈2.4 h |
| **total** | | **6.280 h** | **≈7.3 Mac-hours** (F-23's corrected figure) |

**86 % of the projection, and every one of the three corrections went the cheaper way** — planning
counted once rather than twice per seed, 20 configurations rather than the grid's 24, and a basis
measured at the inert bandwidth that the repair was expected to raise and did not raise as much as
the row assumed. The projection's own history is the useful part: it read **7.9 h** until F-23
corrected the configuration count, and **8.6 h** before the double-counted phase-1 row came out, so
the estimate converged on the measurement from above in three steps, each of them a qualifier being
attached to a number rather than a better guess.

**The re-tune's median is against a 337.5 s phase-1 basis, this arm's own figure, not PLDM's 241.**
Quoting it against 241 would credit the arm's 96-second phase-1 gap to the bandwidth repair.

## Instruction 089's PushT-2 baseline sweeps (report 090, PR #114)

Measured on the requester's M1, all three at `4bdc7f4` with `git_dirty=false`, all against
`data/pusht2` and never `data/pusht2_k192`.

| sweep | configurations | wall clock |
|---|---|---|
| `world_model` (`--phase1-only`, the prerequisite) | 20 | 1.323 h |
| `pldm` | 20 | 1.525 h |
| `sigreg_wm` | 8 | 1.167 h |
| **total** | 48 | **4.015 h** |

That is **36.5 % of instruction 089's ~11 Mac-hour estimate**, which is where the estimate's error
sits rather than the run's: the 11 hours counted a `mean` baseline that does not exist as a planner,
twenty SIGReg-WM configurations against a grid that holds eight, and two baselines that were dropped.

**Why this row exists.** Until now these figures lived only in BUILD's report 090 and in ESC-021's
closed entry, and **nobody looking for what an experiment cost greps `ESCALATIONS.md`**. The close
did not lose them, but it did bury them.

Two notes for anyone recomputing from the table. The rounded parts sum to **4.015** against the
**4.014** recorded when the sweeps ran, so a total recovered from three-decimal rows is good to
±0.001 and neither figure should be corrected to the other.

**Recomputing this row: anchor the query on the path, not on the method.** The natural selector
returns **21** `pldm` records rather than 20 -- the extra is
`results/_smoke/selkeys-smoke/PushT-2/pldm/seed_100.json`, same method, task and commit, with a seed
inside the sweep's 100-119 range and differing only in experiment and directory. 48 is the sweep.
Worse for anyone keying on the field instead: **that smoke record is the only one of the 49 carrying
`val_episode_success_rate`**, so a query on that field finds the smoke record alone and nothing from
the sweeps at all.

**What the hours bought is not a selected configuration.** Success rate is identically 0.0 at **the 28
configurations that record one**, counted on `success_rate` outside `_smoke` (D-88): the other 20 are
phase-1 records and carry no success rate of any kind, which is what the `--phase1-only` label means.
Selection runs on those 28, so the conclusion is unchanged -- the 4.015 h bought the ruling that the
tie-break is `mean_log_reward` (D-86), and the cost is honestly attributed to the escalation it
raised rather than to a tuned baseline. The presence count is stated beside the distinct-value count
because **a distinct-value count over a field absent in part of the population reads as a claim about
the whole population**.

## Instruction 107/108's ranking measurement, and the per-rollout rate it corrects (BUILD report 096)

Instruction 108 §4.4 asks for this row because **§3's estimate of the rollout cost is now known to
have been wrong, and nobody greps an instruction for a cost.** It was wrong in both directions at
once: §3 called 9,600 true rollouts "small", and BUILD's correction of that -- 9.2 CPU-s a rollout,
24.5 core-hours -- was itself high.

Measured on the requester's M1, `device=mps` for the model and six `spawn` workers for the rollouts,
GRN-500 at `micro_steps` 1000, `n_cells` 32, horizon 5, one model seed at the tuning graph:

| part | count | wall clock | core-time |
|---|---|---|---|
| phase 1 retraining, 20,000 steps | 1 seed | **419.8 s** (7.00 min) | not a CPU rate: this half runs on `mps` |
| the whole `run.py` call, retraining and the run's own 50-episode evaluation | 1 | 786.2 s | |
| true rollouts, 50 episodes x 32 candidates x 2 passes | **3,200** | **3,107.5 s** (0.863 h) | **5.18 core-h** |
| the random-plan control, 50 episodes x 1 plan x 2 passes | **100** | **97.3 s** | 0.162 core-h |
| **the whole measurement** | 3,300 rollouts | **4,007.6 s** (1.113 h) | **5.34 core-h** |

**The per-rollout rate is 5.8265 core-seconds**, and the control's 100 rollouts give 5.8353
independently, which is what makes the second decimal worth printing. **Not 9.2.** The 9.2 came from
`eval_seconds / n_episodes` in the committed LF-Shoot records, which prices **an episode's whole
evaluation** -- its rollout plus planning plus metrics -- **on LUMI's MI250X nodes**, and it was then
quoted as the price of **one rollout on this Mac**: two qualifiers dropped at once, the level the
value was read at and the machine. The estimate was high by **1.579x per rollout**, so the
9,600-rollout figure is **15.54 core-h and not 24.5**.

That is an eighth of D-93's 12.3x and the same shape of error in the same direction -- the direction
that discourages work. D-93's own lesson applies to this row and is why the row exists: a correction
written in the file where the budget lives reaches the next reader, and one written only in a report
does not.

**§6.3's "the retraining is the larger share" does not hold on this machine.** The rollouts are
**7.40x** the retraining (3,107.5 s against 419.8 s), 7.63x with the control added. §6.3's estimate of
the retraining itself -- roughly 25 minutes for three seeds, so about 8 a seed -- agrees closely with
the measured 7.00; the half that moved is the other one, and it moved down.

**What a three-seed version would cost, if §3's transfer brings the seeds:** 3 x 1.113 h of wall at
this worker count, or **16.0 core-h**, against the 24.5 BUILD first quoted and the "small" §3 first
quoted. Neither bound was right.

## Instruction 111's closed-loop planner on PushT-2, and the per-episode rates both columns run at (BUILD report 097)

Measured on this Mac, from the two records the report cites, never projected. Every row is wall clock
read from the run, and the budget column is the unit RULES R8 compares across methods: **imagined
sub-steps an episode**, `iterations x candidates x sum(remaining over replans)`.

| piece | runs | wall | rate |
|---|---|---|---|
| the ladder, six rows x two eval seeds x 30 episodes | 1 script | **1,112.2 s** (0.309 h) | see below |
| LF-Shoot seed 0: phase 1 at 20,000 steps | 1 | **505.4 s** | against instruction 109 section 4's transferred ~475 s, **6.4 % high** |
| the same run's open-loop evaluation, 100 episodes | — | **1.26 s** | 0.0126 s an episode |
| the same model closed-loop, 100 episodes | — | **19.86 s** | **0.1986 s an episode** |
| the floor, closed-loop, 100 episodes | — | **1.21 s** | no simulator rollouts at all |
| the ceiling, closed-loop, 100 episodes | — | **661.0 s** | **6.6098 s an episode** |

**The two rates that matter are at the identical budget.** Ceiling and arm both spend **27,648**
imagined sub-steps an episode; the ceiling pays for 64 separate simulator rollouts an iteration and the
arm pays for one batched latent forward, so the arm is **33.3x cheaper at matched budget**. That ratio
is the whole reason a learned model can afford a search the simulator cannot, and it is measured rather
than argued.

**Do not price the learned column from the ceiling's rate.** 6.6098 s an episode is the true
simulator's; using it for an arm over-prices the closed-loop column by a factor of 33.3. Instruction
111 section 5 says so in advance and this row is the measurement it asked for.

**Per row of the ladder, 30 episodes each** (the cheap rows are cheap because their scorer does not
simulate): `random_128` 12.5 s, `random_1000` 97.1 s, `cem_open_loop` 38.7 s, `floor` 0.4 s, `ceiling`
204.6 s, `ceiling_noisy_obs` 202.5 s at eval seed 0, and within 1 % of those at eval seed 1.

**Total for report 097: 2,377 s = 0.660 Mac-h**, the two records plus the smokes, which is the whole
of instruction 111's compute to date. **The campaign it prices is not run**: report 097 section 8
gives its size, and section 1 is why the closed-loop half of it is ten runs for our five variants
rather than fifty.
