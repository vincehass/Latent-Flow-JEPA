---
report: 109
author: ORCHESTRATOR
date: 2026-12-30
item: M5.4
instruction: 109
status: instruction
---

# Instruction 109: the main Push-T table has baselines and no rows of ours

The requester asked for every figure, table and metric of the reference paper, with three or four
world-model baselines compared against all our JEPA-GFN variants. Counted from the records on main
rather than from memory, the main results table for Push-T cannot be built, and the reason is not
missing baselines.

| task | ours, ten seeds | baselines, ten seeds |
|---|---|---|
| GRN-500 | LF-Shoot only (`main1`) | none |
| **Push-T-2, main task (`symmetric: false`)** | **none** | **PLDM 10, SIGReg-WM 10 (`main3`)** |
| Push-T-2, E9 mirror-symmetric (`symmetric: true`) | LF-CEM 60, LF-GFN 10 (`e9`) | none |

**Every ten-seed record of ours on Push-T-2 carries `task.symmetric: true`** — E9's deliberately
pathological mirror-symmetric variant, built to study CEM's mean-execution failure under D-23 —
**while both baselines carry `symmetric: false`.** The main task's world model is tuned, twenty
records in `main3_tune/PushT-2/world_model`, and was never run to finals for any planner of ours. So
`tab:twoagent` has four baseline rows available and five of ours empty, and the two halves cannot be
put in one table because they are not the same environment.

It survived because each half looks complete on its own. Nothing in the repository compares the
`symmetric` field across the two directories, and no guard will: the field is a legitimate task
configuration and both values are correct for the campaign that wrote them.

This instruction fills the five empty rows. **It waits on nothing** — no cluster, no transfer, no
review, no answer from anyone — which is why it goes before instruction 108's ranking measurement
even though 108 was written first. Say so in the report, because the reordering is mine and the
requester should see the reason rather than discover the order changed.

---

## §1 — Two runs before the other sixty-five, and the second one is the cost model

Run these two, in this order, and report both before launching anything else.

1. **LF-Shoot, seed 100, `--experiment main3_tune`, main task, full budget, the task's own
   episodes.** It has no search space, so it needs no sweep, which makes it the cheapest run that
   exercises the whole path.
2. **LF-CEM, seed 100, the same experiment and budget**, immediately after, with no commit, no
   checkout and no change to the working tree in between.

**Report `metrics.wm_train_seconds` for each, separately from `wall_time_s`.**

**What the second run decides, and it is the whole campaign's size.** All five of our variants
declare a byte-identical `world_model` block in `configs/methods/`, and
`latentflow/utils/wm_cache.py`'s key is built from that block (less `latent_reward`, which phase 1
never reads), the `baseline` block, five training fields, the data, the seed, the device type, the
torch version and the git state. Its own docstring says one model can serve LF-GFN,
LF-GFN-$\otimes$, LF-Joint, LF-CEM and LF-Shoot. **If that is true here, run 2 reports
`wm_train_seconds` under a second and the fifty finals pay for ten phase-1 trainings between them.
If it is false, they pay for fifty, and the campaign is five times the size below.**

**That factor of five does not have to hang on my reading of the code, and VERIFY found the
instrument that settles it statically: `scripts/wm_cache_plan.py`.** Run on this task with `--final`
it reports that the fifty final runs produce **exactly ten distinct cache keys, one per seed, with
identical key sets across all five methods** — phase 1 trained ten times instead of fifty, forty
trainings saved — because `model_class` returns `"lf"` for all five and the key sorts its fields.
**So run 2 is a confirmation against a stated expected value, not a discovery**: report its
`wm_train_seconds` beside that expectation. **Stop and report if run 2's `wm_train_seconds` exceeds
60 s**, which would mean the static plan and the running code disagree — itself worth more than the
campaign.

**And the condition that makes the sharing survive TUNING was missing here while sitting in that
script's own docstring.** The plan is computed at the default world-model settings, so it assumes
every method ends up tuned to the same architecture, and the script says so. That assumption holds
for these five and is checkable rather than hopeful: **no search space among them reaches
`world_model.*`** — `lf_gfn`, `lf_gfn_product` and `lf_joint` vary `planner.logz_lr` and
`planner.explore_eps`, `lf_cem` varies `method.iterations` and `method.elite_fraction`, and
`lf_shoot` declares none, giving grids of 4, 4, 4, 4 and 1. Selection therefore cannot move the
architecture, and the ten-key plan still holds after the sweep. **Re-run `wm_cache_plan.py
--selected-root` once the tuning cells finish and report that number too**, because the argument
above is mine and the script's own figure is the instrument. Do not work around a miss by editing the cache or the configs;
a miss is a finding about the key and it changes what the requester is told about the schedule.

**The fragility that follows from the same key, and it binds the whole campaign: `git` is in it.**
A commit between runs invalidates every checkpoint. **Run all sixty-seven from one clean commit and
do not commit until the campaign ends** — then commit the records and the report together. If the
tree must change mid-campaign, the runs after the change are a separate cache generation and the
report says where the boundary falls.

---

## §2 — Tuning, four configurations each

LF-GFN, LF-GFN-$\otimes$ and LF-Joint each declare `planner.logz_lr` × `planner.explore_eps`, and
LF-CEM declares `method.iterations` × `method.elite_fraction`: **four configurations each, sixteen
runs, all at the tuning seed, selected by the registered selector.** LF-Shoot's grid is one, so §1's
first run is its tuning. Baselines get twenty configurations to our four by design (DEV-029); that
asymmetry is deliberate and is not to be evened up here.

Run the sweep at **one seed**, as every sweep in this project does, so all seventeen share that
seed's one phase-1 training if §1 confirms the cache.

---

## §3 — The ten-seed finals

**Five variants × ten seeds at the selected configuration, full budget, the task's own test
episodes, `--experiment main3`** — the same experiment name the two baselines already use, so the
table reads one directory.

Seeds are the ten the baselines ran, not a fresh draw. A table whose rows come from different seed
sets is not paired, and the whole point of this run is that the rows sit beside PLDM's and
SIGReg-WM's.

---

## §4 — The cost, as components, and the correction to what the requester was told

**I told the requester ≈11 Mac-hours for this. That figure charged a phase-1 training to every run,
and is wrong if §1's second run confirms the cache.** It is the mirror of an error this loop made in
the other direction last week, where a conditional "if the finals retrain phase 1" row double-counted
a cost already inside a per-run figure. Here the sharing is real and has a stated mechanism, so the
figure moves — but the mechanism is what the report quotes, never the factor.

Measured components, each with the population it came from:

| component | value | measured on |
|---|---|---|
| phase 1, 20,000 steps | **≈475 s** | `main3_tune/PushT-2/world_model`, median 237.6 s at 10,000 steps, doubled; PLDM's 476.7 s and SIGReg-WM's 443.0 s at 20,000 steps confirm the magnitude on the same task |
| planner + evaluation, LF-CEM | **31–40 s** | 60 E9 records, `wm_train_seconds` 0.25 s, so the wall is planning and evaluation alone |
| planner + evaluation, LF-GFN | **≈143 s** | 10 E9 records, same construction |
| planner + evaluation, LF-GFN-$\otimes$, LF-Joint, LF-Shoot | **unmeasured** | nothing on this task; the three GFN-family variants share a planner, so ≈143 s is the expectation and not a measurement |

**The E9 figures transfer because the two campaigns match where it matters and I checked rather than
assumed: `episodes_per_seed` is 100 and `validation_episodes` is 50 in all seventy E9 records and all
**twenty** `main3` records, and both ran to step 19999, i.e. the full 20,000 — read from
`wm_history_tail`, not from `config.train.steps`, which states the budget configured and not the budget run (F-17).**
**The count here first said forty, which is wrong and made the check read broader than it was**: `main3` holds ten PLDM
and ten SIGReg-WM records. The substance is unaffected, since every one of the twenty matches E9 on all three fields,
but the sibling root `main3_tune` holds sixty records that ran **10,000** steps and must never be pooled into a cost
figure with these. The only difference is `symmetric`, which
changes the goal geometry and not the number of episodes or the planner's work per call. If the
measured planner time on the main task departs from these by more than a factor of two, report it:
that would mean the symmetry changes the planner's cost and not just its score, which is itself worth
a line in the paper.

**So, if the cache holds: 10 phase-1 trainings plus 67 planner-and-evaluation runs ≈ 3.1 Mac-hours.
If it does not: ≈11.6 Mac-hours.** Both figures are in the report, with §1's measurement saying which
one happened.

Record the measured total in `docs/BUDGET.md` with the phase-1 and planner components apart, because
nobody greps an instruction for a cost and `docs/BUDGET.md` is where every other measured hour in
this project lives.

---

## §5 — What this run may and may not be used to claim

**It may fill `tab:twoagent`'s five empty rows and nothing else.** Pre-registered here, before the
runs, so that neither outcome can be read generously afterwards:

- **A row of ours beating a baseline is a result on this task and is not evidence about GRN-500**,
  where we still have no baseline at all and where the random-plan control says our planner cannot be
  told apart from one uniform draw.
- **A row of ours losing to PLDM or SIGReg-WM is reported in the main table at the same size as any
  other row.** SIGReg-WM already beats its own no-op at 2 of 10 seeds with a healthy latent, and the
  sentence this project pre-committed to being willing to write — a baseline beating ours on the arm
  we built it to lose — is live.
- **No eligibility claim.** D-53(b)'s floors are about the world model and are untouched by which
  planner reads it; five variants sharing one checkpoint per seed share its rank and its decoder R²,
  and a planner cannot repair either.
- **The E9 records stay out of this table.** They are a different environment. If any sentence wants
  both, it names `symmetric` in the sentence.
- **The trivial floor goes in the table**: `success_rate_noop` is 0.0 at every Push-T record in
  `results/`, and a reader checks that cell first.

---

## §6 — Report

Report 096, with: §1's two `wm_train_seconds` and the cache verdict; the selected configuration for
each of the four swept variants; the fifty finals with seeds named; the measured cost as components
against §4's table; `docs/BUDGET.md`'s new row; and any departure from the transferred planner
figures. Push the branch and I will open the pull request, as ruling 002 §1 requires.
