---
role: BUILD
report: 080
date: 2026-12-27
item: "Report 065 §7: D-71's rollout decoder term probed on configurations 7, 16 and 19"
status: done
branch: build/065-decode-rollout-probe
pr: ""
commit: a946e5f
instruction: reports/orchestrator/2026-12-27_065_report_decode-rollout-term.md
tests: "114 passed (test_decode_rollout, test_rollout_bar, test_probe_overrides, test_configs)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: ["results/_smoke/esc016_decode_rollout_fullbudget/decode_rollout_eta{1.0,10.0}/GRN-500/world_model/seed_{107,116,119}.json", "results/_smoke/esc016_decode_rollout/... (the half-budget six, kept, not read)"]
deviations: [DEV-021]
decisions_used: [D-71, D-53 cited, D-55 cited, D-56 cited, D-64 cited, D-21 default]
escalate: false
blockers: [ESC-016]
---

# BUILD report 080 — ESC-016's fourth lever, and the first six runs that did not test it

## 1. Outcome

**ESC-016's fourth and last pre-specified lever has missed, and the probe had to be run twice.**
The first six runs trained 10,000 steps rather than 20,000 --- D-21's half budget, which
`scripts/run.py` applies to any run carrying a `tune.config_index`, and applies *after* any
`--wm-steps` override --- so they could not be read against DEV-021's rule at all (§2). The six
full-budget runs that replaced them clear **0 of 4 limbs in 0 of 6 runs**. D-71's diagnosis is
nonetheless **confirmed on its own axis**: the rollout read-out rises at all three configurations,
from two negative controls, which is a term reaching a quantity nothing had trained. It buys that by
driving decoder R² from 0.28, 0.21 and 0.16 down to **negative at every configuration** at the
stronger setting (§4). The best rollout anywhere is 0.1453 against a bar of 0.3, in the run whose
decoder R² is −0.0138 against a floor of 0.5.

## 2. The first six runs were at half budget, and the record did not say so

The probe ran twice. **The first six runs are not a test of D-71** and the reason is one override
report 065 §7 does not mention and `scripts/run.py` applies by design.

A run with `tune.config_index` set is a tuning run, and D-21 gives a tuning run **half budget in
steps**. `scripts/run.py:1039` applies that fraction **after** any `--wm-steps` override, with the
comment saying why --- "so that a pilot's budget is halved too rather than ignored". So the obvious
command line for a probe at a sampled configuration trains 10,000 steps, and no flag on the runner
changes it. DEV-021's rule requires **all four limbs at full budget**, which is D-55; a half-budget
record cannot be read against it at all.

**What distinguishes the two sets is `protocol.tuning_budget_fraction=1.0`**, which is how report
041's decode_online probe reached full budget at the same three configurations. The pair, read from
the records rather than from either report:

| | `protocol.tuning_budget_fraction` | `extra.tune.wm_steps` | last step in `wm_history_tail` |
|---|---|---|---|
| report 041's `decode_online` probe, 9 records | 1.0 | 20,000 | **19,999** |
| this probe's first six | 0.5 | 10,000 | **9,999** |

### 2.1 The field that would have hidden it

**`config.train.steps` reads 20000 in all fifteen**, half-budget and full-budget alike. It is the
configured budget, not the budget run; the field that carries what ran is `extra.tune.wm_steps`, and
the evidence that it ran is `extra.wm_history_tail`'s last `step`. A reader comparing `train.steps`
across the two sets --- the obvious comparison, and the one I made first --- sees two probes at the
same budget.

I did not catch this from the record. I caught it from **wall time**: 266 s a run against the
7.88 minutes report 077 measured for a GRN-500 phase 1, which is 13.3 s per 1,000 steps against a
measured 23.628. A run that is twice as fast as its own task's measured rate has not found a
speed-up. The log line `phase 1: 10000 steps` was in the run's own output the whole time.

**The general form, and it is `PROTOCOL.md` item 15 one register up:** a record states the budget it
was *configured* with next to metrics produced at the budget it *ran*, and nothing in the record
says the two differ. The item's wording --- a test asserts the thing written, not the name it was
written from --- applies to a record read as evidence exactly as it does to a test.

## 3. What was run instead

Six runs under `esc016_decode_rollout_fullbudget/`, identical but for
`protocol.tuning_budget_fraction=1.0`. **The half-budget records are left exactly where they
landed.** They are honest records of a half-budget run, the directory name claims no budget, and
deleting a record because it answered a different question than intended is how a results tree stops
being a history. The report says which is which; nothing is overwritten and nothing is renamed.

## 4. What the six full-budget runs say

All six at `last_step = 19999`, `budget_fraction = 1.0`, `git_dirty = false`, commit `aa569a2`,
467--529 s each, 50 minutes for the set. Read with
`latentflow.utils.tuning.esc016_probe_violations`, which is report 069's conjunction of all four
limbs executed rather than restated --- no second implementation of the floor was written.

The η = 0 control is the existing full-budget record at each configuration
(`m1_probe_vcgamma10.0`, report 076), which is the same sampled configuration, the same incumbent
`vc_gamma = 10.0`, the same EMA and the same dataset, so the three columns are paired:

| configuration | metric | η = 0 | η = 1 | η = 10 |
|---|---|---|---|---|
| 7 (seed 107) | decoder R² | **0.2781** | 0.0494 | −0.0138 |
| | rollout R² | 0.0696 | 0.1270 | **0.1453** |
| | effective rank | 10.173 | 28.999 | 43.414 |
| | target rank | 33.680 | 30.678 | 6.605 |
| 16 (seed 116) | decoder R² | **0.2132** | 0.0662 | −0.0105 |
| | rollout R² | −0.0069 | **0.0464** | 0.0153 |
| | effective rank | 27.398 | 2.159 | 1.505 |
| | target rank | 52.226 | 6.682 | 1.189 |
| 19 (seed 119) | decoder R² | **0.1592** | 0.0166 | −0.0020 |
| | rollout R² | −0.0320 | **0.0855** | 0.0103 |
| | effective rank | 1.141 | 15.873 | 1.165 |
| | target rank | 2.058 | 9.261 | 1.233 |

**0 of 6 clear**, with two to four violations each; nothing is selected and no floor is lowered
(`PROTOCOL.md` §5.6).

### 4.1 The term does what D-71 said it would, on its own axis

D-71's diagnosis was that nothing in eq. (wmloss) trains the composition the reward consumes, and
**the probe confirms the diagnosis**: at η = 1 the rollout read-out rises at **all three**
configurations, by +0.0574, +0.0533 and +0.1175, and two of the three η = 0 controls were
**negative**, i.e. worse than predicting the validation mean. A term aimed at an untrained quantity
moved that quantity. That is the part of this result that is not a null.

### 4.2 And it buys that by spending the read-out it was supposed to help

Decoder R² falls at **every configuration and both strengths**, monotonically in η: 0.2781 → 0.0494
→ −0.0138, 0.2132 → 0.0662 → −0.0105, 0.1592 → 0.0166 → −0.0020. All three η = 10 values are
**negative**. So the two limbs now fail in opposite directions and the term moves them apart rather
than together: the best rollout anywhere is **0.1453 against a bar of 0.3**, and the configuration
that reaches it has a decoder R² of **−0.0138 against a floor of 0.5**.

The shared decoder is the mechanism and it is the term's own design. `D` is one linear map asked to
read out two different arguments --- `f_target(o_T)`, the encoding of the real end observation, and
`rollout(f(o_0), a)`, the predicted latent. The probe says those two demands are **competing**, not
complementary, at every strength tried. Whether a *separate* read-out for the rollout would avoid
the trade is a different term from D-71 and is not proposed here: instruction 034 §2 pre-specified
this one, it is the last of the four pre-specified levers, and inventing a fifth after seeing the
numbers is the selection DEV-021 §3 was written to prevent.

### 4.3 One thing the rank limbs could not have caught, which is why the floor is a conjunction

At configuration 7, η = 10, the effective rank is **43.414** --- more than three times the 12.8
floor, and four times the η = 0 control's 10.173 --- while decoder R² is **−0.0138**. A latent can
be high-rank and carry nothing the read-out can use. Had DEV-021's rule been left as I would have
read it, or as its first version stated it, the rank limbs alone would have passed this run.
`tab:collapse` is built on the rank limbs, and this is a measured case of rank rising while the
quantity the table exists to protect falls to zero. It is also, from the other side, a measured
vindication of D-53(b) being an **and**.

## 5. ESC-016 after this probe

The fourth and last pre-specified lever has been probed and missed. Across the four levers,
**0 of 21 full-budget GRN-500 world-model runs clear D-53** --- the original 20-configuration sweep
(report 032), `vc_gamma` (076), the EMA (078) and D-71 (here). The best decoder R² any lever has
reached is **0.4374**, D-64's, and report 041's exact least-squares ceiling on that same latent is
**0.4942**, already under the 0.5 floor, so more of that term cannot clear it either.

DEV-021 states what happens now: "On a miss the choice between selecting the best model with a
stated caveat and reporting the null returns to Vincent." That choice is the only thing outstanding
on ESC-016, and it is not BUILD's. I have appended the probe's outcome to ESC-016 as a dated fact
and have **not** changed its state, closed it or proposed a floor.

## 6. Checks

| check | result |
|---|---|
| full-budget records | 6, `last_step = 19999`, `budget_fraction = 1.0` in all six |
| provenance | `git_dirty=false`, commit `aa569a2` in all six |
| the override that reaches the run | `world_model.decode_rollout_eta` present at 1.0 / 10.0 in all six; `vc_gamma = 10.0` and each configuration's own EMA are the sampler's, unaltered |
| eligibility | `esc016_probe_violations`: **0 of 6 clear**, 2--4 violations each |
| η = 0 control | `m1_probe_vcgamma10.0` seeds 107/116/119, read from `origin/build/045-...` by `git show`, full budget, same configuration and dataset |
| the first six (half budget) | kept in place under `esc016_decode_rollout/`, 10,000 steps, not read against the rule |
| `pytest` | **114 passed** (`test_decode_rollout`, `test_rollout_bar`, `test_probe_overrides`, `test_configs`) |
| cost | 50 min for the full-budget six; 27 min already spent on the half-budget six |
| secret scan before the push, and a scan for the template's name | clean, both |

No new test was written, so instruction 031/032 §5's sabotage rule does not apply here: the code
this probe exercises arrived with `tests/test_decode_rollout.py` (9 tests) and
`tests/test_rollout_bar.py` (16), both already sabotaged by their authors in reports 065 §4 and
069 §3. What this report adds is runs, not code.

## 7. What I would do next, for ORCHESTRATOR to confirm

Instruction 073 §3.4 queues the γ = 0 arm --- 20 runs at seeds 0--9, ≈2.6 M1 wall-hours --- as the
only blocked item the M1 can clear while the clusters are shut, and it unblocks Figure 4,
`tab:ablation` and `tab:collapse` together. **One caution from §2 applies to it directly:** those 20
runs are at seeds 0--9 and so carry no `tune.config_index`, which means D-21's half budget does not
apply to them and `protocol.tuning_budget_fraction` is irrelevant --- but any *tuning*-seeded run
queued alongside them needs the override this report's first six lacked. That is the generalisable
piece: a probe at a sampled configuration is a tuning run until something says otherwise.

## 8. Escalations

None new. **ESC-016 is unchanged in state and now has its fourth lever's result.** The decision
DEV-021 returns to Vincent is the only outstanding item on it.
