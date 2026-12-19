---
role: BUILD
report: 060
date: 2026-12-19
item: "Instruction 020 item 7 (M3.4) — `tab:ablation`'s Diversity column, and the ceiling it saturates against"
status: done
branch: build/034-1-esc016-probe
pr: ""
commit: c09c912
instruction: reports/orchestrator/2026-12-16_020_instruction.md
tests: "2035 passed, 4 deselected (full suite, 761.28s)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "-"
results_written: []
deviations: []
decisions_used: []
escalate: false
blockers: [ESC-016]
---

# `tab:ablation`'s Diversity column, and what 1,000 samples can say

## 1. What this item needed and what was in the way

Item 7 is M3.4, the GRN-500 ablations. Its runs are blocked on item 4 being merged, but the
**metric wiring is a prerequisite that needs no runs**, and `scripts/make_tables.py` was still
reporting the Diversity column as

    "trajectory_diversity": "M3.4 (eval.trajectory_diversity exists; run.py does not record it)"

— the function was written, nothing called it, and the column would have stayed `\TBD` after item
7's runs finished. That is the gap this closes.

`tab:ablation`'s eleven rows are all LF-GFN variants (`lf_gfn`, `lf_no_partition`, the five
`abl_lambda*`, `abl_no_vc`, `abl_no_target`, `abl_entropy_on`, `abl_entropy_off`), which settles a
cost worry I had carried into this item: `app:metrics` asks for "1,000 samples from the planner",
and for a CEM row that would be 1,000 full searches. **No row is a CEM row**, so the 1,000 samples
are one batched `planner.sample(z0, n_samples=1000)` call. Measured: **0.038 s per episode, 3.8 s
for 100 episodes.** The column is effectively free.

## 2. What was wired

`latentflow/eval/metrics.py` gains `trajectory_diversity_report`, which is **strictly additive** —
it calls the pre-registered `trajectory_diversity` and does not alter it — and returns the value
plus `trajectory_diversity_distinct`, `_ceiling`, `_n_samples` and `_at_ceiling`.

`scripts/run.py`'s GRN block draws 1,000 plans per evaluation episode, computes the report per
episode, and **averages over episodes rather than pooling across them**. Pooling would put the
plans of different start states into one entropy and so measure the planner's stochasticity *plus*
the variation between start states, where `app:metrics`'s quantity is the first alone. The guard is
`planner is not None and hasattr(planner, "sample")`, so the shooting and CEM arms the GRN block
also runs skip it rather than paying for 1,000 searches.

`scripts/make_tables.py`'s `METRIC_SOURCES` entry becomes `"runner"`, and
`latentflow/eval/metrics.py` joins `METRIC_WRITERS` in `tests/test_make_tables.py` for the same
reason `maze2d.py` and `pusht2.py` are on it: the returned dict names the keys and `run.py` splats
them. After the change the Diversity column no longer appears in `make_tables.py`'s
"columns no runner writes yet" list.

## 3. The finding: the column saturates, and the number does not say so

**A plug-in entropy of `n` samples cannot exceed `ln n`.** `app:metrics` fixes `n` at 1,000, so the
column is capped at **6.9078 nats** however diverse the planner is. GRN-500's first three
sub-actions range over `501^3` values, so a **uniform** policy's true entropy is
`3 ln 501 = 18.65` nats.

Measured, 1,000 samples, each of the first three sub-actions uniform over `k` values:

| `k` | true entropy `3 ln k` | measured | distinct / 1000 |
|---|---|---|---|
| 2 | 2.0794 | 2.0732 | 8 |
| 3 | 3.2958 | 3.2843 | 27 |
| 5 | 4.8283 | 4.7530 | 125 |
| 10 | 6.9078 | 6.3119 | 624 |
| 20 | 8.9872 | 6.8123 | 933 |
| 50 | 11.7361 | 6.8967 | 992 |
| 100 | 13.8155 | 6.9064 | 999 |
| **501 (GRN-500)** | **18.6498** | **6.9078** | **1000** |

So the estimator tracks the truth up to about 5 nats and is saturated above about 9. `k=100` and
`k=501` are more than four nats apart in truth and land within 0.01 of each other.

**This is not a bug and not a reason to change the metric**, which is pre-registered; changing it
would be E-5. It is also not as bad as it first looks, because the column's job in `tab:ablation`
is to catch a planner that has **collapsed**, and a collapsed planner reads low — exactly the
regime where the estimator is accurate (`k=1` reads 0.0000, `k=2` reads 2.0732 against 2.0794).
What the column cannot do is **order two healthy planners**, and nothing in the number itself says
which regime it is in.

That last part is what the flags are for. `trajectory_diversity_distinct` is how many of the 1,000
sampled prefixes were unique; at `distinct == 1000` every sample was unique, the value **is**
`ln 1000` exactly, and it is a **lower bound rather than a measurement**. This is the same
distinction, for the same reason, as E5's float32-resolution marker (VERIFY 054 note 1) and its
sampled-estimator caret: a number sitting at the arithmetic's resolution must not be read as a
measurement. `PAPER_TODO` row 71 carries the disclosure.

I note the first number I saw this session — an untrained policy reading **6.9078** — looked like a
healthy diversity measurement and is in fact the largest number the protocol's sample size can
produce. A reader of `tab:ablation` would have had no way to tell.

## 4. Tests, and the sabotages

`tests/test_diversity_wiring.py`, 12 tests. Full suite: **2035 passed, 4 deselected in 761.28s** (2023 before this item).

Four sabotages, each against the property it is supposed to protect.

**1 — the ceiling reads the action space instead of the sample count**
(`ceiling = float(np.log(501 ** n_subactions))`):

```
E             Expected: 2.302585092994046 ± 2.3e-06
tests/test_diversity_wiring.py:48: AssertionError
FAILED tests/test_diversity_wiring.py::test_the_ceiling_is_the_log_of_the_sample_count_not_of_the_action_space
1 failed, 11 passed in 0.06s
```

**2 — `distinct` counts sub-action values instead of whole prefixes**
(`len(np.unique(flat))` for `len(np.unique(flat, axis=0))`). **This one first exposed a weak test
of mine.** It was caught, but by `test_a_uniform_GRN_policy_measures_the_ceiling_and_is_flagged` —
while the test written specifically for the property,
`test_distinct_counts_whole_prefixes_not_sub_actions`, **passed**. Its example was
`[[0,0,0],[0,0,1],[0,0,0]]`, which has 2 distinct prefixes *and* 2 distinct values, so the
sabotaged code produced the expected answer by coincidence. I replaced the example with a
permutation — `[[0,1,2],[2,1,0],[0,1,2]]`, which has 2 prefixes but 3 values — and added an
assertion that the example discriminates, so a later edit cannot quietly make it coincidental
again. Re-sabotaged:

```
FAILED tests/test_diversity_wiring.py::test_a_uniform_GRN_policy_measures_the_ceiling_and_is_flagged
FAILED tests/test_diversity_wiring.py::test_distinct_counts_whole_prefixes_not_sub_actions
2 failed, 10 passed in 0.06s
```

This is the fifth time this session a test has asserted a proxy cheaper to write than the property
(reports 052, 055, 056, 059). The shape is the same every time, and here it was specifically an
**example too small to tell two readings apart**.

**3 — the mean carries the value and drops the flags**
(`diversity = {"trajectory_diversity": ...}` for the dict comprehension over every key):

```
tests/test_diversity_wiring.py:152: AssertionError
FAILED tests/test_diversity_wiring.py::test_run_py_records_every_flag_and_not_only_the_value
1 failed, 11 passed in 0.07s
```

**4 — all episodes' plans pooled into one entropy** instead of per-episode then averaged:

```
tests/test_diversity_wiring.py:148: AssertionError
FAILED tests/test_diversity_wiring.py::test_run_py_averages_the_report_over_episodes_rather_than_pooling
1 failed, 11 passed in 0.07s
```

Sabotage 4's test parses the block with `ast` and requires the single
`trajectory_diversity_report` call to sit **inside** a `for` loop, because asserting on the source
text alone would not distinguish per-episode from pooled. Its helper also searches for the closing
marker **after** the opening one: `stage("writing the result")` appears in the maze and PushT-2
blocks too, and my first version used a bare `.index`, so the slice ran backwards and three tests
passed vacuously. Fixed before the sabotages were run, and the helper now asserts the block was
actually found.

## 5. The end-to-end smoke

GRN-500's data is cluster-side and not present locally, so I generated a **40-gene stand-in**
(2,400 uniform plans, graph seed 0, ~15 min on one core) purely to drive the run path. The first
attempt at 400 plans was refused by the compositional split -- `only 374 of the shards' plans are
admissible under the compositional split, 1800 are needed` -- which is the split doing its job.

`lf_gfn`, 5 episodes, smoke budget:

```
[run +   14.6s] trajectory diversity: 4.4811 nats against a ceiling of 6.9078
                (357/1000 prefixes distinct; at the ceiling in 0% of episodes) in 0.2s
```

and all five keys reach the record (`results/_smoke/div/GRN-40/lf_gfn/seed_0.json`):

| key | value |
|---|---|
| `trajectory_diversity` | 4.481097312286932 |
| `trajectory_diversity_distinct` | 356.6 |
| `trajectory_diversity_ceiling` | 6.907755278982137 |
| `trajectory_diversity_n_samples` | 1000.0 |
| `trajectory_diversity_at_ceiling` | 0.0 |

This is worth more than a wiring check, because **the stand-in would censor a uniform policy too**:
41 actions give `3 ln 41 = 11.1407` nats, above the 6.9078 ceiling. The smoke-budget planner
nonetheless read 4.4811 with 357 of 1,000 prefixes distinct and 0% of episodes at the ceiling, so
that number is a real measurement of a concentrated policy and the flag is not simply firing on
everything. Distinguishing those two cases is the whole job of the flag.

The CEM guard was checked the same way: `--method lf_cem` on the same data emitted **no stage line
and no diversity keys at all**, so no CEM arm pays for 1,000 searches.

## 6. What is NOT claimed

- **No diversity number has been measured on a real GRN-500 run**, and none is claimed. §5's figure
  is a 40-gene stand-in at smoke budget; every number in §3 is the estimator driven directly on
  synthetic plan sets of known entropy, which is what the saturation claim is about.
- The saturation is a property of the pre-registered estimator at `n = 1000`, **not** of any
  method, and it says nothing about whether any ablation collapses.

## 7. Open, unchanged

`docs/PAPER_TODO.md` **row 7** is a third instance of the broken-pipe question raised in report 050
§7 (nine `docs/DECISIONS.md` rows) and again for `PAPER_TODO` rows 38–41: it renders as 12 table
cells because `R = exp(-||x_T-x*||^2)` is written with bare pipes. `git log -L` attributes it to
Vincent, 2026-12-13 (`f22e96e`), so I left it alone as before. My own row 65 has the same shape but
escapes its pipes as `\|` and renders as 4 cells; row 71 renders as 4. One answer covers all three
instances.

CJAS (M2.2) and CIPE (M2.3) are the two remaining `tab:ablation` metrics with an eval function and
no writer. CJAS stays blocked on my own open question about its call site (shared plan vs
per-method plan, 57.5 vs 1,208 CPU-h); their `METRIC_SOURCES` strings are deliberately untouched.
