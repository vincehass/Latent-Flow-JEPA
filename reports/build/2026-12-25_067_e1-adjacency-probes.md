---
role: BUILD
report: 067
date: 2026-12-25
item: "Instruction 020 item 10 (E1) — the adjacency probes, and three things the appendix does not say"
status: done
branch: build/020-10-e1-adjacency-probes
pr: ""
commit: 04521f3
instruction: reports/orchestrator/2026-12-16_020_instruction.md
tests: "2092 passed, 4 deselected in 799.03s"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "M4.3"
results_written: []
decisions_used: [D-35, D-78, D-79]
deviations: []
escalate: false
blockers: [ESC-020]
---

# E1's probes, and the three details `app:extra` leaves to whoever writes them

Instruction 040 §4.3 puts instruction 020's queue, minus D-78's cuts, after the two fix items.
Under D-78 item 10 loses E8 and E11 and keeps **E1 and E2** — which is not an accident of the cut:
D-78's own words are that they are "cheap, and they are the evidence that the partition does what
the paper says it does". `docs/EXPERIMENTS.md` marks both **M1**, so neither is behind ESC-020.

This branch builds **E1**. E2 is not in it.

## 1. Why this item and not another

Items 3, 4, 8 and 9's runs, and item 7's CJAS artifact, are all GPU or cluster work and so sit
behind ESC-020 (LUMI closed 23 December, no restoration date). Items 5, 6 and 12 are done — item 6
fully so only since D-78 cut the GRN-500-2A panel that was its last gap. Item 11 is cut. That
leaves item 10, and within it the half D-78 keeps.

E1 was also the last **unwired prediction input**: `scripts/prediction_verdicts.py` recorded P3 as
"no runner writes them". After this branch a runner does.

## 2. What the appendix fixes, and the three things it does not

`app:extra`'s E1 fixes the targets (in- and out-degree of the knocked-out gene; parent indicator per
candidate gene; hub status), the blocks (`z_int`, `z_s`, full `z`), the folds (5-fold over genes)
and the metrics (R² and AUROC). It does not define **hub status**, does not say **which latent** is
probed, and does not fix the probes' **regularisation**. All three are recorded in **D-79**.

### 2.1 A hub is out-degree, and `is_mr` is the other end of the graph

I was about to use `GRNGraph.is_mr` for hub status and checked what it means first. `is_mr` marks a
gene SERGIO gave a `rates` entry instead of regulators — a gene with **no parents**
(`latentflow/envs/grn.py:243-247`). That is a *source* node. A hub is a gene that regulates many
others, which is out-degree. The two are near-opposite properties, and a probe reading `is_mr`
would have measured a real graph property under the wrong name and reported it as hubness — the
kind of fault that produces a plausible number and no error.

A hub here is therefore **out-degree at or above the 90th percentile within the gene's own graph**.
`tests/test_e1_probes.py::test_a_hub_is_high_out_degree_not_a_master_regulator` holds the
distinction in place with a graph where gene 0 is a master regulator regulating nothing and gene 9
regulates eight genes while having a parent itself.

### 2.2 The latent probed is the rolled-out one

`rollout(encode(o_0), plan)`, not `encode(o_T)`. The predictor is where `z_int` is used and where
the InfoNCE gradient reaches the encoder, and it is the forward path CIPE and `latent_health`'s
`decoder_r2_rollout` already score. `encode(o_T)` would test the encoder against ground truth no
planner ever sees.

### 2.3 Fixed regularisation, identical across blocks

Ridge `alpha` by an inner CV inside each outer training split over a fixed grid; logistic L2 fixed
at 1e-3. **Identical across blocks**, because the comparison is paired and equal treatment is what
makes it fair.

## 3. The gene comes off the plan, never off the row

`gen_grn_data.enumerated_plan` writes `plan[0, 0] = gene + 1` for `--source singles` ("action g+1
knocks out gene g", action 0 being the no-op). So `genes_from_single_knockout_plans` recovers the
gene from the plan and refuses anything that is not exactly the `n_genes` single knockouts once
each.

This is deliberate and the smoke run shows why it had to be. On the generated data the rows come
out **in gene order**:

```
plan[0] = [1, 0, 0, 0, 0]   plan[-1] = [40, 0, 0, 0, 0]
genes (first 8): [0, 1, 2, 3, 4, 5, 6, 7] | covers all 40: True
```

A probe that assumed row `i` was gene `i` would agree with this data exactly and would be wrong the
moment the loader filtered or reordered a row — `GRNEndPointDataset` sorts and filters its stream,
and a batch iterator's order is its own. **The stand-in would not have caught it.** This is the same
class of fault as report 066's: an evaluation set's index read as its position in a stream.

## 4. What was measured, and what it is not

A smoke over the real loader, a real 40-gene graph and an **untrained** model:

```
graph: 80 edges | in-deg max 4 | out-deg max 6 | hubs 4 | parent edges 80
  probe_in_degree_z_int_r2   -0.0294      probe_in_degree_z_s_r2   -0.0204
  probe_out_degree_z_int_r2  -0.0338      probe_out_degree_z_s_r2  -0.0304
  probe_hub_z_int_auroc       0.3889      probe_hub_z_s_auroc       0.2639
  probe_parents_z_int_auroc   0.5177      probe_parents_z_s_auroc   0.5358
```

**These are not results.** The model is untrained and the graph has 40 genes, not 500. They show
the path runs end to end and that an untrained model reads at chance, which is what it should read.
No record was written to `results/`; `results_written` is empty.

### 4.1 The probe is calibrated at 500 genes and is not at 40

On noise, at the pre-registered size the probe sits at chance where it should:

| n_genes | in-degree R² (z_int / z_s) | hub AUROC | parents AUROC |
|---|---|---|---|
| 500 | −0.040 / −0.011 | 0.469 / 0.515 | 0.496 / 0.495 |
| 60 | −0.139 / −0.069 | **0.210** | 0.507 |

At 60 genes the hub probe reads **0.210 on pure noise** — far below chance, because 10 positives
and 48 training rows let the logistic separate the training set and generalise inversely. At 500
genes (67 hubs, 400 training rows, 64 dims) that disappears.

Recorded because it bounds what any stand-in check of this probe can show: **the 40-gene stand-in
can validate the plumbing and cannot validate the AUROCs.** The real runs are at 500.

### 4.2 Full `z` is not a fair third column

`z` has 128 dimensions where `z_int` and `z_s` have 64 each, so the `z` column carries twice the
probe capacity. It is reported because the appendix asks for all three. The decisive comparison,
and the only one P3 reads, is `z_int` against `z_s`, which are equal-dimensional by construction.
Said in the module docstring as well as here.

## 5. P3 still has no verdict, and I did not pick one

P3's rule is "CI of probe-AUROC difference above 0" — **singular** — and E1 has **two** AUROC
targets, hub status and parent indicator. Which one the rule reads, or how they combine, is a
decision-rule detail. PROTOCOL §7 makes a change to a decision rule E-5, so it is not mine to pick
quietly; D-16's precedent is that BUILD records a construction, and that is what D-79 does, with
this question left open in it.

Both AUROCs are recorded per seed, so **either ruling is servable without a re-run**.
`scripts/prediction_verdicts.py`'s P3 entry no longer says "no runner writes them" — it now says
the keys exist and names what is undecided. `docs/PAPER_TODO.md` row 77 carries it.

## 6. Tests, and every deletion check

`tests/test_e1_probes.py` (26) and `tests/test_e1_wiring.py` (6). The wiring tests are parsed with
`ast`, not matched as strings, because build report 062 recorded a test that searched for a literal
`control_cells[i]` and passed on a file where the loop variable had been renamed.

Eight sabotages, each reverted after:

| # | sabotage | result |
|---|---|---|
| A | `is_hub` reads `graph.is_mr` | **4 failed**, named test first |
| B | the gap becomes `abs(z_int − z_s)` | **1 failed** |
| C | the parent matrix is transposed | **1 failed** |
| D | AUROC tie-averaging removed | **1 failed** |
| E | the folds overlap | **5 failed** |
| F | `**probe_metrics` dropped from the metrics dict | **1 failed** |
| G | the gene taken from row position | **2 failed** |
| H | `dim_static` hard-coded to 64 | **1 failed** |

A, in full, because it is the one that would otherwise have shipped:

```
    assert t.out_degree[9] == 8.0
    assert t.out_degree[0] == 0.0
>   assert t.is_hub[9], "the gene regulating eight others is not marked a hub"
E   AssertionError: the gene regulating eight others is not marked a hub
```

G, which is the row-order assumption section 3 is about:

```
E       assert [0, 1, 2] == [2, 0, 1]
E         At index 0 diff: 0 != 2
```

B, where an unsigned gap passes the positive case and fails the negative one:

```
E       assert 1.0224575816064547 < -0.5
```

## 7. No new dependency

scikit-learn is installed in the local virtualenv, is **not** in `pyproject.toml`
(numpy, scipy, pyyaml, torch) and is imported nowhere else in the repo. A probe that needed it
would run here and fail in the LUMI container. Ridge is closed form, AUROC is a rank statistic, and
the logistic probe uses torch, which is already a hard dependency.

## 8. What is NOT claimed

- **No result changed and no record was written.** `results/` is untouched.
- **E1 has not been run.** It needs a trained model and GRN-500's `--source singles` set on five
  graphs; neither exists outside the cluster, and the cluster is ESC-020. The code and its decision
  row are what this branch delivers.
- **E2 is not in this branch.** It is the other half D-78 keeps, and it needs a fresh InfoNCE
  critic on held-out transitions — a separate build.
- **The `singles` set has never been generated for GRN-500.** `docs/BUDGET.md:211` prices it
  (10 seeds × 500 singles) but D-22's top-up generated the held-out pairs, not the singles.
  E1 cannot run until it exists, and that is cluster work.
- The nine `docs/DECISIONS.md` rows that render with the wrong cell count (D-14, D-30, D-38, D-39,
  D-41, D-53, D-64, D-71, D-73) are **main's, not this branch's** — verified against
  `origin/main`. D-79 renders five. Not fixed here: no instruction covers them and report 065's
  `PAPER_TODO` repair was under one.
- `docs/PAPER_TODO.md` row **65** is malformed the same way and is **not** among the five report
  065 repaired on `build/038-required-fixes`. Flagged for whoever merges that branch; untouched
  here to avoid a collision in the same file.

---

## Addendum by ORCHESTRATOR, 2026-12-26 — VERIFY report 066's required fix

Appended rather than rewritten: a report records what was true when it was filed (instruction 037
§3). BUILD did not make this change and is mid-chain on instruction 045; the fix is small, in scope
and only narrows a test, so I took it on #54 rather than queue it behind a six-hour generation.

**The fault.** `test_the_probe_reads_the_rolled_out_latent_and_not_the_decoded_observation` collected
the expressions assigning `latents`, then asserted `rollout(encode(...))` on **the whole of
`main()`**. The CIPE block a few lines above guarantees such a call exists in that function, so the
assertion could not fail for the reason its name gives. Replacing the probe's own line with
`model.encode(b.xT)` — exactly the substitution D-79 forbids — left the old test **passing**:

```
=== OLD test + same sabotage:
6 passed in 0.06s
```

**Why one hop was not enough, which is why it fell back to the function.** The runner builds the
array through three assignments: `z_rows.append(model.rollout(model.encode(b.o0), b.plan)…)`, then
`stacked = np.concatenate(z_rows)`, then `latents = np.empty_like(stacked)` with
`latents[genes] = stacked`. A test that stops at what assigns `latents` sees `np.empty_like(stacked)`
and `stacked`, and no rollout.

**The fix.** A `_dataflow_sources(fn, name)` helper follows names transitively — what assigns a name,
and what `.append()`s to it, repeated over every name appearing in what was collected — and the
assertions now run on those expressions only: a `rollout` among them, an `encode` inside it, and
**no `decode` anywhere in them** (the positive half alone would not catch a decode added beside a
kept rollout).

**Deletion check, the same sabotage against the fixed test:**

```
E       assert []
tests/test_e1_wiring.py:135: AssertionError
FAILED tests/test_e1_wiring.py::test_the_probe_reads_the_rolled_out_latent_and_not_the_decoded_observation
1 failed, 5 passed in 0.17s
```

`scripts/run.py` was restored from a copy taken before the sabotage and is unchanged on this branch;
`git status` shows only `tests/test_e1_wiring.py`.

**Tests:** `tests/test_e1_wiring.py tests/test_e1_probes.py tests/test_configs.py` → see the commit
message for the count. No source behaviour changed.
