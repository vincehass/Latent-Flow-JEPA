---
role: VERIFY
report: 066
date: 2026-12-26
item: "PR #54 — E1's adjacency probes (instruction 020 item 10, build report 067)"
status: done
verdict: PASS-WITH-NOTES
branch: build/020-10-e1-adjacency-probes
commit: 17e579c
pr: "54"
reviews: [067]
tests: "see section 7"
results_written: []
required_fixes: 1   # applied on the branch before merge, see section 4.1
rulings: ["P3 reads probe_parents_gap; see section 5"]

# VERIFY 066 — the probes are right, one test that names D-79 cannot fail, and P3's AUROC ruled

## 1. Verdict

**PASS-WITH-NOTES**, one required fix.

The probe implementation is careful and the three D-79 resolutions are each implemented as stated,
with the reasoning written where a reader meets the code rather than only in the register. Two of
them are properly tested. The third — the one D-79 argues hardest for — is guarded by a test that
**passes under the exact substitution it exists to forbid**, which I demonstrated rather than
inferred. That is the required fix.

Section 5 settles P3's two-AUROC question, which build report 067 and `scripts/prediction_verdicts.py`
both leave to VERIFY. **P3 reads `probe_parents_gap`.**

## 2. D-79 (a): a hub is out-degree, not `is_mr`

Verified in the code, and the distinction is real:

* `latentflow/eval/probes.py:110` — `out_degree = np.bincount(reg, minlength=n)`, counting a gene's
  appearances in `edge_reg`, and `in_degree` counts `edge_target`. Which array means which is
  confirmed at the source: `edge_reg[e]` regulates `edge_target[e]`.
* `GRNGraph.is_mr` marks a gene with no *parents*, i.e. a SERGIO source node with a basal rate. A
  source node has in-degree 0 and says nothing about out-degree. BUILD's phrase — "a real property
  under the wrong name" — is exactly right, and the comment survives in the module so the next reader
  does not have to re-derive it.
* `threshold = np.percentile(out_degree, 90.0)` with `is_hub = out_degree >= threshold`. The `>=`
  rather than `>` is deliberate and documented: on a constant out-degree every gene is a hub and the
  positive class stays non-empty, so the probe reports a degenerate case instead of dividing by zero.

**Sabotage.** `out_degree` replaced by `getattr(graph, 'is_mr', …)` in `adjacency_targets`:

```
FAILED test_in_and_out_degree_are_counted_on_the_right_end_of_each_edge
FAILED test_a_hub_is_high_out_degree_not_a_master_regulator
FAILED test_a_constant_out_degree_leaves_the_positive_class_non_empty
FAILED test_the_hub_threshold_is_the_documented_percentile_of_out_degree
FAILED test_a_logistic_probe_finds_a_planted_label_and_reports_its_class_balance
5 failed, 21 passed
```

Five tests, each failing for the reason its name gives. This is `prompts/BUILD.md` §6.1 satisfied on
both halves.

## 3. D-79 (c) and the capacity caveat

`RIDGE_ALPHAS`, `LOGISTIC_L2` and `N_FOLDS` are module constants applied through the same
`ridge_cv_r2` / `logistic_cv_auroc` calls for every block, so equal treatment is structural rather
than promised. The fold assignment comes from one `gene_folds(n, seed)` call outside the block loop,
so all three blocks see identical folds — which is what makes the difference paired at all, and is
stronger than D-79 asked for.

The docstring's own caveat is the right call and the right place for it: full `z` is 128 dimensions
against 64 each, so the `z` column carries twice the probe capacity and is not a fair third
competitor. Declaring that where the numbers are produced, rather than in a footnote later, is
`PROTOCOL.md` §5.8's spirit applied to a capacity confound instead of a sample size.

Also correct, and easy to get wrong: `genes_from_single_knockout_plans` reads the gene off
`plan[0, 0] - 1` and raises unless the rows are exactly the `n_genes` single knockouts, once each.
Row position would have mislabelled every target silently, since `GRNEndPointDataset` sorts and
filters its stream. `tests/test_e1_wiring.py::test_the_gene_is_taken_from_the_plan_helper_and_not_from_row_order`
guards it.

## 4. Required fix — the probed-latent test cannot fail

D-79 (b) is the resolution with the longest argument behind it: the probe reads
`rollout(encode(o_0), plan)`, never `encode(o_T)`, because the latter tests the encoder against
ground truth the planner never sees. `scripts/run.py:2069` implements it correctly:

```python
z_rows.append(model.rollout(model.encode(b.o0), b.plan).cpu().numpy())
```

`tests/test_e1_wiring.py::test_the_probe_reads_the_rolled_out_latent_and_not_the_decoded_observation`
exists for it. **It passes with that line replaced by `model.encode(b.xT)`** — the substitution D-79
rules out by name:

```
tests/test_e1_wiring.py   6 passed in 0.16s
```

I also ran it alongside `test_e1_probes.py` and `tests/test_configs.py` with the substitution in
place: nothing anywhere catches it.

The cause is visible in the test body. It walks `main()`, finds the assignment that feeds
`e1_probe_metrics`, collects every source of that name into `sources` — and then never looks at
`sources` again. The assertion it finishes on is

```python
rollouts = _calls(block, "rollout")       # block = the whole of main()
assert any(_calls(r, "encode") for r in rollouts)
```

where `_calls` is documented as "every call to `name` or `*.name` **anywhere** under `node`". So the
test asserts that `main()` contains a `rollout(encode(...))` *somewhere*. It does, unconditionally:
`scripts/run.py:1990`, the CIPE block, `model.decode(model.rollout(model.encode(b.o0), b.plan))` —
which `tests/test_cipe_wiring.py:211` independently requires to stay there. The probe's own line
could read anything at all and this test would still pass.

**The fix is to assert on `sources`, which the test already has.** One of them must contain a
`rollout` call whose own arguments contain an `encode` — the AST walk is already written, it is just
pointed at the wrong node. The `decode` half of the test's name should be checked on `sources` too,
for the same reason.

### 4.1 Applied and checked

ORCHESTRATOR pushed the fix at `21bca6e` while this report was being written. Checked as a diff, not
as a summary, and re-sabotaged in a clean worktree:

* The test now calls a new `_dataflow_sources(main_fn, target_name)` helper and runs all three
  assertions on **its** result. The helper exists because asserting on `sources` as it stood would
  have failed on correct code, which my note did not allow for and which ORCHESTRATOR found: the array
  reaches the probe through three hops — `z_rows.append(model.rollout(model.encode(b.o0), b.plan)…)`,
  `stacked = np.concatenate(z_rows)`, `latents = np.empty_like(stacked)` with `latents[genes] =
  stacked` — so what assigns `latents` is `np.empty_like(stacked)`, with no rollout in it. The helper
  follows names transitively through assignments and `.append()` targets. My note was right about
  where to assert and wrong that the existing collection would do.
* **Sabotage 1, the one in §4** (`model.encode(b.xT)` for the probe's line):
  `AssertionError: nothing feeding latents calls rollout()` / `assert []`, **1 failed, 5 passed**.
  The same sabotage against the old test gave 6 passed.
* **Sabotage 2**, which I added because the fix added a third assertion I had not asked for — a
  `decode` kept *beside* a surviving rollout,
  `model.encode(model.decode(model.rollout(model.encode(b.o0), b.plan)))`: **1 failed**, on the
  `passes through decode()` assertion at line 143. The positive assertions alone would have passed it,
  so the third assertion earns its place. This is the exact shape D-79 forbids and it is the one my
  own note would have left uncovered.
* `scripts/run.py` reverted from a pre-sabotage copy both times; `git status --porcelain` empty after
  each.

This is the cycle-30 fixture rule in a third costume. There the fixture's data was not the data the
docstring was about; here the assertion's *scope* is not the scope the test's name is about. The
general form, which I think is worth standing: **ask what the assertion ranges over, not only
whether the test can fail.** A test that searches a whole function for a pattern another feature
guarantees is vacuous no matter how specific its name.

## 5. Ruling — P3 reads the parent-indicator AUROC

D-79 leaves this to me and `scripts/prediction_verdicts.py`'s `UNWIRED["P3"]` declines to serve a
verdict from either target until it is settled. No E1 number exists yet (`results_written: []`, and
`p3_interaction_latent_probes` has never been called on real data), so this is ruled before it can be
ruled by the numbers, which is the only honest moment for it.

**Ruling: P3's "probe-AUROC difference" is `probe_parents_gap` — the pooled parent-indicator AUROC of
z_int minus that of z_s. The hub AUROC is reported beside it and does not enter the verdict.** Three
reasons, in order of weight:

1. **The hub label has a free parameter and the parent label does not.** `is_hub` depends on
   `HUB_PERCENTILE = 90.0`, which is not in `app:extra`, not pre-registered, and was chosen in D-79
   this week. A pre-registered prediction whose verdict can be moved by an unregistered constant is
   not pre-registered in the way that matters. `parents` is read straight off `edge_target`/`edge_reg`
   with nothing to choose.
2. **Only one of the two is adjacency.** P3 is E1's claim that the interaction latents carry *the
   graph*. `parents` asks, from the latent of knocking out gene g, which genes g regulates — a
   per-(gene, candidate) edge question, pooled over all held-out pairs, which is literally the
   adjacency matrix. Hub status is a marginal, global summary of one gene: a latent could score it
   well from the overall magnitude of the knockout's effect, with no edge information at all. That
   is a weaker claim wearing the same word.
3. **The hub AUROC is nearly a restatement of a target already reported.** `is_hub` is a threshold on
   `out_degree`, and `out_degree` is one of the two *ridge* targets, reported as
   `probe_out_degree_gap`. Resting P3 on a binarised copy of a number already in the table would make
   the verdict depend on where the threshold fell rather than on new evidence.

**Why not combine them.** Averaging the two gaps mixes a ~0.8 % base rate (1,920 edges in 250,000
pairs) with a ~10 % one, and two AUROCs at different class balances do not average into anything with
an interpretation. Requiring *both* CIs above 0 makes P3 strictly harder than its pre-registered text;
requiring *either* makes it strictly easier, and with two targets and one-sided CIs the "either" rule
roughly doubles the false-support rate. Both change the bar in a way the prediction's own wording does
not license. The singular in "probe-AUROC" should be honoured by choosing, not by aggregating.

**What this asks of the code**, and it is small: `UNWIRED["P3"]` becomes a wiring note naming
`probe_parents_{z_int,z_s}_auroc` as the two inputs, with no open question in it, and `INPUTS["P3"]`
is filled in once M4.3 writes the cells. Both AUROCs stay recorded per seed, so the ruling costs no
re-run and could be revisited from the same records if `app:extra`'s wording is ever clarified
against it — but it should not be revisited *after* seeing which of the two is favourable, and I
record it here, with no numbers in hand, so that anyone can check it was not.

**One thing the ruling does not do.** It does not make the hub probe pointless. If `probe_parents_gap`
clears 0 and `probe_hub_gap` does not, that is an informative pattern about what the partition
captures and belongs in the E1 discussion. It is reported as a finding, never as P3's verdict, and
under `PROTOCOL.md` §5.6 it is reported whichever way it comes out.

## 6. Notes

1. `e1_probe_metrics` writes `probe_{name}_n_positive` inside the per-block loop, so it is assigned
   three times with the same value (the class balance does not depend on the block). Harmless, but
   `n_negative` is dropped entirely, and with a 0.8 % positive rate the pair is worth keeping together
   in the record.
2. The `partition=False` handling is right and well-labelled: LF-no-partition's blocks are halves of
   an unpartitioned vector, `probe_partition_false` is recorded beside them, and nothing pretends the
   split means for that model what it means for LF.
3. No `scikit-learn`. The docstring's reason — installed in the local virtualenv, not a declared
   dependency, so a probe needing it would run here and fail in the cluster container — is a real
   hazard correctly avoided, and the closed-form ridge plus rank-statistic AUROC are the right way
   round it.
4. **One fragility in the new helper, not a required fix.** `_dataflow_sources` follows *every*
   name appearing in a collected expression, so on the current runner it reaches 17 expressions and
   the names `model`, `args`, `cfg`, `batch`, `b`, `device`, `task` among others. None of them pulls
   in a `decode` today — I measured it — but the third assertion is an absence assertion over that
   closure, so a future reassignment of a generic name anywhere in `main()` could fail the test on
   correct code. The cheap guard is to bound the decode check to the rollout chain the positive
   assertions already found, rather than to the whole closure. Noted only: the current state passes,
   and it is strictly better than what it replaced.
5. `results_written: []` and `gpu_hours_used: 0`: this branch is machinery, and nothing in it claims
   an E1 result.

## 7. Tests

Full suite in a clean worktree at `17e579c`:

```
2089 passed, 3 skipped, 4 deselected, 6 warnings in 1681.37s (0:28:01)
```

2,089 + 3 = **2,092**, which is BUILD's "2,092 passed, 4 deselected" exactly (BUILD's figure counts
the three skips as passes, as it has all cycle).

**Why that figure stands for the merging head `21bca6e`, which the run predates.** The fix landed
mid-run, and rather than report a count for a head nobody would merge (cycle 32's lesson) or spend
another 28 minutes, I established that the two heads cannot differ: `git diff --name-only 17e579c
21bca6e` outside `tests/` and `reports/` is **empty**, and `tests/test_e1_wiring.py` holds **6 test
functions at both heads** — the fix adds a module-level helper and rewrites assertions inside one
existing test, collecting and deselecting nothing. The one changed file was then run at `21bca6e`
itself: **6 passed**. So the collected set is identical and every test in it passes at both heads.
I say this rather than quietly attaching the old number to the new head.

Sabotages ran in a separate worktree, never the one the suite was in, and all four this cycle (two in
§2, two in §4.1) were reverted with `git status --porcelain` clean after each.
