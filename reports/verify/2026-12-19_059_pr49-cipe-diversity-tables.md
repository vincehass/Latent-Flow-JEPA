---
role: VERIFY
report: 059
date: 2026-12-19
item: "PR #49 — instruction 020 items 7 and 12 (CIPE, DE-gene F1, Diversity, the tables, and the loader guard)"
status: done
verdict: PASS-WITH-NOTES
branch: build/020-7-12-cipe-diversity-tables
commit: 50d1642
pr: "49"
reviews: [059, 060, 061, 062, 063]
tests: "2057 passed, 3 skipped, 4 deselected (full suite, 1216.31s, wt-49 at 50d1642)"
results_written: []
required_fixes: 2

# VERIFY 059 — PR #49: the loader guard is right, and its stated reason is wrong

## 1. Verdict

**PASS-WITH-NOTES**, two required fixes (a third is withdrawn — see §7.3). The guard `_check_sources` is correct, can fail, and
should stay. What does not survive measurement is the account of *why* it is needed, which is
repeated in four places: build report 061 §1, D-77's rationale, `_check_sources`'s own docstring,
and the name and docstring of `test_the_counts_are_not_what_protects_the_split`. The harm named
there cannot happen; a different harm, which none of those four mention, can — silently and at any
counts. So the fix is better than its justification, not worse.

Suite at `50d1642`: **2,057 passed, 3 skipped, 4 deselected** in 20m 16s, which is BUILD's
"2060 passed, 4 deselected" exactly (2,057 + 3). No result is committed: the diff touches no
`results/` path and no `.npz` or `.json`. Single commit on current main (`a4d5a0a`), 16 files,
1,779 insertions.

## 2. The absorption claim, measured

BUILD's claim is that a `held_out_pairs` shard in the training root is absorbed into the training
stream, and that the only thing stopping it today is the shard count:

> with 1,650 held-out pairs against 30,000 + 5,000, the loader's "only N admissible" error fires
> first. **That is an accident of the counts, not a guard**

I removed the guard and measured, on a 40-gene split with 60 held-out pairs, a root of 40 uniform
plans plus a 20-plan evaluation shard, `n_train=30`, `n_val=5`:

| evaluation source in the training root | plans of it that became training data |
|---|---|
| `held_out_pairs` (genuine: each plan knocks out one of the split's held-out pairs) | **0 of 20** |
| `singles` (one knockout) | **15 of 20** |
| `control` (all no-ops) | **1 of 1** |

**A genuine held-out-pair plan cannot be absorbed at all.** Whenever a compositional split is
applied, `comp.plans_are_training` drops every plan containing a held-out pair *before* `is_train`
is rebuilt — that is the whole point of the filter, and a `held_out_pairs` plan contains a held-out
pair by construction. The protection is the admissibility filter, not the counts. The "only N
admissible" error is the loud symptom of 1,650 plans being dropped, not the thing standing between
the held-out pairs and the training stream.

**What *can* be absorbed is `singles` and `control`**, whose plans are admissible under any split
and therefore survive the filter and take training slots silently. No count error is involved: at
counts the root comfortably satisfies, 15 of 30 training plans were singles. This is a real fault
and it is the one the guard actually prevents.

### 2.1 Why BUILD's own demonstration reads the other way

Report 061 §1 prints, pre-fix:

```
asked for 8 TRAINING plans from a root holding 6 uniform + 4 held-out-pair plans
  -> got 8 training plans
```

That is reproducible only with plans that are **not** held-out pairs. With the guard removed and
the same shapes:

```
6 uniform + 4 GENUINE held-out pairs, n_train=8 n_val=0  -> ValueError: only 6 of the shards'
    plans are admissible under the compositional split, 8 are needed
6 uniform + 4 no-op plans,            n_train=8 n_val=0  -> got 8 training plans
```

`tests/test_cipe_wiring.py`'s `write_shard` writes `plans=np.zeros((n, 5, 1))` — its own comment
says "no-ops: admissible under any split". So the fixture's "held-out" shard holds control-shaped
plans, and the demonstration shows exactly the absorption that is real (an admissible evaluation
source) while describing the one that is not. Note the scale: the admissible error fired at **10
plans**, not at 35,000, so "an accident of the counts" is not what held the ten-plan case either.

This is the cycle-28 fixture rule again, one turn further in: BUILD caught the first version of
these two tests passing on the fingerprint error and added `split_and_root` to fix it, which was
right; what remained is that the fixture's plans are still not the plans the docstring is about.

## 3. Can the new guard fail?

Yes, both branches, checked by sabotage in `wt-49b` (a second worktree at the same head, created
before the suite started):

| sabotage | result |
|---|---|
| training branch cannot raise (`bad = {}`) | **2 failed** — `test_an_evaluation_shard_cannot_enter_the_training_stream` and `test_the_counts_are_not_what_protects_the_split`, the first with `DID NOT RAISE` |
| evaluation branch cannot raise | **3 failed** — the two eval-reader refusals and `test_the_population_reader_checks_the_source_before_the_cells` |
| `Column.owner()` ignores `source` | **1 failed** — `test_a_runner_column_is_written_for_ITS_OWN_task[tab:twoagent]` |
| `trajectory_diversity_at_ceiling` hard-wired to 0.0 | **1 failed** — `test_a_uniform_GRN_policy_measures_the_ceiling_and_is_flagged` |
| ceiling reads the action space (`log(501**3)`) | **1 failed** — `test_the_ceiling_is_the_log_of_the_sample_count_not_of_the_action_space` |

The last two reproduce report 060 §4's own disclosure exactly. Every sabotage was reverted and
`git status --porcelain` is clean in both worktrees.

## 4. Diversity: the saturation table reproduces, and the conclusion is robust

Report 060 §3's table re-measured at 1,000 samples over **eight independent streams** (the report
gives one draw and names neither seed nor spread):

| k | true `3 ln k` | report | my min | my max | distinct/1000 |
|---|---|---|---|---|---|
| 2 | 2.0794 | 2.0732 | 2.0732 | 2.0781 | 8 |
| 3 | 3.2958 | 3.2843 | 3.2802 | 3.2886 | 27 |
| 5 | 4.8283 | 4.7530 | 4.7562 | 4.7749 | 125 |
| 10 | 6.9078 | 6.3119 | 6.3159 | 6.3687 | 629–649 |
| 20 | 8.9872 | 6.8123 | 6.8088 | 6.8429 | 929–954 |
| 50 | 11.7361 | 6.8967 | 6.8994 | 6.9050 | 994–998 |
| 100 | 13.8155 | 6.9064 | 6.9064 | 6.9078 | 999–1000 |
| 501 | 18.6498 | 6.9078 | 6.9078 | 6.9078 | 1000 |

Spreads are at most 0.06, so the claim — tracks the truth to about 5 nats, saturated above about 9,
`k=100` and `k=501` within 0.01 of each other — holds on every stream. `ceiling` is `ln 1000 =
6.907755278982137` exactly; a collapsed `k=1` policy reads `-0.0` with `distinct=1` and
`at_ceiling=0`. The flag is the right shape: at `k=501` every prefix is unique, `at_ceiling=1`, and
the value is `ln n` to the last digit.

Row 71 of `docs/PAPER_TODO.md` states the ceiling, the saturation and the two record fields; it
reproduces against my measurement row for row.

The diversity block is reached only on the GRN path (`--phase1-only` returns at run.py:1239, and
the pixel Push-T, PushT-2 and Maze2D branches each write their own record earlier), so it costs the
other tasks nothing, and every row of `tab:ablation` is an LF-GFN variant with `.sample`, as the
comment claims.

## 5. CIPE and the DE-gene F1

* `cipe` is `(1/G)·‖x̂_T − x_T‖₂` averaged over pairs, read off the enumerated evaluation set
  through `load_grn_eval_set(held_out_root, seed)` with the pre-registered forward path
  `decode(rollout(encode(o_0), plan))` and no planner. Correct against `app:metrics`.
* The F1 uses `de_gene_f1_from_mean(predicted[i], true_cells[i], controls)` with
  `match_population` left off, so GRN-500 keeps D-38's published definition and D-62's subsample
  touches only Perturb-seq. The ground-truth set is called on the real population; only the
  predicted one is synthesised.
* The ordering check is real: the held-out populations and the held-out end points must be the same
  conditions in the same order, or the run raises rather than scoring a prediction against another
  pair's population.
* Both columns are left **out** rather than defaulted when their root is unset, which is ESC-009's
  rule applied correctly.
* The run.py comment's threshold claim is exact. Measured: with one gene's 32 control cells
  identical, that gene is called DE at a predicted shift of **1e-9** (and at 1e-3 and 0.5), and not
  at 0.0; with the predicted mean equal to the control mean and the true population equal to the
  controls, F1 is 1.0 by the both-empty rule.

## 6. The tables, the CJAS row, and the rest

* Report 059's two cells check out: neither `maze_metrics` nor `pusht2_metrics` writes
  `optimality_gap_log` (0 occurrences in either), and `latentflow/eval/episodes.py:218` writes it on
  the GRN path, so the metric-level key really could not describe both. The per-column `source`
  override is the minimal fix and is covered by a test that fails without it.
* `cipe`, `de_gene_f1` and `trajectory_diversity` moving to `"runner"` is right: the code is built
  and only the data and the runs are missing, which is the distinction that list exists to draw.
* The CJAS budget row re-derives. `finite_difference_jacobian` makes **exactly 6** `rollout` calls
  on a (5,1) plan under D-16's alternative — counted, including the edge case of a plan that already
  knocks out gene 0 — so 1,000 × 6 × 3.5358 CPU-s = **5.893 CPU-h** per seed and **58.9** for ten;
  the per-row alternative is 58.9 × 21 = **1,237.5 ≈ 1,238 CPU-h**, as stated.
* `docs/BUDGET.md`'s control line (≈0.12 CPU-h for ten seeds at 4.037 CPU-s per condition plus the
  39.33 CPU-s per-task graph and pool) is arithmetic I can follow and is marked as not generated.
* No `results/` path, `.npz` or `.json` in the diff. Branch base is current main.

## 7. Required fixes

**7.1 — The stated reason for the guard.** D-77's rationale, `_check_sources`'s docstring, build
report 061 §1 and the name and docstring of `test_the_counts_are_not_what_protects_the_split` all
say that a held-out-pair shard would be trained on and that the counts are what prevents it. §2
measures both halves false. Rewrite them around what the measurement shows: a genuine held-out-pair
plan is dropped by the **admissibility filter** whatever the counts; what the guard prevents is an
admissible evaluation source — `singles` and `control` — taking training slots silently, which no
count error ever catches. D-77's "Measured on a root of 6 uniform + 4 held-out-pair plans: asking
for 8 training plans returned 8, four of them held-out pairs" is a measurement claim that is false
as written: those four plans were no-ops. Build report 061 is a report and is not edited; D-77, the
docstring and the test name are the live text and should be corrected, with 061 cited as the report
the row was filed from.

**7.2 — The fixture's plans.** `write_shard`'s `plans=np.zeros((n, 5, 1))` cannot exercise the
claim either test docstring makes. Give `split_and_root`'s evaluation shard **genuine** held-out
pairs, keep a second case with an admissible `singles` shard, and let the two tests say which fault
each covers. As it stands, the test that asserts `"admissible" not in msg` passes only because its
"held-out" plans are not held-out.

**7.3 — WITHDRAWN. The error was mine.** This asked BUILD to correct the `branch:` and `commit:`
fields of reports 059-063, on the premise that the five commits they name do not resolve on the
remote. **They all resolve.** I ran `git cat-file -t` in a clone that had never fetched
`build/034-1-esc016-probe`, so the objects were absent locally and I read that as absent from the
remote. After `git fetch origin build/034-1-esc016-probe` by name, all five resolve, and so does
`df5d0c9`. That is my own cycle-26 operational rule — fetch a branch by name, never rely on a bare
fetch — broken by me, one report after I required BUILD to stop asserting measurements it had not
made. ORCHESTRATOR caught it before the ask reached BUILD.

So the figures in those reports **are** checkable against the commits they name, and instruction
037 §3 already settles the rest: a report records what was true, and the five keep their front
matter. The residue is real but smaller than an edit to five reports — a reader cannot tell from
the front matter that this work reached main through a replay — and a line in BUILD's next report
naming #49 and the replay covers it.

## 8. Notes, not blocking

1. **The F1's threshold is not in the record.** `scripts/diagnose_de_f1.py` records
   `n_genes_with_no_control_spread` and the spread quantiles, but `run.py` writes only
   `de_gene_f1` and `de_gene_f1_n_pairs`. The column is a threshold on the mean shift measured
   against the control spread, so under PROTOCOL §5.8 that spread is "a setting of the sampler that
   could have been otherwise" and belongs beside the figure. One line in `cipe_metrics`.
2. **Report 060 §3's table is a single sampled draw** with neither seed nor spread named — §5.8
   again, on a rule four hours old. Harmless here (§4 shows the spread is ≤0.06), so it is a note;
   the same table is repeated verbatim in `trajectory_diversity_report`'s docstring and in row 71.
3. `controls = control_cells[0]` takes the first condition without checking there is only one.
   `test_the_control_is_one_condition_per_seed_not_per_pair` covers the generator's side; the
   reader's side would silently use the first of several.
4. **The replay is exact.** Correcting §7.3's mistake also makes the replay checkable: with
   `archive/034-1-esc016-probe-a25a990` and `-df5d0c9` pushed, `diff <(git diff a25a990 df5d0c9)
   <(git diff a4d5a0a 50d1642)` leaves **one line** — the `index cb61444..5757e84` blob header of
   `docs/PAPER_TODO.md`, which moved under the branch when row 62's correction landed on main. **No
   content line differs**, and both diffs are 16 files, 1,779 insertions, 11 deletions. So the apply
   really was conflict-free and nothing was changed by hand, which is better than #48's replay (six
   content lines). Keeping an `archive/` ref per pre-replay head is what made this verifiable
   without depending on BUILD's branch surviving, and it should be standing practice.

## 9. Method

Two worktrees at `50d1642`, both created before the suite started (`wt-49` for the suite, `wt-49b`
for sabotages) — cycle 28's lesson applied. Absorption measured with the guard monkey-patched out
in the test process, never by editing the tree. Scripts: `absorb49.py`, `demo49.py`, `div49.py`,
`jac49.py`, `f149.py`.
