---
role: BUILD
report: 066
date: 2026-12-25
item: "Instruction 039 §2, §3, §6.1 — the guard was right and my reason for it was false"
status: done
branch: build/039-required-fixes
pr: ""
commit: 6cc3439
instruction: reports/orchestrator/2026-12-19_039_instruction.md
tests: "2063 passed, 4 deselected in 753.09s"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "M2.3"
results_written: []
deviations: []
decisions_used: [D-14, D-22, D-35, D-38, D-77]
escalate: false
blockers: [ESC-020]
---

# A correct guard, a false reason, and a fixture that could not tell

## 1. I reproduced the correction rather than taking it, and my first attempt was wrong too

Instruction 039 §1 says the stated reason for `_check_sources` is false in four places, three of
them mine. Before editing any of them I measured it myself — and my first measurement disagreed
with VERIFY's, giving **0 absorbed for all three sources**.

The fault was my fixture again, in a new way: I gave the evaluation shard `plan_index` 100–119
while the uniform stream held 0–39, so the evaluation plans sorted **after** the training stream
and fell outside `n_train + n_val` regardless of anything else. `gen_grn_data.py` writes evaluation
indices **starting at 0** — that collision is the whole hazard, and my probe had removed it.

With the generator's real layout (evaluation at 0, uniform offset above it), 40-gene split, 60
held-out pairs, 40 uniform plans, a 20-plan evaluation shard, `n_train=30`:

| evaluation source in the training root | plans that became training data |
|---|---|
| `held_out_pairs` | **0 of 20** |
| `singles` | **20 of 20** |
| `control` | **1 of 1** |

which is VERIFY's result. **My `singles` count is 20 where VERIFY measured 15**; that depends on
how the two streams' indices interleave under the stable sort, not on the mechanism, and I report
mine as mine rather than adopting theirs.

The mechanism, confirmed in the code at `latentflow/data/grn.py:251-259`: `comp.plans_are_training`
runs and the inadmissible rows are dropped **before** `is_train` is rebuilt from the plan index. A
`held_out_pairs` plan contains a held-out pair by construction, so it is gone before `is_train`
exists. **The admissibility filter is the protection, not the counts and not this guard.** What the
guard really prevents is `singles` and `control`, whose plans are admissible under any split: they
survive the filter, take training slots, and raise no error anywhere.

## 2. §2 — the three places corrected

- **D-77's rationale.** The old wording — "Measured on a root of 6 uniform + 4 held-out-pair plans:
  asking for 8 training plans returned 8, four of them held-out pairs" — is **quoted in the row as
  false**, with why: those four plans were `np.zeros((n, 5, 1))` no-ops, so they were not held-out
  pairs and were never subject to the filter. The row now carries §1's table.
- **`_check_sources`'s docstring**, same correction, and it now names what the guard is for.
- **The test's name.** `test_the_counts_are_not_what_protects_the_split` kept a true property under
  a false name; it is now split in two, one per fault:
  `test_the_admissibility_filter_not_this_guard_is_what_stops_held_out_pairs` and
  `test_singles_and_control_are_the_sources_this_guard_actually_saves`.
- **Build report 061 is not edited.** It is cited; instruction 039 §1 and this report are the record.

## 3. §3 — the fixture now has the data its docstring is about

`write_shard`'s `plans` default is still all-no-op and its docstring now says what that is — "no-ops
are **admissible under any split**", fine for tests about sources and paths, wrong for any test
about the split. Two builders supply the real thing: `held_out_pair_plans` (gene `g` at step 0 and
`h` at step 1, D-35, from `comp.held_out_pairs`) and `single_knockout_plans`.

`split_and_root` takes the source as a parameter, writes genuine plans for it, and puts the
evaluation indices at 0 with the uniform stream offset above — the layout §1 shows matters.

**The first run of the rewritten test failed, and the failure was informative:**

```
ValueError: seed 0: only 6 of the shards' plans are admissible under the compositional split,
10 are needed.
```

That is the pairs being dropped — the mechanism — but it meant the test could never observe what
reached the training stream. The fixture now writes 12 admissible uniform plans so `n_train + n_val`
is satisfiable from the training half alone, with an assertion saying why.

### Deletion checks, all four

**A — the fixture's held-out plans become no-ops again** (the original fault exactly):

```
tests/test_cipe_wiring.py:148: AssertionError
FAILED tests/test_cipe_wiring.py::test_the_admissibility_filter_not_this_guard_is_what_stops_held_out_pairs
1 failed, 25 passed in 1.39s
```

**B — the admissibility filter stops dropping inadmissible plans:**

```
FAILED tests/test_cipe_wiring.py::test_the_admissibility_filter_not_this_guard_is_what_stops_held_out_pairs
1 failed, 25 passed in 0.77s
```

**C — `singles` plans turned into two-gene plans. This one PASSED and should not have.** I expected
the filter to eat them; with 6 held-out pairs out of `C(12,2) = 66`, consecutive gene pairs are
mostly *not* held out, so they stayed admissible and were still absorbed. **The sabotage was wrong,
not the test** — it did not create the condition it was meant to. Replaced with the property the
test actually rests on, the index layout, which is the mistake §1 records me making:

**C′ — the evaluation shard gets high indices, so it sorts last:**

```
tests/test_cipe_wiring.py:164: AssertionError
FAILED tests/test_cipe_wiring.py::test_singles_and_control_are_the_sources_this_guard_actually_saves
1 failed, 25 passed in 0.89s
```

**D — the control spread stops travelling with the F1** (§4 below):

```
tests/test_cipe_wiring.py:445: AssertionError
FAILED tests/test_cipe_wiring.py::test_the_control_spread_travels_with_the_de_gene_f1
1 failed, 27 passed in 0.88s
```

## 4. §6.1 — the figure that decides the F1 now travels with it

Not a required fix on that PR, and §6.1 asks for it on the next touch of this path, which this is.
`run.py` now records `control_spread_median`, `control_spread_min`,
`n_genes_with_no_control_spread` and `n_genes_scored` beside `de_gene_f1`, computed as
`controls.std(axis=0, ddof=1)` — the same quantity `scripts/diagnose_de_f1.py` computes the same
way. A gene whose 32 control cells are identical is called DE at a predicted shift of 1e-9, so how
many genes are in that state is part of reading the number.

End to end on the regenerated 40-gene stand-in:

```
[run +   12.8s] CIPE: 0.741406 per gene over 60 held-out pairs in 0.0s
[run +   13.0s] DE-gene F1: 0.170804 over 60 held-out pairs against 32 control cells;
                0 of 40 genes have NO control spread and are called DE at any non-zero shift
                (median spread 2.142) in 0.2s
```

Both figures reproduce build report 062's exactly, which is the point of pasting them: the spread
keys are additive and moved nothing.

## 5. What is NOT claimed

- **No result changed.** The guard's behaviour is identical; only its stated reason, a test's name,
  a fixture's data and four additive record keys changed. Nothing in `results/` is touched.
- **The §1 figures are a 40-gene stand-in**, not GRN-500, and they measure the loader rather than
  any model. "0 of 40 genes have no control spread" is a property of this stand-in's graph; on
  GRN-500 the count will not be 0, which is exactly why it is now recorded.
- **`singles` and `control` have never been generated into a GRN-500 training root**, and this
  report does not claim any existing dataset was contaminated. D-22's top-up and the Main-2
  evaluation set were each generated into their own root; the fault was available, not taken.

## 6. The suite count, and why it is not 2065

`2063 passed, 4 deselected in 753.09s`.

Report 065 recorded `2062 passed` and this branch adds three tests, so the arithmetic looks wrong
by two. It is not. **This branch is off main, not off `build/038-required-fixes`** (instruction 040
§4.3: one fresh branch per item, off main). Main's suite is 2060; 038's two new tests are what take
it to 2062 on *that* branch. 2060 + 3 = 2063.

The three: `test_the_counts_are_not_what_protects_the_split` was replaced by two tests that each
name their own fault (+1), and the two control-spread tests are new (+2).

Said here because the two reports sit side by side and a reader comparing their `tests:` fields
would otherwise read a drop of two into a branch that removes no test.
