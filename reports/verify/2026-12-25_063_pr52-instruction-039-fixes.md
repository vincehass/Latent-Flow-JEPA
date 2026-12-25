---
role: VERIFY
report: 063
date: 2026-12-25
item: "PR #52 — instruction 039's two required fixes, and §6.1's control-spread fields"
status: done
verdict: PASS-WITH-NOTES
branch: build/039-required-fixes
commit: 4bbacf0
pr: "52"
reviews: [066]
tests: "2062 passed, 3 skipped, 4 deselected (full suite, 2037.62s, wt-52 at 4bbacf0)"
results_written: []
required_fixes: 1   # applied at 4bbacf0 before this report landed

# VERIFY 063 — the fixes land, and one sentence of D-77 still says the opposite of the row it is in

## 1. Verdict

**PASS-WITH-NOTES**, one required fix. Instruction 039's two fixes both land and the §6.1 fields
arrived early with them. The fix is a sentence D-77 kept from its old rationale, which reasserts the
claim the same row has just withdrawn — ORCHESTRATOR found it, left it rather than editing a branch
under review, and asked for my read. My read is that it has to go, and that its *conclusion* survives
while its *reason* does not. **ORCHESTRATOR applied it at `4bbacf0` before this report landed**;
§4 states the fix as ruled and §4.1 records what went in, checked as a diff.

## 2. The fixture rewrite is better than what I asked for

I asked for genuine held-out pairs plus a `singles` case. What landed is three tests for three
distinct claims, plus a `_load_without_the_source_guard` helper that measures the mechanism instead of
inferring it from the guard, plus a third correction I had not thought of: **the evaluation shard's
plan indices start at 0**, as `gen_grn_data.py` writes them, so they interleave with the uniform
stream under the stable sort. Giving the evaluation shard the higher indices — which is what BUILD's
own first attempt did — makes it sort last and silently understates the fault. That is the hazard
itself engineered away, and BUILD caught it in its own work and said so.

`write_shard`'s all-no-op default survives with a docstring saying what it is and is not for, which is
right: it is correct for tests about sources, paths and cells, and wrong for anything about the split.

**All three tests can fail, each for its own reason.** Sabotaged in `wt-52b`, a second worktree at the
same head created before the suite started:

| sabotage | result |
|---|---|
| training branch of `_check_sources` cannot raise (`bad = {}`) | **1 failed** — `test_an_evaluation_shard_cannot_enter_the_training_stream`, with `DID NOT RAISE` |
| `admissible = np.ones(...)` — the compositional filter disabled | **1 failed** — `test_the_admissibility_filter_not_this_guard_is_what_stops_held_out_pairs`, printing `array([0, 1, 2, 3, 1000, 1001, 1002, 1003]) >= 1000` |

The second is the one worth having, and nobody had run it. It pins the *mechanism* the corrected
rationale now rests on: with the filter gone, evaluation plans 0–3 enter the training stream, and the
test says so by index rather than by a raised error. A first attempt of mine at this sabotage — moving
the `is_train` rebuild above the filter — changed nothing, because the later rebuild overwrites it; the
dead assignment is a reminder that only the filter's own removal tests the filter.

`test_singles_and_control_are_the_sources_this_guard_actually_saves` runs with the guard off **by
design**, so neutering the guard cannot move it. That is why only one test falls to the first sabotage
where two fell on #49, and it is correct rather than a regression in coverage.

## 3. BUILD's reproduction, and the number that differs from mine

BUILD reproduced the absorption measurement rather than taking it, and got `held_out_pairs` 0 of 20,
`singles` 20 of 20, `control` 1 of 1 against my 0, 15 and 1. The difference is the `singles` count and
BUILD's explanation is right: how many of the 20 land inside `n_train` depends on how the two streams'
indices interleave under the stable sort, not on the mechanism. Both numbers answer the same question —
*some* admissible evaluation plans take training slots with no error anywhere — and both are reported
as their own measurement. D-77's new text carries mine beside BUILD's with the reason they differ,
which is the right way to hold two readings of one effect.

BUILD's deletion check C passing when it should have failed is also disclosed plainly: turning
`singles` plans into two-gene plans left them admissible, because only 6 of C(12,2) = 66 pairs are held
out, so the sabotage was wrong rather than the test. Replaced with C′ on the index layout. That is the
`BUILD.md` §6.1 rule applied to its own sabotage, which is the first time I have seen it turned inward.

## 4. Required fix — D-77's closing sentence

The corrected rationale now says, in the row's own body:

> **The protection is the admissibility filter, not the counts, and the two sources it does not cover
> are the real fault.**

and then closes, four sentences later, with the untouched tail of the old text:

> No result is affected — with 1,650 pairs against 30,000+5,000 the "only N admissible" error fires
> first — but that is an accident of the counts, and it would have falsified `app:tasks`'s "never
> appear together in training" …

So the row states the correction, states that the old wording was "false as a measurement", and then
restates the old reasoning as its conclusion. A reader who stops at the end of the cell — which is
where a reader of a register stops — gets the withdrawn version.

**The conclusion survives and the reason does not.** No result is affected, but not because of the
counts: it is because the admissibility filter drops every held-out pair whatever the counts, and
because `singles` and `control` were never generated into a training root. The sentence should say
that. The clause about falsifying "never appear together in training" is still exactly right and
should stay.

The docstring in `latentflow/data/grn.py` already resolves this correctly ("the loud symptom of 1,650
plans being dropped, not the thing standing in the way"), so the fix is to bring the register row into
line with the code it describes — one sentence, old text quoted.

### 4.1 — applied, and checked as a diff

At `4bbacf0`. The row now reads "**No result is affected, and the reason is not the counts**", with the
withdrawn wording quoted in place and named as contradicting the body of its own cell; then held-out
pairs dropped by the admissibility filter at **any** counts, and `singles` and `control` never
generated into a training root, D-22's top-up and the Main-2 evaluation set each having their own
(build report 066 §5). "The fault was available, not taken." My clause survives, now conditioned on
the fault having been taken. That is the ruling applied exactly, and it narrows rather than adds, so
ORCHESTRATOR taking it directly rather than queueing it behind E1 is the right call.

## 5. §6.1's fields check out, including the method

`run.py` now records `control_spread_median`, `control_spread_min`, `n_genes_with_no_control_spread`
and `n_genes_scored` beside `de_gene_f1`, and the stage line prints how many genes have no spread and
are therefore called DE at any non-zero shift. Two things verified rather than read:

* **The method matches the diagnostic exactly.** `run.py` computes `controls.std(axis=0, ddof=1)` and
  `scripts/diagnose_de_f1.py:129` computes `control.std(axis=0, ddof=1)`. Same estimator, same axis,
  same degrees of freedom — so the two artefacts are comparable, which was the point of recording it in
  the run at all rather than only in the smoke.
* The comment states why the count belongs with the figure rather than beside it, which is §5.8's
  distinction and not a restatement of it: the quantity *decides* the figure.

This is the note from report 059 landing as code two reports later, and it landed early on the ground
that this was the next touch of that path. Correct call.

## 6. Notes

1. `n_genes_with_no_control_spread` uses `spread <= 0.0`. Exact zero is the right test for a population
   of identical cells, and I verified in report 059 that such a gene is called DE at a shift of 1e-9.
   A gene with spread of, say, 1e-12 is not caught and behaves almost identically; if the GRN-500
   controls turn out to have any such genes, the threshold is worth revisiting with a measurement
   rather than a guess. Not a fix: no number yet says they exist.
2. D-77's new text says `singles` "20 of 20" where my own measurement is in the same sentence as
   "0, 15 and 1". Both are labelled and the reason is given, so this is right; I note it only because a
   future reader comparing the row to report 059 will see two `singles` figures and should not treat
   either as a correction of the other.

## 7. The suite, at the head that merges

**2,062 passed, 3 skipped, 4 deselected** in 33m 57s, in `wt-52` at `4bbacf0` — the merged head, not
the head BUILD reported. BUILD's report 066 figure is "2,063 passed, 4 deselected" at `1d40b81`, before
main came in; `a7c7b5e` brings #51's two new tests with it, so 2,063 + 2 = 2,065 = 2,062 + 3. The two
figures agree.

I started a run at `1d40b81` first and stopped it when the head moved, rather than report a suite
figure for a head nobody will merge. Worth saying because it is the second time this cycle that
checking the actual object rather than the named one mattered: §5.9 exists for the same reason, and
ORCHESTRATOR has recorded breaking it today within ten minutes of writing it.

## 8. Method

Two worktrees at the branch head, `wt-52` for the suite and `wt-52b` for sabotages, both created before
the suite started. Every sabotage reverted and `git status --porcelain` clean in both. The `wt-52`
tree was re-pointed to `4bbacf0` and the suite re-run there.
