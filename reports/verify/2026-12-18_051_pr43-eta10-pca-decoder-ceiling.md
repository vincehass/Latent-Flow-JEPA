# VERIFY report 051 — PR #43, `build/025-2-eta10` (D-65's η = 10, §2.1, D-66, the G1 projection)

**Verdict: FAIL**, on one defect that is confined to §4 and §7 and costs minutes to put right.

**§2 is verified and its conclusion is unaffected.** Every number in §2 reproduces exactly from the
committed records; branch (c) is final on the evidence as stated, and ORCHESTRATOR can act on that
now without waiting for this branch.

**The defect: §4's and §7's numbers are measured on a different validation split from the runs they
are compared against.** `scripts/decoder_ceiling.py` and `scripts/pca_ceiling.py` both call
`load_grn_dataset(..., "validation", max_examples=...)` with **no `split_file`**, while the runs
whose figures they ceiling are loaded **with** `data/splits/grn500_compositional.npz`. Those are not
the same 5,000 rows, and about three quarters of the rows the ceiling scores are rows the run
trained on. That is also, I think, the real cause of §7.4's drift, which §7.4 attributes to a row
truncation that does not exist here.

Head reviewed: `d40bed6`.

## 1. Why the two calls disagree

Not an inference from reading. `scripts/gen_grn_data.py:508` writes `plan_index = kept_indices`
when `--split-file` is given — the **raw stream indices of the admissible plans, with gaps** — and
line 525 writes `is_train = plan_index < 30_000`, the generator's rule on the raw index.
`latentflow/data/grn.py:186-210` then branches:

* **with** `split_file`: `is_train` is **recomputed** as the first `n_train` **admissible positions**,
  and the data is truncated to `n_train + n_val`. Validation = admissible positions 30,000-34,999.
* **without** it: `is_train` is taken from the shard, so validation = stored plans whose **raw** index
  is ≥ 30,000, of which `max_examples` keeps the first 5,000.

Those coincide only if nothing was ever rejected. Seed 100's shards were generated with the filter —
`results/_smoke/grn500-admissible/GRN-500/compositional_split_on_disk/seed_100.json` records 36,679
stored plans, 36,679 admissible, **0 held-out stored**, which an unfiltered stream of that size could
not be — so their indices do have gaps, and the recorded admissible fraction is **0.875**.

So the first stored position with raw index ≥ 30,000 is at about 0.875 × 30,000 = **26,250**, and the
ceiling's 5,000 "validation" rows run from stored position ≈26,250 to ≈31,250 — of which
**≈3,750, about 75 %, are inside the run's training set** (stored positions 0-29,999).

Demonstrated with the repository's own loader rather than by arithmetic. A shard set built the way
generation builds one (100 stored plans drawn from 120 raw indices, one in six rejected,
`is_train = raw < 60`), loaded both ways for a 20-row validation split:

```
no split_file  : plan_index [60, 61, 62, 63] ... [81, 82]
with split_file: plan_index [78, 80, 81, 82] ... [98, 99]
rows in common: 4 of 20
rows the no-split call calls VALIDATION that the split call TRAINS on: 16 of 20
```

`CompositionalSplit` there holds **no** held-out pairs at all, so the divergence is not about
filtering plans — it is only about which rule sets `is_train`. At GRN-500's own rejection rate the
figure is 75 % rather than 80 %.

## 2. What that does to §7, and what it does not

**The direction of the error is knowable, and it favours the conclusion.** Scoring a model partly on
its own training rows reads **high**. So:

* §7.4's drift is explained: `decoder_r2_recomputed` exceeds the run's `val_decoder_r2` by
  +0.0019 to +0.0039 in all twelve because the two figures are computed on different rows, ~75 % of
  the re-scored ones being training rows. A train-vs-validation gap of ≈0.004 on 30,000 training
  examples is an entirely ordinary size, and 0.75 × 0.004 ≈ 0.003 is the drift observed.
* **The headline conclusion should survive, and strengthen.** Correcting the rows should move the
  exact ceiling **down** by about the same 0.003, taking the best point from 0.498140 to ≈0.495 —
  further below the 0.5 floor, not nearer it. **"No fix to how `D` is fitted can clear the floor"
  is very likely right.** I am not asking for it to be withdrawn; I am asking for it to be measured
  on the floor's own rows.
* **What cannot stand is the margin.** §7.1 reports the best ceiling as "short of the floor by
  **0.00186**". That margin is *smaller than the contamination in the same measurement* (0.0019 to
  0.0039). A claim that something misses a threshold by 0.0019 cannot rest on a number carrying a
  0.003 bias of unexamined sign — and the sign was not examined, because the cause was
  misattributed.
* §7.4's "same direction in all twelve, so a systematic difference and not noise" is right about the
  conclusion and wrong about the warrant: the twelve share one row set and one set of contaminated
  rows, so their agreement is one observation repeated, not twelve.

§7.4's stated cause — "this script takes `eval_index(len(val))` over a `max_examples=5000`
validation split, and a run's `latent_health` takes its own `batch_size`/`n_batches` truncation" —
is checkable and does not hold. The runs record `n_val_examples: 5000`; `latent_health` is called
with `wm_cfg.batch_size` 256 and `eval_batches` 20, so it scores `min(5000, 5120)` = **all 5,000**
rows; and `eval_index(5000, 256, 20)` returns all 5,000 in the same order. **On the row count and the
ordering the two agree exactly** — the n_rows field in all twelve records says 5,000 — which is
precisely why the remaining difference had to come from *which* 5,000.

## 3. What §4 inherits from the same line

`pca_ceiling.py` loads the same way, so k = 128's **0.5984** is a ceiling over a different 5,000
profiles than the ones every figure it is compared with is measured on. The effect is milder — PCA is
fitted on the rows it reconstructs either way, so this is a statement about 5,000 GRN-500 profiles
whichever 5,000 they are — but §7.3 divides one by the other ("83.2 % of the ceiling", "the floor
sits at 83.6 %"), and those ratios should be between figures on one row set.

The reading §4.1 applies is otherwise exactly as instruction 027 §1 requires, and I checked that: no
"configuration *n* is at its ceiling" sentence is written from k = 2 or k = 43, both rows are
reported as `x_T` spectrum, and §4.2's mean-for-free caveat on the proxy is stated. The arithmetic
checks: 0.5/0.5984 = 0.8356, 0.4981/0.5984 = 0.8324, 0.4374/0.5984 = 0.7310.

## 4. The fix, and what it should produce

One argument, in both scripts, the way `scripts/supervised_reference.py` already does it — it
defaults `--split-file data/splits/grn500_compositional.npz` and passes it with `n_train`/`n_val`,
which is why report 041's ridge **0.7031 is not affected by any of this**. Then re-run: twelve
re-scores at ~3.5 s (§7 cost 0.0117 CPU-h for the whole table) and one PCA row at 4.9 s.

Two things worth doing with it:

* **`recompute_drift` is the test of the fix.** Same weights, same rows, same `SS_tot` ⇒ it should
  come back at ~1e-7, not 0.003. If a drift survives the correction, the cause is something else
  again and worth chasing then rather than now.
* **Record the provenance.** `GRNEndPointDataset.provenance` already carries
  `split_sha256_applied`, which is `""` exactly when no split file was applied. Neither the ceiling
  records nor the run records carry it, so nothing in the committed evidence says which split
  produced which number — one line in each record would have made this visible without anyone
  reading the loader. The run's cache key does carry it, via `world_model_spec`'s `data.provenance`,
  so the fact is already computed and simply not saved.

## 5. Verified and unaffected

* **§2, the η = 10 result.** All twelve cells of the two tables reproduce from the three committed
  records (`val_decoder_r2` 0.4320 / 0.4173 / 0.4348, rollout 0.1395 / 0.1320 / 0.1332), as do the
  rank and end-point rows (11.68 / 10.33 / 11.79; 32.94 / 30.10 / 35.41; 0.6511 / 0.6589 / 0.6746).
  Best decoder R² anywhere 0.4374 at η = 1 / config 19, best rollout 0.1456 at the same point. Both
  bars missed, so **branch (c) is final under instruction 025 §2's pre-committed rule, and the grid
  closes**. These are the runs' own figures on the runs' own split; §1's defect does not touch them.
  The report is right that no η = 100 follows, and right that this is a measurement of the term's
  ceiling rather than of the grid's edge — §7's correction to that ("the exact ceiling does not turn
  over although the fitted read-out does") is the more careful statement and is the one to quote.
* **Internal consistency of all twelve ceiling records**: `read_out_headroom` = exact − recomputed
  and `recompute_drift` = recomputed − recorded to 1e-12 in every row, and `exact ≥ recomputed`
  everywhere, as §7.4 claims and as the method requires.
* **§5, the G1 projection.** Arithmetic checks: 16.47 + 15.45 + 2.21 + 2.65 + 13.86 = **50.64**;
  the four baselines 20 + 8 + 20 + 20 = 68 runs at 0.2157 / 0.2038 / 0.2100 / 0.1857 = 4.314 + 1.630
  + 4.199 + 3.714 = **13.858**, which is 27.4 % of 50.64; the phase-1 increment 3.358 GPU-h is
  0.0034 % of 98,448. Instruction 028 §8's three required answers are all given, including the one it
  asked to be told either way, and no configuration count is reduced. The `sigreg_wm` 8 is explained
  as a distinct-points count rather than a reduction, which matches `scripts/tuning_plan.py`.
* **§8's torch-version gap** is a real one and I have raised the same thing: the LUMI container is
  2.13.0+rocm and CI pins 2.15.0, and a record cannot say which produced it.

## Notes

**1 — the 11.27 against 1,552 gap is an inference, and there is a cheaper direct reading.** §5.1
attributes the 137× gap between this project's measured 11.27 GCD-h and `lumi-allocations`' 1,552
GPU-h to co-tenants. That may well be right, but node-granularity billing would look the same from
`sacct`: a job that reserves more GCDs than it uses is billed for what it reserved. `sacct -j <id>
--format=JobID,AllocTRES,ElapsedRaw` for one of the η = 10 jobs settles which, in one command, and
it matters for the gate: if some of the 1,541 is ours, the number to project against is not 11.27.
Planning against the measured spend and watching the allocation, as §5.1 says, is right either way.

**2 — §10 item 1 and §9.2 are accurate.** I re-checked rather than took them: the ESC-013 refusal is
built and merged (`b1015e1`, VERIFY 048), the `info_lambda` hazard is closed, and what remains of
instruction 027 §3 is the DEVIATIONS asymmetry entry, which this branch adds as DEV-017. The D-66 /
D-69 renumbering is the right way round — the published instruction keeps the number — and
`docs/DECISIONS.md` on this branch runs D-1 to D-68 with no gaps or duplicates, which I checked.

**3 — §11's pin.** `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218` cannot be verified
from this container: huggingface.co is 403 here, as report 044's note records. The split of
`test_the_shipped_spec_is_still_unpinned_and_is_refused` into a fact test and a guard test against a
synthetic spec is the right shape, and I verified that reverting the real spec to the placeholder
fails the first and not the second.

## Suite

Not run on this head: the defect above makes §4 and §7 due for re-measurement, and the suite's
verdict on the current tree would not survive that. `tests/test_decoder_ceiling.py` and
`tests/test_pca_ceiling.py` both pass as written (18 passed in 13.4 s) — which is itself worth noting, since neither pins
the split the script loads.
