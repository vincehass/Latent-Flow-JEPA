# Report 091 — the random-plan control, and what LF-Shoot's planner is worth

ESC-016 has spent five levers on the world model. **Nobody had established that the planner beats
one random draw**, and the control that would have said so was already in the repository, unused.
`scripts/run.py::_oracle_plan_fn` with `k=1` is it -- one uniform plan, no model, no search -- and
its own docstring says it answers "when a planner does badly, is that the world model or the
search?".

**All ten** GRN-500 seeds have now been run against `lf_shoot`'s Main-1 records, episode for episode
on the same graph. Seed 3 landed after VERIFY's review of the nine and is included here; every figure
below is the ten-seed population, and where a number changed with it the change is stated.

## 1. What was measured, and why the pairing is the whole instrument

**Every GRN-500 seed is its own environment.** `data_seed = args.seed`, so each seed builds its own
graph, pool, start states and target. A control run at seed s therefore has to share that seed's
problem instance with the record it is compared against, or the difference is between two problems
and not between two planners. `lf_shoot`'s ten records carry ten distinct `distance_start` arrays,
all at `eval_seed` 12345.

Each committed record carries a `graph_identity` block -- graph seed, edge count, mean in-degree, and
sha256 prefixes of the edge list, the edge weights, the steady state, the start-state pool and
`x_star` -- so the pairing is checkable without rerunning the generator. `n_edges` reads 1920 at every
seed run, matching `lf_shoot`'s `graph_n_edges`.

**The acceptance criterion is a tolerance and not a hash, and the first version of it was wrong.**
VERIFY and I had both written that the control's `distance_start` must hash-match `lf_shoot`'s. They
are not byte-equal: the maximum absolute difference over all ten seeds is **7.11e-15**, a JSON float
round-trip. A sha over serialised floats tests JSON round-tripping, not episode identity. I would not
have caught this at a tolerance of 1e-9.

`scripts/random_plan_control.py` is the instrument, committed with this report. It reproduces the
throwaway run it replaces to sixteen digits at seed 0, n=3: **1.3226648739738414** against
1.3226648739738414.

## 2. The result

`distance_ratio_to_start` is a ratio of two means over matched episodes, so the denominator is a
shared constant and the comparison belongs on the 100 paired per-episode distances. The ratio is kept
only as the per-seed summary.

| seed | random plan | LF-Shoot | episodes the random plan wins | difference, % of start distance |
|---|---|---|---|---|
| 0 | 1.2479 | 1.2621 | 57 of 100 | -1.41 % |
| 1 | 1.2483 | 1.2337 | 40 of 100 | +1.46 % |
| 2 | 1.2074 | 1.2157 | 58 of 100 | -0.83 % |
| 3 | 1.2480 | 1.2373 | 47 of 100 | +1.07 % |
| 4 | 1.2937 | 1.2907 | 45 of 100 | +0.30 % |
| 5 | 1.2332 | 1.2267 | 49 of 100 | +0.65 % |
| 6 | 1.2180 | 1.2262 | 60 of 100 | -0.82 % |
| 7 | 1.2323 | 1.2307 | 45 of 100 | +0.16 % |
| 8 | 1.2392 | 1.2902 | 68 of 100 | -5.10 % |
| 9 | 1.2235 | 1.2256 | 50 of 100 | -0.21 % |

**The last column is `sum(d_control - d_LF) / sum(d_start)`, so column 2 minus column 3 IS column 5**
-- checked, maximum discrepancy 2.9e-16 over the ten. **It was a different estimand until this
revision**, the mean of the per-episode fractions `(d_control - d_LF)/d_start`, which weights an
episode with a near start more heavily and is **not** the quantity the paragraph above it describes.
The two agree to about two thousandths of a percentage point (-0.471 % against -0.473 %), which is why
nothing looked wrong; **the disagreement with VERIFY's independent recomputation at seed 3 -- +1.045 %
against +1.070 % -- is what exposed it, and a near-agreement between two statistics is the easiest
kind of discrepancy to call rounding.** Neither reading changes the result: the drop-seed-8 figure is
+0.0406 % against +0.0403 %, and both put five of ten below zero.

**Taking the seed as the resampling unit, which is what it is here -- ten environments, not ten
training runs -- the mean difference is -0.473 % of the start distance, 95 % bootstrap CI
[-1.684 %, +0.455 %].** The interval contains zero. The random plan is the better of the two at
**five of ten environments**, and on the pooled 1,000 episodes it wins **519**. (At the nine seeds
VERIFY reviewed: -0.639 %, CI [-1.897 %, +0.334 %], five of nine, 472 of 900 -- reproduced to the
digit from `extra.per_episode` independently of our stored summary fields, report 115.)

**So LF-Shoot's planner is not separable from a single uniform draw on GRN-500.** That is the
finding, and it is stated as a null rather than as equivalence: 45 of 100 is not evidence of no
difference, and the honest form is the interval, whose widest excursion in LF-Shoot's favour is
+0.334 % of the start distance.

### 2.1 The bound that makes this a result rather than a shrug

A null between two methods is uninformative if the task's plan choice barely matters. **It is not the
task.** `greedy_oracle` carries `distance_ratio_to_start` in 1,000 committed records, and ten of
them are at the seeds this comparison is about:

| | `distance_ratio_to_start` |
|---|---|
| greedy oracle, **the ten seeds the planner was evaluated on** | **0.5814 - 0.6514** |
| LF-Shoot, ten seeds | 1.2157 - 1.2907 |
| random plan, ten seeds | 1.2074 - 1.2937 |

**The population, corrected twice and now read off the records rather than inferred.**
`results/grn500-oracle/` holds **1,000 records at 1,000 DISTINCT seeds spanning 0 to 9099, two
episodes each -- one record per seed.** Exactly **ten** of those seeds are in `EVAL_SEEDS`, and the
row above is those ten. My "200 episodes a seed" came from grouping the shards by `seed // 1000`,
which pooled **a hundred distinct environments into each "block"**, so the 0.5742 - 0.6588 I first
quoted is a range of block means and is **neither population**: all 1,000 seeds give 0.5285 - 0.7133.
**Replacing one wrong population with another is worse than the first error**, because the second
arrived in a correction and reads as checked.

**No overlap, and the two groups fall on opposite sides of 1.0.** A search over the true simulator
removes about 0.38 of the start distance; LF-Shoot and the random plan each *increase* it by about
0.25. So plan choice is worth a great deal on this task, and neither our planner nor the null
collects any of it.

**This claim needs no instrument of ours** -- no floor, no rank metric, no definition of collapse,
none of the five quantities ESC-016 has been arguing about. It is three distance ratios.

### 2.2 What it is not

- **Scoped to `lf_shoot`.** Four of the five LF families have no eval-seed GRN-500 records at all, so
  nothing here is said about LF-CEM, LF-GFN, LF-GFN-product or LF-Joint.
- **The oracle comparison is unpaired, and the limit is sharper than that word.** At seeds 0, 1 and
  7, **not one** oracle start distance appears among `lf_shoot`'s hundred at a tolerance of 1e-9, and
  the oracle's starts run higher (seed 0: 27.15, 27.19, 27.27 against 25.68, 23.96, 23.91). Neither
  record carries `graph_seed`, so **whether the two even share the environment is not decidable from
  `results/`** (VERIFY, report 115). The oracle therefore bounds the TASK and pairs with neither
  method. It does not touch the conclusion: the separation is one-sided under all three oracle
  populations, and the ratio already normalises by the start distance.
- **Seed 8, and the sentence that was wrong twice over -- first by assertion, then by population.**
  I wrote that dropping seed 8 turns the mean positive, having never computed it. **At the nine
  seeds VERIFY reviewed it does not**: -0.0853 % by the mean of per-seed means, -0.0853 % pooled over
  the remaining 800 episodes, -0.0944 % as a ratio of sums, negative under all three denominators
  (report 115). **At the ten seeds it does**: **+0.0406 %**, because seed 3's +1.05 % lands on the
  side that moves it.
  **So the finding is neither of our sentences: the sign of the seed-8-dropped mean is not stable to
  adding one environment**, which says the quantity is unresolved in both directions rather than that
  either method is ahead. Seed 8 accounts for **91 % of the ten-seed mean's magnitude** (0.473 ->
  0.041) and **42 % of the summed absolute per-seed differences**; both denominators are named,
  because the two figures differ and neither is wrong.
  **The decision that followed the false premise was still the right one** -- quote the interval,
  never the mean -- so the decision stands and both versions of the sentence go. **The rare direction
  of error: careful to the point of misstating the result against ourselves**, and a referee who
  recomputes finds it where finding it costs us credit. **That the next seed happened to vindicate
  the claim does not retire the fault**, since the claim was never measured at any population.
- **Complete at ten of ten.** Nothing is pending.

## 3. What this changes

1. **Every GRN-500 interval the paper quotes needs a sentence saying what the seed resamples.** Ten
   seeds are ten environments, and a referee reads a seed CI as training variance.
2. **The planner's own contribution is now a measured quantity and belongs in the paper**, beside the
   world model's. ESC-016's five levers all addressed the model; this says that even a working model
   would be handed to a search that, on this task, performs like one draw.
3. **Nothing here moves a floor or a bar.** The control selects nothing and enters no table cell.

## 3.1 A correction to this branch's own history

**Commit `688b98b` on this branch is titled "PROTOCOL item 22, and the estimand the per-seed column
actually was" and contains only the second half.** The `PROTOCOL.md` edit asserted that item 21's text
was present, item 21 lives on `orch/090`, the assertion fired, and the commit and the push were in one
command so it went out regardless. **An honest body under an overstated subject is still a branch that
reads as closed, and the subject is what survives a squash** -- the same fault as PR #99, by my own
hand, in the commit adding the register item about corrections that read as checked.

**Item 22 is on `orch/090` as `653b7ef`**, with the branch mistake recorded in the item itself.

## 4. The practice this bought

**A control that already exists, with a docstring naming the question it answers, is the easiest kind
to leave unrun** -- there is nothing missing to notice, no error to find, and `grep` shows it present.
Five levers were spent on one half of a two-part system before the other half was measured once. The
general form, for `PROTOCOL.md` if VERIFY agrees it generalises: **before attributing a failure to a
component, run the null for the component you are not blaming.**
