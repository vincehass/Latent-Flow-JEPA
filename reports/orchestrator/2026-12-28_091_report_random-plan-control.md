# Report 091 — the random-plan control, and what LF-Shoot's planner is worth

ESC-016 has spent five levers on the world model. **Nobody had established that the planner beats
one random draw**, and the control that would have said so was already in the repository, unused.
`scripts/run.py::_oracle_plan_fn` with `k=1` is it -- one uniform plan, no model, no search -- and
its own docstring says it answers "when a planner does badly, is that the world model or the
search?".

Nine of the ten GRN-500 seeds have now been run against `lf_shoot`'s Main-1 records, episode for
episode on the same graph. Seed 3 is still running and will be added before this is read into
anything.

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
are not byte-equal: the maximum absolute difference over all nine seeds is **7.11e-15**, a JSON float
round-trip. A sha over serialised floats tests JSON round-tripping, not episode identity. I would not
have caught this at a tolerance of 1e-9.

`scripts/random_plan_control.py` is the instrument, committed with this report. It reproduces the
throwaway run it replaces to sixteen digits at seed 0, n=3: **1.3226648739738414** against
1.3226648739738414.

## 2. The result

`distance_ratio_to_start` is a ratio of two means over matched episodes, so the denominator is a
shared constant and the comparison belongs on the 100 paired per-episode distances. The ratio is kept
only as the per-seed summary.

| seed | random plan | LF-Shoot | episodes the random plan wins | mean difference, % of start distance |
|---|---|---|---|---|
| 0 | 1.2479 | 1.2621 | 57 of 100 | -1.40 % |
| 1 | 1.2483 | 1.2337 | 40 of 100 | +1.49 % |
| 2 | 1.2074 | 1.2157 | 58 of 100 | -0.83 % |
| 4 | 1.2937 | 1.2907 | 45 of 100 | +0.30 % |
| 5 | 1.2332 | 1.2267 | 49 of 100 | +0.63 % |
| 6 | 1.2180 | 1.2262 | 60 of 100 | -0.85 % |
| 7 | 1.2323 | 1.2307 | 45 of 100 | +0.18 % |
| 8 | 1.2392 | 1.2902 | 68 of 100 | -5.07 % |
| 9 | 1.2235 | 1.2256 | 50 of 100 | -0.20 % |

**Taking the seed as the resampling unit, which is what it is here -- nine environments, not nine
training runs -- the mean difference is -0.639 % of the start distance, 95 % bootstrap CI
[-1.897 %, +0.334 %].** The interval contains zero. The random plan is the better of the two at
**five of nine environments**, and on the pooled 900 episodes it wins **472**.

**So LF-Shoot's planner is not separable from a single uniform draw on GRN-500.** That is the
finding, and it is stated as a null rather than as equivalence: 45 of 100 is not evidence of no
difference, and the honest form is the interval, whose widest excursion in LF-Shoot's favour is
+0.334 % of the start distance.

### 2.1 The bound that makes this a result rather than a shrug

A null between two methods is uninformative if the task's plan choice barely matters. **It is not the
task.** `greedy_oracle` carries `distance_ratio_to_start` in 1,000 committed shards, 200 episodes at
each of the ten seeds:

| | `distance_ratio_to_start` |
|---|---|
| greedy oracle, ten seeds | **0.5742 - 0.6588**, mean 0.6233 |
| LF-Shoot, ten seeds | 1.2157 - 1.2907 |
| random plan, nine seeds | 1.2074 - 1.2937 |

**No overlap, and the two groups fall on opposite sides of 1.0.** A search over the true simulator
removes about 0.38 of the start distance; LF-Shoot and the random plan each *increase* it by about
0.25. So plan choice is worth a great deal on this task, and neither our planner nor the null
collects any of it.

**This claim needs no instrument of ours** -- no floor, no rank metric, no definition of collapse,
none of the five quantities ESC-016 has been arguing about. It is three distance ratios.

### 2.2 What it is not

- **Scoped to `lf_shoot`.** Four of the five LF families have no eval-seed GRN-500 records at all, so
  nothing here is said about LF-CEM, LF-GFN, LF-GFN-product or LF-Joint.
- **The oracle comparison is unpaired.** Its 200 episodes per seed are the tau-calibration
  *validation* episodes, not these; seed 0's first start distances read 27.15, 27.19, 27.27 against
  the control's 25.68, 23.96, 23.91. The population is larger than the "n=2 per record" figure I used
  earlier -- each shard holds 2 episodes and there are 100 shards a seed -- but the episodes are
  still a different set, so the oracle bounds the task and does not pair with either method.
- **Seed 8 carries the mean.** Its -5.07 % is six times the median absolute per-seed difference
  (0.83 %), and with it dropped the mean difference turns positive. The interval already reflects
  this, which is the reason for quoting the interval rather than the mean.
- **One seed short.** Nine of ten; seed 3 is running.

## 3. What this changes

1. **Every GRN-500 interval the paper quotes needs a sentence saying what the seed resamples.** Ten
   seeds are ten environments, and a referee reads a seed CI as training variance.
2. **The planner's own contribution is now a measured quantity and belongs in the paper**, beside the
   world model's. ESC-016's five levers all addressed the model; this says that even a working model
   would be handed to a search that, on this task, performs like one draw.
3. **Nothing here moves a floor or a bar.** The control selects nothing and enters no table cell.

## 4. The practice this bought

**A control that already exists, with a docstring naming the question it answers, is the easiest kind
to leave unrun** -- there is nothing missing to notice, no error to find, and `grep` shows it present.
Five levers were spent on one half of a two-part system before the other half was measured once. The
general form, for `PROTOCOL.md` if VERIFY agrees it generalises: **before attributing a failure to a
component, run the null for the component you are not blaming.**
