---
role: BUILD
report: 048
date: 2026-12-18
item: M3.2
status: in-progress
branch: build/020-5-maze-twoagent
pr: ""
commit: 29fd69f
instruction: reports/orchestrator/2026-12-17_026_instruction.md
tests: "1682 passed, 4 deselected in 524.38s"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
cpu_hours_used: 0.050
budget_item: "E5"
results_written: ["results/e5_coordination/{beta_1,beta_2,beta_4,beta_8,beta_16,annealed}/coordination/lf_gfn_product/seed_{0..9}.json"]
deviations: []
decisions_used: []
escalate: false
blockers: [ESC-019]
---

# BUILD report 048 — M3.2: E5's coordination panel, and P4 supported on the exact game

## 1. Outcome (two lines max)
E5's coordination panel is built, run on all ten seeds from a clean tree, and **P4 is supported**:
NashConv below the bound at every β for every seed, Spearman ρ = −1.000. The other two E5 panels
stay blocked (Maze2D-2 on ESC-019, GRN-500-2A on the 773.6 CPU-h go/no-go in report 047 §4a), and
the figure draws one panel rather than filling the gap.

## 2. Why this panel was available when the rest of item 6 is not
E5 sweeps three tasks. The coordination game is the only one needing neither a world model nor a
cluster, for two reasons that are properties of the task and not conveniences:

* `ex:qre` sets `u = log R̂` **equal to the payoff**, so the planner trains against the game's own
  exact log-reward. There is no `D ẑ_T` approximating anything, and **phase 1 does not exist here**
  — which is why ESC-019's "every planner binds one `x*`" has no purchase on it.
* The joint action space is `2² = 4` plans, so `CoordinationGame.exact_nashconv` **enumerates** it.
  `latentflow/eval/metrics.py::nashconv` samples (64 opponents × 200 candidates) and can only bound
  NashConv from below. This is the one place in the paper where `prop:softnash`(c) is checked
  against the real quantity rather than a sampled lower bound on it.

Everything needed already existed — the game with `exact_nashconv`/`logit_qre`/`f_beta` from M1.3,
`scripts/fig_e5.py`, and the training loop in `tests/test_planners.py`'s `prop:softnash` test. What
was missing was a runner across the protocol's ten seeds and the aggregation into the JSON the
figure reads. `scripts/run_e5_coordination.py` is both, with `--aggregate` as a separate pass so the
figure is never built from anything but records on disk.

## 3. The result

60 records, clean tree, `git_sha 29fd69f`, `git_dirty false` on all 60, `check_record` failures 0,
no local paths. 3.0 s a run at the protocol's 2,000 planner steps.

| β | NashConv (median) | range over 10 seeds | bound | resolution (quanta) | QRE total variation (max) |
|---|---|---|---|---|---|
| 1 | 6.1126e-01 | 6.086e-01 – 6.167e-01 | 1.386294 | 5,127,640 | 4.62e-02 |
| 2 | 2.2766e-01 | 2.183e-01 – 2.359e-01 | 0.693147 | 1,909,712 | 4.64e-02 |
| 4 | 4.5175e-02 | 4.063e-02 – 4.827e-02 | 0.346574 | 378,958 | 1.28e-02 |
| 8 | 1.3665e-03 | 1.138e-03 – 1.707e-03 | 0.173287 | 11,463 | 4.96e-04 |
| 16 | 4.7684e-07 | 3.576e-07 – 7.153e-07 | 0.086643 | 4 | 2.27e-07 |
| 1→16 | 4.5299e-06 | 3.219e-06 – 6.437e-06 | 0.086643 | 38 | 1.79e-06 |

**P4 supported = True**: below the bound at every β, for every seed; Spearman ρ = **−1.000**. The
verdict comes from `latentflow/stats/predictions.py::p4_softnash_bound_and_trend`, which reads
`stratified_bootstrap_ci` from `latentflow/stats/aggregate.py` — the one implementation, not a
second copy.

The QRE column is the check that the sampler approximates the thing `prop:softnash` is *about*
rather than merely scoring well: total variation to the exact logit-QRE falls to 2.3e-07, so at high
β the trained product sampler **is** the QRE to seven digits.

### 3.1 Two things the verdict alone does not carry
Both are results, not problems, and neither is re-tuned.

**The bound is supported but very loose at large β.** Measured NashConv falls about six orders of
magnitude across the sweep while `T Σᵢ log|Aⁱ| / β` falls only 16×, so by β = 16 the bound sits five
orders of magnitude above the measurement. "Below the bound at every β" is exactly what P4 predicts
and is true; it is **not** evidence the bound is tight, and a caption saying the sampler "approaches
the bound" would be wrong.

**The linear 1→16 anneal is worse than training at a fixed β = 16.** Checked paired across seeds:
worse in **10/10**, ratio median 9.00, range 6.33–12.67. One honest point about the schedule the
appendix names.

## 4. A precision fault I found in my own first run, and fixed
After committing the first sweep I checked the β = 16 records seed by seed. The ten values are
**exact integer multiples of 2⁻²³** — 3, 3, 3, 4, 4, 4, 4, 5, 6, 6 quanta of 1.1921e-07.
`exact_nashconv` is float64, but `q` reaches it from the planner as torch **float32**, and a
probability of `0.9999999403953552` is `1 − 6e-08`, sitting on float32 eps. At β = 16 the
measurement is therefore at the resolution floor of the planner's own output.

The records now carry `nashconv_resolution`, `nashconv_quanta` and `nashconv_at_resolution_floor`
beside the value, so nobody downstream reads `4.7684e-07` as four significant figures. That is the
over-precise cousin of inventing a number, and it is what turns into a wrong caption months later.
The method was **not** changed: computing `q` in float64 would alter the planner for one
experiment's benefit, and the precision is already gone by the time `measure` sees it.

What it changes, each checked rather than asserted:

* **P4's verdict stands.** 4.8e-07 against a bound of 0.0866 is five orders of magnitude; a
  1.2e-07 quantum cannot flip it. `test_the_resolution_floor_does_not_reach_the_bound_at_any_beta`
  pins that the tightest bound in the sweep is >1e5 quanta above the floor, so "below the bound at
  β = 16" is a statement about the sampler and not about float32. ρ = −1.000 likewise: the ordering
  is monotone with orders of magnitude between points.
* **The anneal ratio is resolution-limited, and my first commit message overstated it.** The
  denominator carries ~4 quanta. The direction (10/10 seeds) and the order of magnitude are solid;
  "9×" is not good to three figures, and §3.1 says so.

## 5. Tests
12 in `tests/test_e5_coordination.py`, covering what a clean figure would otherwise hide:

* the panel name is pinned against `fig_e5.py`'s own self-test, so the runner and the figure cannot
  drift the way `task_label` and `tab:twoagent` nearly did (report 047 §2.2);
* `measure` reads the **same** `softnash_bound` the figure plots, not the game's `nashconv_bound` —
  reporting one while plotting the other is how a disagreement hides;
* the annealed point is scored against β = 16's bound, the one its schedule **ends** at. Against
  β = 1's it would compare a 16-tempered sampler to a 16× looser bound, so "below the bound" would
  be nearly free. **Sabotage-checked**: re-pointing it at β = 1 fails that test and nothing else;
* a β with no records is left out of the aggregate rather than filled in;
* each β gets its own experiment directory, because `save_result` uses `experiment` verbatim and two
  βs sharing a label would overwrite one another and silently reduce the sweep to one point.

One thing I would have got wrong by assumption and did not: `p4_softnash_bound_and_trend` refuses a
Spearman over fewer than three βs, because two points are not a trend. That refusal is correct, so
the end-to-end test sweeps three.

Full suite `1682 passed, 4 deselected in 524.38s`; ruff at the four pre-existing errors.

## 6. What is left of item 6, and what gates it
* **E5's other two panels** — Maze2D-2 (ESC-019), GRN-500-2A (the 773.6 CPU-h go/no-go).
* **E6 (M3.3).** Its **success** panel is blocked on ESC-019 like everything else on Maze2D-N. Its
  **cost** panel may not be: P5's claim is about the slope `c₁` of planning cost against N, and cost
  is determined by shapes rather than by the goal's value — the same argument `scripts/run.py`
  already makes when it rebuilds an untrained planner to count FLOPs. I have **not** started it,
  because it needs phase 1 at six values of N across ten seeds and `docs/BUDGET.md` still carries
  Main-3's GPU as `\TBD` pending the M2.4 probes. That is a budget decision, not a coding one.
* **E9 (mirror PushT-2)** — unexamined this session.

## 7. Costs
No GPU. 60 runs × 3.0 s = **0.050 CPU-h**, local, CPU-only. The figure goes to `paper/figures/`,
which is git-ignored, and rebuilds from the committed `results/e5/figure_data.json` in one command.
