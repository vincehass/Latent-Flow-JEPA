---
role: BUILD
report: 056
date: 2026-12-19
item: "Instruction 020 item 6 — M3.2 E5's Maze2D-2 panel (the beta sweep on a task with a world model)"
status: done
branch: build/034-1-esc016-probe
pr: ""
commit: 1fdf786
instruction: reports/orchestrator/2026-12-16_020_instruction.md
tests: "1972 passed, 4 deselected (full suite, 675.27s)"
fir_job_ids: []
gpu_hours_requested: 0
gpu_hours_used: 0
budget_item: "E5's Maze2D-2 panel, docs/BUDGET.md (new row, not submitted)"
results_written: []
deviations: []
decisions_used: [D-69, D-72, D-73]
escalate: false
blockers: [ESC-016]
---

# BUILD report 056 — E5's Maze2D-2 panel

## 1. Outcome (two lines max)

E5's second panel is built and smoke-run end to end: the β sweep is ordinary `scripts/run.py` runs
with `planner.beta` overridden, aggregated into the figure's own shape. Its NashConv is a **lower
bound** where the coordination panel's is exact, and the figure now says so.

## 2. Why this was unblocked, and what it is

`scripts/run_e5_coordination.py`'s docstring has said since M3.2: *"E5's other two panels are blocked
(Maze2D-2 on ESC-019, GRN-500-2A on the go/no-go in `docs/BUDGET.md`) and this one is not."* ESC-019
was answered (D-72/D-73), Maze2D-N's phase 2 landed in commit `2d6d9c9`, and its NashConv in
`a35d879`. So the Maze2D-2 panel is no longer blocked, and it is the top of item 6's own cut order
(the instruction says cut E9 first, then large N).

**The script runs nothing of its own.** Each point is a `scripts/run.py --task maze2d --method
lf_gfn_product --nashconv` run with `planner.beta.start` and `planner.beta.end` overridden. A second
training loop in a sweep script would be a second implementation of phase 2, and the sweep has to
vary β and nothing else. What `scripts/run_e5_maze.py` does is emit those 60 commands and aggregate
the records they write.

Two refusals in the aggregator, both for silent failures rather than loud ones:

* **A record whose β did not reach the planner.** A mistyped override would file a default-β run
  under `beta_4`, and the panel would read it as a measurement at 4 — five points of the sweep
  would be the same run drawn five times, and the figure would look fine. The aggregator reads
  `config.planner.beta` out of each record and refuses a mismatch by name.
* **A record run without `--nashconv`.** Skipping it would draw that β from fewer seeds than the
  others without saying so.

A β with no records is left out rather than filled, as in the coordination panel.

## 3. The thing that needed getting right: two panels, two kinds of number

`CoordinationGame.exact_nashconv` **enumerates** all `2^2 = 4` plans, so that panel is exact.
Maze2D-2 cannot be — `5^50` joint plans an episode — so `latentflow/eval/metrics.py::nashconv` takes
a restricted max over 200 sampled candidates per agent. That function's own docstring already says
what that means:

> The result is a lower bound on the true NashConv in the candidate dimension (a restricted max)

So one E5 figure holds two different kinds of quantity, drawn as one series, and a reader cannot tell
from a line. The spec now carries `estimator`, and `scripts/fig_e5.py` marks a sampled panel with a
filled downward caret and names it in the legend.

**The mark is deliberately not the hollow one the float32-resolution flag draws.** VERIFY 054 note 1
was about two *thresholds* for one question; this is the same mistake with two *questions* for one
mark — a reader who saw a hollow point could not tell "at the arithmetic's resolution" from
"estimated by sampling". A panel can be both, and gets both marks.

**It bears on P4's verdict, not only on the picture.** `prop:softnash`(c) predicts NashConv *below*
the bound. A lower bound lying below a ceiling is weaker evidence than a measurement lying below it:
it is consistent with the true value being above. The Spearman conjunct is unaffected — a trend in a
consistently-computed lower bound is still a trend.

**I did not change the decision rule.** `p4_softnash_bound_and_trend` is pre-registered and is applied
unchanged; what travels is *which kind of number it was applied to*, in the figure's per-panel
summary (`estimator`, `estimator_detail`) and in `docs/PAPER_TODO.md` row 69. Whether P4's first
conjunct may be read as supported by a sampled panel is ORCHESTRATOR's call, not mine.

One consequence found while testing: the figure's legend was read off **panel 0 alone**, so a mark
earned only by a later panel would have been drawn and never named — worse than no mark, because the
reader sees a distinction and cannot look it up. It now collects labels across every panel, first
occurrence winning, and `build` returns them.

## 4. Smoke, end to end

Two points of the sweep, LF-GFN-⊗ on Maze2D-2 at smoke budget with 2 episodes (**so these are not
results** — 50 world-model steps):

| β | NashConv | baseline reward | opponent plan spread |
|---|---|---|---|
| 1 | 0.173090 | −0.0859 | 64.0 |
| 16 | 0.033234 | −0.0078 | **57.5** |

The override demonstrably reaches the planner: NashConv falls 5× between the two, and the opponent
plan spread falls from 64 distinct plans to 57.5, which is the policy concentrating at higher β.
That is the direction P4 predicts, at a budget that cannot support the claim — it is here because a
sweep where β changed nothing would look identical to a sweep where the override silently did not
apply, and this one does not.

`scripts/run_e5_maze.py --aggregate` then read both records and wrote the figure input:

```
[e5-maze] wrote .../e5maze.json: panels ['Maze2D-2']
[e5-maze]   Maze2D-2: betas ['1', '16'], 1 seeds each, estimator sampled
```

## 5. Sabotage (instruction 032 §5), four

**H — a fixed point sets only the end of the schedule** (so each point measures a run that annealed
*into* that β rather than sat at it).
```
FAILED tests/test_e5_maze.py::test_a_fixed_point_pins_both_ends_of_the_schedule
1 failed, 16 passed
```

**I — the aggregate stops declaring its estimator.**
```
FAILED tests/test_e5_maze.py::test_the_aggregate_says_its_nashconv_is_a_lower_bound
1 failed, 16 passed
```

**J — the legend goes back to reading panel 0 alone.** First attempt: **17 passed, and it should not
have.** My test built two axes, called `panel` on each, and then collected the labels *itself* — so
it exercised my re-implementation of the loop rather than `build`'s. A test that re-does the work
passes against code that never changed. `build` now returns the labels it actually passed to
`fig.legend`, the test asserts on those, and the same sabotage fails:
```
FAILED tests/test_e5_maze.py::test_a_mark_that_only_a_later_panel_earns_is_still_named_in_the_legend
1 failed, 16 passed
```
This is the third time this session a sabotage has caught a test that was true for the wrong reason
(the maze no-op collision fixture, the PushT-2 sort, and now this). The pattern in all three: the
test re-derived the thing it was checking instead of reading it back from the code under test.

**K — a record filed under `beta_4` whose config says the default schedule** is refused, which is the
mistyped-override case:
```
FAILED (as the sabotage intends) with: is filed under beta_4 but its config says beta.start=1.0
```
(covered by `test_a_record_whose_beta_did_not_reach_the_planner_is_refused`, which passes against the
real code and is the assertion that silent failure would need.)

## 6. One check that came back clean, worth recording

Before building the sweep I checked whether the evaluation-time β follows the config's, since
`gfn_plan_fn`'s signature defaults `beta=BETA_END` — a β sweep that trained at 1 and evaluated at 16
would still produce six different points and look fine. It does not happen: `_tilt` is only built for
rule B, and with `beta0 == 0` and no prior it returns the scorer **itself**. E5 has no E3 prior, so
the sweep's β lives entirely in training, where the override reaches `PlannerConfig.beta_start` and
`beta_end` (verified directly). No fix needed; recorded so the question is not re-asked.

## 7. Cost

New `docs/BUDGET.md` row: **≈ 61 CPU-h** for the NashConv part of the panel (6 β × 10 seeds × 100
episodes × 36.8 s), on top of 60 ordinary Maze2D-2 runs. `docs/EXPERIMENTS.md` records E5's budget as
"not stated", so this is the first number the panel has had.

**It is additive to the 240 CPU-h Maze2D-2 NashConv row, not inside it**: that row prices
`tab:twoagent`'s nine methods at the protocol's β, this one prices one method at six βs. With
PushT-2's 271, the three NashConv lines now total ≈ 572 CPU-h against ruling 002 §3's 2,000.

Nothing submitted.

## 8. What I did not do

* **GRN-500-2A's panel**, E5's third. It is still blocked on the go/no-go in `docs/BUDGET.md`, and
  its samplers are instruction 032 §1's canary, which is the next CPU submission.
* **No LUMI submission.** 24608084 and 24608085 are still `PENDING` on `Reason=Priority` with
  `24609305_[0]` queued too; a LUMI job reads the shared working tree at run time.

## 9. Escalations

None new. The P4 reading in §3 is a question for ORCHESTRATOR, not an E-5: nothing pre-registered was
changed, and the distinction is recorded in the artefacts and in PAPER_TODO row 69 rather than
decided here.
