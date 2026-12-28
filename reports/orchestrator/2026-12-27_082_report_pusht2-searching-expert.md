# Report 082 — PushT-2's searching expert, implemented and measured

**Item:** DEV-025, approved on a decision card 2026-12-27 20:35 UTC ("Regenerate with best-of-K
search"). `scripts/gen_pusht2_data.py`.
**Answers:** report 080's diagnosis — the task calibrates at 0.700 and the data succeeds at 0.090.
**Escalations:** none opened. ESC-016 is untouched by this.

## 1. What was implemented

`search_plan` draws the goal-directed half as a **best-of-K search over perturbed reference plans**,
candidate 0 being the episode's own plan and candidates 1…K−1 drawn at `search_epsilon`. Two flags,
`--best-of` (default **1**) and `--search-epsilon` (default **0.35**), and two new shard statistics,
`expert_best_of` and `expert_search_epsilon`, because a shard that does not say which expert drew it
cannot be compared with one that does.

**K is 192 and the perturbation 0.35, neither chosen from this measurement** — but **two different
things vouch for them, and this report first said "the calibration record" for both, which is wrong.**
`config.best_of` reads **192** in that record, committed **2026-12-12**. **0.35 appears in no record**:
it is a literal at `scripts/diagnose_pusht.py:88`, inside the search that produced the record. So the
record vouches for K and **the script** for the perturbation, and the second is the weaker of the two,
because a literal can be edited without any record disagreeing. (VERIFY, report 107 on PR #96; the
`--search-epsilon` help text at `:193` was already accurate, which is why only §1 was wrong.) Picking K from the new
data's success rate is how a deviation turns into selection on favourability; the K already written
down is the one that cannot be.

## 2. The design decision that is not implied by "add a search": the score is the QUANTISED plan

The shard stores `quantise(cont)` and the end state `rollout_discrete` reaches from it.
`median_quantisation_block_gap` is **0.0579** against a success radius of **0.050** (`PAPER_TODO` row
81), so **a search that optimises the continuous plan hands its winner to a quantiser able to push it
back out of the goal.**

It is not a theoretical worry. Over **40 seeds at K=8** the continuous and quantised scores pick
**different candidates on 21**; at seed 8 the continuous winner ends **0.1388** from the goal after
quantisation against the quantised winner's **0.0504** — **2.8× further**, on an episode where the
quantised winner is inside the radius and the continuous one is not. (VERIFY reproduces **23 of 40**
and a worst episode at **2.9×**; both are stronger than what I wrote, and the difference is which
seeds counted as a disagreement at the margin.)

**Two populations appear in this report and §2 as first written named neither.** The 0.0579 is from a
**400-episode** shard at data seed 0; §3's table is **120 episodes**, where the same statistic reads
**0.0695**. **And the single 0.0579 is not the figure to carry.** Over six 400-episode shards, one per
data seed, the gap is **0.0522, 0.0579, 0.0624, 0.0746, 0.0751, 0.0787** — **above the radius in 6 of
6, median 0.0685**, so the design decision is better supported than its citation, and 0.0579 is the
most conservative of the six. Its margin over the radius is **0.0079** against a spread of **0.0266**
across seeds, **3.4× the margin** — which is why `PAPER_TODO` row 81, the row that sends this to print,
now carries the range rather than a four-decimal point value. VERIFY's required fix on #96, measured
here independently and reproducing all six figures.

## 3. Measured, K=1 against K=192 on the same 120 episodes

| | K=1 (shipped) | K=8 | K=32 | K=64 | **K=192** |
|---|---|---|---|---|---|
| success rate of the data | 0.1250 | 0.1583 | 0.2167 | 0.2500 | **0.3167** |
| goal-directed half, quantised | 0.2586 | 0.3276 | 0.4483 | 0.5172 | **0.6552** |
| median block displacement | 0.0065 | 0.0077 | 0.0096 | 0.0096 | 0.0119 |
| CPU seconds, 120 episodes | 0.9 | 3.1 | 12.6 | 18.7 | 55 |

**The goal-directed half reaches 0.6552 against the 0.700 the 2026-12-12 calibration record
measured** — the task's calibrated ceiling, with the remaining gap sampling on 58 directed episodes.
**Overall shard success tops out near 0.32 by construction, not by fault**: D-76 draws half the
episodes uniformly at random and a random plan essentially never succeeds, so 0.5 × 0.6552 is the
mixture's ceiling and 0.3167 is at it.

Cost of the regeneration: **55 s per 120 episodes → ≈46 CPU-minutes for 6,000**, single-core, no GPU.

## 4. The existing row this falsifies, which is the half that is easy to skip

`success_rate_goal_directed_continuous` and `…_quantised` were a **pair measuring the grid's cost**:
the same plans, quantised and not. **At `best_of > 1` the pair stops measuring that**, because the
winner was chosen **for** its quantised end state, so its continuous counterpart is not a demonstrator
the grid was applied to. The columns **invert**: 0.6552 quantised against **0.2759** continuous at
K=192.

`PAPER_TODO` row 81 reads exactly that pair, and its claim — the grid can push a winning plan out of
the goal — is **still true** and now has to be sourced to a **K=1 shard** or to `diagnose_pusht.py`'s
own continuous search, never to the regenerated data's statistics. Row 81 scoped, and the comment at
the statistics' own site scoped with it, because that is where the next reader meets them.

## 5. Checks

- **`--best-of 1` is bit-identical to the shards that predate DEV-025**, plan for plan *and* in the
  generator's stream afterwards — asserted on both, since a search that drew and discarded a
  candidate at K=1 would shift every later episode's noise while leaving this plan alone.
- **Seven tests**, and six sabotages each asserted to land first: scoring the continuous plan **1
  failed**, ties to the last candidate **1**, candidate 0 drawn at `search_epsilon` **4**, the winner
  taken regardless of score **3**, the two expert fields dropped **2**.
- **The sixth sabotage did not land, and that is the finding of §5.** Deleting the `if best_of <= 1:
  return cont` early return left all six behavioural tests green — correctly, because at K=1 the
  candidate loop runs zero times either way, so neither the plan nor the stream changes. What it
  changes is **one extra true-simulator rollout per goal-directed episode on every shard ever
  generated at K=1**, which is the whole existing PushT-2 corpus. **A property no test can fail on is
  a property nobody is keeping**, so a seventh test now asserts the claim in the currency it is spent
  in — **zero scoring calls at K=1, exactly three at K=3** — and the sabotage lands against it.
- `ruff check` and `ruff check --select E501` clean; **119 passed** across the PushT-2 neighbourhood
  (`test_pusht2_data`, `test_pusht2_run`, `test_pusht`, `test_eval_pusht2`, `test_task_dims`,
  `test_record_data_provenance` and the new file).
- `PAPER_TODO`: **81 rows, no duplicate number, and no row's arity changed** — compared cell by cell
  against `HEAD`, not eyeballed.

## 6. What this does not do, and what BUILD is owed

**No PushT-2 number has moved.** This produces no shard: `--best-of` defaults to 1, so main's
behaviour is unchanged until the regeneration is ordered. The regeneration itself, the retrain and
E9's re-run are **BUILD's**, on the M1, ≈3 h, and the command is in §7 of the instruction that orders
them.

**And the thing DEV-025 already promised, repeated because this is the report a later reader opens:**
if E9 re-runs at zero on data that succeeds at 0.65, **the zero is then about the method rather than
the data** — a result, and a publishable one. Nothing here makes that outcome less likely; it makes it
interpretable.

## 7. The commands, for BUILD

Run **after** the residual/normalised predictor probe of report 079 §3, which is already queued and
answers a different question. ≈3 h on the M1 in all, of which ≈46 min is CPU-only generation.

**(1) Generate, into a data root of its own.**

```
python scripts/gen_pusht2_data.py --n-pushers 2 --best-of 192 \
    --data-root data/pusht2_k192 --results-root results/_smoke/pusht2_k192
```

**The separate `--data-root` is deliberate.** The generator writes
`<root>/n_2/shard_0.npz`, keyed on the pusher count and the shard alone, so running it over
`data/pusht2` would **replace the corpus every existing PushT-2 record was trained on** — the same
hazard the calibration script was taught to refuse four hours ago, except that here overwriting is
half-intended, which makes it the easier one to walk into. `--best-of 1` reproduces the old shard bit
for bit, so nothing is lost in principle; keeping both on disk means nothing has to be reproduced to
compare them.

**Check before training on it** — the shard record under `results/_smoke/pusht2_k192/` must carry
`expert_best_of: 192.0` and a `success_rate_goal_directed_quantised` near **0.65**. If it reads ≈0.26
the search did not run, and the retrain must not start.

**(2) Retrain the world model and (3) re-run E9** against `data/pusht2_k192`, unchanged in every other
respect: same seeds, same arms, same floors, same P7 rule. **Nothing about the eligibility limbs, the
goal band, the success radius or the decision rules moves** (DEV-025), so a re-run that still returns
zero is a statement about the method, and one that separates from the no-op is the first evidence P7
has had either way.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
