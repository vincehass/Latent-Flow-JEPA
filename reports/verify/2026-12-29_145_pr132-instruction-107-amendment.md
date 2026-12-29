# VERIFY report 145 — PR #132, the amendment to instruction 107 before it runs

**Branch** `orch/113-instruction-107-amendment`, head `47c099ff`, one file, **+53 / −0**. Reviewed
ahead of #131 because BUILD starts instruction 107 when stage B ends and should run the amended
version. **Verdict: PASS WITH NOTES — one required fix, because the substitution check §6.1 orders
cannot be performed on the quantities it names; one required rule, because "sit close" decides nothing;
and one addition that is free and matters more than it looks.**

## 1. REQUIRED — the three metrics the substitution check names are in none of those records

§6.1 asks for "the retrained model's validation metrics beside the original record's, at minimum
`val_decoder_r2_rollout`, `val_decoder_r2` and `val_effective_rank`". **The eleven LF-Shoot GRN-500
records carry none of the three**, and this is read from the key list rather than from a `.get`, which
would have returned the same answer for a misspelling:

```
metrics keys, results/main1/GRN-500/lf_shoot/seed_2.json:
  distance_mean, distance_median, distance_ratio_to_start, distance_start_mean, eval_seconds,
  log_reward_max, log_reward_mean, log_reward_median, log_reward_per_gene, log_reward_start_mean,
  n_episodes, n_train_examples, n_val_examples, optimality_gap_log, phase2_seconds,
  plan_seconds_iqr, plan_seconds_median, success_rate, tau, train_end_point,
  train_end_point_relative, val_end_point, val_end_point_relative, wm_steps, wm_train_seconds
```

No `val_decoder_r2*` and no `val_effective_rank` at any level. **No `lf_shoot` record anywhere carries
the three together**; the methods that do are `world_model` (67 records), `lf_cem` (62), `pldm` (31),
`sigreg_wm` (30), `lf_gfn` (11) and two on Maze2D-2. So the check as written would be run against an
empty comparison and would print three pairs of nothing — the empty-set shape, one register up, in the
section added to stop an unsupported claim.

**The quantities that do exist, and they are a better fingerprint anyway.** Every one of the eleven
carries `val_end_point`, `val_end_point_relative`, `train_end_point`, `distance_ratio_to_start`, and
`extra.wm_history_tail`, whose last entry holds the final `decoder`, `end_point`, `info_nce`, `vc`,
`total` and `grad_norm` at step 19,999. A retrained run writes all of them. **The substitution check
should name those**, and the training-tail losses are the sharper half: they compare the model's final
objective state rather than a downstream evaluation.

## 2. REQUIRED — "if they sit close" is not a rule, and the data supplies the calibration

§6.1 says if the metrics "sit close, the substitution is defensible … if they do not, the retrained
model is a different model". **Nothing says how close.** That is the third decidability gap in a day —
after §1.3's withdrawn ×2 and §4's three readings — and it is the one with a calibration available in
the records, so it need not be arbitrary.

Across the ten committed LF-Shoot seeds:

| quantity | min | max | median | max/min |
|---|---|---|---|---|
| `val_end_point` | 2.0310 | 7.5598 | 3.9121 | **3.72×** |
| `train_end_point` | 1.8366 | 7.6065 | 3.7497 | 4.14× |
| `val_end_point_relative` | 1.963e−05 | 7.798e−04 | 2.738e−04 | 39.7× |
| `distance_ratio_to_start` | 1.2157 | 1.2907 | 1.2322 | **1.06×** |
| tail `decoder` at step 19,999 | 491.75 | 534.14 | ~507.8 | 1.09× |

**So the natural rule is the seed-to-seed spread of the same quantity at the same recipe**: a retrained
seed that lands inside it is as close as two runs of this recipe ever are, and one that lands outside
it is a different model by the only standard the project has. Note which way each quantity cuts —
`val_end_point` varies 3.72× between seeds and could hide almost anything, while
`distance_ratio_to_start` varies 1.06× and is where a real difference would show. **Write the rule on
the tight quantity and report the loose ones beside it.**

## 3. CONFIRMED at source — the prefix claim is exactly true, not merely defensible

§6.2 insists the 50 episodes be called "a prefix subset of the population the control was measured on"
rather than "the episodes the control was measured on". **The stronger reading is available and is
true**: `latentflow/eval/episodes.py:136-140` builds episode *i* from
`make_rng(eval_seed, "grn-episode", i)`, a function of the index alone, so the list is prefix-stable
and the first 50 of a 50-episode run are **bit-identical** to the first 50 of the 100-episode run.
Nothing is reshuffled or re-drawn when `n_episodes` changes.

That is worth saying because the careful wording invites the opposite inference — a reader told
"subset" may assume a sample rather than the same first fifty. The amendment's sentence is right and
can be sharpened: *the same first fifty episodes, by construction, of the hundred the control was
measured on.*

## 4. ADDITION, free and the same size as the effect — recompute the control on the same fifty

The control's 100-episode figure must not be compared against this measurement's 50-episode figure,
and the fix costs no rollouts: **the records carry `extra.per_episode` with 100-length `distance`,
`distance_start`, `log_reward`, `log_reward_start` and `plans` arrays**, so the control's own statistic
on the first fifty is computable from what is already committed.

It matters because the shift is not negligible against this comparison. Recomputing
`median(distance / distance_start)` on the first fifty against all hundred:

- LF-Shoot, ten seeds: differences **−0.00125, −0.00115, +0.00519, −0.00090, +0.01230, −0.00030,
  −0.00768, 0.00000, +0.00309, −0.00048**; median |shift| **0.0012**, max **0.0123**.
- `random_plan`, ten seeds: median |shift| **0.0017**, max **0.0088**.

**The planner-versus-random advantage this measurement sits beside is about 0.005 in the same units**
(−0.47 % of the starting distance, interval −1.68 % to +0.46 %). So an n-mismatch of up to 0.0123 at a
single seed is the same order as the effect, and in two seeds larger than it. Comparing fifty against a
hundred would put a bookkeeping difference inside the result. **Compute the control at fifty, state
that both are at fifty, and the comparison is exactly paired because the episodes are the same fifty.**

## 5. What is right

§6.1's separation of the scientific question from the gluing is exactly the distinction that matters:
*does a model trained this way rank plans the way the world does* is answered by a model trained this
way, and the bar on attributing the ranking number to the run that produced the control follows from
it. §6.3's instruction to report the retraining wall and the rollout wall separately rather than one
total is the project's components rule applied before anyone is tempted. And accepting fifty episodes
rather than doubling the rollouts is right for the reason given — the pooled interval was already about
0.054 where §4's categories separate at the scale of tenths.

## 6. Checks run

Record keys listed rather than queried. Episode construction read at
`latentflow/eval/episodes.py:128-140`. Spreads and prefix shifts computed in this container from the
twenty committed records. Secrets scan with the stored pattern: clean. Draft gate against
`origin/main`: clean.
