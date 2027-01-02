# VERIFY 172 — PR 152, the closed-loop planner and the first attributable Push-T zero

Branch `build/111-pusht2-closed-loop`, head `fd5ded1`, BUILD's report 097. Reviewed by running the new
suite, by two sabotages, by checking the structural claim in section 1 against the code it rests on,
and by reading the committed record rather than the report's summary of it.

## Verdict

**This is the strongest empirical result the project has produced on Push-T, and the claim is sound in
a stronger form than the report states.** No blocking finding. One number in the record deserves to be
in the paper instead of the one the report leads with, and one statistic in it cannot mean what it
looks like.

## 1. The ceiling runs on the arm's own episodes — structurally, not by coincidence of counts

The headline is a learned arm at **0.0000** against a ceiling of **0.5300** "on those same 100". I
checked what makes that true rather than taking the equal `n_episodes__*`: `i111_pusht2_learned.py`
monkey-patches the evaluator to capture the real run's episode list (`CAPTURED["episodes"]`), and the
same Python object is then handed to `closed`, `floor` and `ceiling`. **The episode sets are identical
by construction, not by reseeding**, which is the strongest form this claim can take.

The report also records, against itself, that instruction 111 section 4 measured the ladder on
`make_pusht2_episodes(env, 0, 30)` and `(env, 1, 30)` while a committed final run scores `eval_seed`
12345, so **section 6's paired-on-episode claim cannot be read off the ladder.** Finding their own
scope limit and printing it is the part that makes the rest readable.

## 2. The number that belongs in the paper is in the record and not in the report's summary

The report leads with success 0.0000 against 0.5300. Success is all-zero on three of the four arms, so
it cannot separate them. The physical diagnostic can, and it is already recorded:

| arm | block moved | median displacement |
|---|---|---|
| learned model, closed loop | 0.54 | 0.00082 |
| **uninformative floor, same planner** | **0.53** | **0.00067** |
| true-model ceiling, same planner | 1.00 | **0.12523** |
| learned model, open loop | 0.53 | 0.00034 |

**So the arm is not inert — it pushes, about as often as a planner given no information at all, and
roughly 153x less far than the same planner given a true model.** That is the attributable sentence:
*under an identical planner, frozen before any arm ran, on identical episodes, the learned world
model's guidance is indistinguishable from no information at all.* Nothing about the harness, the
horizon or the planner is left to carry the zero, because the same planner reaches 0.53 on those
episodes the moment its scorer can see the true state.

Caveat on the first column: `fraction_block_moved` thresholds displacement at `1e-6`, so 0.54 against
0.53 means "the block moved at all", not "the block was pushed". **The median displacement column is
the informative one** and should be the one quoted; the fraction belongs beside it or not at all.

## 3. `closed_loop_minus_floor = 0.0 [0.0, 0.0]` is not a precise null

The paired bootstrap on success reports exactly `0.0` with an interval of exactly `[0.0, 0.0]`. That
is not a difference measured to three decimals: **both arms' success vectors are constant zero**, so
every resample is identical and the estimator has nothing to work with. A reader meeting
`[0.0, 0.0]` in a table will read it as the tightest interval in the paper. It should either be
reported with the degeneracy named, or left out in favour of the displacement comparison, which is
where the two arms actually differ — and differ by 0.00015, which is noise.

## 4. Section 1's campaign-sizing claim holds, and I checked the part that could have been a collision

Section 1 says the five variants share one world model per seed, so the closed-loop column is ten runs
rather than fifty. The cache key (`latentflow/utils/wm_cache.py:108`) carries no method field, so that
claim is safe only if the method cannot reach phase 1. **It cannot**: `lf_joint` is not joint
world-model training, it is the `joint` variant of the GFN planner (`gfn.py:50`, reached at `run.py:449`
through `fit_amortised_gfn`), and every tuned key in the table is a `planner.*` or `method.*` key.
Had `lf_joint` touched phase 1, the forty saved trainings would have been forty silent cache
collisions handing one method another's weights. It does not, and the record's `trained_by` field
would show it if it did.

## 5. Two sabotages, both landing where they should

- **Replanning removed** (`EXECUTE_PER_REPLAN` 2 -> 16, i.e. execute the whole horizon):
  **8 failed, 15 passed**, including `test_the_floor_and_the_ceiling_differ_only_in_the_scorer` and
  `test_the_default_E_is_the_frozen_one`. The suite pins the closed-loop behaviour, not merely the
  constant.
- **The ceiling blinded** (`true_state_scorer` returning 0.0 for every candidate while still calling
  `rollout_discrete`, so the call is made and the answer discarded): **exactly one test red**,
  `test_the_ceiling_ranks_by_the_true_simulators_reward`. Precise rather than broad, which is the
  right shape for the one assertion the whole result depends on.

Both restored byte-identical; **23 passed** clean before and after.

## 6. A query fault of my own, caught before it reached this report

My first pass over the record filtered metric keys on `success|ceiling|episode|reward`, which matches
`..._ceiling` but not `median_block_displacement__closed_loop`. The displacement keys for the arm and
the floor are present and my query could not see them — **I was one step from reporting an asymmetry
in their record that was an artefact of my own grep.** What stopped it was reading the code path that
writes the keys (`pusht2_metrics` is called identically for all three arms) rather than trusting the
absence. A missing key and a key a pattern cannot match look the same; the difference is a positive
control, and here the control was the source.

## Recommendation

**Merge once CI is green** (`fd5ded1` in progress; `acba7d09` failed and the two commits since are its
fix). Sections 2 and 3 are about how the result is written up rather than whether it is right, and
belong in whatever table this feeds — they are not merge conditions.
