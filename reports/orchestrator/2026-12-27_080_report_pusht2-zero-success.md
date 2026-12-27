# ORCHESTRATOR report 080 — why PushT-2 succeeds nowhere, and the one thing that would change it

**Date:** 2026-12-27 · **Item:** E9, `tab:twoagent`'s PushT-2 group, P7 · 
**Branch:** `orch/080-pusht2-diagnosis`
Asked for directly by the principal at 17:03 UTC on seeing E9's seventy zeros: find the fix.

## 1. The answer in one line

**The task is correctly calibrated and solvable; the training data is not.** A search reaches 70 %
where the demonstrator that generates our data reaches 19 %, and the planner inherits the data's
modal behaviour, which is that the block does not move.

## 2. The task is not broken — and the record that says so was already committed

`results/_smoke/pusht-calibration/PushT-2/straight_push_sr_T16_f4_d20_k4.3_g0.13-0.17/seed_0.json`,
best-of-**192** over **60** episodes at the committed constants:

| | success rate | best distance, median |
|---|---|---|
| one pusher | **0.000** | 0.1307 |
| two pushers | **0.700** | 0.0285 |

That is exactly what D-27 calibrated for: `app:tasks`'s "one pusher cannot succeed in the step
budget" holds, and two pushers comfortably can. The reachable window, from the `--mode window`
record at the same constants: one pusher's **largest** displacement 0.0224 against the 0.080 it must
stay under, two pushers' **median** 0.1851 against the 0.170 they must pass. **OPEN** at both ends.

**A note on my own measurement, because it is the kind that quietly replaces a better one.** I re-ran
both modes here at best-of-**64** over **40** episodes and got **0.000 / 0.700** and a window of
(0.072, 0.185) — the same conclusion at lower power. That re-run **overwrote the committed records**,
whose K and episode count are three and 1.5 times larger, so I reverted it. **The committed
calibration is the stronger measurement and the conclusion is its, not mine**; mine is a successful
reproduction and belongs in this sentence rather than in the results tree.

**And the script now refuses to let that happen to the next reader.** VERIFY hit the identical
overwrite within the hour, which makes it a property of the tool rather than of either of us: the
results path is keyed on the **constants alone** — mode, horizon, force, damping, frictionloss, goal
band — and **not** on `--episodes`, `--best-of`, the date or the machine, so **the documented command
lands on the committed record every time.** `scripts/diagnose_pusht.py` now refuses to overwrite an
existing calibration, printing what that record holds against what this run would write, and pointing
at `--results-root` or an explicit `--overwrite`. **It is spelt `--overwrite` because `--force`
already means "override `pusher_force`"** — a collision the positive control caught, which is the
whole reason the refusal was run before it was believed.

**What the two runs together are worth, which is more than either alone.** VERIFY's at 40 episodes and
the committed record at 60 give **identical success rates**, and one-pusher best-distance medians of
0.1344 against 0.1307. **The one-pusher ceiling reproduces across episode counts and machines**, which
is a better basis for D-27's calibration than any single run.

**One check VERIFY asked for, and the answer inverts it.** It reported the restored record carrying
`sr_2_pushers: None`, which would mean the two-pusher figure was never in the file and this report
should cite a run instead. The committed record on main carries **`sr_2_pusher: 0.7`** — singular.
The key `sr_2_pushers` does not exist, so what was read as a missing value is **a field name that is
not the field's name**, which is `git_commit` from this morning in a different file. The citation
stands as written: 0.700 is the committed 2026-12-12 record's, at 60 episodes and best-of-192.

## 3. The data is the problem, measured rather than inferred

A fresh 400-episode shard from `scripts/gen_pusht2_data.py` at the committed defaults
(`goal_directed_fraction` 0.5, `epsilon` 0), 3.7 s of CPU:

| statistic | value |
|---|---|
| `success_rate_of_the_data` | **0.090** |
| `success_rate_goal_directed_continuous` | 0.2222 |
| `success_rate_goal_directed_quantised` | **0.1905** |
| `median_block_displacement` | **0.0058** |
| `fraction_block_moved` | 0.7675 |
| `median_quantisation_block_gap` | **0.0579** |

**So the demonstrator half of the data succeeds 19 % of the time and the whole data set 9 %, against
a search's 70 % on the same constants.** The block is touched in 77 % of episodes and moves a median
of 0.0058 — about a twentieth of what success needs.

**E9's seventy runs reproduce the data's modal episode and not much else.** Median block displacement
**0.0042**, against the data's 0.0058. `mean_log_reward` is **−0.022584**, and since the
environment's log-reward is `−‖x_T − x*‖²`, that is an end-state distance of **0.1503**, the
middle of the goal band `[0.13, 0.17]`, i.e. **the block finishes where it started**. The no-op's figure is
−0.022381, the same quantity to three decimals, which is why no arm separates from doing nothing.

**The 0.1503 is a DERIVATION, not a recorded field** (VERIFY's note on #94, a forward hazard rather
than a fault). No E9 record carries an end-state distance key; the figure is
`sqrt(-median(mean_log_reward))` = `sqrt(0.022584)`, and it is a distance **in the block's units only
because `log_reward_per_gene` is 0.0 in all seventy**, so that field is the raw `-||block - goal||^2`.
**PR #91 has just made the thing it derives from configurable:** under `latent_reward` the same field
is a squared distance in latent space and this square root silently stops being a distance in the
block's units at all. Anyone recomputing it on later records checks both flags first.

**And a correction on my own verification of that claim, which is this cycle's own fault committed
once more.** The commit that first wrote this paragraph said the flag had been "verified here, the
field has one distinct value". **The glob it ran matched nothing** — this branch was cut from main
before #93 landed E9's records, so the check reported agreement over an empty set. The claim is
nevertheless true: re-run after merging main, `log_reward_per_gene` has exactly one distinct value,
**0.0**, over all **70** records, and the only `distance` keys present are
`cem_best_elite_symmetry_distance` and `cem_mean_symmetry_distance`, so there is indeed no end-state
distance field. **A check over an empty population returns the answer you wanted and cannot fail** —
the same shape as the zero counts of report 068 and the lint rule nobody selected, and the reason it
is corrected in place rather than quietly re-verified is that the earlier commit message is on main's
history whatever this paragraph says.

**"No arm separates from doing nothing" is a fact about these seventy records and not about the
method** (VERIFY's correction on its own #93 finding, carried here because this report repeats the
observation). Section 5's diagnosis is why: the planner was trained on data whose modal episode does
not move the block, so **the comparison with the no-op was uninformative about the arm rather than
unfavourable to it**. The sentence that would be wrong is "the two-agent planner does not beat doing
nothing"; the right one is "on data that succeeds 9 % of the time, nothing here could have told us
either way".

**Stated precisely, because the looser version is tempting and I used it first:** what is measured is
that the *realised* end state does not move and that this matches the data's modal episode. That the
*model* predicts no movement for every plan is a reading consistent with it, not a measurement —
`model_log_reward_sd` is 0.0094–0.0145 across plans, which is not nothing. The fix below does not
depend on which it is.

## 4. The demonstrator is weaker than this project's own standard for an expert

`app:tasks` describes both task families' data as half uniform and half "from the expert", and
**GRN-500's expert is a greedy oracle search over the simulator** (DEV-001). PushT-2's is
`envs.pusht.reference_plan`: a single scripted three-phase push, computed from the start state and
the goal, with **no search at all** — its own docstring says so, "a data-coverage device and a
calibration probe, not an oracle".

**That asymmetry is the whole gap.** 0.19 against 0.70 on identical constants is the difference
between one scripted attempt and sixty-four perturbed ones. So the proposed change is not a new
licence — it is **making PushT-2's expert the same kind of object GRN-500's already is.**

## 5. The fix

**Generate the goal-directed half with a best-of-K search over perturbed reference plans, scored by
the true simulator, instead of one scripted plan.** `reference_plan` already takes `epsilon` and
`rng`, and `scripts/diagnose_pusht.py --mode sr` already performs exactly this search — the code
exists and is the thing that measured 0.700.

- **Cost:** 9.1 ms per episode today, dominated by one rollout; K rollouts on the directed half of
  6,000 episodes at K = 64 is roughly **15 CPU-minutes**, then one world-model retrain and E9's
  seventy runs again — about **three hours end to end on the M1**, inside what the window allows.
- **Not a floor, a threshold or a metric.** Nothing about success, the goal band, the radius or any
  eligibility limb moves. §5.6 is untouched: this changes what the model is shown, not what counts
  as succeeding, and the direction was fixed by the calibration record **before** any new data
  existed.
- **It carries DEV-025**, because D-76 fixed the mixture, and it needs the principal's word because
  D-76 mirrors a sentence of `app:tasks`. Put to him at 17:1x UTC with this report's numbers.

**What it does not promise.** It raises what the model is trained on; it does not guarantee the
planner clears the radius. If E9 re-runs at 0 on data that succeeds 50 %, the zero is then about the
method rather than the data, which is a *result* and a publishable one. Either way the present
seventy records cannot answer P7, and that does not change.

## 6. A second finding that caps every method on this task

**`median_quantisation_block_gap` is 0.0579 and the success radius is 0.050.** Mapping a continuous
plan onto the pre-registered 5×5 grid moves the block's end position, on a median episode, **by more
than the distance that defines success** — visible in the data as 0.2222 continuous against 0.1905
quantised. The action space itself can push a winning plan out of the goal, and no planner choosing
on that grid can recover it.

This is independent of everything above and holds whatever is done about the data. It belongs in the
paper wherever PushT-2's action space is described, as a stated ceiling rather than as a surprise in
a table: `docs/PAPER_TODO.md` row 81.
