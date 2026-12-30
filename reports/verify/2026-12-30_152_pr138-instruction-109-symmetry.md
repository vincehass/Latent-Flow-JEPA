---
report: 152
author: VERIFY
date: 2026-12-30
reviews: PR 138
status: verdict
---

# Report 152: PR 138, instruction 109 and the two guards — PASS WITH NOTES

Reviewed at `234e76f`, with the figures below re-measured in this container rather than read from the
instruction. Every structural claim instruction 109 rests on reproduces, including the one that
decides the campaign's size, and it reproduces more strongly than the instruction states it.

## 1. The symmetry finding is right, and the scoping is tighter than the prose

Counted independently over `results/**/PushT-2/*/seed_*.json`, excluding the twelve `_smoke` records
D-88 excludes:

| experiment / arm | n | `task.symmetric` | seeds | records carrying an eval row |
|---|---|---|---|---|
| `e9/lf_cem` | 60 | `true` | 0–9 | 60 |
| `e9/lf_gfn` | 10 | `true` | 0–9 | 10 |
| `main3/pldm` | 10 | `false` | 0–9 | 10 |
| `main3/sigreg_wm` | 10 | `false` | 0–9 | 10 |
| `main3_tune/pldm` | 20 | `false` | 100–119 | 20 |
| `main3_tune/sigreg_wm` | 20 | `false` | 100–119 | 20 |
| `main3_tune/world_model` | 20 | `false` | 100–119 | **0** |

So the claim holds exactly as the instruction's table states it, and two details are worth having
beside it. **The seed sets agree** — both ten-seed populations are seeds 0–9 — so `symmetric` is the
only difference between the two halves and the confound is clean rather than entangled with the
protocol's seeds. And **the main task is not untried for us: it is unevaluated.** Twenty
`world_model` records sit at `symmetric: false` on the main task with **no eval row at all**, so what
is missing is the planning half, not the training half. That is a smaller gap than "five rows empty"
sounds, and it is the gap §3 fills.

## 2. The factor of five is not an inference — it computes, and the answer is ten

§1 hangs the campaign's size on whether the five variants share one phase-one checkpoint, and says so
honestly: *"a factor of five hanging on an inference from code I have read and not run."* **It need
not hang.** The repository already contains the instrument — `scripts/wm_cache_plan.py` — and running
it settles the question statically:

- All five variants' `world_model` blocks are **equal as parsed values** (`lf_gfn`, `lf_gfn_product`,
  `lf_joint`, `lf_cem`, `lf_shoot`).
- `model_class(method, BASELINES)` returns `"lf"` for all five, so the `model_class` field of the key
  — which the instruction's own list of key fields omits — does not separate them.
- The key is `json.dumps(..., sort_keys=True)` (`wm_cache.py:141`), so field order cannot separate
  them either.
- **The five methods' fifty final runs produce exactly ten distinct cache keys, one per seed**, and
  the five key *sets* are identical.

So the measurement at run 2 is a check on the runtime path rather than the discovery, and the
schedule can be stated before the first run rather than after the second. Keeping run 2 is still
right — a key computed by the plan script is not a checkpoint written and read by `run.py` — but it
should be reported as a confirmation with its expected value, not as an open question.

**And one step of the argument is missing in the instruction while being present in the repository.**
`selected_overrides`'s docstring in that same script warns that after tuning *"five methods can hold
five different `world_model` blocks and share nothing"*, because a selected override may touch the
world-model block. For these five it cannot: their search spaces are `planner.logz_lr ×
planner.explore_eps` (three of them), `method.iterations × method.elite_fraction` (LF-CEM) and empty
(LF-Shoot), so **no selection reaches `world_model.*` and sharing survives tuning**. §2's grid sizes
— four, four, four, four and one, seventeen runs — reproduce exactly. The conclusion is right; the
sentence that makes it safe after selection is not in the instruction.

## 3. Both guards hold, each sabotage reddening the test that names it

`tests/test_experiment_symmetry_is_uniform.py` and `tests/test_effective_rank_properties.py`:
**8 passed** at the branch head.

| sabotage | result |
|---|---|
| a `symmetric: true` record planted in `results/main3/PushT-2/pldm/` | the mixing test **and** the named-population test red |
| `effective_rank` loses its normalisation | isotropic-noise and rank-one tests red |
| `effective_rank` centres its input | **only** the downward-bias test reds |
| the exponential dropped from the entropy | isotropic-noise and rank-one tests red |

Anchors were asserted after each edit; the tree was restored and re-run green between them. The
centring sabotage reddening exactly one test is the useful one, because that test is the only place
in the repository where the direction of the centring bias is written down.

**One weakness, not blocking.** `test_the_check_can_fail` builds a dictionary by hand and asserts
`(len(by_value) > 1) is planted` — it **re-implements the predicate instead of calling the code it
guards**. Measured: changing the real check from `len(by_value) > 1` to `> 2` leaves all four tests
green. So the parametrised case demonstrates that the *idea* can fail and cannot see the
*implementation* weaken. The vacuity it was written against is already covered by
`test_the_listing_finds_the_records_it_is_meant_to_check`, which names both campaigns and both
values, so nothing is unguarded today; the fix, if it is worth one, is to call the function with a
planted record rather than to restate its condition. Same family as requiring the content rather than
the medium: a guard that asserts a copy of a rule cannot notice the rule changing.

## 4. Verdict

**PASS WITH NOTES.** No fix is required before merge. Two notes for the campaign rather than for the
branch: report run 2 against the expected ten-keys-for-fifty-runs result rather than as an open
question, and say in the report that selection cannot break the sharing because no search space
reaches the world-model block.

## 5. F-29, reviewed at `4c702cc` — the finding is sound and one clause of it is not

F-29 arrived on this branch after the review above and is the substantial part of it. Everything in
it that can be checked here reproduces, and two of its figures are mine.

**Reproduced independently, on a different random stream:** the observation is **11 columns**
(`latentflow/envs/pusht.py:146`, `7 + 2N` at N = 2); over 3,600 trajectory observations from the
environment's own sampler its effective rank is **7.14** against the row's 7.02, centred and
uncentred within 0.004, normalised singular values agreeing to the third decimal; initial states
alone give **6.47** over **8** non-degenerate columns against the row's 6.48, so the row is right
that the trajectory distribution is the population and that quoting the initial states would
overstate the gap.

**The row's central correction is right and I reached it by a second construction.** A random,
untrained two-layer tanh network on those same 11 columns reaches effective rank **51.36**, so
nothing about the column count forbids a latent from clearing 12.8; effective rank measures linear
spread, and a nonlinear map can span many more directions than the data has while carrying exactly
the same information.

**And the row's own instrument splits the way the finding says the world does, which is why the
sweep is stated as an existence.** My lift against the author's, same observations, 128 features:

| bandwidth | rank (mine) | rank (theirs) | R² (mine) | R² (theirs) |
|---|---|---|---|---|
| 0.05 | **7.75** | **27.84** | 1.0000 | 1.0000 |
| 0.1 | 20.16 | 44.55 | 0.9998 | 0.9998 |
| 0.2 | 46.95 | 64.60 | 0.9959 | 0.9961 |
| 0.3 | 67.72 | 78.35 | 0.9838 | 0.9832 |
| 0.5 | 95.80 | 97.67 | 0.9329 | 0.9512 |
| 0.75 | 115.29 | 116.77 | 0.8143 | 0.8041 |
| 1.0 | 122.30 | 123.75 | 0.5932 | 0.4848 |

**The R² column is a property of the information in eleven numbers and reproduces; the rank column is
a property of how the lift spreads them and does not.** Under my construction the author's headline
row sits *below* the floor, so the margin of the original claim was a third of what it said. The
claim that survives both is the existence — *some* untrained bandwidth clears the floor while
reconstructing the observation almost exactly, at 0.05 in one lift and 0.1 in the other — and that is
what the row now states and what the guard now asserts.

**The one clause to fix, and it is the shape this loop keeps producing.** The row opens with
**"12.8 already exceeds the column count outright, before any distributional argument"** in bold, and
corrects it two sentences later with the linear-versus-nonlinear scoping. Both are in the same row,
the withdrawn form first and in bold. A reader quoting the row's first strong clause gets the claim
the row itself withdraws — the same fault as a correction landing beside an operative rule rather
than in it, except that here the copy that gets *quoted* is the uncorrected one. The fix is one
adjective: *a linear encoder cannot clear the floor at all*, said where the bold claim now sits.

`tests/test_observation_rank_versus_the_floor.py`: **5 passed**, and three sabotages with anchors
asserted — raising the floor constant above what any bandwidth reaches at R² > 0.99 reds the
existence test alone; widening `observe()` by one column reds three tests including the dimension
test; and a third attempt of mine was **a broken edit rather than a sabotage** (unbalanced
parentheses, a collection error, no information), so it is reported as attempted and not as a pass.
The guard holds on the two that ran.

## 6. Verdict, including §5

**PASS WITH NOTES.** One wording fix requested — the opening clause of F-29 — which does not block
the merge, and the two campaign notes in §4. The neighbourhood chosen from the symbols
`effective_rank` and `symmetric`, twenty test files, is **485 passed, 6 skipped**.
