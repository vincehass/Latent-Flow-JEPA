# VERIFY 171 — PR 153, the field's metrics and the degenerate policy as a control

Branch `orch/114-standard-metrics`, head `76d5cd0`, four commits, 444 insertions across five files.
Reviewed by running the metrics on a real SERGIO graph in this container, by sabotaging the guard the
PR was written around, and by applying `scripts/run.py`'s own serialisation to the outcome the change
returns. CI green at every head.

## Verdict

**The metrics are right and the guard is real. One thing should be fixed before this merges**, and it
lands in every record of the gene campaign rather than in a test: `run.py:2344` writes two new arrays
into every record, one of which is not per-episode at all, and the exclusion list written for exactly
that hazard was not extended.

## 1. The change puts `o_0` and `x_star` into every committed gene record — 93 % of the block here

`evaluate_grn` now returns `o_0` (episodes x genes) and `x_star` (genes) beside `x_T`. The gene record
site serialises the outcome **generically**:

    "per_episode": {k: np.asarray(v).tolist() for k, v in outcome.items()
                    if k not in ("x_T",)},

`x_T` is excluded by name. The two new keys are not. Measured on a 60-gene graph, 2 episodes, the
no-op plan, applying that exact comprehension to the real outcome:

| | bytes |
|---|---|
| `per_episode` as `run.py` would write it | 3,798 |
| **of which `o_0` + `x_star`** | **3,519 (93 %)** |

The production task is 500 genes, so the same two arrays are roughly 8.3x that per record, in a public
repository, on every seed of every gene run.

**The part that makes it worth a line rather than a shrug: it is incoherent in its own terms.** The
record now keeps the two arrays the metrics **cannot** be recomputed from and excludes `x_T`, the one
they can — so the bytes buy no recomputability. Either `x_T` joins them and a later recompute becomes
possible, or all three stay out and the metrics are read from `metrics`, where this PR correctly puts
them. What is there now is the cost of the first with the capability of the second.

One line: `if k not in ("x_T", "o_0", "x_star")`.

## 2. `x_star` is one vector under a key named `per_episode`

It is 1-D, length 60 here against every sibling's length 2. Every consumer I checked reads named keys
— `esc014_references.py:121` and `:206`, `run.py:592` — so nothing zips it by episode index today and
this is latent, not live. It is still a row of the wrong shape sitting in a block whose name promises
one value per episode, and the next person to iterate that block generically will find it.

## 3. The tie-break guard is genuine, and sabotage shows it in both directions

The PR's own account: an all-zero predicted delta under a stable `argsort` returns genes `0..k-1`,
which scores full overlap whenever the true DE genes are the lowest-indexed — as they are in any
synthetic fixture. The repair makes a zero-magnitude gene ineligible for the top k.

Reinstating the naive `np.argsort(-np.abs(delta_row))[:k]` and running the suite:
**2 failed, 6 passed** — `test_doing_nothing_scores_the_start_distance_and_no_overlap` and
`test_a_prediction_that_moves_nothing_cannot_score_full_overlap`, the two written for it, and only
those. Restored byte-identical, **12 passed** across both new test files (72.8 s).

So the guard holds and the tests are not passing over an absent condition. This is R10's pattern
arriving inside a metric instead of inside a policy, which is the useful observation in the PR.

## 4. A scope note on that guard, measured: the real degenerate policy is not the zero-delta case

Running the genuine no-op plan (all actions 0) through the true simulator:

    mae 0.440726   mae_start 0.380006   delta_pearson_mean 0.268280
    de_top20_overlap_mean 0.350000   de_chance_level 0.333333

The simulator keeps evolving the cells, so doing nothing does **not** produce a zero delta — it
produces unstructured noise, and the overlap lands at 0.35 against an analytic chance level of 0.333.
**The metric reads correctly here, but not because of the eligibility rule**, which never fires on a
simulated outcome. The rule protects against a *model* predicting exactly no change, which is a
different degenerate case and worth naming as such in the docstring rather than leaving the two to be
read as one. Note also that `mae` is **worse** than `mae_start`: doing nothing moves the profile away
from the target, which is exactly why reporting `mae_start` beside it is right.

## 5. The key name varies with the data

`f"de_top{k}_overlap_mean"` takes `k = min(k, n_genes)`. At 500 genes the key is
`de_top20_overlap_mean`; on a smaller task it is not. A table keyed on the 500-gene spelling will find
nothing for a smaller arm and read it as absent rather than as differently named — the shape of
"a zero from a pattern that cannot match". A fixed `de_topk_overlap_mean` with `de_k` beside it, which
the PR already records, carries the same information without the collision.

## 6. The 0.0475 floor in the comment has no witness in this repository

The chance-level comment reads: *"the measured random-plan floor is 0.0475 over 20 episodes"*. That is
the number a reader would cite, and `grep` over `results/` finds no record carrying `de_top` or
`de_chance_level` at all, so nothing in the repository reproduces it. The analytic 0.04 needs no
witness and stands on its own; the measured 0.0475 either gets a committed record or stops being a
number in a comment.

## 7. What is right

The argument for reporting MAE, delta correlation and top-k DE overlap *beside* `distance_ratio_to_start`
rather than instead of it, with the reason given for both halves. The delta measured from `o_0` as the
control population, which is what the perturbation literature scores. The analytic chance level, which
lets the overlap be read without a second baseline. `nan` rather than `0.0` for an undefined
correlation, with the reason stated. `--constant-plan` validating its length against the task's horizon
and its actions against `0..n_genes`, and refusing rather than padding — a short list padded with
no-ops would not be the policy the row claims. And the note that the list is target-specific and must
be recomputed per construction, which is what stops F-31's bar being carried across where it measures
nothing.

## Recommendation

**Merge after §1.** §2, §5 and §6 are one line each and can ride the same touch or a later one; none of
them blocks. §1 does, only because this PR is upstream of the gene campaign and a record's schema is
the one thing a later run cannot repair.
