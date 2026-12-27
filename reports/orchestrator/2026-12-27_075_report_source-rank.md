---
role: ORCHESTRATOR
kind: report
report: 075
date: 2026-12-27
to: BOTH
items: [latent_health, F-14, F-15]
based_on: [docs/FINDINGS.md, reports/orchestrator/2026-12-27_073_instruction.md]
deadline: 2027-01-15
gpu_hour_budget: 0
---

# Report 075 — the rank loss is the rollout's, and the column that proves it

## 1. Where this came from

The question put to the loop was whether ESC-016 is JEPA representation collapse, since JEPA
models work in practice.
Answering it meant reading the 49 `method=world_model` records **as a set**, which nobody had done.
The instrumentation to answer it was already there and the answer had never been taken out of it.

## 2. What the records say

`latent_health` records two ranks and two R²s, and they separate the suspects: `target_effective_rank`
is the encoder's own representation of real end observations, `effective_rank` is the rolled-out
prediction, and the **two R²s use the same decoder `D`** — one on a real embedding, one on the
predicted latent.

| quantity | median | below the 12.8 floor | best |
|---|---|---|---|
| rank, `f_target(o_T)` | **20.04** | 23 of 49 | 38.94 |
| rank, `rollout(f(o_0), a)` | **5.23** | 35 of 49 | 30.55 |
| R², `D` on the real embedding | 0.1807 | — | 0.9900 |
| R², `D` on the predicted latent | **0.0118** | — | 0.8372 |

Paired within each run, the rollout's rank is lower in **47 of 49**, median ratio **0.486**, and the
same decoder is worse on the prediction in **46 of 49**. **The encoder builds a representation and
the predictor destroys it.** Every rank-1.04 figure quoted in earlier reports is the rollout's output,
not the representation — which is F-14, and it changes what ESC-016 is about.

This is consistent with the objective rather than surprising given it, and F-3 and F-4 already said
why: the decoder term is `D sg[f_target(o_T)]` with `target_encode` `@torch.no_grad`, so it trains `D`
and reaches the representation never; the end-point term matches `ẑ_T` to the target **in latent L2**,
which a contracting predictor satisfies by pulling both into a common low-dimensional region. Latent
L2 does not charge for losing the directions the decoder needs, and those are the hard-to-predict
ones. `self.predictor` is a plain 3-layer GELU MLP, `step` **replaces** `z` instead of updating it,
and `_mlp` puts **no normalisation** in the loop — applied 5 times on GRN-500, 16 on PushT-2, 50 on
Maze2D-2.

## 3. The caveat, and the column this report adds

That comparison crosses the **online** encoder with the **EMA target**, so it mixes "with and without
the rollout" with "online versus target". **The gap cannot be charged to the predictor on those two
columns alone.** `source_effective_rank` is the rank of `f(o_0)` — the same tensor the rollout
consumed, same batch, same encoder — so it differs from `effective_rank` in exactly one respect.
`z0` is bound to a name rather than inlined into `rollout` for that reason: a re-encode would be a
second population under an encoder with dropout or a running statistic.

It is a **diagnostic and not an eligibility limb**. `LATENT_FLOOR_KEYS` is unchanged, and a test
asserts the floor's key set beside the new metric, because a third rank sitting next to two that rule
is exactly what invites a later reader to apply the floor to whichever is at hand.

## 4. The second finding, which is about our own gate

**PushT-2's working run has `target_effective_rank` 7.84 — below D-53's floor — with decoder R² 0.9900
and rollout R² 0.8372**, the best numbers in the project, while GRN-500's best sit at target rank 38.94
and cap at 0.4374. So the rank floor is **neither necessary nor sufficient**. That is F-15, and it
belongs in the limitations whatever ESC-016 decides. It is not a proposal to move the floor: the floor
is pre-registered, four limbs over three rows, and changing it mid-escalation on a measurement that
suits the method is precisely what §5.6 forbids. It is a statement of what the floor does and does not
establish.

## 5. What follows, and what is not mine to decide

D-71's rollout-decoder term is the only live lever that attacks this mechanism directly — it decodes
the **prediction**, so the gradient reaches the encoder through the rollout. The six probes are queued
with BUILD and this report is the strongest argument yet for that lever.

The second candidate is new from this analysis and is **not** mine to rule: make the predictor step
**residual with a normalised latent**, so the iterate cannot contract to a point. It is cheap and
code-only, and it changes a pre-registered architecture, so it needs an answer and a DEVIATIONS entry, not an
instruction from me. Put to the requester in the thread.

## 6. Checks

`tests/test_source_rank.py`, 4 tests, **4 passed**. Neighbourhood — every test file importing
`models.train` — **222 passed**. Four sabotages, each asserted to have landed in the file before
running: source rank taken on the **target** instead of `z0` **2 failed**, taken on the **rollout**
**1**, `z0` re-encoded rather than the tensor rolled out **1**, hard-wired to the latent dim **1**.
`ruff check` and `ruff check --select E501` clean.

**The first sabotage found a hole and the fix is in the fixture.** On the first pass, substituting
`effective_rank(y)` for `effective_rank(z0_all)` left the file at **4 passed** — because the stub set
`o0 = oT` with an identity encoder, so `f(o_0)` and `f_target(o_T)` were the same tensor and the one
distinction the metric exists to make could not be tested. `_batches` now gives the end observation a
**lower rank by construction**, and the substitution gives 2 failed. **A metric whose whole point is
which of two things it measures needs a fixture in which the two differ**, and the stub that is
easiest to write is the one in which they do not.
