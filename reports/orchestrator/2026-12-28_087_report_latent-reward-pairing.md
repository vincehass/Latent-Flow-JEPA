---
role: ORCHESTRATOR
kind: report
report: 087
date: 2026-12-28
item: "The decoded and latent reward arms could not share a trained model, so the comparison was unpaired before it began"
status: done
branch: orch/087-latent-reward-cache-key
---

# Report 087 — one world model, two rewards: making that true rather than hoped for

**Raised by:** Vincent's decision of 2026-12-28 01:08 UTC to adopt the published-JEPA recipe as three
changes, the first being latent-space scoring. **Escalations:** none.

## 1. The fact that settles the design, verified rather than assumed

**`WorldModel.loss` contains no occurrence of `latent_reward`** — zero, measured over the method's
whole body. The flag is read by `log_reward`, `reward_target` and `latent_variance_penalty`, all of
which are on the **planner's** path. So phase 1 is byte-identical between the decoded arm and the
latent arm, and phase 2 is where they differ, which is exactly the thing under test.

**This dissolves the hazard that was pre-committed when the flag merged.** The worry recorded then
was that the latent reward "changes the quantity the floor is measured on rather than the model the
floor judges", making it the lever most able to commit §5.6's fault. It does not: D-53's limbs are
measured on the **model**, the model is the same model, so every limb applies exactly as before and
nothing is relaxed. The arm is a **planning-side ablation on a fixed world model**, not a candidate
world model, and no eligibility question arises at all.

## 2. What stood in the way, and it was in the cache key

`world_model_spec` put `dict(wm_kwargs)` into the key, and `latent_reward` is in that block. So the
two arms hashed to different keys and **could not share a checkpoint**. Two consequences, and the
second is the one worth a PR:

* it pays for a full phase-1 retrain per seed for an arm whose phase 1 is identical, and on GRN-500
  phase 1 is the expensive half;
* **it makes the comparison unpaired at the model.** The arms become two trainings whose agreement
  nobody has checked. With the field excluded they load **the same file**, and the pairing is a fact
  about the filesystem rather than an assumption about determinism across two processes.

`PLANNER_ONLY_WM_FIELDS = ("latent_reward",)` is stripped from the block. The key's own promise is
that a hit is the *same* model; a field that cannot change a weight does not threaten that promise.
Only the named field is dropped — an unknown or mistyped field is still in the key, so a typo in a
config cannot silently share a checkpoint with the setting it was meant to differ from.

No stale hit is possible: the key changes, so entries written before this are not found. They are
orphans, not wrong answers. (And the invalidation worry is empty in any case -- `git` is already in
the key, so every commit invalidates the cache.)

**What makes the exclusion safe is a property of `load_world_model`, not of the field** (VERIFY
report 112, and the question I had not asked). A hit loads a `state_dict` into a model the **caller**
constructed, so the live config governs and the flag is honoured. A cache that rebuilt the model from
the stored spec would hand the latent arm a checkpoint declaring `latent_reward: false`, and **the arm
would silently run as its own control**. That is now the comment's second sentence rather than
something a reviewer has to reconstruct.

VERIFY also tested the premise three ways rather than lexically -- the transitive self-call closure
of `loss` is twelve methods and six submodules, none reading the flag, and the flag is absent from
`__init__` so no submodule is built differently; and **the records, which I had not checked and which
D-53 is read off**: `train.py` has zero occurrences of `log_reward` and `reward_target`, and
`episodes.py:171` uses the **environment's** module-level `log_reward` on the true state. So the
model is **bit-identical**, not merely equivalent.

## 3. The pass rule, fixed before any run

1. **One trained world model per seed, loaded by both arms.** The record's cache key must be
   identical across the pair; if it is not, the pair is void regardless of its numbers.
2. **The eligibility floor is unchanged and still applies.** D-53's two limbs, D-56's and D-64's are
   measured on the shared model, so both arms inherit the same verdict. An arm is not admitted
   because its reward is new.
3. **The comparison is on the task metric, paired per episode**, over the same episode set — which,
   as of tonight, means **the same seed, because each seed builds its own graph, start states and
   target**. Interval overlap with the best cell, and a paired test on the per-episode values.
4. **The decoder and rank columns stay as diagnostics.** A latent distance means something only if
   the encoder separates profiles that differ, and the decoder R² was the evidence for that. The
   latent reward is satisfiable *inside* the rollout's own degenerate subspace — F-14 puts that
   subspace at median rank 5.23 against the encoder's 20.04 — so a plan can match the encoded goal
   while the decoded prediction is nowhere near it. **That is the failure this arm must be read
   against, and those columns are the only instrument that would detect it.**
5. **`log_reward_per_gene`'s divisor is the width of the vector whose squared norm was taken.** Under
   this reward that is `latent_dim`, not `obs_dim`; the flag's name misleads here and is not renamed
   (§5.18), with the caption fact carried on `PAPER_TODO` row 26.

## 4. Checks

- **6 tests**, three sabotages each asserted to land first: drop the whole `world_model` block
  **2 failed**, revert the exclusion **2**, keep only a fixed allow-list of fields **1**. Clean:
  **6 passed**; **92 passed over the five files** matching `cache`, `wm_cache` or `latent_reward`
  (VERIFY's count; my first figure of 102 stated no population and came from a wider selection).
- **The premise is measured, not read off the source.** `test_training_does_not_depend_on_the_planner
  _only_field` trains two models through five real optimiser steps on identical batches, differing
  only in the flag, and asserts every parameter is equal. If the flag ever reaches the loss this goes
  red before any run can be handed a checkpoint trained under the other setting.
- **That test has its own positive control**, because a comparison of two identically-seeded
  trainings passes for any pair of settings that both do nothing: a setting that *does* reach the
  loss (`predictor_width`) is asserted to come out different through the same code path.
- **The measurement for line length is `--select E501` or `awk 'length>110'`, never plain `ruff
  check`.** The comment this report's reviewer asked for ran into the sentence below it and made a
  139-character line; plain `ruff check` said *All checks passed!*, because `[tool.ruff]` sets only
  `line-length` and no `select`, so E501 is not in the enabled rule set — and `.github/workflows/
  tests.yml` does not run `ruff` at all, so CI would have gone green over it. **Third time in this
  project that a comment-only change has introduced an over-length line while `ruff check` reported
  clean, and the second time in an edit made to satisfy a review** (VERIFY report 112). Checked here
  with `awk` over every `.py` file this branch touches, not with the tool that has now missed it
  three times.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
