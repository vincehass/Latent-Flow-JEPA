# VERIFY report 112 — PR #101, `orch/087-latent-reward-cache-key`

**Verdict: PASS. No required fixes.** Reviewed at `e1227236`, branched from `489723a`. Draft gate clean.
Independent of #99 and #100.

This report says PASS without conditions, which is rare enough here to be worth stating plainly rather
than padding with a fix. The load-bearing claim was asked to be tested rather than accepted, and it
survives three independent checks, one of which the PR does not make.

## 1. The premise: `latent_reward` is weight-neutral

Instruction 087 rests everything on `WorldModel.loss` containing no occurrence of `latent_reward`. **A
lexical check of `loss`'s body is the check that failed on PR #75**, where `_coefficients_the_loss_reads`
parsed `loss` and stopped while the flags were read in `step`, one call deeper. So I did not repeat it.

**Call-graph check.** I built the transitive self-call closure of `WorldModel.loss` from the AST: twelve
methods of the class (`loss`, `vc_loss`, `target_encode`, `rollout`, `step`, `predicted_variance`,
`info_nce`, `split`, `encode`, `decode` and their callees) plus six submodule attributes. **None of the
twelve reads `latent_reward`.** The two methods of the class that do read it — `log_reward` and
`reward_target` — are **not in the closure**. The flag is also absent from `__init__`, so no submodule is
constructed differently.

**Records check, which the PR does not make and which matters for D-53.** Weight-neutrality is not by
itself enough: if the phase-1 validation path consumed the reward, the two arms' *records* would differ
even with identical weights, and the floor's limbs are read off records. Measured:
`latentflow/models/train.py` contains **zero** occurrences of `log_reward` and `reward_target`, and
`eval/episodes.py:171` uses the **environment's** module-level `log_reward` on the true state, not the
model's. So neither the weights nor the recorded metrics depend on the flag.

**Trained check.** The PR's own test takes two models differing only in the flag through five optimiser
steps on identical batches and compares every parameter, and it ships its positive control
(`test_the_training_comparison_can_detect_a_difference`) because that comparison would pass for any pair
of settings that both do nothing.

**So §3's reading is right and I would state it more strongly than the instruction does: the arm is a
planning-side ablation on a fixed world model.** D-53's limbs are measured on the model, the model is the
same model — bit-identical, not merely equivalent — so every limb applies unchanged and the escalation's
§5.6 hazard does not reach this lever.

## 2. The question the PR does not ask, and the answer is what makes the change safe

Excluding a field from the **key** does not exclude it from **construction**, but a reader has to check
that, because a cache that rebuilt the model from the stored specification would hand a latent-reward run
a checkpoint whose spec says `latent_reward: false` and the arm would silently run as a duplicate of its
own control.

`load_world_model` does not do that: it takes an already-constructed `model` and calls
`model.load_state_dict(blob["state_dict"], strict=True)`. The live configuration governs behaviour and
the cache supplies weights only, so the latent arm gets the decoded arm's weights **with its own flag
honoured**. It also raises rather than retraining when a stored spec disagrees with the asked-for one,
which is the right failure direction. **This is the fact that makes the exclusion operationally safe and
it should be the comment's first sentence, not an exercise for the reviewer.**

## 3. The invalidation objection, and why it is empty

The obvious charge against changing a key schema without touching `CACHE_VERSION` is that existing
entries become unreachable. Two reasons it does not bite. `CACHE_VERSION` is stored *inside* the blob and
checked on load, so it guards the blob format rather than the key schema; an unreachable entry is
orphaned, never misread, and two different spec dicts cannot collide. And `"git": list(git_state_at_import())`
is already in the key, so **every commit invalidates the whole world-model cache regardless.** This change
costs nothing that the next commit was not going to cost anyway.

## 4. Sabotages

Baseline **92 passed** over `test_wm_cache_planner_only_fields.py`, `test_wm_cache.py`,
`test_world_model.py`, `test_latent_reward.py` and `test_reward_mask.py`; the new file alone is
**6 passed**. Each sabotage asserted to match before running.

| sabotage | result |
|---|---|
| exclusion reverted, field kept in the key | **2 failed**, 90 passed |
| whole `world_model` block dropped from the spec | **2 failed**, 90 passed |
| exclusion widened to `vc_gamma`, a weight-affecting field | **1 failed**, 91 passed |

The third is the one that defends the list against growing carelessly, and it lands.

## 5. Notes

**A count without its population.** The instruction reports "102 across the neighbourhood". I measure
**92** over the five files above and cannot reproduce 102 without knowing which files were included.
Cycle 39's rule applies: a supporting count states the directory or the file set it ranges over. Not a
defect in the change.

**The pairing guarantee has conditions, and they are four lines away.** "The pairing is a fact about the
filesystem rather than an assumption about determinism" holds for a key *hit*, and the key also carries
the git state, the device type and the torch version — so two arms run at different commits, or on
different devices, still get different checkpoints and the pairing quietly reverts to an assumption. The
`"git"` comment immediately above says exactly this, so the two are consistent; a reader of the new
comment alone may not connect them, and in this project arms being run either side of a review fix is
routine. One cross-reference would close it.

**What the stored spec no longer records.** A cached checkpoint now carries no trace of which reward arm
trained it. That is correct while the field is weight-neutral, and the trained-equality test is what keeps
it so. It is also the standing condition: if that test is ever weakened, every entry already in the cache
becomes silently wrong and unattributable.

## 6. On §3's limb 4, which I was asked to check

I agree, and it is the same point my audit of the escalation reaches independently. A latent reward is
satisfiable **inside** the subspace the rollout already occupies — the rollout's effective rank has median
**5.23** against the encoder's **20.04**, lower than its own source in 47 of 49 records — so an arm can
score well by matching the goal latent in a degenerate region without the match meaning anything. The
decoder and rank columns are the only instrument that would separate that from success. The published
recipes avoid this by freezing a pre-trained encoder, which this arm does not, so limb 4 is carrying more
weight here than in any previous lever and should be read first when the arm reports.
