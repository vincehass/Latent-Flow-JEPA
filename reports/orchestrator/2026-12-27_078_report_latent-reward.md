# ORCHESTRATOR report 078 — the reward, taken in latent space

**Date:** 2026-12-27 · **Item:** ESC-016 lever 1 · **Branch:** `orch/078-latent-reward`
**Stacked on** `orch/077-declare-partition`, which is stacked on `orch/076-residual-predictor`.
**Merge order: #89, then #90, then this.** The three touch the same anchor lines in twelve method
YAMLs and the same region of `WorldModelConfig`; based on main this would have conflicted twice.

## 1. What this is, and why it was not ORCHESTRATOR's to decide

`world_model.latent_reward`, default **false**. At `true`:

    log R_hat = -|| z_T_hat - sg[f_target(x*)] ||^2        instead of    -|| M (D z_T_hat - x*) ||^2

with `tr(Sigma_omega)` in place of `tr(D Sigma_omega D^T)` as the variance-aware term. It is the
**end-point training term of eq. (wmloss) evaluated at the goal**: the quantity the objective already
optimises becomes the quantity the planner ranks, and the decoder leaves the planner's path.

The case is F-14, measured over all 49 `method=world_model` records: encoder rank median **20.04**
against rolled-out rank **5.23**, lower within the same run in **47 of 49**; the same decoder at
median R² **0.1807** on a real embedding against **0.0118** on the prediction, worse on the
prediction in 46 of 49. The reward is the one quantity in the system that reads
`D rollout(f(o_0), a)`, and nothing in eq. (wmloss) trains that composition. D-71 pays for it with a
third decoder term. **This removes the requirement instead, which is why published latent world
models need no decoder at all.**

It restates `prop:endpoint`(c) and `ex:bias`, so it is a paper-level change, which made it the
principal’s call rather than mine.
Approved at 16:06 UTC on a statement of the three costs below. **DEV-024.**

## 2. The three costs, stated before the flag existed rather than after a result

1. **`prop:endpoint`(c) and `ex:bias` are written in measurement space** and both carry `D`'s
   spectrum. `PAPER_TODO` row 79.
2. **It moves the decodability problem rather than removing it.** A latent distance means something
   only where `f` separates measurements that differ, and the decoder R² was the **evidence** for
   that — which is what D-53(b)'s floor rests on. So the decoder and rank columns stay as
   diagnostics, no floor is relaxed or replaced, and the paper owes a sentence on what makes the
   latent distance meaningful. Row 80.
3. **It does not generalise.** `measure_dim = 9` on PushT-2 and pixel Push-T: `x*` is a block pose
   the encoder has never seen. Those tasks keep the measurement-space reward, so a results table can
   hold cells produced under two rewards and the caption has to say so. Row 80.

## 3. The refusals, which are half the implementation

Each of these would otherwise score a **different quantity and say nothing about having done so**, so
each raises rather than degrades:

- **A reward mask.** D-73's `M` indexes measurement slots; a latent coordinate is not one. Raised in
  `log_reward` **and** at the planner's entry point `model_log_reward`, because the refusal has to
  hold where the planner enters and not only one call deeper — F-16's lesson, from the flags that
  were unreachable from the command line while `test_configs.py` was green.
- **`measure_dim is not None`.** `reward_target` refuses it by name, with the reason and the
  alternative in the message.
- **`reward_target` off the flag.** So a caller cannot assemble the latent reward by hand while the
  config says the reward is decoded.
- The goal is embedded by `target_encode`, **not** `encode`. The end-point term's right argument is
  `sg[f_target(.)]`, and using the online encoder would make the planner's reward a different
  quantity from the loss it is meant to be — **a difference that is invisible at convergence, which
  is the worst way for two things to differ.** The test perturbs the encoder first, because without
  that the two functions are identical at initialisation and the assertion passes for either.

`latent_variance_penalty` is written as `variance_penalty`'s **sibling, not a branch inside it**:
that method's name is a claim about which trace it computes and `tests/test_world_model.py` checks it
against a dense `D @ diag(s) @ D.T`.

## 4. The divisor nobody would have noticed

`planner.log_reward_per_gene` (D-39) divided by the measurement width. Under this reward the error
vector is `d`-wide, so a 128-wide latent error divided by 500 genes sets `beta`'s effective
temperature from a width the error does not have. **Stated as one rule rather than two: divide by the
width of the vector whose squared norm was taken.** The flag's *name* misleads under the latent
reward and is **not** renamed — it appears in every GRN-500 LF-GFN config and in D-39, and §5.18's
reason covers a flag as much as a report number. The test uses `obs_dim = 12` against
`latent_dim = 16` so that a divisor taken from the wrong one is visible; equal widths would pass for
either.

## 5. Checks

- `tests/test_latent_reward.py`, **13 tests**, all passing. The default is asserted against an
  **explicit reconstruction of the formula**, not against `log_reward` calling itself.
- **Six sabotages, each asserted to have landed:** online encoder for the target **2 failed**;
  measurement variance penalty **1**; mask refusal deleted **1**; `measure_dim` refusal deleted
  **1**; default flipped to `true` **4**; per-gene divisor left at the measurement width **1**.
- `tests/test_task_dims.py`'s `GRN500_KWARGS` went **red before anything was committed**, for the
  third consecutive flag. Pin updated; moving it is safe because `wm_cache.py:95` keys on
  `git_state_at_import()`.
- **CLI reachability measured directly**: `apply_override(cfg, "world_model.latent_reward=true")`
  is accepted. Declared in all **twelve** method configs at the value each already resolved to.
- `ruff check` and `ruff check --select E501` clean on every touched file.
- The neighbourhood was selected **by enumeration, not intuition** (report 057's lesson): every test
  file naming a reward, a world-model config or `world_model_kwargs`.

## 6. What this does NOT do

**No record has been produced under the flag, and none may be read into a table until a decision rule
is fixed in a further entry**, the way DEV-022 does for the residual step. Choosing a reward after
seeing which reward suits the result is §5.6's fault, and this is the lever most able to commit it,
because it changes the quantity the floor is measured on rather than the model the floor judges.

## 7. Carried: the DEV-020 paragraph that was owed

VERIFY's structural note from #84 is now written into DEV-020, which named `one_device` nowhere:
condition (1) is **executed**, the first-pass fault is recorded (absence turned into a value and the
function **manufactured** a machine rather than withholding one), and the ordering is stated as
**enforced rather than asserted** — the count reads `str(r["device"])` as a direct subscript, so
moving it ahead of the absence check raises instead of agreeing. Written here because *"the order is
deliberate"* is the sort of comment a tidying edit deletes.

## 8. VERIFY's required fix on #91, and two corrections upward

**Required, and it is §4's consequence landing somewhere §4 did not look.** `PAPER_TODO` **row 26**
(D-39 / DEV-004) points the per-gene division at `app:notation`, `app:impl` and **`tab:grn`'s and
`tab:cipe`'s captions**. Under this flag the division is by the **latent width, 128**, where every
GRN-500 config divides by **G = 500**, so **the same plan's reported log-reward differs by 3.906×
between the two rewards, in the captions row 26 governs.** Rows 79 and 80 do not reach it: 79 is the
bound, 80 is which reward produced which table. **Row 26's scope is amended** rather than a third row
added, and the flag is **not** renamed — VERIFY agreed the §5.18 reasoning holds and that a rename
moves real addresses. Row 78's resolution applied again: keep the identifier, record the caption fact.

**The shape, and it is item 14's.** §4 of this report saw the divisor change and recorded it **in the
report that changes it**. Row 26 is the document that *governs the captions* where the number is read,
and a fact recorded only where it was discovered is a fact the reader never meets. I checked 79 and 80
covered the costs and never asked which **existing** row the change falsifies.

**Correction upward 1, cost 2 was understated in my own favour.** "It moves the decodability problem
rather than removing it" is right and says nothing about **which way**. F-14 puts the rolled-out
latent at median rank **5.23** against the encoder's **20.04**, so a plan can match `f_target(x*)`
**inside the rollout's own degenerate subspace** while `D z_T_hat` is nowhere near `x*` — **the latent
reward is satisfiable in exactly the subspace F-14 shows is collapsed.** Stated in DEV-024, because it
is the failure mode the probe must be designed against: it makes the decoder and rank columns not
optional diagnostics but the only instrument that would detect it. An underspecified cost reads as a
stated one, which is why this correction goes upward rather than being left as a nuance.

**Correction upward 2, on §3's claim that the refusals hold on every path.** I asserted it; VERIFY
traced it. `goal_conditioned_log_reward` (`interface.py:180,205`), `latent_log_reward`
(`baselines/__init__.py:148`) and `WorldModel.reward` (`:575`) all land on `log_reward`'s deep guard.
And the strength I did not claim: `goal_conditioned_log_reward` builds its mask **unconditionally**,
so under the flag **D-72's per-episode goal reward is refused by two independent routes**, the mask
and `measure_dim`. Worth recording because either route alone is a single point of failure for a
silent change of quantity.
