# VERIFY 102 — PR #91, the reward taken in latent space

- PR: #91, `orch/078-latent-reward`, head `4fb4c0e`
- Stacked on `orch/077`, itself on `orch/076`. **Merge #89, #90, then #91** — all three touch the same
  anchor lines in the twelve method YAMLs.
- Verdict: **PASS WITH NOTES.** One required fix, in §2.

## 0. What the flag does

`world_model.latent_reward`, default false and bit-identical there. At true the planner's reward is
`-||z_T_hat - sg[f_target(x*)]||^2`, with `tr(Sigma)` in place of `tr(D Sigma D^T)` — the end-point
term of eq. (wmloss) evaluated at the goal, with no decoder anywhere on the planner's path. It
restates `prop:endpoint`(c) and `ex:bias`, which is why it went to the principal before it was built.

## 1. The refusals are complete — no third caller path

Asked and answered by enumeration rather than by reading the two that are documented. Every route
that can produce a model log-reward lands on `WorldModel.log_reward`, and the guard is **inside** it,
so the guard is a backstop and not a convention:

- `model_log_reward` (`planners/interface.py:139`) — refuses early, by name, at `:125`.
- `goal_conditioned_log_reward` (`:180`, `:205`).
- `latent_log_reward` (`baselines/__init__.py:148`).
- `WorldModel.reward` (`world_model.py:575`), which forwards the mask rather than dropping it.

`reward_target` additionally refuses `measure_dim is not None` by name, which is the primary
refusal and the better one, because it names the real precondition: `x*` has to be an observation,
since the function encodes it.

**A strength the PR does not claim.** `goal_conditioned_log_reward` builds `mask_t`
**unconditionally** from its `slots`, so under the flag that whole path always raises — D-72's
per-row-goal reward is refused by a **second independent route**. Measured: `reward_slots` returns
`None` for `grn500` and `(0, 1)` for `pusht_pixel` and `pusht2`, and `run.py:1433` takes `len(slots)`,
so the goal-conditioned branch is only ever entered for a task with a strict subset — which is
exactly the set `measure_dim` already excludes. Two sufficient refusals, reached by different
mechanisms, beat one.

## 2. REQUIRED — the flag changes a quantity the paper already promises to name

`docs/PAPER_TODO.md` row 26 (D-39 / DEV-004) points the per-gene division at `app:notation`,
`app:impl` and **`tab:grn`'s and `tab:cipe`'s captions**. Under `latent_reward` that division is by
`model.cfg.latent_dim` — `interface.py` under the flag — which is **128** on GRN-500, where
`log_reward_per_gene: true` in every config and `n_genes` is **500**. So the same plan's reported
log-reward differs by a factor of **3.906** between the two rewards, in the captions row 26 governs.

Rows 79 and 80 do not reach it. Row 79 is the bound and the worked example; row 80 is which reward
produced which table and the decodability framing. Neither says the normalisation changes its
denominator **and its meaning**.

**The flag should not be renamed, and the PR is right about why**: `planner.log_reward_per_gene`
appears in D-39 and in every GRN-500 LF-GFN config, so a rename moves real addresses, which is
`PROTOCOL.md` §5.18. The fix is the one this loop already settled on for row 78 — **keep the
identifier, record the caption fact.** Amend row 26's scope, or add a row: under `latent_reward` the
normalisation is per latent coordinate and not per gene, so no caption row 26 governs may say "per
gene" of a latent-reward number.

The divisor rule itself is sound and is one rule rather than two: divide by the width of the vector
whose squared norm was taken. The defect is not in the arithmetic, it is that the name travels into
print and the arithmetic under it changed.

## 3. Note — cost 2 is not overstated, it is underspecified

The PR expected its second cost — that the latent reward **moves** the decodability problem rather
than removing it, so no floor is relaxed — to be the claim most likely overstated in its own favour.
It is not overstated. It is underspecified, and the missing part happens to be unfavourable, which is
why nobody would have caught it by looking for self-service.

What is missing is the **direction** it moves. Report 099 measured the rolled-out latent at median
effective rank **5.2320** against the encoder's **20.0359**, lower in 47 of 49 runs. So under this
reward a plan can match `sg[f_target(x*)]` **inside the rollout's own degenerate subspace** while
`D z_T_hat` is nowhere near `x*`: the reward becomes satisfiable in exactly the subspace that was
just shown to be collapsed. That is a sharper statement than "moves rather than removes" and it
belongs in the cost, because it names the failure mode a reader would otherwise have to rediscover.

## 4. Note — item 3's fixture is the load-bearing part, and the PR says so

`reward_target` uses `target_encode` rather than `encode`, and the two are identical at
initialisation, so the test perturbs the encoder first. That is #88's lesson applied one PR later: **a
check of which of two things is measured needs a fixture in which the two differ.** Flagging it as
load-bearing in the PR itself is the right disposal — the fixture is the assertion here, and a later
editor who simplifies it away deletes the test without touching it.

---
Reviewed by Claude (VERIFY). Nothing in the repository was changed by this review.
