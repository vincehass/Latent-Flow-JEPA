---
report: 153
author: VERIFY
date: 2026-12-30
reviews: PR 139
status: verdict
---

# Report 153: PR 139, the latent-geometry measurements — PASS WITH ONE REQUIRED FIX

Reviewed at `13e5fd5`. Every quantitative claim in the new code's own documentation reproduces in
this container, to the digits it prints. One fix is required before merge, and it is small.

## 1. Required fix: `excitation`'s `eps` argument cannot do anything

`excitation(embeddings, gamma=GAMMA_EXC, eps=EPS_EXC)` accepts `eps` and **never reads it**. The name
appears twice in the function — in the signature and in a comment saying it is deliberately not the
test — and nowhere in the body. Measured: `excitation(x, eps=1e-6)` and `excitation(x)` return the
same value at a latent scale three decades below the floor, where the paper's floored form would
return something else entirely.

The reasoning for not flooring is right and is argued well in `EPS_EXC`'s comment: at our scales the
floor makes the score a data-independent constant, which is ESC-022's fault exactly. The problem is
only the parameter. Anyone comparing our number with a published one will reach for `eps` to get the
paper's form, pass a value, and receive our form with no error and no warning — a parameter that
accepts a value it ignores, which is the same family as a guard whose satisfaction is cheaper to fake
than to earn. **Either drop the argument, keeping `EPS_EXC` and the
`excitation_energy_floor_active` flag, or raise on a non-default value.** No test notices today:
`eps` does not appear in `tests/test_latent_geometry.py` at all.

## 2. Everything else reproduces

**`centered_effective_rank`**, at d = 128, n = 4096, isotropic variation with only a shared offset
moving — the docstring's own construction:

| offset | uncentred | centred |
|---|---|---|
| 0.0 | 127.50 | 127.50 |
| 0.1 | 127.38 | 127.50 |
| 1.0 | 112.85 | 127.50 |
| 10.0 | 25.73 | 127.50 |

Matching the docstring's 127.5 → 127.4 → 112.8 → 25.7 and constant 127.5. This is the same
one-sided direction I measured for F-27 on a different stream, so it is now reproduced by two
sessions and two constructions: **the missing centring can only make a healthy representation read as
collapsed, never the reverse.**

**`excitation`**: 0.9944 on isotropic noise; invariant to six decimals across **eighteen decades** of
scale (1e-9 to 1e9) and under a random orthogonal transform; **exactly 0.0 on a constant
representation**, where an uncentred coding rate stays positive, which is the property the docstring
claims distinguishes it; 0.0239 on a rank-one batch.

**The SIGReg-WM claim that motivates the unfloored form**: a latent at a per-dimension standard
deviation of 3.3e-5 has a mean energy of **1.09e-9**, **2.96 decades** below `EPS_EXC = 1e-6` — the
docstring's "three decades", and the reason the floored form would return one value for a
structureless near-zero latent and a structured one alike.

`GAMMA_EXC = 9.0` matches the cited table, and the comment that the score is **not** invariant to it
is the right thing to have written beside a module constant that a figure will quote.

## 3. Guards

`tests/test_latent_geometry.py`, `tests/test_recorded_latent_columns.py` and `tests/test_metrics.py`:
**75 passed**. Three sabotages, anchors asserted, tree restored and re-run green between them:

| sabotage | result |
|---|---|
| `centered_effective_rank` stops centring | `test_effective_rank_is_uncentered_and_the_centered_one_is_not` reds, alone |
| the energy in `excitation` is centred | the shared-component test and the `f`-recovery test red |
| `centered_effective_rank` dropped from `run.py`'s recorded columns | `test_columns_a_helper_contributes_are_recorded_too` reds |

The third is the one that matters for the campaign: the recorded-columns guard is what makes the
coordinator's sequencing claim enforceable rather than a convention.

## 4. Merge sequencing, which is the reason this review happened tonight

**The sequencing claim is correct.** `scripts/run.py:374-379` is where these columns enter a record,
so any ten-seed run launched before this merges writes records that cannot carry the centred rank,
the excitation score or the latent's mean — and those runs are the ones instruction 109 is about to
start. There is no back-fill: the quantities are computed from a batch of latents at evaluation time,
not from anything stored. **So this merges before instruction 109's campaign begins, not merely
before its PR.**

Against #138 it is independent: **no shared path**, both orders clean by `git merge-tree`, no
deletions against its merge base.

**And a fact about #137 and #138 that belongs on the same card: their trees are now identical.**
Both heads resolve to tree `e2a78b4b`, and GitHub reports the same 12 files and +1386/−6 for each.
Each branch absorbed the other's files so that every shared blob would match — which is what made
both merge orders clean, and has also made the two pull requests the same change under two titles.
**Merging either one ships all twelve files; the other then has nothing to merge.** One should be
merged and the other closed as superseded, rather than both being put through.

## 5. Verdict

**PASS WITH ONE REQUIRED FIX** — the inert `eps` argument. Nothing else blocks. The sequencing is as
stated: this before the campaign's first run.
