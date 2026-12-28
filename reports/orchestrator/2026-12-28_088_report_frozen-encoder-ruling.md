---
role: ORCHESTRATOR
kind: report
report: 088
date: 2026-12-28
item: "Which reading of frozen is the DINO-WM baseline, and the sweep that was choosing it"
status: done
branch: orch/088-frozen-encoder-ruling
---

# Report 088 — a baseline whose default contains the thing the paper is about

**Why now.** The question has been open since the baseline was written; `latentflow/baselines/
dino_wm.py` says so in its own docstring and flags it for ORCHESTRATOR. ESC-015's closure removed the
blocker that was shielding it, and **Vincent's adoption of the frozen encoder as a method change on
2026-12-28 made it block two things at once.** The coordinator asked for it directly.
**Escalations:** none.

## 1. The ruling — D-83, DEV-026

**`random_frozen` is the baseline. `pretrain_then_freeze` is a separately named second arm. Both are
reported. `encoder_init` is not swept.**

**(a) Why not the old default.** During a `pretrain_then_freeze` warm-up the encoder *is* trainable
while the target `f(o_T)` is stop-gradiented, and the objective has no anti-collapse term — so for
those steps the model can reduce the loss by making every feature identical. DINO-WM itself is immune
because its encoder is frozen throughout; **our warm-up reintroduces exactly the failure mode LF's
InfoNCE and SIGReg's isotropy penalty exist to prevent.** In a paper about representation collapse, a
baseline whose default configuration contains a collapse window is not a control — it is a second
instance of the phenomenon under study, **and a reader cannot tell which of the two they are being
shown.** `random_frozen` has no such window.

**(b) The limb I did not expect to find, and the one that matters more.** `encoder_init` was in
`configs/methods/dino_wm.yaml`'s `search_space`:

```yaml
baseline.encoder_init: [pretrain_then_freeze, random_frozen]
```

So **the baseline's identity was decided by whichever reading scored better.** The sweep was free to
select the configuration that can collapse, and no table would have said which it chose — the row
would have been labelled "DINO-WM" either way. That is not a hyper-parameter; it is which method the
row describes.

**(c) Both arms are reported**, because `random_frozen` alone invites the fair objection that a random
convolutional feature map is a straw man against DINOv2, and DINOv2's strength is the whole point of
the published method. One row for the literal claim, one for the strongest version buildable at our
encoder size, each labelled. **The cost is unchanged:** `random_frozen` ignores `pretrain_steps`, so
that grid was 1 + 3 = 4 distinct models and still is. What changes is that they are two rows instead
of one selected cell, so no budget row moves.

**(d) The warm-up's collapse is measured, not assumed.** Every `pretrain_then_freeze` run records
`effective_rank` of the frozen features at the freeze point. If it collapses, that is itself a
finding — **and it is the same finding as ours**, which is a reason to measure it rather than to
avoid the configuration.

## 2. What this is NOT, and the register fault it avoids

Vincent's change applies to **our** objective: InfoNCE, the variance-covariance term, the EMA target
and reconstruction all stay, and the only thing that varies is whether the encoder receives gradient.
**DINO-WM removes all four.** They are different single-variable changes and conflating them would be
the worse kind of convenient. Running `DINOWMWorldModel` on GRN-500 would create a **new baseline row
the paper never promised**, from a config present in the repo and in none of the registers — DEV-023's
fault exactly, one month after it was closed. Our change gets its own flag, its own register row and
its own arm, and this report rules only how the **baseline** reads.

That also makes change two a genuinely single-variable test, which is what Vincent was promised: the
freezing alone, against our own objective, rather than a bundle of four differences.

## 3. Checks

- **6 tests.** The dataclass default and the shipped config's declared value are pinned
  **separately**, because flipping a default changes no shipped run when the config declares the
  field — the #78 property, and the reason `tests/test_latent_reward.py:195` exists. Verified here:
  with the default flipped and the config untouched, all 39 existing DINO-WM tests still passed.
- `encoder_init` is asserted absent from `search_space`, with a **positive control** that the grid
  was narrowed rather than emptied (`pretrain_steps` is still `[500, 2000, 5000]`).
- Both readings are asserted still available, since the ruling picks a default and a sweep, not a
  deletion.
- The ruling is asserted **cited where the value is set**, in the config and in the module: a ruled
  default with no pointer is a value somebody tidies back.
- `215 passed` over the `dino`/`config` neighbourhood. No `.py` file this branch touches has a line
  over 110, measured with `awk` and not with plain `ruff check` — see report 087 §4.
  **`awk` over several files needs `FNR`, not `NR`:** my first run reported this file's line 26 as
  "236", because `NR` keeps counting across files, and I nearly went looking for a line that does
  not exist.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
