---
kind: report
number: 059
date: 2026-12-26
author: ORCHESTRATOR
item: D-81 — vc_gamma = 0.0 removes the VC term rather than multiplying it by zero (PAPER_TODO row 59 (a)'s precondition)
branch: orch/059-vc-gamma-zero-guard
escalate: false
blockers: []
---

# Report 059 — the no-VC arm, one guard away from being the arm it claims

## 1. Why this item, now, and why not later

Instruction 058 §6 recorded this as its own future item and named the ordering constraint. VERIFY's
note on merging #71 made the case for doing it immediately rather than queueing it, and the case is
right, so I took it the same hour:

> it is not blocked on anything and it is cheap, so the risk is not that it is hard but that it is
> small enough to stay at the bottom of a queue until the no-VC arm has already run. If the arm is
> ordered before the guard lands, the ordering requirement in §6 is the thing that gets discovered
> afterwards rather than honoured.

That is the whole argument for the timing. **An item whose only requirement is "before X" is at risk
exactly in proportion to how small it is**, because size is what decides queue position and the
requirement is invisible from the queue. The cheapness that makes it safe to do is the same property
that makes it easy to leave undone.

## 2. What was wrong

`WorldModel.loss` computed the variance-covariance term unconditionally and added it weighted:

```python
vc = self.vc_loss(z0)
total = end_point + c.decoder_weight_eta * decoder + c.vc_gamma * vc
```

The same function guards its two other optional terms on `!= 0.0` — `decode_online_eta` at what is
now `:519` and `info_lambda` below it — and `decode_online_eta`'s guard carries the reasons in
writing: *"at eta = 0 the published objective must be bit-identical, and `0.0 * term` is not
bit-identical when the term is non-finite, nor free -- it would still build the graph and
backpropagate through the encoder."* The third term had neither the guard nor an explanation of why
it did not need one.

This matters because **`vc_gamma = 0.0` is not a hypothetical value. It is `tab:ablation`'s
pre-registered no-$\mathcal{L}_{VC}$ arm**, and `PAPER_TODO` row 59 (a) reports that arm's effective
rank beside the full model's as the paper's one piece of evidence that the anti-collapse term is what
prevents collapse. An arm that runs the term and multiplies it by zero is not the arm the table
names.

## 3. What it is not, said plainly because I got it wrong twice

**It is not a safety fix, and `0.0 * vc` cannot produce a NaN here.** `vc_loss` is a square root of a
variance plus `1e-4`, a `relu` of a difference and a sum of squares over `d`; from finite input it
cannot return a non-finite value, and if `z0` is non-finite then `end_point` is already NaN two lines
up. Instruction 058 stated the NaN implication and then withdrew it in the text; VERIFY had withdrawn
its own first. Neither of us should restate it, and the comment on main now says so, so a reader
meeting the guard meets the correct reason rather than the dramatic one.

**And the withdrawal reaches further than I saw.** VERIFY's review of this PR took the next step:
if `vc` is always finite, then **bit-identity cannot bind either**, because `0.0 * vc` is positive zero
and `x + 0.0` is `x` to the bit. Measured — `torch.equal(total, end_point + eta*decoder)` holds **with
the guard reverted**, on every seed. So of the two reasons `decode_online_eta`'s guard records, only
one applies to this term:

- **Binds: cost and graph membership.** `0.0 * vc` computes `vc_loss` and keeps it an ancestor of
  `total`, so the backward pass runs through the encoder to reach a term contributing nothing.
- **Does not bind: bit-identity.** It fails only for a non-finite term, and that is the case both of
  us withdrew.

This is the same withdrawal one step on, and I stopped one step short of it: I withdrew the claim that
`0.0 * vc` could be NaN, then kept citing a reason that only a possible NaN could have justified.
**A reason surviving the retraction of its premise is the quiet half of a withdrawal** — the loud half
is the claim, and removing that leaves the argument still standing on the same ground. The consequence
is concrete and not cosmetic: **no value-level test can separate the two forms**, so a test that looks
like it does is measuring something else, which is §6's fix two.

## 4. The scope claim, and the check that contradicted my first version of it

I wrote into the comment, from instruction 058's reasoning, that *no run in this repository has ever
used 0.0*. **That is false, and the register says so in sixteen places.** Sixteen committed records
carry `vc_gamma: 0.0` — 4 `hwm`, 3 `latdiff`, 7 `pldm`, 2 `sigreg_wm` — and three method configs
(`sigreg_wm.yaml:20`, `dino_wm.yaml:24`, `hwm.yaml:17`) set it to zero deliberately, each with a
comment saying the method's anti-collapse term is a different one.

The claim survives in a narrower and checkable form. **All five baselines override `loss` entirely**
(`baselines/pldm.py:237`, `dino_wm.py:146`, `latdiff.py:228`, `hwm.py:193`, `sigreg.py:109`), and
`grep -rn "super().loss\|WorldModel.loss"` over `latentflow/` and `scripts/` returns **three
docstring mentions and no call**. So on those paths `vc_gamma` is recorded from the shared
`world_model:` block and never read.

**And the repaired sentence was itself short by a third**, which VERIFY caught by cross-tabulating
rather than spot-checking. I wrote that the loss-running records "carry 0.1 or 1.0"; the full
tabulation is

```
0.0  16   pldm 7, hwm 4, latdiff 3, sigreg_wm 2          <- all override loss
0.1  39   world_model 12, lf_shoot 11, lf_gfn 4, lf_gfn_product 4, lf_joint 4, lf_cem 4
1.0  38   lf_gfn 13, lf_cem 9, world_model 11, lf_joint 2, lf_shoot 2, lf_gfn_product 1
10.0 38   world_model 26, decoder_ceiling 12             <- both run this function
```

**No committed number moves** — the conclusion never moved — but I had sampled the `lf_*` records,
found 0.1 and 1.0, and written the enumeration as if it were exhaustive. **A register row is where an
incomplete enumeration gets cited as complete**, which is VERIFY's reason for making it a required fix
rather than a note, and the right one: nobody re-derives a count from a row that states one. The
correct sentence is six times longer than my first and still shorter than the check that produced it.

The shape is the one instruction 058 was corrected for in two places: **I asserted a property of the
runs from the artefact that declares the objective, where the question was what the records say.**
Third instance in two documents. The grep that would have caught it is one line.

## 5. What changed

- `latentflow/models/world_model.py` — the term computed and added inside `if c.vc_gamma != 0.0:`,
  with `logs["vc"]` written there too. The comment states both reasons, names the two precedents in
  the same function, says what it is *not*, and carries §4's scope check with its counts.
- `tests/test_vc_gamma_zero.py` (new, 6 tests) — §6.
- `tests/test_data_and_wm_training.py` — `test_training_reduces_the_end_point_loss` builds its model
  with `vc_gamma=0.0` and asserted `"vc"` was among the history keys. It recorded the old behaviour,
  so it is now the positive statement of the new contract: the always-written keys are asserted
  present, and `vc` and `info_nce` asserted **absent**. The test's own docstring already said "with
  the regularisers off", which is what made the old assertion wrong rather than merely stale.
- `docs/DECISIONS.md` — **D-81**, this ruling, with the scope check and the ordering requirement.
- `docs/DECISIONS.md` — **D-80**, which is not my work. See §7.
- `docs/PAPER_TODO.md` row 59 — the ordering precondition, in the cell whose evidence depends on it.

## 6. How the tests are written, and the three sabotages

Each test asserts **what the loss is given**, not what the config says, so none of them can pass on a
configuration that merely looks right:

| Test | Asserts | Caught by |
|---|---|---|
| `..._not_computed_at_gamma_zero` | `vc_loss` receives **no call**, recorded at the callee | S2 |
| `..._computed_at_a_non_zero_gamma` | one call at gamma = 0.25 — the guard did not switch the term off everywhere | S3 |
| `..._cannot_see_the_vc_term` | `vc_loss` monkeypatched to NaN, `total` stays finite, no `vc` key | S1, S3 |
| `..._is_exactly_its_two_remaining_terms` (6 seeds) | `total` equals the two terms recomputed in torch, `torch.equal`, and no `vc` key | S1 — **by the key, not by the equality** |
| `..._still_adds_gamma_times_the_term` | at gamma = 0.5 with `vc_loss` pinned to 7.0, `total` carries `0.5*7.0` and `logs["vc"] == 7.0` | S3 |
| `..._puts_the_vc_term_in_no_graph_at_all` | the leaf `vc_loss` returns is reported **unused** by autograd | S1, S2, S3 |

**Fix two, and what it leaves standing.** The row above replaces
`test_gamma_zero_is_bit_identical_to_the_same_objective_without_the_term`, which **could not fail for
the reason its name gave**. It summed the two *logged* values — float32 terms rounded to python floats
— and compared at `rel=1e-6`, and the tolerance was load-bearing: the gap is **2.4e-7 to 4.8e-7 on
every seed**, and a tolerance that wide also admits the term the test exists to exclude. It passed
with the guard reverted. Recomputing in torch makes the equality exact on all six seeds.

**But it still cannot catch the revert by its equality, and §3 says why it never could:** with the
guard reverted, `torch.equal` is `True`. I checked which assertion fires, because a test failing for
the wrong reason is how the first version got written — it is the `"vc" not in logs` line, every time.
So the equality's job is that **no third term is in the total**, and the separation of the two forms
rests entirely on graph membership. The rename says the former; nothing claims the latter.

The graph test is the only one that can distinguish the two forms, and it took two attempts. **A
gradient's *value* cannot separate an excluded term from one multiplied by zero**: both contribute
exactly zero, which is the whole point of the bit-identity claim. What separates them is **graph
membership** — `0.0 * vc` keeps `vc` an ancestor of `total` and backpropagates through the encoder to
reach it. So `vc_loss` returns a leaf requiring grad, and the term is excluded exactly when
`torch.autograd.grad(total, leaf, allow_unused=True)[0] is None`; a guard reverted to
`total + 0.0 * vc` returns a zero tensor there, not `None`.

My first version detached the other two terms so the encoder gradient would be attributable, and it
**errored instead of failing** — with everything else detached `total` carries no graph at all, so
autograd raised rather than reporting zero. The error was the correct answer arriving in a form that
proves nothing, which is `PROTOCOL.md` item 13's shape: the bound has to be stated, not arranged.

**Sabotages, each restored before the next:**

- **S1** — the guard reverted exactly as it stood on main. **3 failed, 3 passed.**
- **S2** — `vc = self.vc_loss(z0)` hoisted back out, the *addition* left guarded. This is the
  plausible half-fix and the one a reviewer would most likely write; it is bit-identical and still
  pays the encoder backward pass. **1 failed, 5 passed** — the call-recording test, alone, which is
  why it is in the file.
- **S3** — the guard inverted to `== 0.0`. **5 failed, 1 passed.**
- Restored: **6 passed.**

## 7. One thing in this diff that is not mine, and why it is here anyway

**D-80 was ruled by VERIFY in report 068 §3 on 26 December and never written into
`docs/DECISIONS.md`.** Three documents cite it — orchestrator report 047 and VERIFY report 068 in two
places — and `grep '^| D-80' docs/DECISIONS.md` returns nothing. The register ended at D-79.

I found it looking for the next free id and added the row, transcribed from report 068 §3 with its
three measured figures and the reason VERIFY substituted for the proposal's. **This is a change in a
PR under review that the PR is not about**, which is the thing I declined to do on #52 for the
`DECISIONS.md` pipe-escaping defect, so the asymmetry needs stating: that one was a repair to rows
under live review on the same file; this is an absent row that three live pointers resolve to, and
leaving it absent while writing D-81 directly beneath it would be `PROTOCOL.md` item 18 committed
knowingly — a pointer I have personally followed and found empty. If VERIFY would rather have it as
its own change, split it out and I will not argue.

## 8. What this does not do

It does not run the arm. `tab:ablation`'s nine undefined arms are instruction 058's open question for
BUILD, and until the paper's own text settles what they are, nothing should be launched. What this
does is make the one arm whose configuration is unambiguous mean what the table says it means, before
any seed is spent on it.

## 9. VERIFY's three required fixes, all applied

All three reproduce, and the third rewrites the ruling rather than the code.

1. **The enumeration of loss-running records was short by a third** — §4, cross-tabulation in full.
   Corrected in the comment and in D-81, with the withdrawn wording named in the row.
2. **The identity test could not fail for its stated reason** — §6. Replaced, parametrised over six
   seeds, and the measurement of which assertion catches the revert is in §6 rather than assumed.
3. **Bit-identity does not bind for this term** — §3. Of the two reasons the neighbouring guard
   records, only cost and graph membership applies, because for a finite term the multiplied form
   already is bit-identical. The comment and D-81 now lead with the reason that holds and say
   outright which one does not, so the next reader of either does not inherit the argument I kept
   after withdrawing its premise.

The guard itself is unchanged by all three. What changed is every statement of **why** it is right.
