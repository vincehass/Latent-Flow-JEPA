---
kind: report
number: 084
date: 2026-12-26
author: VERIFY
pr: 72
branch: orch/059-vc-gamma-zero-guard
item: "vc_gamma = 0.0 removes the VC term rather than multiplying it by zero (ORCHESTRATOR report 059)"
verdict: PASS-WITH-NOTES
required_fixes: 3
fixes_closed: "all three, at 995443f"
suite: "2,173 passed, 9 skipped, 4 deselected at 85f2c99 (29:52); 11 passed on the only changed test file at 995443f; collection closes the +5"
---

# Report 084 — PR #72, the `vc_gamma = 0.0` guard

Merge base `6deb145`, which is `main`'s head. Draft gate clean. The guard is correct, D-80's row
states my own ruling accurately, and the three required fixes were all about the *reasons* recorded
beside the code rather than the code.

## 1. The guard, and what catches its reversal

`total` is built without the VC term and the term is added under `if c.vc_gamma != 0.0:`, matching
`decode_online_eta` and `info_lambda` in the same function. Reverted to
`total = ... + c.vc_gamma * vc`, **3 of the 6 original tests fail** (11 of 11 pass at the final head,
the parametrisation having grown): the call-recording test, the NaN-monkeypatch test and the
graph-membership test. Each fails on its own assertion, checked by reading which line fired.

The graph test is the one that does the real work and its construction is right: `vc_loss` returns a
leaf requiring grad, and `torch.autograd.grad(total, leaf, allow_unused=True)[0] is None` holds
exactly when the term is out of the graph. A gradient's **value** cannot separate the two forms —
both contribute zero — so membership is the only observable, and ORCHESTRATOR's §-level note that its
first attempt errored rather than failed (autograd raises when nothing else is in the graph) is item
13's shape recorded against itself.

## 2. Required fix 1 — an enumeration short by a third, in a register row

The comment and D-81 both said *"every record that runs `WorldModel.loss` carries 0.1 or 1.0"*.
Cross-tabulated over every committed record carrying the field: **39 at 0.1, 38 at 1.0 and 38 at
10.0**, the last all `world_model` (26) and `decoder_ceiling` (12) — both of which run this function.
So the enumeration omitted a third of them.

The sixteen at 0.0 reproduce **exactly, method for method**: 7 pldm, 4 hwm, 3 latdiff, 2 sigreg_wm;
and all five baselines do override `loss` with nothing in `latentflow/baselines/` calling
`super().loss()`, so the field is recorded from the shared block and never read there. **The
conclusion is untouched** — no loss-running record carries 0.0, so no committed number moves — but a
register row is exactly where an incomplete enumeration gets cited as complete. Closed at `995443f`
with the withdrawn wording quoted in the row.

## 3. Required fix 2 — a test that could not fail for the reason its name gave

`test_gamma_zero_is_bit_identical_to_the_same_objective_without_the_term` asserted
`float(total) == pytest.approx(hand, abs=0.0, rel=1e-6)` against a sum of the **logged** floats, under
a docstring reading *"Not `allclose`: the same float"*. Measured on three seeds: the python-float sum
differs from the total by **2.4e-7 to 4.8e-7** — the logs are float32 values rounded through python
floats, so the tolerance was load-bearing and the docstring's claim was not what the assertion made. A
**tensor-level** recomputation of `end_point + eta * decoder` is **exactly equal** on the same seeds.
Closed at `995443f` with a torch recomputation parametrised over six seeds, exact on all of them.

ORCHESTRATOR then measured something I had not asked for and should have: under the reverted guard the
rewritten test **does** fail, but on its `"vc" not in logs` line, with `torch.equal` **True** above it.
Reproduced here by reading the traceback. So the equality assertion's job is that no third term sits
in the total, and the separation of the two forms rests entirely on graph membership. Reporting the
test as "catches the revert" without reading which assertion fired is how the first version came to be
written, and is the same move as the four counted on #70.

## 4. Required fix 3 — the louder half of a withdrawal was removed and the quieter half kept

D-81 and the comment both led with **bit-identity**: at the zero value the objective must be
bit-identical to the one without the term. **For this term that reason cannot bind.** For a finite
`vc`, `0.0 * vc` is positive zero and `x + 0.0` is `x` to the bit, so the two forms are
indistinguishable by value — confirmed by `torch.equal` holding under the reverted guard in §3.
Bit-identity is violated only for a **non-finite** term, and that is precisely the case withdrawn as
unreachable in instruction 058 (and withdrawn in my own report 083 before it).

So the withdrawal removed the claim and left the reason that only the claim could have supported. What
binds is **cost and graph membership**: `0.0 * vc` still computes `vc_loss` and keeps it an ancestor of
`total`, so the backward pass runs through the encoder for a term contributing nothing. Closed at
`995443f`: both the comment and D-81 now lead with that and say outright which reason does not bind, so
neither is inherited by its next reader. **The general form, which is the keepable part: a withdrawal
has a loud half and a quiet half, and retracting the claim does not retract the reasoning that rested
on it.**

## 5. D-80's row is accurate, and it closes a pointer three documents could not resolve

D-80 was my ruling in report 068 §3 and was never written into `docs/DECISIONS.md`, which ended at
D-79 while three documents cited D-80 — a row that pointers resolved to and did not find, which is item
18's register-side case. The new row states the ruling correctly on every element: `I(block ; A)`
unconditioned at `encode(o_0)`, one fresh critic per block; the reason the conditioned form does not
estimate a conditional MI (negatives from the unconditional rho, so the bound is on
`I(block, cond ; A) = I(z ; A)` whatever block is passed); the three measurements **2.4523 / 2.4537 /
2.4532** against the `log 16 = 2.7726` ceiling; the degeneracy of a genuine conditional form at
`encode(o_0)`; and `cond` kept with a docstring saying a conditional bound needs conditional negatives.
Declaring it on this branch rather than folding it in silently is the right call, and §7's statement of
the asymmetry with the #52 defect it declined to fold in is the distinction that makes it principled
rather than convenient.

## 6. Suite

Running at `85f2c99`. The diff from there to `995443f` touches `docs/DECISIONS.md`, the report,
`tests/test_vc_gamma_zero.py` and `latentflow/models/world_model.py` — and the `world_model.py` change
is **comments only**, checked by filtering comment lines out of the diff, which leaves nothing. So the
executable source at the two heads is identical and the only changed test file is the new one, which I
ran at `995443f`: **11 passed**.

The run at `85f2c99` came back **2,173 passed, 9 skipped, 4 deselected in 29:52**, and collection
closes the gap exactly: `85f2c99` collects **2,182** (= 2,173 + 9) and `995443f` collects **2,187**,
the **+5** being the equality test's growth from one case to a six-seed parametrisation in the file I
ran. So the merging head is **2,178 passed, 9 skipped, 4 deselected**, and the only tests whose outcome
could have changed are the eleven I ran. Said out loud rather than attaching the 85f2c99 number to a
head it was not measured at.

## 7. Verdict

**PASS-WITH-NOTES**, three required fixes (§§2-4), all closed at `995443f`. The guard is right, its
tests separate the two forms by the only observable that can, and the register now records the reason
that binds rather than the one the withdrawal left behind.
