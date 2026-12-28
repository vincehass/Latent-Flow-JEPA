# Report 092 — `encoder_frozen`: Vincent's second recipe change, and what it is paired against

**ORCHESTRATOR, 2026-12-28.** Implements the second of the three changes Vincent approved at 01:08
UTC ("we strictly need them to make our paper strong for all means"): **freeze the encoder**.
Default false and bit-identical there. D-84, DEV-027, `PAPER_TODO` row 83,
`tests/test_encoder_frozen.py`.

## 1. The finding that decides the design

Freezing does not remove one thing from `WorldModel.loss`. It acts **unevenly on four terms**, and
the uneven part is counter-intuitive, so the arm's whole meaning turns on it. Measured through
graph membership rather than gradient value, which is the instrument #72 settled on:

| term | under a frozen encoder |
|---|---|
| `vc_loss(z0)` (VICReg) | **completely inert** — parameterless, `requires_grad=False`, `grad_fn is None` |
| `info_nce(z0, ...)` | **NOT inert** — still reaches `action_embed`, `critic`, `predictor` through `self.step`, under both partitions; never reaches the decoder |
| `decode_rollout_eta`'s term | keeps its path, through the rollout into the predictor |
| `decode_online_eta`'s term | keeps its *value* and loses its **reason** |

**So "freezing makes the auxiliary terms inert" is true of VICReg and false of InfoNCE**, and a test
written in that general form would pass for the wrong reason. The asymmetry is asserted by name,
including the module InfoNCE does **not** reach.

## 2. What the arm is compared against, which is the ruling

**A trainable encoder at `vc_gamma = 0.0`, never the shipped model.** VICReg is taken on the
encoder's own output, so a frozen arm at `vc_gamma = 1.0` and one at `vc_gamma = 0.0` are **the same
model**. Freezing and removing VICReg are therefore not two changes here: freezing *is* removing it,
plus the rest, and a comparison against the shipped model would charge the regulariser's departure
to the freeze.

Two configurations are **refused in `__init__` rather than run**, because each would otherwise write
a record whose config names a term the run could not apply, with nothing downstream to disagree:

1. `encoder_frozen` at a non-zero `vc_gamma`. Since `vc_gamma` **defaults to 1.0**, the flag alone
   is refused too — the pairing cannot be written by omission, and `tab:hparams` can never carry a
   coefficient for a term absent from the objective.
2. `encoder_frozen` with `decode_online_eta != 0`. D-64 added that term for one stated reason, that
   it reaches the representation through the **online** encoder rather than the `@torch.no_grad`
   target. Freezing severs exactly that path and leaves it training `D` alone, like the term it was
   added to complement.

## 3. What the arm cannot claim, written before any run

**A frozen encoder cannot collapse, so a frozen arm that clears the floor is the published recipe
working, not this paper solving collapse.** It is a baseline-grade control on our own objective. And
the EMA still runs but `target_encoder` tracks a constant, so **D-56's limb on the target's rank
becomes a statement about the initialisation** — any `tab:collapse` cell from a frozen run carries
that sentence. Row 83 sends both to the caption.

The flag appears in **no line of `WorldModel.loss`**, which a test asserts: freezing is
`requires_grad_(False)` in `__init__` and nothing else, so the arm stays *the same objective with
the encoder held still* rather than becoming a second objective — the #90/#102 shape, where one
cell spans two configurations.

## 4. Checks

15 tests. Seven attempts to break it, each asserted to land before the code was believed:

| attempt | failures |
|---|---|
| the freeze loop removed from `__init__` | 6 |
| the `vc_gamma` refusal removed | 2 |
| the `decode_online_eta` refusal removed | 1 |
| `encoder_is_frozen` reads the flag instead of the parameters | 1 |
| the predictor frozen along with the encoder | 6 |
| `loss` skips the InfoNCE term when frozen (the general-form error) | 1 |
| the predictor path inside `info_nce` cut | 3 |

**827 passed, 6 skipped** over the 33 test files that touch `WorldModel`, selected by
`grep -rln "WorldModelConfig\|from latentflow.models.world_model" tests/`.

### 4.1 An eighth attempt that was not one, and the check of it that was wrong first

Detaching `z` inside `info_nce` when the encoder is frozen left **15 passed**. That is correct:
with the encoder frozen `z` already carries `requires_grad=False`, so the detach is an **equivalent
transformation** and there is nothing for a test to catch.

**My first check of that explanation disagreed with it, and the check was the thing at fault.**
`info_nce(z)` against `info_nce(z.detach())` came back **unequal** — because the term adds
`info_sigma * torch.randn_like(block)`, a fresh draw per call. With the RNG held fixed the two are
bit-equal and both still carry gradient. **A term with noise in it cannot be compared across two
calls without pinning the draw**, and the contaminated comparison pointed at the sabotage having
landed, which is the direction that would have been written down.


## 5. VERIFY report 119's required fix: one predicate, written once

`DINOWMWorldModel` inherits from `WorldModel`, and report 092 added `encoder_is_frozen` to the
parent while the subclass already defined it -- **two byte-identical copies, the subclass's
shadowing the parent's, with no test comparing them**, under a parent docstring saying the two arms
compared in `tab:robust` share one predicate. **That is #97's fault created by the sentence
disclaiming it.** The subclass copy is deleted and the property inherited; behaviour is unchanged,
and `tests/test_encoder_frozen.py` now asserts
`DINOWMWorldModel.encoder_is_frozen is WorldModel.encoder_is_frozen` -- **object identity, not
behaviour agreeing today**, because two copies that agree are what drift looks like before it
drifts. Re-adding the subclass copy fails that test (1 failed).

VERIFY also narrowed §4.1 correctly and the narrower form is the right one: detaching `z` inside
`info_nce` is an equivalence **under freezing only** -- with a trainable encoder, backward reaches
the encoder without the detach and does not with it. So "15 passed" licenses the edit *under the
flag*, not the edit. And it recorded the thing the guard rests on that no test can hold:
**`vc_gamma`'s default being 1.0 is what makes the flag alone refused**, so moving that default to
0.0 would silently weaken the guard.
