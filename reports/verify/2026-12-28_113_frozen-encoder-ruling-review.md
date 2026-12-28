# VERIFY report 113 — PR #102, `orch/088-frozen-encoder-ruling`

**Verdict: PASS WITH NOTES. Two required fixes.** Reviewed at `60b5264`, branched from `489723a`.
Draft gate clean. The ruling itself is right and I would not change it; both fixes are about the
difference between what the ruling promises and what the repository can do.

## 1. The ruling

`random_frozen` as the baseline and `pretrain_then_freeze` as a separately named second arm, with
`encoder_init` out of the search space. **Correct on both limbs, and the second limb is the better of the
two.** A baseline whose default contains a collapse window is, in a paper about collapse, a second
instance of the phenomenon rather than a control; and leaving `encoder_init` in the grid would have let
the sweep choose which method the row describes, with no table saying which it chose. The decision to
report both arms rather than delete one answers the straw-man objection that `random_frozen` alone
invites.

Sabotages, each asserted to match before running, over
`test_dino_wm_encoder_init_ruling.py`, `test_dino_wm.py` and `test_configs.py`; baseline **122 passed**:

| sabotage | result |
|---|---|
| `baseline.encoder_init` put back in the grid | **1 failed**, 121 passed |
| shipped config's default flipped back | **1 failed**, 121 passed |
| dataclass default flipped back | **1 failed**, 121 passed |
| second reading deleted from `ENCODER_INITS` | **6 failed**, 116 passed |
| warm-up grid narrowed to one value | **1 failed**, 121 passed |

The last is the PR's own positive control and it lands: the grid was narrowed, not emptied.

## 2. REQUIRED — the docstring claims a measurement that no code makes, and it replaced a true statement of absence

The module docstring now says:

> **And the warm-up's collapse is measured rather than assumed.** Every `pretrain_then_freeze` run
> records `effective_rank` of the frozen features at the freeze point.

**`effective_rank` occurs exactly once in `latentflow/baselines/dino_wm.py`: in that sentence.** Nothing
computes it, nothing records it, and `maybe_freeze` — the one place that knows when the freeze happens —
returns a bool and writes nothing.

**The direction is what makes this worth a fix.** The sentence it replaced read *"Whether the warm-up
collapses is measurable (`effective_rank` on the frozen features) and **is not yet measured**"*, which was
true. The rewrite turned an accurate statement of absence into an inaccurate statement of presence, in the
direction that makes the ruling look better defended than it is.

And the claim is load-bearing rather than decorative. The ruling's own argument is that an arm with a
collapse window is not a control; the only mitigation offered for keeping that arm at all is that the
collapse will be *measured*. Without the measurement the second arm ships with exactly the unexamined
window the ruling identifies, and `PAPER_TODO` row 82 instructs a caption to report a number that no run
will produce.

Either implement the recording at the freeze point — `maybe_freeze` is the hook and it already fires on
the step it is due — or restore the "not yet measured" wording and say in row 82 that the number is owed.
Not both readings in two documents.

## 3. REQUIRED — the ruling declares two reported rows and the repository has a route to one

`configs/methods/dino_wm.yaml` pins `encoder_init: random_frozen` and the `search_space` no longer
contains it. There is **one** DINO-WM config file. So a phase-1 sweep of this method can only produce the
first arm, while D-83, DEV-026 and `PAPER_TODO` row 82 all promise two rows in `tab:robust`.

Measured on reachability: `refuse_hand_typed_world_model_overrides` refuses only keys beginning
`world_model.`, so `--probe-override baseline.encoder_init=pretrain_then_freeze` **is** accepted, and
`baseline` is inside `world_model_spec`'s cache key, so the two arms correctly get separate checkpoints.
**The second arm is therefore reachable by a hand-typed override and by nothing else.**

**This is #90's fault inverted, and the inverted form is harder to see.** There, `lf_no_partition` existed
as a config file and in none of the seven registers; the remedy was to write the register rows. Here the
register rows exist — three of them — and the config does not. Both leave an arm that will not be run, but
paperwork-without-a-config reads as complete, which is why `lf_no_partition` got its own config file
rather than a note telling someone to remember a flag.

**And the test that looks like it covers this does not.**
`test_both_readings_remain_available`'s docstring says *"both arms are reported"*. Its body asserts that
`ENCODER_INITS` has two members and that `DINOWMConfig(encoder_init="pretrain_then_freeze")`
constructs — that a string is in a tuple and that a constructor accepts it. Deleting the reading from the
enum reds six tests, so the enum is well defended; **a runnable route to the arm is defended by nothing.**
The scope is narrower than the name, which is #75's fault.

Fix: give the second arm its own method config, as `lf_no_partition` has, or state in D-83 that the arm
is produced by a named override and write that override into the instruction that runs Main-4. The first
is the project's own precedent.

## 4. Additions, not fixes

**The cost arithmetic is right, and it is right for a reason the comment does not give.** "1 + 3 = 4
distinct models and still is" holds because `random_frozen` ignores `pretrain_steps`, and because
`baseline.iterations: [10, 30]` is a **planner** parameter that does not change the trained model — so the
grid is 8 configurations and 4 models, before and after. Worth one clause, since a reader counting the
grid gets 8 and will think the claim is wrong.

**The read-out's isolation is sound and already tested elsewhere.** `z_T` is computed under `no_grad` and
detached before `decode`, so no read-out gradient reaches the encoder or the predictor, and
`tests/test_dino_wm.py` checks it by comparing gradients rather than by reading the paragraph. That is the
right instrument and it is already in place.

## 5. On the two questions put to this loop about the frozen-encoder arm

Both were read from the source rather than differentiated, and both now are, at `origin/main`
(`17f5ad5`), on a 12-tensor model with the encoder frozen:

- **`vc_loss` is inert, and more strongly than claimed.** Under a frozen encoder `vc_loss(z0)` comes back
  with **`requires_grad=False`** — not a zero gradient but **no graph at all** — so it is a constant with
  respect to every trainable parameter. Its only `self.` reference is `self.cfg.vc_std_target`, a config
  scalar; it has no parameters of its own. **The right test is graph membership, not a zero gradient**:
  #72 established that a gradient's *value* cannot separate a term contributing zero from a term that is
  absent, and here the term is absent.
- **The InfoNCE reading survives `partition: false`.** With the encoder frozen, `info_nce` still carries
  gradient to **`action_embed`, `critic` and `predictor`** and to nothing else — **identically under
  `partition: true` and `partition: false`**. So "InfoNCE stops being an encoder regulariser and becomes a
  predictor regulariser" holds in both, and the module it never reaches is the decoder, which is correct.

**So the proposed control — a trainable encoder at `vc_gamma = 0` — is not merely advisable, it is the
only arm that isolates freezing**, because freezing silently removes VICReg from the graph entirely. A
frozen arm at any `vc_gamma` has the same VICReg contribution as the same arm at `vc_gamma = 0`: none.
