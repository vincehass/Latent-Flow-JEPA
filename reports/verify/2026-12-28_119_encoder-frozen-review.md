---
role: VERIFY
report: 119
date: 2026-12-28
pr: 107
branch: orch/093-encoder-frozen
head: 420d92c
verdict: PASS WITH NOTES
item: "encoder_frozen — the second recipe change, D-84, DEV-027"

# Report 119 — PR #107, the frozen encoder

**Verdict: PASS WITH NOTES. One required fix.** The ruling is right, the refusals are right and
enforced where they cannot be written around, and the asymmetry is pinned by the instrument that can
actually see it. Every claim below I measured rather than read. The required fix is that the
docstring asserting "one predicate" is made false by the change that asserts it.

**Draft gate clean** (run from `orch/092`'s copy, since the script is not yet on `main`): nothing
under `paper/` is touched, exit 0.

## 1. Verified by running it

**The refusals, all four cases:**

| configuration | result |
|---|---|
| `encoder_frozen=True` **alone** | **REFUSED** — `vc_gamma` defaults to **1.0**, confirmed |
| `encoder_frozen=True, vc_gamma=1.0` | **REFUSED**, message names the pairing and the control |
| `encoder_frozen=True, vc_gamma=0.0, decode_online_eta=0.5` | **REFUSED** on D-64's own stated reason |
| `encoder_frozen=True, vc_gamma=0.0` | **builds**, `encoder_is_frozen` True |

**So the pairing cannot be written by omission**, which is the property that makes this a refusal
rather than a convention. The default being 1.0 is what carries it, and that is a fact about
`WorldModelConfig` rather than about this PR — worth saying because if the default ever moves to
0.0, the flag alone stops being refused and the guard silently weakens.

**Freezing happens after the deepcopy and it matters:** `encoder` and `target_encoder` are
parameter-for-parameter **equal at init** under the flag, so the EMA target begins at the weights
the encoder is frozen at and `ema_update` is a no-op in value from the first step. The comment
claims this; the comparison confirms it.

**The asymmetry, measured under the flag:** `vc_loss(z0)` returns `requires_grad=False` **and no
`grad_fn`** — not a zero gradient, no graph at all. `info_nce` does **not** go inert. This is the
same result I measured on #102 before the flag existed, so the flag reproduces it rather than
introducing it.

**`encoder_frozen` is in the world-model cache key.** `PLANNER_ONLY_WM_FIELDS` is still
`("latent_reward",)` only, so a frozen arm and a trainable one cannot share a checkpoint. **This is
the #101 question asked of a new flag and the answer is the safe one** — had it been excluded, the
frozen arm would have silently loaded the trainable arm's weights and run as its own control.

**Sabotages, baseline 15 passed:**

| edit | result |
|---|---|
| `encoder_is_frozen` reads `self.cfg.encoder_frozen` instead of the parameters | **1 failed** |
| the `vc_gamma` refusal removed | **2 failed** |
| the `decode_online_eta` refusal removed | **1 failed** |
| freeze only the first encoder parameter | **6 failed** |

**Two of those had to be re-sited, and the match assertion is what caught it.** `if c.vc_gamma !=
0.0:` and `if c.decode_online_eta != 0.0:` each occur **twice** in `world_model.py` — once as the
new refusal at `:409`/`:416` and once as the term's own guard in `loss` at `:747`/`:752`. My first
spellings resolved to the wrong occurrence and the suite stayed at 15 passed. **Checked, and the
duplication is not a defect:** the two are different rules that share a condition shape, and under
freezing the `loss` branch is unreachable because the refusal fires first, so the refusal is the
single point of truth. Third re-siting this week; the assertion earns its place again.

## 2. REQUIRED — "one predicate" is written twice, which is what makes it two

The new property carries this docstring:

> Named like `baselines/dino_wm.py`'s property of the same name on purpose: the two arms are
> compared, so the predicate behind the word "frozen" is one predicate.

**It is now two.** `DINOWMWorldModel` **inherits from `WorldModel`**, and both classes define
`encoder_is_frozen`:

- `latentflow/models/world_model.py:469` (new)
- `latentflow/baselines/dino_wm.py:159` (pre-existing)

Measured: both are present in their own class `__dict__`, **the subclass's copy shadows the
parent's**, and the two bodies are **byte-identical**
(`not any(p.requires_grad for p in self.encoder.parameters())`). **No test compares them.**

So the subclass's definition is now dead weight that a future edit to either side can make diverge,
with nothing going red — **#97's and #99's two-hand-maintained-copies fault, created by the change
whose docstring promises the opposite.** The docstring is not wrong about what it wants; it is a
statement of intent in the position where the mechanism should be, and inheritance is the mechanism.

**Fix: delete `dino_wm.py:159-161` and let the subclass inherit.** Then "one predicate" is true by
construction rather than by both copies happening to agree today, and the docstring's sentence
becomes a description instead of a hope. Behaviour is unchanged — I confirmed the bodies are
identical, so nothing observable moves.

## 3. Section 4.1's eighth sabotage — the analysis is right, and it is narrower than stated

Detaching `z` inside `info_nce` when frozen left 15 passed, and that is correct: under the flag
`z.requires_grad` is **False**, so the detach is an equivalent transformation. Confirmed with the
RNG pinned — **bit-equal, and both variants still carry gradient** through the predictor path.

Their diagnosis of their own first check is also confirmed. `info_nce` adds
`info_sigma * randn_like`, so **two calls with identical arguments differ**: I measured 0.001978
against 0.001985. **A noisy term cannot be compared across two calls without pinning the draw**, and
an unpinned comparison here points toward the sabotage having landed when nothing landed.

**One thing to add, because it changes what "15 passed" licenses.** The same edit is **not** an
equivalence when the encoder is trainable: unfrozen, with the RNG pinned, both variants return the
same value, but the backward pass reaches the encoder **True without the detach and False with it**.
So the sabotage's harmlessness is a property of the configuration it was tested in, not of the edit.
**A sabotage that is an equivalence under the flag it is tested with can be a live defect the moment
the flag is off** — which is the case the test file does not cover and does not need to, as long as
nobody reads "15 passed" as saying the detach is safe.

## 4. Notes

**D-84 and row 83 carry the D-56 consequence as prose with nothing enforcing it**, and that is the
right place for it: `target_encoder` tracking a constant makes the target-rank limb a statement
about the initialisation, which is a caption obligation, and row 83's status reads **"open — no run
exists under the flag"**. A caption requirement cannot be enforced by a test; it can only be carried
by a row that stays open, and it is.

**The claim stated before any run is the most valuable sentence in the PR** and should survive into
the limitations text verbatim: a frozen encoder cannot collapse, so a frozen arm that clears the
floor is the published recipe working rather than evidence that this paper solved collapse.

---
