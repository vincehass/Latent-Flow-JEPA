r"""DINO-WM: world models on pre-trained visual features, `zhou2025dinowm` (item M3.5).

Source: *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*
(arXiv:2411.04983). `sec:experiments`: "and **DINO-WM** on pixel tasks only" — so this baseline
appears in `tab:robust` (Main-4, pixel Push-T) and nowhere else. `app:experiments` says so twice
over: Main-1's setup is "all methods ... except DINO-WM (no images)".

**What the method is**, and which part of it survives `app:impl`'s "re-implemented with our encoder
size". Four properties distinguish DINO-WM from the other baselines:

1. **The visual encoder is frozen and never trained by the world-model objective.** This is the
   paper's central claim — a world model on *pre-trained* features — and it is the one property
   that must survive, because every other baseline here trains its encoder.
2. **There is no reconstruction term in the objective.** The loss is the latent prediction loss
   alone. The paper trains a decoder for *visualisation* and says so explicitly; it carries no
   gradient into the model.
3. **There is no EMA target and no anti-collapse regulariser.** Neither is needed: the target is
   the frozen encoder's own output, which cannot collapse because nothing updates it.
4. **Planning is CEM/MPPI over the learned dynamics**, scoring a candidate by the distance between
   predicted and goal features.

Properties 1-4 are implemented. What does **not** survive the encoder-size constraint is the
patch-token structure: DINOv2 gives a ViT-B/14 patch grid and the paper's predictor is a transformer
over patch tokens plus action tokens. Our encoder is the shared `ConvEncoder` of `tab:hparams`
(64x64x3 -> one 128-D latent), the same one every other method gets, and a patch grid is not a
thing it has. Giving DINO-WM a transformer over patches would mean giving it a different and much
larger encoder than the eight methods it is compared against, which `prompts/BUILD.md` 4 (equal
treatment: "same ... encoder size ... for every method") forbids. So the predictor is the shared
MLP, as for every other method, and the paper's architecture claim is **not** reproduced. That is a
real limit on what a DINO-WM row can be read as saying, and it is in `docs/DEVIATIONS.md`.

**The open question this baseline cannot answer for itself.** "Pre-trained" has no analogue at our
encoder size: DINOv2's features come from self-distillation over ImageNet, which is neither
reproducible here nor comparable to anything the other methods get. A frozen encoder has to be
frozen *from* something, and the choice changes what the row measures:

* `encoder_init: "random_frozen"` (**the default, D-83**) freezes the randomly-initialised encoder
  from step 0. This is the literal reading of "the world model never trains the encoder", and a
  random convolutional feature map is a real (if weak) image representation.
* `encoder_init: "pretrain_then_freeze"` trains the encoder with the prediction loss for
  `pretrain_steps` and then freezes it for the remainder. This keeps the method's structure -- the
  dynamics are learned against a representation that is fixed while they are learned -- and spends
  the same total step budget as every other method.

One technical point decided it, and it is stated here rather than discovered later: during a
`pretrain_then_freeze` warm-up the encoder *is* trainable while the target `f(o_T)` is
stop-gradiented, and the objective has no anti-collapse term (property 3) -- so for those steps the
model can reduce the loss by making every feature identical. DINO-WM itself is immune because its
encoder is frozen throughout; our warm-up reintroduces exactly the failure mode that LF's InfoNCE
and SIGReg's isotropy penalty exist to prevent. `random_frozen` has no such window.

**That is why `random_frozen` is the default (D-83): in a paper about representation collapse, a
baseline whose default configuration contains a collapse window is not a control -- it is a second
instance of the phenomenon under study, and a reader cannot tell which they are being shown.**
`pretrain_then_freeze` is kept and reported as a **separately named second arm**, because
`random_frozen` alone invites the fair objection that a random convolutional feature map is a straw
man against DINOv2. The pair is the honest answer: one row for the literal method, one for the
strongest version buildable at our encoder size, each labelled.

**And the warm-up's collapse is measured rather than assumed.** `loss` records
`frozen_feature_effective_rank` -- `effective_rank` of `encode(o_0)` on the batch of the step the
encoder is frozen at -- once per run, under both readings, and it reaches the record's logs. Under
`random_frozen` that is the random features' rank at step 1, which is the comparison the warm-up's
number needs. If the warm-up collapses, that is itself a finding, and it is the same finding as ours.

**The number this sentence promises did not exist when the sentence was first written** (VERIFY
report 113): the previous wording said truthfully that it "is not yet measured", and the replacement
asserted a recording nothing performed, while `PAPER_TODO` 82 was already sending the number to a
caption. It is the only mitigation offered for keeping this arm, so it is implemented here rather
than promised again.

Neither is DINOv2 and neither is a neutral choice. **Ruled by ORCHESTRATOR on 2026-12-28 as D-83
and DEV-026** (report 088), after the question had sat open since ESC-015 closed.
ESC-015 is resolved (D-52: pixel Push-T's block friction is recalibrated
to 2.0, so the task is solvable and Main-4 can run), so this choice was the only thing between this
baseline and a number.

**D-83's second limb: `encoder_init` is NOT a tuned hyper-parameter.** It was in
`configs/methods/dino_wm.yaml`'s `search_space`, which meant the baseline's identity was decided by
whichever reading scored better -- in a paper about collapse, the sweep was free to select the
configuration that can collapse, and no table would have said which it chose. The two readings are
two arms, each reported, each tuned over `pretrain_steps` alone. The cost is unchanged: that grid was
1 + 3 = 4 distinct models and still is.
"""
from __future__ import annotations

import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig

__all__ = ["ENCODER_INITS", "DINOWMConfig", "DINOWMWorldModel"]

ENCODER_INITS = ("pretrain_then_freeze", "random_frozen")


class DINOWMConfig:
    """DINO-WM's own settings. Everything architectural comes from `world_model:`, as for all."""

    __slots__ = ("decoder_weight", "encoder_init", "pretrain_steps")

    def __init__(self, encoder_init: str = "random_frozen", pretrain_steps: int = 2000,
                 decoder_weight: float = 0.0):
        if encoder_init not in ENCODER_INITS:
            raise ValueError(
                f"encoder_init {encoder_init!r} is not one of {ENCODER_INITS}. The two are not "
                f"interchangeable: see the module docstring and docs/DEVIATIONS.md.")
        if pretrain_steps < 0:
            raise ValueError(f"pretrain_steps must be >= 0, got {pretrain_steps}")
        if decoder_weight != 0.0:
            # Not a style preference: a non-zero weight makes this a different method. The paper's
            # decoder is for visualisation and is explicitly not part of the objective, and the
            # whole point of the DINO-WM row is a model trained on features alone.
            raise ValueError(
                f"decoder_weight must be 0.0 for DINO-WM (got {decoder_weight}). The paper's "
                f"decoder is for visualisation only; a weighted reconstruction term would make "
                f"this a different method. The read-out `D` is still trained -- see the note on "
                f"`loss` -- it just carries no gradient into the encoder or the predictor.")
        self.encoder_init = encoder_init
        self.pretrain_steps = int(pretrain_steps)
        self.decoder_weight = float(decoder_weight)

    @classmethod
    def from_dict(cls, cfg: dict) -> DINOWMConfig:
        return cls(encoder_init=str(cfg.get("encoder_init", "random_frozen")),
                   pretrain_steps=int(cfg.get("pretrain_steps", 2000)),
                   decoder_weight=float(cfg.get("decoder_weight", 0.0)))

    def to_dict(self) -> dict:
        return {"encoder_init": self.encoder_init, "pretrain_steps": self.pretrain_steps,
                "decoder_weight": self.decoder_weight}


class DINOWMWorldModel(WorldModel):
    """The prediction loss on a frozen encoder's features. No reconstruction, no EMA, no regulariser.

    `steps_taken` counts optimiser steps so that `pretrain_then_freeze` knows when to freeze. It is
    incremented by `loss`, which is called exactly once per step by `train_world_model`.
    """

    def __init__(self, cfg: WorldModelConfig | dict, dino: DINOWMConfig | None = None):
        super().__init__(cfg)
        self.dino = dino or DINOWMConfig()
        self.steps_taken = 0
        # D-83's mitigation for keeping the warm-up arm at all: the rank of the features the
        # encoder is frozen AT, measured on the batch of the step the freeze happens. None until
        # then, and `loss` sets it exactly once. Said in the docstring above before it existed --
        # VERIFY report 113 found the sentence with no code behind it, which is why this is here
        # and not in a later PR.
        self.frozen_feature_effective_rank: float | None = None
        if self.dino.encoder_init == "random_frozen":
            self._set_encoder_trainable(False)

    # ------------------------------------------------------------------------------- freezing
    def _set_encoder_trainable(self, flag: bool) -> None:
        for p in self.encoder.parameters():
            p.requires_grad_(flag)

    # `encoder_is_frozen` is INHERITED from `WorldModel` and deliberately not redefined here.
    # It lived in this file first; report 092 added the identical property to the parent so that
    # the two arms compared in `tab:robust` share one predicate, and a comment saying so while two
    # byte-identical copies existed is exactly the #97 fault -- a sentence disclaiming a
    # duplication it created. `tests/test_encoder_frozen.py` asserts the subclass resolves to the
    # parent's object, which is the only form of "one predicate" a grep cannot drift away from.

    def maybe_freeze(self) -> bool:
        """Freeze the encoder once `pretrain_steps` have been taken. Returns whether it is frozen.

        Called from `loss`, so freezing happens on the step it is due rather than whenever a caller
        remembers to ask; `train_world_model` knows nothing about this baseline.
        """
        if self.dino.encoder_init == "random_frozen":
            return True
        if self.steps_taken >= self.dino.pretrain_steps:
            if not self.encoder_is_frozen:
                self._set_encoder_trainable(False)
            return True
        return False

    # ----------------------------------------------------------------------------------- loss
    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """`|| g(f(o_0), a) - f(o_T) ||^2`, with `f` frozen, plus the shared read-out.

        Three differences from `WorldModel.loss`, each one the paper's:

        * the target is `self.encode(o_T)` and **not** `target_encode` -- there is no EMA target,
          because a frozen encoder cannot drift from itself;
        * there is no InfoNCE term and no variance-covariance term;
        * there is no reconstruction term in the total.

        The read-out `D` is still *trained*, on a detached latent, because every method on every
        task is scored by `log R_hat = -||D z_T - x*||^2` (D-39) and a method with an untrained `D`
        would be scored through a random projection -- that is a scoring instrument shared by all
        nine methods, not a part of this method's objective.

        What keeps it out of the objective is that `z_T` is computed under `no_grad`, so the
        read-out term has no path back to the encoder or the predictor at all; the `.detach()` is
        belt-and-braces and would matter only if that `no_grad` were ever removed. Either way no
        gradient from the read-out reaches the model, so it is trained on features alone exactly as
        the paper says. `tests/test_dino_wm.py` checks this by comparing gradients against the
        prediction term computed alone, rather than by reading this paragraph.
        """
        self.steps_taken += 1
        frozen = self.maybe_freeze()

        z0 = self.encode(batch["o0"])
        if frozen and self.frozen_feature_effective_rank is None:
            # Imported here, not at module scope: `latentflow.eval` imports the environments, and a
            # top-level import would make `baselines` and `eval` circular -- the same reason
            # `baselines/__init__.py` imports the planners inside its factory.
            from latentflow.eval.metrics import effective_rank
            self.frozen_feature_effective_rank = float(
                effective_rank(z0.detach().cpu().numpy()))
        z_T_hat = self.rollout(z0, batch["plan"])
        with torch.no_grad():
            z_T = self.encode(batch["oT"])

        pred = ((z_T_hat - z_T) ** 2).sum(dim=-1).mean()

        # Trained, but on a detached latent, and its gradient is not added to `pred`: the two are
        # summed only so one `backward()` reaches both parameter groups.
        readout = ((self.decode(z_T.detach()) - batch["xT"]) ** 2).sum(dim=-1).mean()
        total = pred + readout

        return total, {
            "end_point": float(pred.detach()),
            "readout": float(readout.detach()),
            "total": float(total.detach()),
            "encoder_frozen": float(frozen),
            "steps_taken": float(self.steps_taken),
            # Only once it exists, so an unfrozen warm-up step carries no key rather than a zero --
            # a zero here would read as a collapsed representation, which is the one wrong answer.
            **({} if self.frozen_feature_effective_rank is None
               else {"frozen_feature_effective_rank": self.frozen_feature_effective_rank}),
        }

    def ema_update(self, rate: float | None = None) -> None:
        """A no-op: DINO-WM has no EMA target. Overridden so the shared loop can call it blindly."""
        return
