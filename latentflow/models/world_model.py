"""Latent Flow world model (item M1.2). main.tex eq. (wmloss), Table `tab:hparams`.

    L_WM =   E|| z_T_hat - sg[f_target(o_T)] ||^2          end-point prediction
           + eta   * E|| D sg[f_target(o_T)] - x_T ||^2    decoder
           + gamma * L_VC(z)                               anti-collapse, WHOLE latent
           - lambda * I_NCE                                intervention info

Four details of that equation are easy to get wrong, so each has a test in
`tests/test_world_model.py`:

* **The target encoder never receives gradient.** It is an EMA copy of the encoder and every use
  of it is wrapped in `sg[.]`.
* **The decoder is trained on the target embedding, not on the rollout.** The second term is
  `D sg[f_target(o_T)]` against `x_T`, so the decoder learns to read out the measured quantity
  from a *real* end embedding. It gets no gradient from the end-point term.
* **The VC penalty covers the whole latent**, "so that neither block can collapse"
  (main.tex §4). It is computed on the concatenated `[z_s, z_int]`, never per block. eq. (wmloss)
  writes `L_VC(z)` without saying which `z`; it is taken on `z_0 = f(o_0)`, the online encoder's
  output in the batch (the end observation is only ever seen through the stop-gradded target
  encoder, so it carries no gradient to regularise). Recorded as D-12.
* **InfoNCE reaches the encoder only through `z_int`** (main.tex §5, after `def:info`). This is
  not automatic: `z_tilde_int = Pi g(z, A)` is a function of the *whole* `z`, so without care
  gradients would flow back into `z_s` through the predictor. The static block is therefore
  detached before the predictor call in that term, which makes d(I_NCE)/d(z_s) exactly zero.

Partition variants, used by Main-2 and the ablations:

* `partition: true`  — `z = [z_s(64), z_int(64)]`, InfoNCE on `z_int` (the method).
* `partition: false` — "LF, no partition (same d)": one unstructured latent of the same total
  size, with InfoNCE applied to all of it (`Pi = identity`), so action information is not
  concentrated in a block. This is what makes it differ from the `lambda = 0` ablation, which
  keeps the partition but stops training the block. The appendix lists the two as separate rows
  (`tab:cipe`, `hyp:partition`), so they must not collapse to the same model; see build report 004.

Reward (main.tex §4, `prop:endpoint`(c)). Everything is in **log space**: on GRN-500,
`exp(-||.||^2)` over 500 genes underflows float32, and the planner needs `log R~` anyway.

    log R_hat     = -|| D z_T_hat - x* ||^2
    log R_hat_var = -|| D z_T_hat - x* ||^2 - tr(D Sigma_omega D^T)
    log R~        = beta * log R_hat                       (prior tilting is the planner's job)
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


# --------------------------------------------------------------------------------------- config
@dataclass
class WorldModelConfig:
    """Defaults are the `prelim.` column of Table `tab:hparams`; the rest are tuned."""

    obs_dim: int = 500
    measure_dim: int | None = None          # dim of x_T; defaults to obs_dim
    dim_static: int = 64
    dim_int: int = 64
    partition: bool = True
    encoder: str = "mlp"                    # mlp (state) | conv (pixels)
    encoder_layers: int = 2                 # not fixed by tab:hparams; see build report 004
    encoder_width: int = 256
    predictor_layers: int = 3               # tab:hparams: 3-layer MLP, width 256, GELU
    predictor_width: int = 256
    # ORCHESTRATOR report 076, from report 075's F-14. The predictor is a plain MLP and `step`
    # **replaces** `z` rather than updating it, with no normalisation in the loop, applied 5 times
    # on GRN-500, 16 on PushT-2 and 50 on Maze2D-2. Measured over all 49 `method=world_model`
    # records: the rolled-out latent's effective rank is below the EMA target's in **47 of 49**
    # runs, median ratio **0.486**, and the same decoder scores a median R² of 0.1807 on a real
    # embedding against 0.0118 on the predicted one. A map iterated T times with nothing holding
    # its scale is free to contract, and that is what the records look like.
    #
    # Both default **False**, and with both off the loss is bit-identical to the published
    # objective -- `tests/test_residual_predictor.py` asserts that against an explicit
    # reconstruction of the old `step`, because every number measured so far was measured under
    # `app:model` and has to stay comparable (the same reason `decode_online_eta` and
    # `decode_rollout_eta` default to 0.0).
    #
    #   predictor_residual : step is `z + g(z, a)` instead of `g(z, a)`, so the identity is the
    #                        default behaviour of an untrained step and T applications cannot
    #                        shrink the batch toward a point without the predictor learning to.
    #   predictor_norm     : a LayerNorm on the step's output, which fixes the scale of every
    #                        iterate rather than leaving it to T multiplications.
    #
    # Turning either on changes a pre-registered architecture (`tab:hparams`), so it carries a
    # DEVIATIONS entry and is Vincent's call, not ORCHESTRATOR's; the flags exist so the question
    # can be measured at two seeds instead of argued.
    predictor_residual: bool = False
    predictor_norm: bool = False
    decoder_weight_eta: float = 1.0         # search {0.1, 1}
    # D-64 (ORCHESTRATOR instruction 023 §3). Weight on a SECOND decoder term, taken on the
    # **online** encoder and with no stop-gradient, so that the measured quantity has a gradient
    # path into the representation:
    #
    #     decode_online_eta * E|| D f(o_T) - x_T ||^2
    #
    # Default 0.0, and the loss is then bit-identical to the published objective -- which
    # `tests/test_decode_online.py` asserts, because `app:model` is what every number so far was
    # measured under. (That identity is **true and is not what the guard below is for**: see
    # the withdrawal beside the guard. D-81, PROTOCOL item 19.) Why it exists: the existing
    # decoder term is `D sg[f_target(o_T)]`, and `target_encode` is `@torch.no_grad` by
    # construction, so that term's gradient reaches `D` and nothing else, while the target
    # encoder is an EMA copy and is never trained. No term in
    # eq. (wmloss) asks the representation of `o_T` to be linearly decodable to gene space, so `D`
    # is fitted to whatever code the other terms happen to produce -- which is a complete
    # explanation of report 041's 0.42 R² gap and of the rank-43-of-128 target latent, and is a
    # property of the pre-registered objective rather than a bug in it.
    decode_online_eta: float = 0.0
    # D-71 (ORCHESTRATOR instruction 034 §2, activated 2026-12-27 on Vincent's choice of the fourth
    # ESC-016 lever). Weight on a THIRD decoder term, taken on the **rollout** rather than on any
    # encoding of the real `o_T`:
    #
    #     decode_rollout_eta * E|| D rollout(f(o_0), a) - x_T ||^2
    #
    # Default 0.0. Same decoder `D` as both terms above -- no second decoder and no new parameters,
    # so `val_decoder_r2` keeps measuring the same read-out and the floor's numbers stay comparable
    # with reports 032, 035, 041, 076 and 078.
    #
    # What distinguishes it from `decode_online_eta` is the argument, and that is the whole point.
    # `decode_online_eta` decodes `f(o_T)`, an encoding of the **real** end observation;
    # this decodes `rollout(f(o_0), a)`, the **predicted** latent. The planner's reward is
    # `R_hat = exp(-|| D z_T_hat - x* ||^2)` over exactly that composition (`log_reward`), and no
    # term of the pre-registered objective trains it: the end-point term matches the prediction to
    # the target **in latent space**, and both decoder terms read out the real `o_T`. That gap is
    # the measured one -- decoder R2 reaching 0.2894, and 0.4374 with `decode_online_eta`, against
    # rollout R2 of 0.0584 to 0.1456 -- and it is the quantity nothing optimises.
    #
    # **The objection, which the draft states rather than hides:** with this term the model is
    # partly a direct regressor from `(o_0, a)` to `x_T`. `prop:endpoint`(a) licenses that as the
    # identification target; the term makes the decodable part of the interventional mean explicit
    # instead of hoping latent L2 delivers it. The partition, the InfoNCE term and the VC penalty
    # still shape the latent, and E1/E2 still test whether the intervention block carries graph
    # structure. It changes a pre-registered equation, so it carries DEV-021.
    decode_rollout_eta: float = 0.0
    # Vincent, 28 Dec 2026, on aligning with what published JEPAs do: "we strictly need them to
    # make our paper strong for all means". The second of his three changes -- **freeze the
    # encoder**. Default false, and at the default `loss` is bit-identical to the published
    # objective, which `tests/test_encoder_frozen.py` asserts.
    #
    # **What freezing does to each term is not uniform, and the differences are the whole reason
    # this is a flag rather than a line in a training script.** Measured, not reasoned about, in
    # that test file:
    #
    #   * `vc_loss(z0)` goes **completely inert**. `z0` is then the output of parameters with
    #     `requires_grad = False`, so the term is parameterless, carries no `grad_fn` and is not an
    #     ancestor of anything trainable. **So a frozen encoder with `vc_gamma != 0` declares an
    #     anti-collapse term it cannot apply**, and `__init__` refuses that pairing rather than
    #     running it. Put at its sharpest (VERIFY, measured on #102): a frozen arm at
    #     `vc_gamma = 1.0` and a frozen arm at `vc_gamma = 0.0` are **the same model**. Without the
    #     refusal, `tab:hparams` would carry a coefficient for a term absent from the objective,
    #     and the records would be indistinguishable from VICReg working.
    #   * **Therefore the control for this arm is a TRAINABLE encoder at `vc_gamma = 0`, never the
    #     full model.** Freezing and removing VICReg are not two changes here; freezing *is*
    #     removing it, plus the rest. Comparing frozen against the shipped model would charge the
    #     difference to freezing when half of it is the regulariser leaving the graph.
    #   * `info_nce(z0, ...)` does **NOT** go inert, which is the asymmetry easiest to get wrong.
    #     It builds `z_tilde` through `self.step`, so gradient still reaches `action_embed`,
    #     `predictor` and `critic` identically under both partitions -- only the path back into
    #     `encoder` is cut. It stays on, and it is then a predictor-side term.
    #   * `decode_rollout_eta`'s term keeps its gradient path too, through the rollout into the
    #     predictor, so it also stays on.
    #   * `decode_online_eta` is refused. D-64 added it for one stated reason -- that it is the
    #     decoder term **with** a gradient path into the representation, the online encoder rather
    #     than the `@torch.no_grad` target. Freezing severs exactly that path, so the term would
    #     survive with its reason void, training `D` alone like the term it was added to complement.
    #   * The EMA still runs and is harmless, but `target_encoder` now tracks a constant, so
    #     D-56's limb on the target's rank becomes a statement about the **initialisation** under
    #     `random_frozen`, or about the warm-up's end state once a warm-up exists here. Any
    #     `tab:collapse` cell from a frozen run carries that sentence.
    #
    # **And the claim this arm cannot support, said to Vincent before any run: a frozen encoder
    # cannot collapse, so a working frozen arm is the published recipe working, not us solving
    # collapse.** It is a baseline-grade control on our own objective, not a contribution.
    encoder_frozen: bool = False
    # Vincent, 28 Dec 2026, the third of his published-JEPA changes: **supervise several rollout
    # steps**, not the end point alone. Weight on
    #
    #     multistep_eta * (1/(T-1)) sum_{t=1}^{T-1} || z_t - sg[f_target(o_t)] ||^2
    #
    # Default 0.0, and the loss is then bit-identical to the published objective.
    #
    # **The sum stops at T-1 on purpose.** `end_point` already charges t = T, so including it here
    # would give the end point weight `1 + multistep_eta` and `tab:hparams`'s coefficient would
    # stop meaning what it says -- the same class of error as a divisor taken from the wrong width
    # (D-39). The term is therefore strictly *additional* supervision, never a reweighting of the
    # supervision that exists.
    #
    # **It needs data no shard carries yet.** Both corpora are end-point-only by construction --
    # GRN-500 keeps `(o_0, a_0..4, o_5)` and PushT-2 keeps `o_0/plans/o_T/goals` -- while both
    # simulators pass *through* the intermediate states, so nothing is lost in principle and only
    # regeneration recovers them. The batch key is `o_steps`, shape (B, T-1, obs_dim), holding the
    # observations at t = 1 .. T-1. `loss` **raises by name** when the term is on and the key is
    # absent, rather than falling back to the end-point term: a silent fallback would produce a
    # run whose config claims multi-step supervision and whose objective is the published one.
    multistep_eta: float = 0.0
    # ORCHESTRATOR report 078, on Vincent's answer of 2026-12-27 ("yes I agree go ahead"). The
    # reward is computed in LATENT space instead of measurement space:
    #
    #     log R_hat = -|| z_T_hat - sg[f_target(x*)] ||^2      instead of  -|| D z_T_hat - x* ||^2
    #
    # Default **False**, at which `log_reward` is bit-identical to `prop:endpoint`(c).
    #
    # Why it exists. F-14 measured that the rolled-out latent's effective rank is below the EMA
    # target's in 47 of 49 runs and that the same decoder scores a median R^2 of 0.1807 on a real
    # embedding against 0.0118 on the predicted one: the encoder builds a representation and the
    # predictor destroys it, because nothing in eq. (wmloss) trains `D rollout(f(o_0), a)`. D-71
    # pays for that composition with a third decoder term. **This removes the requirement instead**:
    # with the target encoded once, the reward IS the end-point training term evaluated at the goal,
    # the decoder leaves the planner's path entirely, and the gap F-4 names closes by construction.
    # It is why published latent world models need no decoder.
    #
    # **What it does not do, and the draft must say so: it moves the decodability problem rather
    # than removing it.** A latent distance is meaningful only if `f` separates measurements that
    # differ; the decoder R^2 was the *evidence* for that, which is what D-53's floor is built on.
    # So `val_decoder_r2` and the rank columns stay as diagnostics, and `prop:endpoint`(c) and
    # `ex:bias` -- both stated in measurement space, with `tr(D Sigma D^T)` as the variance term --
    # have to be restated. That makes it a paper-level change, which is why it carries DEV-024 and
    # was Vincent's call rather than ORCHESTRATOR's.
    latent_reward: bool = False
    vc_gamma: float = 1.0                   # search {0.1, 1, 10}
    vc_std_target: float = 1.0              # VICReg hinge target
    info_lambda: float = 0.1                # search {1e-3, 1e-2, 1e-1, 1}; prelim. 1e-1
    info_k: int = 64                        # K = total candidates: 1 positive + K-1
                                            # negatives from rho. The InfoNCE ceiling is
                                            # log K. tab:hparams says "K=64 negatives",
                                            # main.tex says K-1 negatives; we follow
                                            # main.tex (docs/PAPER_TODO.md #4).
    info_sigma: float = 0.1                 # search {0.01, 0.1}
    info_critic_width: int = 256            # critic: 2-layer MLP
    ema: float = 0.996                      # search {0.99, 0.996, 0.999}
    variance_head: bool = False
    variance_head_width: int = 256          # 2-layer MLP, diagonal output
    action_sizes: tuple[int, ...] = (501,)  # per agent; GRN-500: no-op + 500 knockouts
    action_embed_dim: int = 32
    horizon: int = 5

    @property
    def latent_dim(self) -> int:
        return self.dim_static + self.dim_int

    @property
    def n_agents(self) -> int:
        return len(self.action_sizes)

    @property
    def x_dim(self) -> int:
        return self.measure_dim if self.measure_dim is not None else self.obs_dim

    @classmethod
    def from_dict(cls, cfg: dict) -> WorldModelConfig:
        """Build from the `world_model:` block of a loaded YAML config, ignoring unknown keys."""
        known = {f for f in cls.__dataclass_fields__}
        flat = dict(cfg)
        pred = flat.pop("predictor", None)
        if isinstance(pred, dict):          # configs/methods/lf_gfn.yaml nests these
            flat["predictor_layers"] = pred.get("layers", cls.predictor_layers)
            flat["predictor_width"] = pred.get("width", cls.predictor_width)
            # tab:hparams fixes GELU. Fail loudly rather than ignore a different request.
            act = str(pred.get("activation", "gelu")).lower()
            if act != "gelu":
                raise ValueError(
                    f"predictor.activation={act!r}: only 'gelu' is implemented, and "
                    "Table tab:hparams specifies GELU. Changing it is a protocol deviation."
                )
        if isinstance(flat.get("action_sizes"), list):
            flat["action_sizes"] = tuple(flat["action_sizes"])
        return cls(**{k: v for k, v in flat.items() if k in known})


def _mlp(sizes: list[int], activation=nn.GELU, final_activation: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or final_activation:
            layers.append(activation())
    return nn.Sequential(*layers)


def conv_resolution(obs_dim: int, in_channels: int = 3) -> int:
    """The square frame side a flat observation of `obs_dim` values unflattens to.

    Kept here, beside `ConvEncoder`, rather than taken from `latentflow.envs.pusht_pixel`: that
    module imports mujoco, and a GRN-500 run that never touches a pixel should not pay for it (the
    same reason `latentflow/utils/task_dims.py` imports the environments lazily). The channel count
    is a default rather than a lookup for the same reason, and `tab:hparams` fixes it at 3.

    Raises rather than rounding. An `obs_dim` that is not `C * s * s` means the config and the
    encoder disagree about what the observation is, and a rounded side would build a head of the
    wrong size and train anyway.
    """
    if obs_dim <= 0 or in_channels <= 0:
        raise ValueError(f"obs_dim {obs_dim} and in_channels {in_channels} must both be positive")
    if obs_dim % in_channels:
        raise ValueError(
            f"a flat observation of {obs_dim} values is not {in_channels} equal channels")
    per_channel = obs_dim // in_channels
    side = math.isqrt(per_channel)
    if side * side != per_channel:
        raise ValueError(
            f"{obs_dim} values over {in_channels} channels is {per_channel} per channel, which is "
            f"not a square frame. `encoder: conv` needs a square observation; a task with a "
            f"non-square one needs its own branch here rather than a rounded side.")
    return side


class ConvEncoder(nn.Module):
    """4-block ConvNet for pixel observations (Table `tab:hparams`): 64x64x3 -> latent.

    **Takes the flat observation vector the rest of the code passes around, and reshapes here.**
    Every task hands the model a `(B, obs_dim)` row: that is what `EndPointBatch` carries, what
    `obs_dim` counts, what the world-model cache key is computed from, and what `end_point_metrics`
    and `latent_health` index. Pixel Push-T's rows are 64*64*3 = 12,288 wide. Only this encoder
    needs the pixels back in their grid, so it is the one place that restores it -- the
    alternative, making `batch()` emit `(B, C, H, W)` for this one task, would put a task-shaped
    special case into the container that four other call sites read as flat rows.

    `(B, C, H, W)` is accepted unchanged, so a caller holding real frames (the dataset's own
    `images()` accessor) does not have to flatten them just to have them restored.

    `resolution` is explicit rather than assumed. The old head read `chans[-1] * 4 * 4`, which is
    the right size for a 64x64 input and silently the wrong one for any other: four stride-2
    blocks take 64 -> 32 -> 16 -> 8 -> 4, and the 4 was written in. `tab:hparams` fixes 64x64x3,
    so the default does not move; what changes is that a different resolution now fails loudly at
    construction instead of quietly mis-sizing the head.
    """

    def __init__(self, latent_dim: int, in_channels: int = 3, width: int = 32,
                 resolution: int = 64):
        super().__init__()
        if resolution % 16 != 0 or resolution < 16:
            raise ValueError(
                f"resolution {resolution} must be a multiple of 16 and at least 16: four "
                f"stride-2 blocks halve it four times, and a non-multiple would make the head's "
                f"input size depend on how Conv2d rounds rather than on the architecture.")
        self.in_channels, self.resolution = int(in_channels), int(resolution)
        self.obs_dim = self.in_channels * self.resolution * self.resolution
        chans = [in_channels, width, width * 2, width * 4, width * 8]
        blocks: list[nn.Module] = []
        for i in range(4):
            blocks += [nn.Conv2d(chans[i], chans[i + 1], 4, stride=2, padding=1), nn.GELU()]
        self.blocks = nn.Sequential(*blocks)
        spatial = resolution // 16                             # 64 -> 32 -> 16 -> 8 -> 4
        self.head = nn.Linear(chans[-1] * spatial * spatial, latent_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 2:
            if obs.shape[1] != self.obs_dim:
                raise ValueError(
                    f"a flat observation of width {obs.shape[1]} cannot be a "
                    f"{self.in_channels}x{self.resolution}x{self.resolution} frame "
                    f"({self.obs_dim} values). The encoder reshapes the flat row the batch "
                    f"carries; a width that does not divide into the frame means the config's "
                    f"`obs_dim` and this encoder's resolution disagree.")
            obs = obs.reshape(obs.shape[0], self.in_channels, self.resolution, self.resolution)
        elif obs.dim() != 4:
            raise ValueError(
                f"expected a flat `(B, {self.obs_dim})` batch or `(B, C, H, W)` frames, got "
                f"shape {tuple(obs.shape)}.")
        h = self.blocks(obs)
        return self.head(h.flatten(1))


class ActionEmbedding(nn.Module):
    """One embedding table per agent; a joint action is the concatenation over agents."""

    def __init__(self, action_sizes: tuple[int, ...], embed_dim: int):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(n, embed_dim) for n in action_sizes])
        self.out_dim = embed_dim * len(action_sizes)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """actions: (..., n_agents) long -> (..., n_agents * embed_dim)."""
        parts = [table(actions[..., i]) for i, table in enumerate(self.tables)]
        return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------------- the model
def world_model_kwargs(cfg: dict, obs_dim: int, horizon: int, *,
                       action_sizes: tuple[int, ...] | None = None,
                       measure_dim: int | None = None) -> dict:
    """The shared architecture, identical for every method -- that is the equal-treatment rule.

    Lives here rather than in `scripts/run.py` because the world-model cache keys on it
    (`latentflow/utils/wm_cache.py`), and `scripts/wm_cache_plan.py` derives the same keys
    without running anything: two copies of this mapping would be two different keys.

    `obs_dim` was `n_genes` while GRN-500 was the only task with a run path. It is the observation
    width, which on GRN-500 is the gene count because "the observation *is* the expression profile"
    (`latentflow/data/grn.py`) and on pixel Push-T is the flattened image.

    **`action_sizes` and `measure_dim` default to GRN-500's derivation so that task's kwargs -- and
    therefore its cache key, and therefore every checkpoint and record already written -- do not
    move.** `action_sizes` defaults to `(obs_dim + 1,)`, which is GRN-500's "one action per gene
    plus the no-op", and that identity is a coincidence of this task rather than a general rule, so
    a task whose action space is not its observation width passes its own. `measure_dim` is left out
    of the dict entirely when it is None, rather than set to the dataclass default, because a key
    present with its default value is a *different* cache key from a key absent:
    `tests/test_task_dims.py::test_grn500_s_world_model_kwargs_have_not_moved` pins the exact dict.
    """
    wm = dict(cfg.get("world_model", {}))
    pred = wm.pop("predictor", {}) or {}
    kw = {k: v for k, v in wm.items() if k in WorldModelConfig.__dataclass_fields__}
    kw.update(obs_dim=obs_dim,
              action_sizes=(obs_dim + 1,) if action_sizes is None else tuple(action_sizes),
              horizon=horizon)
    if measure_dim is not None:
        kw["measure_dim"] = int(measure_dim)
    if "layers" in pred:
        kw["predictor_layers"] = int(pred["layers"])
    if "width" in pred:
        kw["predictor_width"] = int(pred["width"])
    return kw


class WorldModel(nn.Module):
    """Encoder, EMA target encoder, predictor, linear decoder, InfoNCE critic, variance head."""

    def __init__(self, cfg: WorldModelConfig | dict):
        super().__init__()
        self.cfg = cfg if isinstance(cfg, WorldModelConfig) else WorldModelConfig.from_dict(cfg)
        c = self.cfg
        d = c.latent_dim

        if c.encoder_frozen:
            # Refused rather than run, because each of these would produce a record whose config
            # names a term the run could not apply, and nothing downstream would disagree.
            if c.vc_gamma != 0.0:
                raise ValueError(
                    f"encoder_frozen=True with vc_gamma={c.vc_gamma!r}: VICReg is taken on the "
                    "encoder's own output, so freezing leaves it parameterless and out of the "
                    "graph -- the term would be declared and never applied. Set vc_gamma=0.0. The "
                    "control for a frozen arm is a TRAINABLE encoder at vc_gamma=0.0, not the "
                    "shipped model.")
            if c.decode_online_eta != 0.0:
                raise ValueError(
                    f"encoder_frozen=True with decode_online_eta={c.decode_online_eta!r}: D-64 "
                    "added that term for one reason, that it reaches the representation through "
                    "the ONLINE encoder. Freezing severs that path and leaves it training the "
                    "decoder alone, which is what the existing decoder term already does. Set "
                    "decode_online_eta=0.0.")

        if c.encoder == "conv":
            # `obs_dim` is the flat frame width, so the resolution follows from it and the channel
            # count rather than being a second place the 64 is written down.
            self.encoder: nn.Module = ConvEncoder(d, resolution=conv_resolution(c.obs_dim))
        else:
            sizes = [c.obs_dim] + [c.encoder_width] * c.encoder_layers + [d]
            self.encoder = _mlp(sizes)

        # Target encoder: an EMA copy. Never trained, never given gradient.
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        if c.encoder_frozen:
            # After the deepcopy, so the EMA target starts from the same weights the online
            # encoder is frozen at and `ema_update` is a no-op in value from the first step.
            for p in self.encoder.parameters():
                p.requires_grad_(False)

        self.action_embed = ActionEmbedding(c.action_sizes, c.action_embed_dim)
        pred_sizes = ([d + self.action_embed.out_dim]
                      + [c.predictor_width] * (c.predictor_layers - 1) + [d])
        self.predictor = _mlp(pred_sizes)
        # Built only when asked for, so a model with the flag off has the same parameters and the
        # same `state_dict` keys as every checkpoint on disk.
        self.predictor_norm = nn.LayerNorm(d) if c.predictor_norm else None

        self.decoder = nn.Linear(d, c.x_dim, bias=False)        # linear decoder D

        # InfoNCE critic (2-layer MLP). Sees the perturbed intervention block, the candidate
        # action, and the *detached* current latent -- the MI in `def:info` is conditional on z.
        info_dim = c.dim_int if c.partition else d
        self.critic = _mlp([info_dim + self.action_embed.out_dim + d, c.info_critic_width, 1])

        # Sigma_omega(X) with X = (o_0, a_{0:T-1}). It is conditioned on [z_0, z_T_hat]:
        # z_0 carries o_0 and z_T_hat carries the plan's whole effect, so the input is a
        # function of X for any horizon T. The appendix fixes only "a small network
        # Sigma_omega(X) (diagonal) trained with a Gaussian NLL on the end-point residuals",
        # so this parameterisation is a design choice; see build report 004.
        self.variance_head = (
            _mlp([2 * d, c.variance_head_width, d]) if c.variance_head else None
        )

    # ---------------------------------------------------------------------------- basic pieces
    @property
    def encoder_is_frozen(self) -> bool:
        """Whether NO encoder parameter can take gradient. Read off the parameters, not the flag.

        Named like `baselines/dino_wm.py`'s property of the same name on purpose: the two arms are
        compared, so the predicate behind the word "frozen" is one predicate.
        """
        return not any(p.requires_grad for p in self.encoder.parameters())

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    @torch.no_grad()
    def target_encode(self, obs: torch.Tensor) -> torch.Tensor:
        """sg[f_target(o_T)]. `no_grad` makes the stop-gradient of eq. (wmloss) structural."""
        return self.target_encoder(obs)

    def prediction_target(self, obs: torch.Tensor) -> torch.Tensor:
        """The embedding the end-point prediction is compared against, for metrics.

        For eq. (wmloss) this is `sg[f_target(o_T)]`, so it is `target_encode`. An external
        baseline whose paper has no target network overrides it with its own target (item M2.1),
        so that `end_point_metrics` measures each system against the target it was trained on
        rather than against an encoder it never uses.
        """
        return self.target_encode(obs)

    def split(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """z -> (z_static, z_int). With `partition: false` the whole latent plays both roles."""
        if not self.cfg.partition:
            return z, z
        return z[..., : self.cfg.dim_static], z[..., self.cfg.dim_static :]

    def step(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """One predictor step g(z, a). action: (B, n_agents) long.

        With `predictor_residual` and `predictor_norm` both off -- the default and what every
        committed record was measured under -- this is exactly
        `predictor(cat([z, action_embed(action)]))` and nothing else.

        The order is `norm(z + g(...))` and not `z + norm(g(...))`: the quantity that must not
        drift over T applications is the **iterate**, and normalising the update alone leaves the
        running sum free to grow or shrink. Stated here because the two read alike and only one of
        them bounds what the rollout does.
        """
        out = self.predictor(torch.cat([z, self.action_embed(action)], dim=-1))
        if self.cfg.predictor_residual:
            out = z + out
        if self.predictor_norm is not None:
            out = self.predictor_norm(out)
        return out

    def rollout_states(self, z0: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """Every latent the plan passes through: (B, T, d), holding z_1 .. z_T.

        `z_0` is NOT included -- it is the caller's input and including it would make the
        multi-step term charge the encoder for its own output at t = 0.

        This exists because `rollout` threw the intermediates away, and Vincent's third
        published-JEPA change (2026-12-28) is to supervise several rollout steps rather than the
        end point alone. `rollout` is now this function's last column, which
        `tests/test_multistep.py` asserts is bit-identical to the loop it replaces rather than
        assuming it -- the same contract `step` carries inside `info_nce`.
        """
        z = z0
        out = []
        for t in range(plan.shape[1]):
            z = self.step(z, plan[:, t])
            out.append(z)
        return torch.stack(out, dim=1)

    def rollout(self, z0: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """z_T after the whole plan. plan: (B, T, n_agents) long."""
        z = z0
        for t in range(plan.shape[1]):
            z = self.step(z, plan[:, t])
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def ema_update(self, rate: float | None = None) -> None:
        """Move the target encoder towards the encoder. Call once per optimiser step."""
        m = self.cfg.ema if rate is None else rate
        with torch.no_grad():
            for tgt, src in zip(self.target_encoder.parameters(), self.encoder.parameters()):
                tgt.mul_(m).add_(src.detach(), alpha=1.0 - m)
            for tgt, src in zip(self.target_encoder.buffers(), self.encoder.buffers()):
                tgt.copy_(src)

    # --------------------------------------------------------------------------------- reward
    def predicted_variance(self, z0: torch.Tensor, plan: torch.Tensor | None = None,
                           z_T: torch.Tensor | None = None) -> torch.Tensor:
        """Diagonal Sigma_omega(X), X = (o_0, a_{0:T-1}). Softplus keeps it positive.

        Give `z_T` when the rollout has already been computed; otherwise `plan` is rolled out.
        """
        if self.variance_head is None:
            raise RuntimeError("variance_head is disabled in this config")
        if z_T is None:
            if plan is None:
                raise ValueError("predicted_variance needs either plan or z_T")
            z_T = self.rollout(z0, plan)
        return F.softplus(self.variance_head(torch.cat([z0, z_T], dim=-1))) + 1e-6

    def variance_penalty(self, sigma_diag: torch.Tensor) -> torch.Tensor:
        """tr(D Sigma D^T) for diagonal Sigma: sum_j sigma_j * ||D[:, j]||^2."""
        col_sq = (self.decoder.weight ** 2).sum(dim=0)          # (d,)
        return (sigma_diag * col_sq).sum(dim=-1)

    def latent_variance_penalty(self, sigma_diag: torch.Tensor) -> torch.Tensor:
        """`tr(Sigma)` -- `variance_penalty`'s sibling for `latent_reward`.

        `prop:endpoint`(c) penalises `tr(D Sigma D^T)` because the error it bounds is measured
        **after** the decoder. With the reward in latent space there is no `D` on the path, so the
        same derivation gives `tr(Sigma)`: the identity in place of `D`. Written as its own method
        rather than as a branch inside `variance_penalty`, because that method's name is a claim
        about which trace it computes and `tests/test_world_model.py` checks it against a dense
        `D @ diag(s) @ D.T`.
        """
        return sigma_diag.sum(dim=-1)

    def reward_target(self, x_star: torch.Tensor) -> torch.Tensor:
        """`sg[f_target(x*)]`, the goal embedding the latent reward compares against.

        The **target** encoder, not the online one, for the same reason the end-point term uses it:
        the reward has to be the training objective evaluated at the goal, and that term's right
        argument is `sg[f_target(.)]`. Using `encode` would make the planner's reward a different
        quantity from the loss it is meant to be, and the difference would be invisible at
        convergence, which is the worst way for two things to differ.
        """
        if not self.cfg.latent_reward:
            raise ValueError(
                "reward_target is only defined under `latent_reward`; the measurement-space reward "
                "compares `D z_T` with `x*` directly and needs no goal embedding.")
        if self.cfg.measure_dim is not None:
            raise ValueError(
                f"`latent_reward` needs x* to be an OBSERVATION, because it encodes it, and this "
                f"task sets measure_dim={self.cfg.measure_dim} with obs_dim={self.cfg.obs_dim}: x* "
                f"is a measurement the encoder has never seen. It holds on GRN-500, where "
                f"`GRNEndPointDataset.batch` sets `x_T = o_T` and measure_dim is left unset. On a "
                f"task whose target is not an observation this needs a goal encoder of its own, "
                f"which does not exist -- so the reward stays in measurement space there, and the "
                f"paper says which reward produced which table.")
        return self.target_encode(x_star)

    def log_reward(self, z_T: torch.Tensor, x_star: torch.Tensor, beta: float = 1.0,
                   sigma_diag: torch.Tensor | None = None,
                   mask: torch.Tensor | None = None) -> torch.Tensor:
        """log R~ = beta * log R_hat, with log R_hat = -||M(D z_T - x*)||^2.

        Passing `sigma_diag` gives the variance-aware reward of `prop:endpoint`(c):
        log R_hat_var = -||D z_T - x*||^2 - tr(D Sigma D^T).

        `mask` is D-73's: a 0/1 vector over the measurement, selecting the slots the task's own
        reward reads. `None` means **all of them**, which is GRN-500's case and the behaviour
        every number measured so far was produced under -- so a run without a mask is unchanged.
        It is not a default to be guessed at: on pixel Push-T the measurement is PushT-2's
        9-float state and the task scores 2 of them, so an unmasked reward would penalise end
        velocity, block angle and pusher position, which the task does not score, and the model
        reward would differ from the true reward by construction. The masks live in
        `latentflow/utils/reward_mask.py`, each beside the line of the reward it mirrors.
        """
        if self.cfg.latent_reward:
            if mask is not None:
                raise ValueError(
                    "a reward mask cannot be applied under `latent_reward`. D-73's mask selects "
                    "slots of the MEASUREMENT that the task scores, and a latent coordinate is not "
                    "a measurement slot -- there is no correspondence to mask through. Masking the "
                    "latent would silently score a different quantity. Either keep the "
                    "measurement-space reward on a masked task, or give that task a goal encoder "
                    "and a mask defined in latent space, which does not exist.")
            err = z_T - self.reward_target(x_star)
            log_r = -(err ** 2).sum(dim=-1)
            if sigma_diag is not None:
                log_r = log_r - self.latent_variance_penalty(sigma_diag)
            return beta * log_r
        err = self.decode(z_T) - x_star
        if mask is not None:
            err = err * mask
        log_r = -(err ** 2).sum(dim=-1)
        if sigma_diag is not None:
            log_r = log_r - self.variance_penalty(sigma_diag)
        return beta * log_r

    def reward(self, z_T: torch.Tensor, x_star: torch.Tensor, beta: float = 1.0,
               variance_aware: bool = False, z0: torch.Tensor | None = None,
               plan: torch.Tensor | None = None,
               mask: torch.Tensor | None = None) -> torch.Tensor:
        """R~ in linear space. Prefer `log_reward`: this underflows for large measurement dims.

        `mask` is forwarded rather than dropped: the two must not be able to disagree about what
        the reward scores.
        """
        sigma = None
        if variance_aware:
            if z0 is None:
                raise ValueError("variance_aware reward needs z0 for Sigma_omega(X)")
            sigma = self.predicted_variance(z0, plan=plan, z_T=z_T)
        return torch.exp(self.log_reward(z_T, x_star, beta=beta, sigma_diag=sigma, mask=mask))

    # ----------------------------------------------------------------------------- loss terms
    def vc_loss(self, z: torch.Tensor) -> torch.Tensor:
        """VICReg variance + covariance penalty (Bardes et al. 2022) on the WHOLE latent."""
        z = z - z.mean(dim=0, keepdim=True)
        n, d = z.shape
        std = torch.sqrt(z.var(dim=0, unbiased=True) + 1e-4)
        var_term = F.relu(self.cfg.vc_std_target - std).mean()
        cov = (z.T @ z) / max(n - 1, 1)
        off_diag = cov - torch.diag_embed(torch.diagonal(cov))
        cov_term = (off_diag ** 2).sum() / d
        return var_term + cov_term

    def info_nce(self, z: torch.Tensor, actions: torch.Tensor,
                 negatives: torch.Tensor) -> torch.Tensor:
        """InfoNCE lower bound on I(z_tilde_int ; A | z), `def:info`.

        `actions`   : (B, n_agents) the true A ~ rho(.|z).
        `negatives` : (B, K-1, n_agents) drawn from rho(.|z), independently.

        Gradients reach the encoder **only through z_int**: the static block is detached before
        the predictor call, so d/d(z_s) of this term is exactly zero even though the predictor
        consumes the whole latent.
        """
        z_static, z_int = self.split(z)
        if self.cfg.partition:
            z_for_pred = torch.cat([z_static.detach(), z_int], dim=-1)
        else:
            z_for_pred = z            # no partition: the whole latent is the intervention block

        def perturbed_block(action: torch.Tensor, z_in: torch.Tensor) -> torch.Tensor:
            # `self.step`, not `self.predictor` directly: `z_tilde_int = Pi g(z, A)` names the same
            # `g` the rollout applies, so a residual or normalised step has to be the same step in
            # both places or the InfoNCE term would be measuring a map the planner never uses. At
            # the defaults this is bit-identical to the direct call it replaces, which
            # `tests/test_residual_predictor.py` asserts rather than assumes.
            nxt = self.step(z_in, action)
            block = nxt if not self.cfg.partition else nxt[..., self.cfg.dim_static :]
            return block + self.cfg.info_sigma * torch.randn_like(block)

        z_tilde = perturbed_block(actions, z_for_pred)          # (B, info_dim)
        z_cond = z.detach()                                     # conditioning, no gradient path

        k = negatives.shape[1] + 1
        candidates = torch.cat([actions.unsqueeze(1), negatives], dim=1)      # (B, K, n_agents)
        a_emb = self.action_embed(candidates)                                 # (B, K, A)
        scores = self.critic(torch.cat([
            z_tilde.unsqueeze(1).expand(-1, k, -1),
            a_emb,
            z_cond.unsqueeze(1).expand(-1, k, -1),
        ], dim=-1)).squeeze(-1)                                               # (B, K)

        # E[ log( e^{c(x,y_1)} / ((1/K) sum_k e^{c(x,y_k)}) ) ]  <=  I(X;Y), ceiling log K.
        return (scores[:, 0] - torch.logsumexp(scores, dim=1) + math.log(k)).mean()

    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """eq. (wmloss). `batch` holds o_0, plan, o_T, x_T and (for InfoNCE) rho samples.

        Keys: `o0` (B, obs...), `plan` (B, T, n_agents) long, `oT` (B, obs...), `xT` (B, x_dim),
        and optionally `rho_action` (B, n_agents) + `rho_negatives` (B, K-1, n_agents).
        """
        c = self.cfg
        z0 = self.encode(batch["o0"])
        if c.multistep_eta != 0.0:
            # One rollout, not two: the intermediates and the end point come from the same pass.
            # `rollout_states(...)[:, -1]` is bit-identical to `rollout(...)`, asserted in
            # `tests/test_multistep.py` rather than assumed.
            #
            # **What this does NOT buy, because the reason matters more than the saving** (VERIFY,
            # report 120): the usual justification -- that the term would otherwise score a
            # trajectory the end-point term did not take -- is true here only because `step` holds
            # no dropout and no noise and `encode(o0)` is bit-equal across calls, so two passes
            # cannot differ. **Nothing in the suite reds if that stops being true**: a second
            # rollout was tried as a sabotage and stayed green, correctly. So this is a saving and
            # a guard against a *future* stochastic step, not a property any test is holding
            # today, and it is written as a clause rather than left to read as one.
            rollout_states = self.rollout_states(z0, batch["plan"])
            z_T_hat = rollout_states[:, -1]
        else:
            rollout_states = None
            z_T_hat = self.rollout(z0, batch["plan"])
        y = self.target_encode(batch["oT"])                 # sg[f_target(o_T)]

        end_point = ((z_T_hat - y) ** 2).sum(dim=-1).mean()
        decoder = ((self.decode(y) - batch["xT"]) ** 2).sum(dim=-1).mean()
        # `vc_gamma == 0.0` is `tab:ablation`'s **no-VC arm**, and it has to mean the published
        # objective **with the term removed**. Guarded on `!= 0.0` like `decode_online_eta` below
        # and `info_lambda` at the bottom -- but for **one** of the two reasons stated there, not
        # both, which VERIFY established on this PR and which the comment must not blur:
        #
        #   * **It binds: cost and graph membership.** `0.0 * vc` still computes `vc_loss` and
        #     keeps it an ancestor of `total`, so the backward pass runs through the encoder to
        #     reach a term contributing nothing. `tests/test_vc_gamma_zero.py` measures this by
        #     asking autograd whether the term's leaf is used; it is the only property that
        #     separates the two forms.
        #   * **It does NOT bind: bit-identity.** For a finite `vc`, `0.0 * vc` is positive zero
        #     and `x + 0.0` is `x` to the bit -- measured, `torch.equal` holds with the guard
        #     reverted. Bit-identity fails only for a non-finite term, and `vc_loss` cannot return
        #     one from finite input (a square root of a variance plus 1e-4, a `relu` of a
        #     difference, a sum of squares over `d`); if `z0` is non-finite then `end_point` above
        #     is already NaN. That implication was raised and withdrawn twice -- see D-81 -- so no
        #     value-level test here can distinguish the two forms, and none claims to.
        #
        # **No committed number moves.** Checked by cross-tabulation, because the naive check says
        # otherwise: sixteen committed records carry `vc_gamma: 0.0` -- 7 pldm, 4 hwm, 3 latdiff,
        # 2 sigreg_wm -- and three method configs set it to zero on purpose. All five baselines
        # **override `loss` entirely**; nothing in `latentflow/baselines/` calls `super().loss()`,
        # so there the field is recorded from the shared `world_model:` block and never read. The
        # records that run *this* function are 39 at 0.1, 38 at 1.0 and 38 at 10.0 (the last all
        # `world_model` and `decoder_ceiling`) -- **none at 0.0**. What changes for the arm is that
        # its records carry no `vc` key, as they already carry no `info_nce` key at
        # `info_lambda = 0.0`; no consumer indexes it (`train.py` prints `total` and `end_point`).
        total = end_point + c.decoder_weight_eta * decoder
        logs = {"end_point": float(end_point.detach()), "decoder": float(decoder.detach())}

        if c.vc_gamma != 0.0:
            vc = self.vc_loss(z0)
            total = total + c.vc_gamma * vc
            logs["vc"] = float(vc.detach())

        if c.decode_online_eta != 0.0:
            # D-64. `self.encode`, NOT `self.target_encode`: the whole point is that this one is
            # differentiable, so the gradient reaches the online encoder and the representation is
            # asked to carry the measured quantity. `D` is SHARED with the term above -- no second
            # decoder, no new parameters -- so `val_decoder_r2` keeps measuring the same read-out
            # on the same target and the floor's numbers stay comparable with reports 032 and 035.
            #
            # Guarded by `!= 0.0` rather than always added. **The first of the two reasons this
            # comment used to give is withdrawn** (D-81, `PROTOCOL.md` item 19); it is kept in place
            # rather than deleted, because instruction 058, instruction 059, VERIFY reports 083-085
            # and D-81 all cite it and a silent deletion would leave those pointing at text that no
            # longer contains what they cite. Withdrawn wording:
            #
            #   > at eta = 0 the published objective must be bit-identical, and `0.0 * term` is not
            #   > bit-identical when the term is non-finite
            #
            # **It binds for none of the three optional terms.** Each is finite by construction -- a
            # squared error here, a `logsumexp` difference for `info_nce`, a `relu` plus a sum of
            # squares for `vc_loss` -- so `0.0 *` it is positive zero and `x + 0.0` is `x` to the
            # bit. Measured on all three by building the guarded total and the multiplied form and
            # comparing with `torch.equal`: equal in every case. So bit-identity holds at zero
            # **either way**, and cannot be a reason to prefer one form.
            #
            # **The reason that stands, and it does so for all three:** `0.0 * term` is not free --
            # it would still build the graph and backpropagate through the encoder for a term
            # contributing nothing. That is what the guard is for.
            decode_online = ((self.decode(self.encode(batch["oT"])) - batch["xT"]) ** 2
                             ).sum(dim=-1).mean()
            total = total + c.decode_online_eta * decode_online
            logs["decode_online"] = float(decode_online.detach())

        if c.decode_rollout_eta != 0.0:
            # D-71. `z_T_hat` is REUSED from the end-point term above rather than rolled out again:
            # one rollout, so the gradient from this term and from the end-point term reach the
            # encoder and the predictor through the same graph, which is what makes this train the
            # composition rather than a second copy of it. Decoding a re-rolled latent would be the
            # same number and a different gradient.
            #
            # Guarded on `!= 0.0` for the reason that stands for all four optional terms (D-81,
            # `PROTOCOL.md` item 19): at zero the multiplied form would still build the graph and
            # backpropagate for a term contributing nothing. Bit-identity at zero holds either way
            # and is **not** the reason -- this term is a squared error, hence finite by
            # construction, so `0.0 *` it is positive zero and `x + 0.0` is `x` to the bit.
            decode_rollout = ((self.decode(z_T_hat) - batch["xT"]) ** 2).sum(dim=-1).mean()
            total = total + c.decode_rollout_eta * decode_rollout
            logs["decode_rollout"] = float(decode_rollout.detach())

        if c.multistep_eta != 0.0:
            if "o_steps" not in batch:
                raise KeyError(
                    "multistep_eta != 0 needs `o_steps` in the batch -- the observations at "
                    "t = 1 .. T-1 -- and this batch has none. Both shipped corpora are "
                    "end-point-only by construction, so this term requires regenerated data; it "
                    "raises rather than falling back to the end-point term, because a run whose "
                    "config claims multi-step supervision and whose objective is the published "
                    "one is indistinguishable in `results/` from one that worked.")
            o_steps = batch["o_steps"]
            want = batch["plan"].shape[1] - 1
            if o_steps.shape[1] != want:
                raise ValueError(
                    f"`o_steps` holds {o_steps.shape[1]} step(s) and the plan has "
                    f"{batch['plan'].shape[1]}, so {want} are expected (t = 1 .. T-1; t = T is "
                    "`end_point`'s). A silent broadcast here would supervise the wrong steps.")
            n, steps = o_steps.shape[0], o_steps.shape[1]
            y_mid = self.target_encode(o_steps.reshape(n * steps, -1)).reshape(n, steps, -1)
            multistep = ((rollout_states[:, :-1] - y_mid) ** 2).sum(dim=-1).mean()
            total = total + c.multistep_eta * multistep
            logs["multistep"] = float(multistep.detach())

        if c.info_lambda != 0.0 and "rho_action" in batch:
            info = self.info_nce(z0, batch["rho_action"], batch["rho_negatives"])
            total = total - c.info_lambda * info
            logs["info_nce"] = float(info.detach())
            logs["info_ceiling"] = math.log(batch["rho_negatives"].shape[1] + 1)

        if self.variance_head is not None:
            # Gaussian NLL on the end-point residual, in latent space: Sigma_omega predicts
            # Cov[Y | X] with Y = f_target(o_T). The mean path is detached so the variance head
            # cannot move the predictor.
            sigma = self.predicted_variance(z0.detach(), z_T=z_T_hat.detach())
            resid_sq = (z_T_hat.detach() - y) ** 2
            nll = 0.5 * (torch.log(sigma) + resid_sq / sigma).sum(dim=-1).mean()
            total = total + nll
            logs["variance_nll"] = float(nll.detach())

        logs["total"] = float(total.detach())
        return total, logs


def build_world_model(cfg: dict) -> WorldModel:
    """From a loaded YAML config: reads the `world_model:` block."""
    return WorldModel(WorldModelConfig.from_dict(cfg.get("world_model", cfg)))
