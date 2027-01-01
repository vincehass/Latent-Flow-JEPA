"""Phase 1 of `alg:lf`: train the world model by eq. (wmloss) (item M1.5).

Verbatim (`alg:lf`): "Train f, g, D by minimising eq. (wmloss); update f_target by moving average;
fit the variance head."

`tab:hparams`, Optimiser row: "Adam, lr 3e-4 cosine to 0, batch 256, clip 1.0". The target
encoder's EMA rate is searched over {0.99, 0.996, 0.999} and lives in `WorldModelConfig`.

The validation number reported here is the **end-point loss on the validation split**, not the
full objective: the VICReg and InfoNCE terms are regularisers whose value on held-out data says
nothing about prediction quality, and `app:common` selects tuning configurations "on the
validation split" -- of the thing being predicted.

Two forms of it are reported, and the relative one is what tuning compares (D-18). The absolute
end-point loss ||g(f(o_0),a) - sg[f_target(o_T)]||^2 is measured in the latent space the same
objective is free to rescale: with eta > 0 the decoder term stretches the latent, so this number
can rise over training while prediction improves, and two tuning configurations with different
eta/gamma are not on one scale. The relative form divides by E||sg[f_target(o_T)]||^2, which is
scale-free and leaves the ordering within a configuration unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..data.grn import GRNEndPointDataset
from ..utils.checkpoint import (
    TrainingState,
    load_training_state,
    restore_rng,
    rng_snapshot,
    save_training_state,
)
from .world_model import WorldModel


@dataclass
class WMTrainConfig:
    """Defaults are `tab:hparams`'s Optimiser row."""

    steps: int = 20_000
    batch_size: int = 256
    lr: float = 3e-4
    grad_clip: float = 1.0
    cosine_to_zero: bool = True
    # Was 0, which is off, and was set in NO shipped config -- so `val_end_point` has never been
    # written by any run in this corpus and a training curve has never had a validation curve
    # beside it. A reader looking at a loss curve is looking for the gap between these two.
    eval_every: int = 500
    eval_batches: int = 20
    log_every: int = 0
    # How often to take the collapse diagnostics DURING training, in steps; 0 keeps the old
    # behaviour of taking them once at the end. Collapse over training is a CURVE -- a rank that
    # ends at 111 tells you nothing about whether it was ever higher -- and a record holding one
    # point cannot be back-filled afterwards, because the intermediate models are gone.
    health_every: int = 200

    @classmethod
    def from_dict(cls, cfg: dict) -> WMTrainConfig:
        train = cfg.get("train", {})
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in cfg.items() if k in known}
        for key, name in (("lr", "lr"), ("batch_size", "batch_size"), ("grad_clip", "grad_clip")):
            if key in train:
                kwargs[name] = train[key]
        if train.get("schedule", "cosine") not in ("cosine", "none"):
            raise ValueError("tab:hparams specifies a cosine schedule to 0")
        kwargs["cosine_to_zero"] = train.get("schedule", "cosine") == "cosine"
        if train.get("optimizer", "adam").lower() != "adam":
            raise ValueError("tab:hparams specifies Adam")
        return cls(**kwargs)


# The fraction of the target's second moment its variance has to reach before the relative metric
# is a ratio at all. Below this the target is constant to floating-point precision and the score is
# `inf`: see `end_point_metrics`.
DEGENERATE_VAR_FRACTION = 1e-9


@torch.no_grad()
def _measured(measurement: str | None) -> dict:
    """`{"measurement": ...}` when a task names which array `x_T` is, and `{}` when it does not.

    Pixel Push-T has two candidates -- the state and the image (ESC-017 item 1) -- and D-58 ruled
    the state, so the run path passes `"state"`. Forwarded only when it is not None so that a
    dataset whose `x_T` is unambiguous (GRN-500, Maze2D, Perturb-seq) is called with exactly the
    arguments it was called with before, and does not grow a keyword it has no use for. That is
    also why this is a dict rather than a default: `GRNEndPointDataset.iter_batches` would raise on
    an unexpected `measurement=None`, and silently accepting one is how the wrong array gets
    trained against.
    """
    return {} if measurement is None else {"measurement": str(measurement)}


def end_point_metrics(model: WorldModel, data: GRNEndPointDataset, batch_size: int = 256,
                      n_batches: int = 20, device=None, measurement: str | None = None) -> dict:
    """End-point loss on `data`, absolute and relative, over up to `n_batches` batches.

    `end_point` is the mean `||g(f(o_0), a) - sg[f_target(o_T)]||^2`. `end_point_relative`
    divides the summed error by the target's summed **variance** about its own mean,
    `sum ||y - ybar||^2`, which is the scale-free form tuning compares (D-18, as amended by
    ORCHESTRATOR instruction 018 section 4). Batches are taken unshuffled from the front, so the
    same `n_batches` always means the same examples.

    **It divides by the variance and not by the second moment `sum ||y||^2`, and the difference
    decided a selection.** Dividing by the second moment rewards a latent with a large constant
    offset: the offset inflates the denominator without making the prediction any better, so a
    configuration can win the sweep by pushing its target encoder away from the origin. That is
    what happened on Main-1's 20-configuration sweep -- configuration 3 had `E||y||^2` about
    86,485 against roughly 35 for the others, ranked 9th of 20 on absolute error and 2nd-worst on
    the decoder loss, and still won. Its selection was withdrawn (VERIFY report 033). Subtracting
    the mean makes the score invariant to a constant offset in the latent, so the denominator can
    only grow by the target actually varying, and a constant encoder scores 1 or worse instead of
    winning.

    `target_sq_norm` (the second moment) stays in the record, because it is what makes an offset
    visible after the fact; `target_var` is the denominator now used.
    """
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    sq_err, sq_target, seen = 0.0, 0.0, 0
    sum_y = None
    for i, batch in enumerate(data.iter_batches(batch_size, shuffle=False, drop_last=False,
                                                **_measured(measurement))):
        if i >= n_batches:
            break
        b = batch.to(device)
        z_hat = model.rollout(model.encode(b.o0), b.plan)
        y = model.prediction_target(b.oT)
        # **Accumulated in float64, deliberately.** The variance is taken as
        # sum||y - ybar||^2 = sum||y||^2 - n*||ybar||^2, one pass, and that identity is the
        # textbook unstable one: when the latent sits far from the origin the two terms nearly
        # cancel. A collapsed configuration is exactly that case -- Main-1's config 3 had
        # E||y||^2 near 86,485 against a variance that may be a thousandth -- so in float32 the
        # cancellation would eat every significant digit of the denominator the selection divides
        # by. Measured: with a constant offset of 50 on a latent of variance 0.12, float32
        # accumulation moved the variance by 1.2 %, which is a selection metric that moves when
        # nothing about the model does.
        # On CPU, because MPS has no float64 at all and this is the one place that needs it. The
        # copy is (batch x d) per batch, so it costs nothing next to the rollout that produced it.
        yd = y.detach().cpu().double()
        sq_err += float(((z_hat.detach().cpu().double() - yd) ** 2).sum(dim=-1).sum())
        sq_target += float((yd ** 2).sum(dim=-1).sum())
        batch_sum = yd.sum(dim=0)
        sum_y = batch_sum if sum_y is None else sum_y + batch_sum
        seen += b.o0.shape[0]
    model.train(was_training)
    if seen == 0:
        # Never return 0.0 here. D-18 selects a tuning configuration on
        # `val_end_point_relative`, and a zero would read as a perfect fit, so an empty
        # evaluation set has to stop the run rather than win the search.
        raise ValueError("end_point_metrics saw no examples: the dataset passed to it is empty")
    mean_y = sum_y / seen
    # Clamped at 0: the identity above is exact in real arithmetic but can go slightly negative in
    # floating point when the target is almost constant, which is the collapsed case.
    var_target = max(sq_target - seen * float((mean_y ** 2).sum()), 0.0)

    # A target with no variance is **infinitely** bad, not zero. If `f_target` maps everything to
    # one point there is nothing to predict, and a model that predicts that point has error 0 over
    # variance 0. Dividing by a small floor would hand that configuration a score of 0.0 -- the best
    # in the sweep -- which is the withdrawn selection in a worse form: not merely rewarded for an
    # offset but rewarded for collapsing completely. So a degenerate denominator returns `inf`, and
    # `select_best` already ranks a non-finite score last. Judged relative to the second moment,
    # because "constant" is scale-free: a target of 1e-8 +- 1e-20 is as constant as one of 30 +- 0.
    degenerate = var_target <= DEGENERATE_VAR_FRACTION * max(sq_target, 1e-30)
    return {"end_point": sq_err / seen,
            "end_point_relative": math.inf if degenerate else sq_err / var_target,
            "target_sq_norm": sq_target / seen,
            "target_var": var_target / seen,
            "target_mean_sq_norm": float((mean_y ** 2).sum()),
            "target_var_fraction": var_target / max(sq_target, 1e-30),
            "n": seen}


@torch.no_grad()
def latent_health(model: WorldModel, data: GRNEndPointDataset, batch_size: int = 256,
                  n_batches: int = 20, device=None, measurement: str | None = None) -> dict:
    """The collapse diagnostics the validity floor is applied to (instruction 018 section 4, item 2).

    A small `val_end_point_relative` is also what a **collapsed** encoder scores: if `f_target`
    maps every observation to nearly the same point, the prediction is easy and carries no
    information about which plan was taken. The relative metric alone cannot tell that apart from a
    good fit, so three quantities are recorded next to it and a configuration has to clear a floor
    on two of them before it is eligible to be selected at all:

    * `effective_rank` -- the M1.4 metric, `exp` of the entropy of the normalised singular values
      of the rolled-out `z_T`. It is `d` when the batch spreads over every dimension and 1 when it
      is rank one.
    * `decoder_r2` -- the linear decoder's R-squared in **gene space**, against the variance of
      `x_T` about its own mean. A latent can have full effective rank and still decode to nothing;
      this is the check that the code is a readable summary of the measurement and not just a
      well-spread one. Measured on `D sg[f_target(o_T)]`, **the quantity the decoder is trained
      on** (`world_model.loss`: `eta * E||D sg[f_target(o_T)] - x_T||^2`), so that it scores the
      decoder's own job and nothing else.
    * `decoder_r2_rollout` -- the same read-out applied to the **rolled-out** `z_T`, which is what
      the planner's reward actually reads (`R_hat = exp(-||D z_hat_T - x*||^2)`). The two come
      apart and the difference is diagnostic: the trained one near 1 with the rollout one near 0
      means the decoder is fine and the predictor cannot reach the right latent, while both near 0
      means the code itself is unreadable. The floor is applied to the trained one, because a
      configuration should not be ruled ineligible for a failure that belongs to the predictor --
      that is what `val_end_point_relative` already ranks on.
    * `source_effective_rank` -- the same metric on `f(o_0)`, the **online** encoder's output that
      the rollout is started from. This is the one that makes the attribution clean, and it was
      missing. `effective_rank` and `target_effective_rank` differ in two respects at once -- with
      and without the rollout, *and* online encoder versus EMA target -- so a gap between them
      cannot by itself be charged to the predictor. `source_effective_rank` and `effective_rank`
      differ in exactly one respect, the rollout, through one encoder and one batch, so the drop
      between them is the predictor's and nothing else's. Added after reading the 49
      `method=world_model` records as a set: the rollout's rank is below the target's in **47 of
      49**, median ratio 0.486, and the same decoder scores a median 0.1807 on a real embedding
      against 0.0118 on the predicted latent. The instrumentation already named that pattern as
      "the decoder is fine and the predictor cannot reach the right latent"; what no column could
      settle was how much of the drop is the rollout, which is what ESC-016 now turns on.
    * `per_dim_std` -- the per-dimension standard deviation of `z_T`, summarised as min, median and
      max. Not part of the floor, but it is what shows *how* a collapse happened: a few live
      dimensions and the rest flat.

    The effective rank is measured on the rolled-out `z_T` -- the quantity the planner ranks --
    with the target encoder's reported beside it, so that a collapse can be attributed to the
    encoder or to the rollout.
    """
    import numpy as np

    from ..eval.metrics import centered_singular_spectrum, effective_rank, latent_geometry

    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    zs, targets, x_hats, x_target_hats, xs = [], [], [], [], []
    sources: list = []
    for i, batch in enumerate(data.iter_batches(batch_size, shuffle=False, drop_last=False,
                                                **_measured(measurement))):
        if i >= n_batches:
            break
        b = batch.to(device)
        # `z0` is kept rather than inlined into `rollout`: `source_effective_rank` has to be the
        # rank of the SAME tensor the rollout consumed, on the same batch, or the comparison the
        # metric exists for is between two different populations.
        z0 = model.encode(b.o0)
        z_hat = model.rollout(z0, b.plan)
        sources.append(z0.detach().cpu().numpy())
        zs.append(z_hat.detach().cpu().numpy())
        targets.append(model.prediction_target(b.oT).detach().cpu().numpy())
        x_hats.append(model.decode(z_hat).detach().cpu().numpy())
        # `D sg[f_target(o_T)]`: the decoder term's own argument, so `decoder_r2` scores the
        # decoder rather than the predictor that feeds it.
        x_target_hats.append(model.decode(model.prediction_target(b.oT)).detach().cpu().numpy())
        xs.append(b.xT.detach().cpu().numpy())
    model.train(was_training)
    if not zs:
        raise ValueError("latent_health saw no examples: the dataset passed to it is empty")

    z = np.concatenate(zs, axis=0)
    z0_all = np.concatenate(sources, axis=0)
    y = np.concatenate(targets, axis=0)
    x_hat = np.concatenate(x_hats, axis=0)
    x_target_hat = np.concatenate(x_target_hats, axis=0)
    x = np.concatenate(xs, axis=0)

    # R^2 against the variance of x about its own mean, so a decoder that predicts the mean
    # measurement scores 0 and one that predicts nothing scores negative.
    ss_tot = float(((x - x.mean(axis=0, keepdims=True)) ** 2).sum())

    def r2_of(pred):
        if ss_tot <= 0:
            return float("-inf")
        return 1.0 - float(((x - pred) ** 2).sum()) / ss_tot

    std = z.std(axis=0)
    return {"effective_rank": effective_rank(z),
            # The whole shape behind the rank cell, not just its summary. 128 floats and one SVD on
            # a batch already built -- and the only quantity here that can tell "variation in three
            # directions" apart from "variation spread evenly", which read alike once exponentiated.
            "centered_singular_spectrum": centered_singular_spectrum(z),
            # SADL's shared-component diagnostics, on all three latents this function already
            # materialises (2026-12-30). The prefixes mirror the rank names below: no prefix is
            # the rollout, `source_` is `f(o_0)`, `target_` is `sg[f_target(o_T)]`. They are
            # DIAGNOSTIC and no floor reads them -- `LATENT_FLOOR_KEYS` is unchanged, and
            # `tests/test_latent_geometry.py` asserts that beside them, for the same reason
            # `source_effective_rank` carried that assertion.
            **latent_geometry(z),
            **latent_geometry(z0_all, "source_"),
            **latent_geometry(y, "target_"),
            "target_effective_rank": effective_rank(y),
            "source_effective_rank": effective_rank(z0_all),
            "decoder_r2": r2_of(x_target_hat),
            "decoder_r2_rollout": r2_of(x_hat),
            "latent_dim": int(z.shape[1]),
            "per_dim_std_min": float(std.min()),
            "per_dim_std_median": float(np.median(std)),
            "per_dim_std_max": float(std.max()),
            "per_dim_std": [float(v) for v in std],
            "n": int(z.shape[0])}


def end_point_loss(model: WorldModel, data: GRNEndPointDataset, batch_size: int = 256,
                   n_batches: int = 20, device=None, measurement: str | None = None) -> float:
    """The absolute end-point loss alone; see `end_point_metrics` for the relative form."""
    return end_point_metrics(model, data, batch_size, n_batches, device,
                             measurement=measurement)["end_point"]


def train_world_model(model: WorldModel, train_data: GRNEndPointDataset,
                      cfg: WMTrainConfig | None = None,
                      val_data: GRNEndPointDataset | None = None,
                      device=None, generator: torch.Generator | None = None,
                      checkpoint_dir=None, checkpoint_every: int = 0,
                      checkpoint_spec: dict | None = None, stop=None,
                      measurement: str | None = None) -> dict:
    """Train in place and return the history plus the final validation end-point loss.

    One optimiser step per batch; the EMA target encoder is updated after each step, which is
    what makes `sg[f_target(o_T)]` a slowly moving target rather than the online encoder.

    **Resumable** when `checkpoint_dir` is given (instruction 016 §3, ESC-011): state is written
    every `checkpoint_every` steps and whenever `stop` becomes true, and a run started in a
    directory that already holds a checkpoint continues from it. The batch sequence survives the
    boundary -- the epoch's permutation and the position in it are part of the state -- so a run
    split over a chain of short jobs trains on exactly the batches an uninterrupted run would, in
    the same order. `out["stopped_at_step"]` is set when training returned early for the signal
    rather than because it finished; the caller's next job picks it up.
    """
    cfg = cfg or WMTrainConfig()
    device = device or next(model.parameters()).device
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=0.0)
             if cfg.cosine_to_zero else None)
    n_actions = max(model.cfg.action_sizes)
    # A full batch is dropped only when there is more than one of them: on a dataset smaller
    # than `batch_size` (a smoke run) dropping the remainder would leave the epoch empty and
    # the step counter would never advance.
    drop_last = len(train_data) >= 2 * cfg.batch_size
    history, step = [], 0
    resume_order, resume_at = None, 0
    spec = dict(checkpoint_spec or {}, steps=int(cfg.steps), phase="world_model")
    saved = (load_training_state(checkpoint_dir, spec) if checkpoint_dir else None)
    if saved is not None:
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        if sched is not None and saved.get("scheduler") is not None:
            sched.load_state_dict(saved["scheduler"])
        restore_rng(saved, generator)
        step, history = int(saved["step"]), list(saved["history"])
        resume_order, resume_at = saved.get("epoch_order"), int(saved.get("batch_in_epoch", 0))
        print(f"[wm] resumed from step {step}/{cfg.steps} "
              f"(batch {resume_at} of its epoch)", flush=True)

    def _save(order, batch_in_epoch) -> None:
        save_training_state(checkpoint_dir, TrainingState(
            step=step, model=model.state_dict(), optimizer=opt.state_dict(),
            scheduler=None if sched is None else sched.state_dict(),
            epoch_order=order, batch_in_epoch=batch_in_epoch, history=history, spec=spec,
            **rng_snapshot(generator)))

    # Recovered from the history on a resume rather than reset to zero, and derived rather than
    # added to the checkpoint schema: a restarted run that began its epoch count again would put
    # two different epoch 0s in one curve, which is worse than no epoch axis at all.
    epoch_index = int(history[-1].get("epoch", 0)) + 1 if history else 0

    while step < cfg.steps:
        n_batches = 0
        # One permutation per epoch, drawn HERE rather than inside `iter_batches`, so it can be
        # checkpointed. The draw is the same one from the same generator, so an uninterrupted run
        # is bit-for-bit what it was before this was added.
        if resume_order is not None:
            order, batch_in_epoch = resume_order, resume_at
            resume_order = None
        else:
            order = torch.randperm(len(train_data), generator=generator)
            batch_in_epoch = 0
        for batch in train_data.iter_batches(cfg.batch_size, drop_last=drop_last,
                                             order=order, start_at=batch_in_epoch,
                                             **_measured(measurement)):
            n_batches += 1
            if step >= cfg.steps:
                break
            if stop is not None and bool(stop):
                _save(order, batch_in_epoch)
                out = {"history": history, "steps": step, "stopped_at_step": step}
                print(f"[wm] stopping at step {step}/{cfg.steps} on "
                      f"{getattr(stop, 'reason', 'request')}; state saved", flush=True)
                return out
            b = batch.to(device)
            payload = b.as_dict()
            if model.cfg.info_lambda != 0.0:
                # THIS BATCH's rows, not `arange(batch_size)`. `rho_samples` returns the positive
                # action for the rows it is given, and `info_nce` applies that action to this
                # batch's `z0`. Handed the first rows of the dataset instead, the positive came
                # from a fixed slice -- the same <=256 actions at every step of every run -- while
                # the negatives were uniform over the whole table, so a critic could separate them
                # by WHICH action it was with no use of z_tilde at all. See report 037.
                # A dataset that does not set `rows` is a FATAL error, not an arange fallback:
                # the fallback is exactly the bug above, and it fails silently. Report 045.
                if batch.rows is None:
                    raise ValueError(
                        f"{type(train_data).__name__}.batch() does not set EndPointBatch.rows, "
                        "and info_lambda != 0 needs this batch's own rows for rho_samples. "
                        "Set rows=torch.as_tensor(idx, dtype=torch.long) in that dataset's "
                        "batch(); do not fall back to arange, which silently pairs InfoNCE "
                        "against the first rows of the dataset (see report 037)."
                    )
                idx = batch.rows
                rho = train_data.rho_samples(idx, n_actions, model.cfg.info_k,
                                             generator=generator)
                payload.update({k: v.to(device) for k, v in rho.items()})
            loss, logs = model.loss(payload)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            logs["step"] = step
            # The epoch axis, which the loop already tracks and never wrote down. A reader asking
            # for "loss against epochs" cannot derive it from the step alone without knowing the
            # batch count, which is not in the record either.
            logs["epoch"] = epoch_index
            logs["lr"] = float(opt.param_groups[0]["lr"])   # the lr this step actually used
            logs["grad_norm"] = float(grad_norm)
            opt.step()
            if sched is not None:
                sched.step()
            model.ema_update()
            if val_data is not None and cfg.eval_every and step % cfg.eval_every == 0:
                val = end_point_metrics(model, val_data, cfg.batch_size, cfg.eval_batches,
                                        device, measurement=measurement)
                logs["val_end_point"] = val["end_point"]
                logs["val_end_point_relative"] = val["end_point_relative"]
            if (val_data is not None and cfg.health_every
                    and step % cfg.health_every == 0):
                # Prefixed `h_` and kept on the SAME log entry as the losses, so a curve of rank
                # against a curve of loss needs no join on step. Centred rank travels with the
                # uncentered one wherever either appears (F-29): uncentered reads about 126 of 128
                # on pure noise, so alone it is not a collapse measurement.
                h = latent_health(model, val_data, cfg.batch_size, cfg.eval_batches, device,
                                  measurement=measurement)
                for key in ("effective_rank", "centered_effective_rank", "target_effective_rank",
                            "source_effective_rank", "decoder_r2", "decoder_r2_rollout",
                            "per_dim_std_min", "per_dim_std_median", "per_dim_std_max",
                            "mean_cosine"):
                    if key in h:
                        logs[f"h_{key}"] = float(h[key])
            history.append(logs)
            if cfg.log_every and step % cfg.log_every == 0:
                print(f"step {step:6d} total {logs['total']:.5f} "
                      f"end_point {logs['end_point']:.5f}", flush=True)
            step += 1
            batch_in_epoch += 1
            if checkpoint_dir and checkpoint_every and step % checkpoint_every == 0:
                _save(order, batch_in_epoch)
        epoch_index += 1
        if n_batches == 0:
            raise ValueError(f"no batches: {len(train_data)} examples, "
                             f"batch_size {cfg.batch_size}")
    out = {"history": history, "steps": step}
    if checkpoint_dir:
        # KEPT, not cleared (instruction 016 s7, after VERIFY report 031 note 2). Clearing it here
        # was correct only while the world-model cache was on: the cache is where the finished
        # model lived, so the next link loaded it from there. With `--no-wm-cache` the handover had
        # nowhere to land -- link N finished phase 1, cleared the state, and link N+1 found neither
        # a checkpoint nor a cache entry and started phase 1 again from step 0, as VERIFY saw. On a
        # GPU that is over an hour, so no link's time limit could hold it and the chain would run
        # to the deadline writing nothing.
        #
        # The final state is saved instead, and `scripts/run.py` clears it once the run's RECORD is
        # written -- after the episodes, which is the first moment the work cannot be lost. A link
        # that reloads it finds `step == cfg.steps`, so the `while` loop above does not execute and
        # phase 1 is not re-entered: the model, the optimiser and every RNG stream come back as
        # they were when training ended, which is what makes the phase 2 that follows identical.
        #
        # `order=None` and `batch_in_epoch=0`: an epoch position means nothing to a finished
        # training, and nothing will read them, because no batch will be drawn.
        _save(None, 0)
    if val_data is not None:
        val = end_point_metrics(model, val_data, cfg.batch_size, cfg.eval_batches, device,
                                measurement=measurement)
        out["val_end_point"] = val["end_point"]
        out["val_end_point_relative"] = val["end_point_relative"]
        out["val_target_sq_norm"] = val["target_sq_norm"]
        # The denominator the selection metric actually uses (instruction 018 section 4). Carried
        # beside the second moment so that the two can be compared in a record: a configuration
        # whose `target_sq_norm` dwarfs its `target_var` is one that moved its latent away from the
        # origin rather than making it informative.
        out["val_target_var"] = val["target_var"]
    return out


def subsample_history(history: list[dict], every: int = 100) -> list[dict]:
    """The training curve, thinned to something a record can carry.

    `wm_history_tail` holds the LAST FIVE steps and is left exactly as it is, because two readers
    depend on it: `scripts/i107_rank_fidelity.py:259`, and F-17's rule that the executed budget is
    read from the last entry rather than from `config.train.steps`, which disagrees with what ran in
    109 of 209 records. This is a second field beside it, never a replacement.

    Three things are always kept whatever `every` is, and each for its own reason:

    * **the first entry**, because a curve missing its start cannot show a collapse that happened
      immediately, which is the collapse we have;
    * **the last entry**, so this field alone still answers what budget ran;
    * **every entry carrying a health column**, so the rank and decoder curves are never thinned
      below the rate they were measured at -- taking a diagnostic every 1,000 steps and then
      dropping four of every five of them would leave a curve whose gaps look like the measurement
      and are the sampler.
    """
    if not history:
        return []
    if every <= 0:
        raise ValueError(f"every must be positive, got {every!r}: a zero or negative stride would "
                         "silently return an empty curve, which reads exactly like a run that "
                         "logged nothing")
    keep, last = [], len(history) - 1
    for i, entry in enumerate(history):
        if (i == 0 or i == last or i % every == 0
                or any(k.startswith("h_") for k in entry)):
            keep.append(entry)
    return keep
