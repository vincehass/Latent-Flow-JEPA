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
    eval_every: int = 0
    eval_batches: int = 20
    log_every: int = 0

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


@torch.no_grad()
def end_point_metrics(model: WorldModel, data: GRNEndPointDataset, batch_size: int = 256,
                      n_batches: int = 20, device=None) -> dict:
    """End-point loss on `data`, absolute and relative, over up to `n_batches` batches.

    `end_point` is the mean `||g(f(o_0), a) - sg[f_target(o_T)]||^2`; `end_point_relative`
    divides it by the mean `||sg[f_target(o_T)]||^2` on the same examples, which is the
    scale-free form tuning compares (D-18). Batches are taken unshuffled from the front, so
    the same `n_batches` always means the same examples.
    """
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    sq_err, sq_target, seen = 0.0, 0.0, 0
    for i, batch in enumerate(data.iter_batches(batch_size, shuffle=False, drop_last=False)):
        if i >= n_batches:
            break
        b = batch.to(device)
        z_hat = model.rollout(model.encode(b.o0), b.plan)
        y = model.prediction_target(b.oT)
        sq_err += float(((z_hat - y) ** 2).sum(dim=-1).sum())
        sq_target += float((y ** 2).sum(dim=-1).sum())
        seen += b.o0.shape[0]
    model.train(was_training)
    if seen == 0:
        # Never return 0.0 here. D-18 selects a tuning configuration on
        # `val_end_point_relative`, and a zero would read as a perfect fit, so an empty
        # evaluation set has to stop the run rather than win the search.
        raise ValueError("end_point_metrics saw no examples: the dataset passed to it is empty")
    return {"end_point": sq_err / seen, "end_point_relative": sq_err / max(sq_target, 1e-12),
            "target_sq_norm": sq_target / seen, "n": seen}


def end_point_loss(model: WorldModel, data: GRNEndPointDataset, batch_size: int = 256,
                   n_batches: int = 20, device=None) -> float:
    """The absolute end-point loss alone; see `end_point_metrics` for the relative form."""
    return end_point_metrics(model, data, batch_size, n_batches, device)["end_point"]


def train_world_model(model: WorldModel, train_data: GRNEndPointDataset,
                      cfg: WMTrainConfig | None = None,
                      val_data: GRNEndPointDataset | None = None,
                      device=None, generator: torch.Generator | None = None,
                      checkpoint_dir=None, checkpoint_every: int = 0,
                      checkpoint_spec: dict | None = None, stop=None) -> dict:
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
                                             order=order, start_at=batch_in_epoch):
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
                idx = torch.arange(b.o0.shape[0])            # rho samples for this batch
                rho = train_data.rho_samples(idx, n_actions, model.cfg.info_k,
                                             generator=generator)
                payload.update({k: v.to(device) for k, v in rho.items()})
            loss, logs = model.loss(payload)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            logs["step"] = step
            logs["lr"] = float(opt.param_groups[0]["lr"])   # the lr this step actually used
            logs["grad_norm"] = float(grad_norm)
            opt.step()
            if sched is not None:
                sched.step()
            model.ema_update()
            if val_data is not None and cfg.eval_every and step % cfg.eval_every == 0:
                val = end_point_metrics(model, val_data, cfg.batch_size, cfg.eval_batches,
                                        device)
                logs["val_end_point"] = val["end_point"]
                logs["val_end_point_relative"] = val["end_point_relative"]
            history.append(logs)
            if cfg.log_every and step % cfg.log_every == 0:
                print(f"step {step:6d} total {logs['total']:.5f} "
                      f"end_point {logs['end_point']:.5f}", flush=True)
            step += 1
            batch_in_epoch += 1
            if checkpoint_dir and checkpoint_every and step % checkpoint_every == 0:
                _save(order, batch_in_epoch)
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
        val = end_point_metrics(model, val_data, cfg.batch_size, cfg.eval_batches, device)
        out["val_end_point"] = val["end_point"]
        out["val_end_point_relative"] = val["end_point_relative"]
        out["val_target_sq_norm"] = val["target_sq_norm"]
    return out
