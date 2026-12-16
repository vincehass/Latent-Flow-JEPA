#!/usr/bin/env python
"""D-57 (ORCHESTRATOR instruction 022 §1, as sharpened by §5): the achievable gene-space ceiling.

Report 035 measured the world model's trained read-out at full budget: **R² 0.2800** against the
0.5 floor. ESC-016's two remaining options both presume the *model* is the limiting factor, and
nobody had measured whether the end point is predictable at all on this data. This script measures
it, three ways, so that §1's pre-committed rule chooses on a number rather than on elimination:

1. **MLP reference** -- a plain MLP from (`x_0`, plan) to `x_T` in gene space: no latent
   bottleneck, no VC term, no target encoder, no planning. Also fitted **plan-only**, since
   ESC-010 says `x_T` largely forgets the start state: if plan-only matches the full one, that is
   worth knowing for the paper whichever branch of §1 applies.
2. **Ridge reference** beside it -- the comparison that isolates the read-out, because the read-out
   under test is linear by construction (`D z_T`). MLP clears 0.5 while ridge sits near 0.28 means
   the linear read-out is the limit; both near 0.28 means no read-out change helps.

Part 3 of D-57 -- the task's own simulator noise floor -- needs Fir and is `scripts/noise_floor.py`.

**Comparability is the whole point**, so every number here is on the same validation split, in gene
space, over the same rows, under the floor's own R² definition: against the variance of `x_T` about
its own mean, summed over all entries. `gene_space_r2` is that definition and
`tests/test_supervised_reference.py` proves it equals `latent_health`'s `decoder_r2` by feeding the
same predictions through `latent_health` itself. A number computed any other way is not comparable
to the 0.2800 and does not count (§5).

This is a measurement, not a method change: it trains no world model, writes under `results/_smoke/`
where it can never be aggregated, and enters no table.

For GRN-500 `x_T` **is** `o_T` and `x_0` **is** `o_0` -- "the observation *is* the expression
profile" (`latentflow/data/grn.py`) -- so §1's "(x_0, plan)" and §5's "(o_0, plan)" name the same
inputs on this task, and this script uses `o_0`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.data import load_grn_dataset
from latentflow.models.train import WMTrainConfig
from latentflow.utils.results import anonymise_path, save_result
from latentflow.utils.seed import derive_seed
from latentflow.utils.tuning import DECODER_R2_FLOOR

# `latent_health`'s own evaluation window, so the rows are the same rows.
EVAL_BATCH_SIZE = 256
EVAL_N_BATCHES = 20

METHODS = ("mlp", "mlp_plan_only", "ridge", "ridge_plan_only")
EXPERIMENT = "esc016_reference"
TASK_LABEL = "GRN-500"
RIDGE_LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10_000.0)


# ----------------------------------------------------------------- the floor's own R²
def gene_space_r2(pred: np.ndarray, x: np.ndarray) -> float:
    """R² in gene space against the variance of `x` about its own mean.

    Verbatim the definition `latent_health` applies the decoder floor to
    (`latentflow/models/train.py`): one global sum of squares, the mean taken per gene, so a
    predictor of the mean measurement scores 0 and one that predicts nothing scores negative.
    `tests/test_supervised_reference.py` proves the two agree.
    """
    pred = np.asarray(pred, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if pred.shape != x.shape:
        raise ValueError(f"pred {pred.shape} and x {x.shape} must have the same shape")
    ss_tot = float(((x - x.mean(axis=0, keepdims=True)) ** 2).sum())
    if ss_tot <= 0:
        return float("-inf")
    return 1.0 - float(((x - pred) ** 2).sum()) / ss_tot


def eval_index(n: int, batch_size: int = EVAL_BATCH_SIZE,
               n_batches: int = EVAL_N_BATCHES) -> torch.Tensor:
    """The rows `latent_health` scores: `iter_batches(shuffle=False, drop_last=False)`, truncated.

    Spelled out rather than inferred, and `test_eval_index_is_the_rows_latent_health_scores`
    asserts it against what `iter_batches` actually yields.
    """
    order = torch.arange(n)
    chunks = [order[s:s + batch_size] for s in range(0, n, batch_size)][:n_batches]
    if not chunks:
        raise ValueError("an empty dataset has no evaluation rows")
    return torch.cat(chunks)


# ----------------------------------------------------------------- features
def plan_one_hot(plans: torch.Tensor, n_actions: int) -> torch.Tensor:
    """`(n, T, n_agents)` action indices -> `(n, T * n_agents * n_actions)` one-hot.

    One block per step, so the ordering of a plan is representable -- a multi-hot over the plan's
    genes would throw it away, and the simulator is not order-free.
    """
    if plans.ndim != 3:
        raise ValueError(f"plans must be (n, T, n_agents), got {tuple(plans.shape)}")
    if int(plans.max()) >= n_actions or int(plans.min()) < 0:
        raise ValueError(f"plan entries must lie in [0, {n_actions}), got "
                         f"[{int(plans.min())}, {int(plans.max())}]")
    oh = torch.zeros((plans.shape[0], plans.shape[1], plans.shape[2], n_actions),
                     dtype=torch.float32)
    oh.scatter_(3, plans.unsqueeze(-1), 1.0)
    return oh.reshape(plans.shape[0], -1)


def features(o0: torch.Tensor, plans: torch.Tensor, n_actions: int,
             use_x0: bool = True) -> torch.Tensor:
    """The design matrix: the plan's one-hot, with `x_0` in front of it unless `use_x0` is off."""
    oh = plan_one_hot(plans, n_actions)
    return torch.cat([o0.float(), oh], dim=1) if use_x0 else oh


def standardiser(x: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard deviation of the **training** features; a flat column is left alone.

    Standardising the inputs is a fitting detail, not a method change, and it can only help the
    reference -- which is the right direction for a measurement whose job is to be an upper bound.
    """
    mean = x.mean(dim=0)
    std = x.std(dim=0)
    std = torch.where(std < eps, torch.ones_like(std), std)
    return mean, std


# ----------------------------------------------------------------- ridge
def fit_ridge(x: torch.Tensor, y: torch.Tensor, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ridge with an unpenalised intercept, in float64."""
    if lam < 0:
        raise ValueError(f"the ridge penalty must be non-negative, got {lam}")
    x = x.double()
    y = y.double()
    xm, ym = x.mean(dim=0, keepdim=True), y.mean(dim=0, keepdim=True)
    xc, yc = x - xm, y - ym
    gram = xc.T @ xc
    gram.diagonal().add_(lam)
    w = torch.linalg.solve(gram, xc.T @ yc)
    return w, (ym - xm @ w).squeeze(0)


def predict_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    return (x.double() @ w + b).numpy()


def select_lambda(x: torch.Tensor, y: torch.Tensor, lambdas=RIDGE_LAMBDAS,
                  holdout_fraction: float = 0.1, seed: int = 0) -> tuple[float, list[dict]]:
    """Pick the penalty on a slice of **training** data, never on the validation split.

    Selecting it on the validation split would tune the reference on the very number it reports,
    which would make the ceiling flattering rather than honest.
    """
    n = x.shape[0]
    n_hold = max(1, round(n * holdout_fraction))
    if n_hold >= n:
        raise ValueError(f"{n} training rows cannot spare a {holdout_fraction} holdout")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    hold, keep = perm[:n_hold], perm[n_hold:]
    trace = []
    for lam in lambdas:
        w, b = fit_ridge(x[keep], y[keep], lam)
        trace.append({"lambda": float(lam),
                      "holdout_r2": gene_space_r2(predict_linear(x[hold], w, b),
                                                  y[hold].double().numpy())})
    best = max(trace, key=lambda r: r["holdout_r2"])
    return float(best["lambda"]), trace


# ----------------------------------------------------------------- MLP
def build_mlp(d_in: int, d_out: int, width: int, depth: int = 2) -> nn.Sequential:
    """`depth` hidden layers of `width`, GELU between -- a plain net, no bottleneck anywhere."""
    if depth < 1:
        raise ValueError(f"the reference needs at least one hidden layer, got depth {depth}")
    if width < d_out:
        raise ValueError(
            f"a hidden width of {width} below the {d_out}-dimensional output is a bottleneck, "
            "which is the one thing this reference is meant not to have")
    layers: list[nn.Module] = []
    sizes = [d_in] + [width] * depth
    for a, b in pairwise(sizes):
        layers += [nn.Linear(a, b), nn.GELU()]
    layers.append(nn.Linear(sizes[-1], d_out))
    return nn.Sequential(*layers)


def train_mlp(model: nn.Module, x: torch.Tensor, y: torch.Tensor, x_val: torch.Tensor,
              y_val: np.ndarray, cfg: WMTrainConfig, device, seed: int = 0,
              eval_every: int = 1000, log=print) -> dict:
    """The same budget and optimiser settings a full-budget world model gets.

    Steps, batch size, learning rate, gradient clipping and the cosine-to-zero schedule all come
    from `WMTrainConfig`, so "the same budget as a full-budget world model" is that object rather
    than a number retyped here.
    """
    gen = torch.Generator().manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=0.0)
             if cfg.cosine_to_zero else None)
    x_val_d = x_val.to(device)
    trace, best = [], {"step": -1, "val_r2": float("-inf")}
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        idx = torch.randint(0, x.shape[0], (cfg.batch_size,), generator=gen)
        pred = model(x[idx].to(device))
        loss = ((pred - y[idx].to(device)) ** 2).sum(dim=1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if sched is not None:
            sched.step()
        if step % eval_every == 0 or step == cfg.steps:
            r2 = gene_space_r2(_predict(model, x_val_d), y_val)
            trace.append({"step": step, "train_loss": float(loss.item()), "val_r2": r2})
            if r2 > best["val_r2"]:
                best = {"step": step, "val_r2": r2}
            log(f"    step {step}/{cfg.steps}  loss {loss.item():.4f}  val R2 {r2:.4f}")
    final = gene_space_r2(_predict(model, x_val_d), y_val)
    return {"val_r2": final, "best_val_r2": best["val_r2"], "best_step": best["step"],
            "trace": trace, "train_seconds": time.time() - t0,
            "n_params": sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def _predict(model: nn.Module, x: torch.Tensor, chunk: int = 1024) -> np.ndarray:
    model.eval()
    out = [model(x[i:i + chunk]).float().cpu().numpy() for i in range(0, x.shape[0], chunk)]
    model.train()
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------- the run
def run_reference(method: str, train_data, val_data, *, steps: int, width: int, depth: int,
                  device, seed: int, log=print) -> dict:
    """One reference, start to finish, returning the metrics its record carries."""
    if method not in METHODS:
        raise ValueError(f"{method!r} is not one of {METHODS}")
    use_x0 = not method.endswith("plan_only")
    n_actions = train_data.n_genes + 1          # one knockout per gene, plus the no-op
    rows = eval_index(len(val_data))
    x_tr = features(train_data.o0, train_data.plans, n_actions, use_x0)
    y_tr = train_data.oT.float()
    x_va = features(val_data.o0[rows], val_data.plans[rows], n_actions, use_x0)
    y_va = val_data.oT[rows].double().numpy()
    mean, std = standardiser(x_tr)
    x_tr, x_va = (x_tr - mean) / std, (x_va - mean) / std
    log(f"  {method}: {x_tr.shape[0]}x{x_tr.shape[1]} train, {x_va.shape[0]} val rows, "
        f"{y_tr.shape[1]} genes")

    out = {"n_train_examples": int(x_tr.shape[0]), "n_val_examples": int(x_va.shape[0]),
           "n_features": int(x_tr.shape[1]), "uses_x0": use_x0}
    if method.startswith("ridge"):
        t0 = time.time()
        lam, trace = select_lambda(x_tr, y_tr, seed=derive_seed(seed, "ridge-holdout"))
        w, b = fit_ridge(x_tr, y_tr, lam)
        out |= {"val_gene_space_r2": gene_space_r2(predict_linear(x_va, w, b), y_va),
                "train_gene_space_r2": gene_space_r2(predict_linear(x_tr, w, b),
                                                     y_tr.double().numpy()),
                "ridge_lambda": lam, "fit_seconds": time.time() - t0,
                "n_params": int(w.numel() + b.numel())}
        out["lambda_trace"] = trace
    else:
        torch.manual_seed(derive_seed(seed, "mlp-init"))
        model = build_mlp(x_tr.shape[1], y_tr.shape[1], width, depth)
        cfg = WMTrainConfig.from_dict({"steps": steps})
        fit = train_mlp(model, x_tr, y_tr, x_va, y_va, cfg, device,
                        seed=derive_seed(seed, "mlp-data"), log=log)
        out |= {"val_gene_space_r2": fit["val_r2"],
                "val_gene_space_r2_best": fit["best_val_r2"], "best_step": fit["best_step"],
                "train_gene_space_r2": gene_space_r2(
                    _predict(model, x_tr[:x_va.shape[0]].to(device)),
                    y_tr[:x_va.shape[0]].double().numpy()),
                "steps": cfg.steps, "width": width, "depth": depth,
                "n_params": fit["n_params"], "fit_seconds": fit["train_seconds"]}
        out["trace"] = fit["trace"]
    out["decoder_r2_floor"] = DECODER_R2_FLOOR
    return out


def compare_number(path: str | None) -> dict:
    """The world model's own trained read-out R², read from its record -- never retyped.

    The path goes through `anonymise_path` before it is stored. Every record in this repository is
    committed and this one is given a path on a shared cluster: on LUMI that is
    `/scratch/project_<id>/<user>/...`, which carries both the allocation and the login. The first
    run of this script wrote exactly that into four records and the pre-push secret scan caught it
    (report 041). `save_result` anonymises the paths it knows about; this one arrives from the
    command line, so it is anonymised here.
    """
    if not path:
        return {}
    rec = json.loads(Path(path).read_text())
    return {"world_model_val_decoder_r2": rec["metrics"]["val_decoder_r2"],
            "world_model_val_decoder_r2_rollout": rec["metrics"].get("val_decoder_r2_rollout"),
            "world_model_record": anonymise_path(path), "world_model_seed": rec.get("seed")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--data-seed", type=int, default=100,
                   help="the ONE tuning graph every configuration was tuned on (D-37); 100")
    p.add_argument("--split-file", default="data/splits/grn500_compositional.npz")
    p.add_argument("--n-train", type=int, default=30_000)
    p.add_argument("--n-val", type=int, default=5_000)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--steps", type=int, default=WMTrainConfig().steps)
    p.add_argument("--width", type=int, default=2048)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--results-root", default="results/_smoke")
    p.add_argument("--compare-record", default=None,
                   help="a world-model record whose val_decoder_r2 is printed beside the "
                        "references, read from the file rather than retyped")
    a = p.parse_args(argv)

    device = torch.device(a.device) if a.device else torch.device(
        "cuda" if torch.cuda.is_available() else
        ("mps" if torch.backends.mps.is_available() else "cpu"))
    split_file = (ROOT / a.split_file) if a.split_file else None
    kw = ({"split_file": split_file, "n_train": a.n_train, "n_val": a.n_val}
          if split_file is not None else {})
    train_data = load_grn_dataset(a.data_root, a.data_seed, "train",
                                  max_examples=None if split_file else a.n_train, **kw)
    val_data = load_grn_dataset(a.data_root, a.data_seed, "validation",
                                max_examples=None if split_file else a.n_val, **kw)
    print(f"[reference] {len(train_data)} train / {len(val_data)} validation plans, "
          f"{train_data.n_genes} genes, horizon {train_data.horizon}, device {device}")
    comparison = compare_number(a.compare_record)
    if comparison:
        print(f"[reference] the world model's trained read-out: "
              f"R² {comparison['world_model_val_decoder_r2']:.4f}, rollout "
              f"{comparison['world_model_val_decoder_r2_rollout']:.4f} "
              f"({comparison['world_model_record']})")

    summary = {}
    for method in a.methods:
        t0 = time.time()
        metrics = run_reference(method, train_data, val_data, steps=a.steps, width=a.width,
                                depth=a.depth, device=device, seed=a.seed)
        summary[method] = metrics["val_gene_space_r2"]
        save_result(a.results_root, EXPERIMENT, TASK_LABEL, method, a.seed,
                    metrics={k: v for k, v in metrics.items()
                             if k not in ("trace", "lambda_trace")},
                    config={"data_seed": a.data_seed, "split_file": str(a.split_file),
                            "n_train": a.n_train, "n_val": a.n_val, "width": a.width,
                            "depth": a.depth, "steps": a.steps, "seed": a.seed},
                    device=str(device), wall_time_s=time.time() - t0,
                    extra={"trace": metrics.get("trace"),
                           "lambda_trace": metrics.get("lambda_trace"),
                           "comparison": comparison,
                           "d57": "ORCHESTRATOR instruction 022 §1 and §5, parts 1 and 2"})
        print(f"[reference] {method}: val gene-space R² {metrics['val_gene_space_r2']:.4f}")

    print(f"\n[reference] floor {DECODER_R2_FLOOR}", end="")
    if comparison:
        print(f", world model {comparison['world_model_val_decoder_r2']:.4f}", end="")
    print()
    for method, r2 in summary.items():
        print(f"[reference]   {method:16s} {r2:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
