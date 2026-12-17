#!/usr/bin/env python
"""Main-5's Perturb-seq prediction split (instruction 020 item 9, M4.2).

    python scripts/run_perturbseq_prediction.py --method lf --seed 0

`app:extra`, Main-5: *"prediction split with LF world model, LF without partition, GEARS and a
perturbation-mean baseline"*; metrics *"MAE, DE-gene F1, PDS per stratum"*.

**One record is one (method, seed) and holds all five splits.** The appendix fixes both "10 seeds
(0--9) per (method, task, setting)" and "5 random splits", and the two are orthogonal: a seed fixes
network initialisation and data shuffling, a split fixes which doubles are held out. So the
per-stratum value in the record is the mean over the five splits, and the IQM and the stratified
bootstrap run over the ten seeds exactly as `PROTOCOL.md` §5 requires. There is no second
aggregation layer and `latentflow/stats/aggregate.py` is used unchanged.

**What a method is.** A callable from a held-out condition to one predicted pseudobulk profile.
`latentflow/eval/perturbseq.py` scores all of them with identical code on identical populations and
never tells a method which stratum it is in.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from latentflow.data.perturbseq import (
    LATENT_DIM,
    build_split_datasets,
    encode_condition,
    load_perturbseq,
)
from latentflow.envs.perturbseq import (
    N_PREDICTION_SPLITS,
    perturbation_mean_baseline,
    prediction_splits,
)
from latentflow.eval.perturbseq import evaluate_split, prediction_metrics
from latentflow.models.train import WMTrainConfig, train_world_model
from latentflow.models.world_model import WorldModel, WorldModelConfig
from latentflow.utils.results import save_result
from latentflow.utils.seed import derive_seed, seed_everything

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("lf", "lf_no_partition", "gears", "mean")
TASK_LABEL = "Perturb-seq"
SMOKE = {"steps": 200, "splits": 1, "control_cells": 256}
# How many control cells a prediction is averaged over. The whole control population by default:
# the prediction is a population mean and subsampling it would add a choice nobody made.
ALL_CONTROLS = -1


def device_for(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mean_predictor(data, split):
    """Main-5's "perturbation-mean baseline": the mean over TRAINING conditions' pseudobulk.

    One profile for every question, which is exactly the thing PDS is in the table to catch. It is
    the best a method that has learned nothing about *which* perturbation it was asked about can do,
    so it is the floor every other row is read against.
    """
    profile = perturbation_mean_baseline(data, split.train_conditions)
    return lambda _condition: profile


def lf_predictor(data, split, cfg: dict, *, partition: bool, seed: int, steps: int,
                 device, control_cells: int, generator):
    """Train the world model on this split's pairs, then decode the plan from the controls.

    The prediction for a condition is `mean over control cells of D(rollout(encode(o_0), plan))` --
    a population mean, which is what MAE and PDS are measured on and what D-38 option (a) expands
    back into a population for DE-gene F1.
    """
    train_ds, val_ds, pairs = build_split_datasets(
        data, split.train_conditions, seed=derive_seed(seed, "perturbseq-pairs"))
    wm_cfg = WorldModelConfig(
        obs_dim=data.n_genes, dim_static=LATENT_DIM, dim_int=LATENT_DIM,
        action_sizes=train_ds.action_sizes, horizon=train_ds.horizon,
        partition=bool(partition),
        **{k: v for k, v in (cfg.get("world_model") or {}).items()
           if k in {"decoder_weight_eta", "vc_gamma", "info_lambda", "info_sigma", "info_k",
                    "ema", "action_embed_dim", "variance_head"}})
    model = WorldModel(wm_cfg)
    train_cfg = WMTrainConfig.from_dict(cfg)
    train_cfg.steps = int(steps)
    history = train_world_model(model, train_ds, train_cfg, val_data=val_ds, device=device,
                               generator=generator)
    model.eval()

    controls = data.expression[data.control_mask()]
    if control_cells != ALL_CONTROLS:
        controls = controls[: int(control_cells)]
    obs = torch.as_tensor(np.ascontiguousarray(controls), dtype=torch.float32)
    gene_index = {g: j for j, g in enumerate(data.perturbed_genes)}

    @torch.no_grad()
    def predict(condition) -> np.ndarray:
        plan = torch.as_tensor(encode_condition(tuple(sorted(condition)), gene_index),
                               dtype=torch.long)[None, :, None]
        total, n = None, 0
        for start in range(0, len(obs), 1024):
            chunk = obs[start:start + 1024].to(device)
            z0 = model.encode(chunk)
            zT = model.rollout(z0, plan.expand(len(chunk), -1, -1).to(device))
            xT = model.decode(zT).double().sum(dim=0).cpu().numpy()
            total = xT if total is None else total + xT
            n += len(chunk)
        return total / float(n)

    info = {"n_train_pairs": len(train_ds), "n_val_pairs": len(val_ds), "n_pairs": len(pairs),
            "n_control_cells": len(obs), "wm_steps": int(train_cfg.steps),
            "val_end_point_relative": history.get("val_end_point_relative")}
    return predict, info


def gears_predictor(*_a, **_k):
    """GEARS is pre-registered for Main-5 and is **not dropped** -- it is not yet runnable here.

    `gears.PertData.__init__` downloads `gene2go_all.pkl` from Harvard Dataverse unconditionally,
    and `docs/DATA.md` records that file as *not downloaded* with its licence **"to confirm before
    use"**. Fetching it is an outward-facing action against an unconfirmed licence, so BUILD does
    not do it unilaterally. Unlike GRN-500 (D-34) the gene symbols are real and GO-annotated, so
    once the licence is confirmed the only work left is building `PertData` from the processed
    matrix.
    """
    raise SystemExit(
        "GEARS is not wired for Main-5 yet: it needs gene2go_all.pkl, which docs/DATA.md lists as "
        "not downloaded with its licence 'to confirm before use'. BUILD does not download it "
        "unilaterally. Run the other three methods; GEARS' column stays \\TBD until the licence is "
        "confirmed. This is a recorded gap, not a dropped baseline (app:extra, Main-5).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--splits", type=int, default=N_PREDICTION_SPLITS)
    ap.add_argument("--experiment", default="main5_prediction")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--data", default=None, help="the processed Norman 2019 matrix")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--control-cells", type=int, default=ALL_CONTROLS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("overrides", nargs="*", default=[])
    args = ap.parse_args()

    from latentflow.utils.config import load_config
    cfg = load_config(ROOT / "configs/base.yaml", overrides=args.overrides)
    seed_everything(args.seed)
    device = device_for(args.device)
    n_splits = SMOKE["splits"] if args.smoke else int(args.splits)
    steps = args.steps or (SMOKE["steps"] if args.smoke else int(cfg["train"].get("steps", 20000)))
    control_cells = (SMOKE["control_cells"] if args.smoke and args.control_cells == ALL_CONTROLS
                     else args.control_cells)

    t0 = time.time()
    data = load_perturbseq(args.data)
    print(f"[main5] {data.n_cells} cells x {data.n_genes} genes, "
          f"{len(data.conditions())} conditions, {len(data.perturbed_genes)} perturbed genes "
          f"({time.time() - t0:.1f}s)", flush=True)
    splits = prediction_splits(data)[:n_splits]

    results, per_split_info = [], []
    for split in splits:
        s0 = time.time()
        if args.method == "mean":
            predict, info = mean_predictor(data, split), {}
        elif args.method == "gears":
            predict, info = gears_predictor(), {}
        else:
            gen = torch.Generator().manual_seed(derive_seed(args.seed, "data", split.index))
            predict, info = lf_predictor(
                data, split, cfg, partition=(args.method == "lf"), seed=args.seed + split.index,
                steps=steps, device=device, control_cells=control_cells, generator=gen)
        r = evaluate_split(data, split, predict)
        results.append(r)
        info["wall_time_s"] = time.time() - s0
        per_split_info.append(info)
        live = {k: v["n"] for k, v in r["strata"].items() if v["n"]}
        print(f"[main5] split {split.index}: {live} in {info['wall_time_s']:.1f}s", flush=True)

    metrics = prediction_metrics(results)
    path = save_result(
        args.results_root, args.experiment, TASK_LABEL, args.method, args.seed,
        metrics=metrics,
        config={"task": "perturbseq", "method": args.method, "n_splits": n_splits,
                "wm_steps": int(steps), "control_cells": int(control_cells),
                "latent_dim": LATENT_DIM, "smoke": bool(args.smoke),
                "data_provenance": data.provenance, "base": cfg},
        device=str(device), wall_time_s=time.time() - t0,
        extra={"splits": results, "per_split": per_split_info})
    print(f"[main5] wrote {path}")
    for k in sorted(metrics):
        print(f"    {k} = {metrics[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
