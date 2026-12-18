#!/usr/bin/env python
"""D-66 (instruction 027 §2): the exact best linear read-out of a trained code.

`scripts/pca_ceiling.py` ceilings a **rank-k** read-out of `x_T`, and instruction 027 §1 is clear
that none of these codes is rank-k for any k below 128 — `effective_rank` is the exponential of the
entropy of the normalised singular values, not algebraic rank. So the PCA rows bound `x_T`'s own
spectrum and not any particular run. **This bounds the run.**

`latent_health` computes `decoder_r2` as `r2_of(model.decode(model.prediction_target(o_T)))`: the
learned decoder `D` applied to the stored target embedding `y`. `D` is `nn.Linear(d, x_dim,
bias=False)`, fitted by SGD jointly with four other loss terms. **The closed-form least-squares
solution of that same problem is its upper bound by construction**, because

    r2_of(pred) = 1 - ||x - pred||^2 / SS_tot

holds `SS_tot` fixed, so maximising `decoder_r2` over linear maps *is* minimising `||x - y W||^2`
over `W`, which `lstsq` solves exactly. **No intercept is fitted**, because `D` has none: a ceiling
fitted with a bias would not be a ceiling for `D`. (This is the asymmetry instruction 027 §2 asks to
be recorded against the PCA proxy, which does get the mean for free and is therefore generous.)

This separates a third explanation of ESC-016 that neither earlier measurement can:

- **exact ≈ the run's own figure** → `D` is already at its optimum and **the code is the limit**.
  What remains are the terms that shape the code — `vc_gamma`, the EMA, the partition — and
  instruction 026 §2 makes those Vincent's choice.
- **exact well above it** → the code carries the structure and **the joint objective fails to
  extract it**. A different fix from D-64 — about how `D` is fitted rather than what the code holds
  — and ORCHESTRATOR's, since D-18's read-out is not a pre-registered training procedure.
- **exact below it** → impossible, since the closed form is the optimum of the very quantity the run
  reports. Reported as a bug in the measurement, not as a finding.

It is a **re-score, not a retrain**: one forward pass of a cached checkpoint over the validation
split. Instruction 027 §2 forbids retraining for it, so a missing checkpoint is reported and skipped.

Comparability is the point (instruction 022 §5), so the rows, the split and the R² definition are
taken the same way `scripts/pca_ceiling.py` takes them — `eval_index` from
`scripts/supervised_reference.py`, where `tests/test_supervised_reference.py` proves it is the rows
`latent_health` scores.

    python scripts/decoder_ceiling.py --data-root "$SCRATCH_DIR/data/grn500" \
        --record results/_smoke/esc016_decode_online/decode_online_eta1.0/GRN-500/world_model/seed_119.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latentflow.data.grn import load_grn_dataset
from latentflow.models.world_model import WorldModel
from latentflow.utils.results import save_result
from latentflow.utils.tuning import DECODER_R2_FLOOR
from latentflow.utils.wm_cache import CACHE_VERSION
from scripts.run import build_world_model
from scripts.supervised_reference import eval_index

EXPERIMENT = "esc016_decoder_ceiling"
TASK_LABEL = "GRN-500"
METHOD = "decoder_ceiling"


def exact_linear_r2(y: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray]:
    """The best `R^2 = 1 - ||x - yW||^2 / SS_tot` any no-bias linear `W` achieves, and that `W`.

    `SS_tot` centres `x` by its own per-gene mean, matching `latent_health`'s `r2_of`, so a read-out
    that predicts the mean scores 0. `W` is fitted WITHOUT an intercept, matching `D`.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    ss_tot = float(((x - x.mean(axis=0, keepdims=True)) ** 2).sum())
    if ss_tot <= 0:
        return float("nan"), np.zeros((y.shape[1], x.shape[1]))
    w, *_ = np.linalg.lstsq(y, x, rcond=None)
    return 1.0 - float(((x - y @ w) ** 2).sum()) / ss_tot, w


def model_from_record(record: dict) -> WorldModel:
    """Rebuild the architecture the record describes so the checkpoint's keys line up exactly.

    Via `scripts/run.py`'s own `build_world_model` rather than by reading the record's
    `world_model` block into `WorldModelConfig` directly: that block is partial (it holds a nested
    `predictor` sub-block and omits every key left at its default), so reconstructing it by hand
    would quietly build a *different* architecture whenever `world_model_kwargs` changed. Reusing
    the builder means the model re-scored here is the model the run trained, by construction, and
    `load_state_dict(strict=True)` below is what proves it.
    """
    cfg = record["config"]
    task = cfg["task"]
    return build_world_model(cfg, int(task["n_genes"]), int(task["horizon"]),
                             method=record["method"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--record", required=True,
                    help="the run record whose code is ceilinged; supplies the cache key and the "
                         "world_model block to rebuild")
    ap.add_argument("--wm-cache", default=None,
                    help="default: the record's own extra.world_model_cache.root, expanded")
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--results-root", default="results/_smoke")
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    record = json.loads(Path(args.record).read_text())
    wmc = record["extra"].get("world_model_cache") or {}
    key = wmc.get("key")
    if not key:
        print(f"[ceiling] {args.record} carries no world_model_cache key: nothing to re-score.")
        return 2
    root = args.wm_cache or os.path.expandvars(wmc.get("root", ""))
    ckpt = Path(root) / "lf" / key[:2] / f"{key}.pt"
    if not ckpt.is_file():
        print(f"[ceiling] no checkpoint at {ckpt}. Instruction 027 §2 makes this a re-score and "
              f"not a retrain, so this is skipped rather than retrained.")
        return 3

    graph_seed = int(record["config"].get("tune", {}).get("data_seed", record["seed"]))
    # VERIFY report 051: this call had no `split_file`, while the runs it ceilings are loaded with
    # the record's own `task.split_file`. `gen_grn_data.py` writes `is_train` off the RAW plan index
    # while `grn.py` recomputes it by admissible POSITION when a split file is passed, so the two
    # calls do not return the same 5,000 rows -- at the recorded admissible fraction ~3,750 of the
    # "validation" rows the ceiling scored are rows the run TRAINED on. The record is the authority
    # on which split applied, so the split comes off the record rather than off a flag: a ceiling
    # must be measured on the rows its run held out, or it is not a ceiling for that run.
    task = record["config"].get("task", {}) or {}
    split_file = ROOT / task["split_file"] if task.get("split_file") else None
    load_kw = ({"split_file": split_file,
                "n_train": int(task.get("n_train_plans", 0)),
                "n_val": int(task.get("n_val_plans", args.n_val))}
               if split_file is not None else {})
    val = load_grn_dataset(args.data_root, graph_seed, "validation",
                           max_examples=None if split_file is not None else args.n_val,
                           **load_kw)
    idx = eval_index(len(val))
    batch = val.batch(idx)
    x = batch.xT.detach().cpu().numpy()
    o = batch.oT.detach().cpu().numpy()
    assert np.array_equal(x, o), "on GRN-500 x_T must be o_T; the loader has changed"

    model = model_from_record(record)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    if int(blob.get("version", -1)) != CACHE_VERSION:
        print(f"[ceiling] {ckpt} was written by cache version {blob.get('version')}, not "
              f"{CACHE_VERSION}. Nothing in that cache is a result; stopping.")
        return 4
    # strict=True: a key mismatch means the architecture was rebuilt wrongly, which would silently
    # re-score a different model. That is a reason to stop, not to carry on with partial weights.
    model.load_state_dict(blob["state_dict"], strict=True)
    model.eval()

    with torch.no_grad():
        y = model.prediction_target(batch.oT).detach().cpu().numpy()
        x_learned = model.decode(model.prediction_target(batch.oT)).detach().cpu().numpy()

    ss_tot = float(((x - x.mean(axis=0, keepdims=True)) ** 2).sum())
    r2_recomputed = 1.0 - float(((x - x_learned) ** 2).sum()) / ss_tot
    r2_exact, _ = exact_linear_r2(y, x)
    r2_recorded = float(record["metrics"]["val_decoder_r2"])

    wall = time.time() - t0
    print(f"[ceiling] {x.shape[0]} validation rows x {x.shape[1]} genes, code width {y.shape[1]}, "
          f"graph seed {graph_seed}, eta={record['config']['world_model'].get('decode_online_eta')}")
    print(f"[ceiling] recorded   D  R2 = {r2_recorded:.6f}  (the run's own val_decoder_r2)")
    print(f"[ceiling] recomputed D  R2 = {r2_recomputed:.6f}  (same weights, re-scored here)")
    print(f"[ceiling] exact     W*  R2 = {r2_exact:.6f}  (closed-form optimum for THIS code)")
    print(f"[ceiling] read-out headroom = {r2_exact - r2_recomputed:+.6f}")
    print(f"[ceiling] floor {DECODER_R2_FLOOR}: the exact ceiling "
          f"{'CLEARS' if r2_exact >= DECODER_R2_FLOOR else 'is below'} it")
    if r2_exact + 1e-9 < r2_recomputed:
        print("[ceiling] IMPOSSIBLE: the closed form is below the fitted decoder on the quantity it "
              "optimises. Report as a measurement bug (instruction 027 §2), not as a finding.")
    print(f"[ceiling] {wall:.1f} s")

    metrics = {"decoder_r2_exact": r2_exact,
               "decoder_r2_recomputed": r2_recomputed,
               "decoder_r2_recorded": r2_recorded,
               "read_out_headroom": r2_exact - r2_recomputed,
               "recompute_drift": r2_recomputed - r2_recorded,
               "n_rows": int(x.shape[0]), "n_genes": int(x.shape[1]),
               "code_width": int(y.shape[1]), "graph_seed": graph_seed}
    if args.no_write:
        return 0
    written = save_result(Path(args.results_root), args.experiment, TASK_LABEL, METHOD,
                          int(record["seed"]), metrics, record["config"],
                          device="cpu", wall_time_s=wall,
                          extra={"source_record": str(args.record), "wm_cache_key": key,
                                 "fitted_on": "the rows it scores, without an intercept, as D has "
                                              "no bias",
                                 # VERIFY 051: the record says which split was applied, and says it
                                 # by the sha of the file, so a reader can tell these rows from the
                                 # run's. "" exactly when no split was applied.
                                 "split_file": str(task.get("split_file") or ""),
                                 "provenance": val.provenance})
    print(json.dumps({"result": str(written)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
