"""Score a trained arm on the Norman inverse task: instruction 113's missing piece.

PR 151 gave the construction, the controls and the pass rule, and they are policy-agnostic by
design -- but nothing turned a TRAINED MODEL into the `(n_episodes, n_candidates)` score matrix
`score_ranking` consumes, so the pass rule governed an arm that could not be run.

**No model code is written here, and that is the point.** `lf_predictor` in
`scripts/run_perturbseq_prediction.py` already returns `predict(condition) -> profile`, one
predicted pseudobulk per condition. The inverse task needs a profile for each candidate and then
`distances` into the matrix -- exactly the shape the ADDITIVE baseline already uses
(`run_norman_inverse_controls.py` line 87 is `distances(split.target, additive_profiles(...))`).
Reusing the forward path means the arm's model cannot drift from the forward arm's.

**What an arm may train on is `arm_training_view`, not the library half.** The library half of an
episode is in `split.library` because the ORACLE is the ceiling by definition and may look up the
answer; an arm trained on those cells reaches the ceiling by memorising it, and the leak makes the
arm look good rather than broken. The view withholds both halves of every episode.

**The policy is judged on the MEASURED outcome of the plan it picked**, never on the outcome its own
model predicted -- `score_ranking`'s `achieved_against` is that, and it is passed the measured
distance matrix.

    python scripts/run_norman_inverse_arm.py --method lf --seed 0 --held-out-fraction 0.7
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))          # the convention check_graph_identity.py uses

from latentflow.envs.perturbseq import load_norman2019                       # noqa: E402
from latentflow.eval.norman_inverse import (                                 # noqa: E402
    arm_training_view,
    bootstrap_ci,
    build_split,
    distances,
    score_ranking,
)
from latentflow.utils.results import save_result                             # noqa: E402
from latentflow.utils.seed import derive_seed                                # noqa: E402


class _ForwardSplitShim:
    """`lf_predictor` reads exactly one attribute off a split. Nothing else is needed.

    Passing the arm view's own conditions makes the training set "everything the arm may see",
    which is what the view already encodes -- the shim adds no policy of its own.
    """

    def __init__(self, conditions) -> None:
        self.train_conditions = list(conditions)
        self.index = 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="lf", choices=("lf", "lf_no_partition"))
    ap.add_argument("--data", default="data/processed/norman2019.npz")
    ap.add_argument("--config", default="configs/methods/lf_shoot.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--held-out-fraction", type=float, default=0.7,
                    help="0.7 is PerturBench's combo split and instruction 113's PRIMARY reading: "
                         "all singles and 30%% of the duals trainable, the rest the episodes. At "
                         "1.0 every dual is an episode, so an arm may train on singles alone, "
                         "which is not the protocol the literature reports.")
    ap.add_argument("--wm-steps", type=int, default=None,
                    help="override the config's training budget. A SMOKE value makes the row a "
                         "smoke row: the record says so and the results root must too.")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--experiment", default="i113_norman_inverse_arm")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    t0 = time.time()
    from run_perturbseq_prediction import ALL_CONTROLS, device_for, lf_predictor

    data = load_norman2019(ROOT / args.data if not Path(args.data).is_absolute() else args.data)
    split = build_split(data, seed=args.seed, held_out_fraction=args.held_out_fraction)
    view = arm_training_view(data, split)
    plans = list(split.conditions)

    print(f"[inverse-arm] {len(split.episodes)} episodes, {len(plans)} candidates, "
          f"{data.n_genes} genes; the arm may see {view.n_cells} of {data.n_cells} cells "
          f"({data.n_cells - view.n_cells} withheld as episodes)", flush=True)

    cfg = yaml.safe_load((ROOT / args.config).read_text()) or {}
    steps = int(args.wm_steps if args.wm_steps is not None
                else (cfg.get("train") or {}).get("steps", 20000))
    device = device_for(args.device)
    generator = torch.Generator().manual_seed(derive_seed(args.seed, "norman-inverse-arm"))

    predict, info = lf_predictor(view, _ForwardSplitShim(view.conditions()), cfg,
                                 partition=(args.method == "lf"), seed=args.seed, steps=steps,
                                 device=device, control_cells=ALL_CONTROLS, generator=generator)

    t_score = time.time()
    profiles = np.stack([predict(c) for c in plans])
    scores = distances(split.target, profiles)

    # The MEASURED outcome matrix: what each episode's target would actually have been had each
    # candidate been run. The arm is judged on this, never on its own prediction of it.
    measured = distances(split.target, split.library)
    s = score_ranking(scores, split, plans, achieved_against=measured)

    metrics = {"n_episodes": len(split.episodes), "n_candidates": len(plans),
               "held_out_fraction": float(args.held_out_fraction),
               "n_cells_visible_to_arm": int(view.n_cells),
               "n_cells_withheld": int(data.n_cells - view.n_cells),
               "score_seconds": float(time.time() - t_score)}
    for key in ("top1", "top5", "normalised_rank", "achieved_distance"):
        if key in s:
            v = np.asarray(s[key], dtype=np.float64)
            lo, hi = bootstrap_ci(v, seed=derive_seed(args.seed, "norman-inverse-ci", key))
            metrics[f"{key}_mean"] = float(np.nanmean(v))
            metrics[f"{key}_ci_lo"], metrics[f"{key}_ci_hi"] = float(lo), float(hi)

    record = save_result(args.results_root, args.experiment, "Perturb-seq-inverse", args.method,
                         args.seed,
                         metrics,
                         {"task": "norman-inverse", "method": args.method, "seed": int(args.seed),
                          "held_out_fraction": float(args.held_out_fraction),
                          "wm_steps_configured": steps, "config": args.config},
                         device=str(device), wall_time_s=float(time.time() - t0),
                         extra={"predictor": info,
                               "arm_view": dict(view.provenance.get("norman_inverse_arm_view", {}))})
    print(json.dumps({k: metrics[k] for k in sorted(metrics)}, indent=2))
    print(f"record: {record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
