#!/usr/bin/env python
"""Single entry point for one (experiment, task, method, seed) run.

    python scripts/run.py --experiment main1 --task grn500 --method lf_gfn --seed 0 [key=value ...]

Writes results/<experiment>/<task>/<method>/seed_<seed>.json via save_result.
BUILD: wire training/evaluation in item M1.5 (pilot). Keep this interface; the Slurm templates call it.
"""
import argparse
import time
from pathlib import Path

from latentflow.utils.config import load_config
from latentflow.utils.device import describe_device, get_device
from latentflow.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--extra-config", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true", help="resolve config and exit")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    files = [ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
             ROOT / f"configs/methods/{args.method}.yaml", *args.extra_config]
    cfg = load_config(*files, overrides=[*args.overrides, f"seed={args.seed}"])
    device = get_device(None if cfg.get("device") == "auto" else cfg.get("device"))
    seed_everything(args.seed)
    print(f"[run] {args.experiment}/{args.task}/{args.method} seed={args.seed} device={describe_device(device)}")
    if args.dry_run:
        return
    t0 = time.time()
    raise NotImplementedError("BUILD item M1.5: train + evaluate, then save_result(..., wall_time_s=time.time()-t0)")


if __name__ == "__main__":
    main()
