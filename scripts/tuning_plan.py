#!/usr/bin/env python
"""Print a method's tuning configurations, or just how many it has. No side effects.

    python scripts/tuning_plan.py --task grn500 --method lf_gfn            # the list
    python scripts/tuning_plan.py --task grn500 --method lf_gfn --count    # just the number

`slurm/submit.sh tune` calls `--count` to size the array, because the array range must match the
method's configuration count: `app:common` asks for 20, and a method whose grid holds fewer points
has fewer (`latentflow/utils/tuning.py`). A hard-coded `--array=0-19` would have launched 16 jobs
for LF-CEM that exit on an out-of-range index, and the 4 real ones would look like a complete
sweep.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from latentflow.utils.config import load_config
from latentflow.utils.seed import tuning_seed
from latentflow.utils.tuning import grid_size, sample_configs, sampler_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--count", action="store_true", help="print only the number of configurations")
    ap.add_argument("--json", action="store_true", help="print the configurations as JSON")
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
                      ROOT / f"configs/methods/{args.method}.yaml")
    space = cfg.get("search_space", {}) or {}
    n = int(cfg["protocol"]["tuning_configs"])
    configs = sample_configs(space, n, sampler_seed(args.method, args.task))

    if args.count:
        print(len(configs))
        return
    if args.json:
        print(json.dumps({"method": args.method, "task": args.task,
                          "sampler_seed": sampler_seed(args.method, args.task),
                          "grid_size": grid_size(space), "requested": n,
                          "configs": configs}, indent=2))
        return
    print(f"{args.method} on {args.task}: {len(configs)} configuration(s) "
          f"from a grid of {grid_size(space)} ({n} requested), "
          f"sampler seed {sampler_seed(args.method, args.task)}")
    for j, c in enumerate(configs):
        print(f"  [{j:2d}] seed {tuning_seed(j)}  " + "  ".join(f"{k}={v}" for k, v in c.items()))


if __name__ == "__main__":
    main()
