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
    ap.add_argument("--world-model-sha", action="store_true",
                    help="print the commit recorded in the --phase1-only sweep's selected.json "
                         "for this task, or nothing if there is no such file. `slurm/submit.sh "
                         "tune` uses it to refuse a planner sweep submitted from another commit "
                         "(instruction 016 §6). It lives here rather than in the shell because "
                         "the path needs the task *label* (GRN-500, not grn500), and duplicating "
                         "that mapping in bash is how the two would drift apart.")
    ap.add_argument("--experiment", default="main1_tune",
                    help="only with --world-model-sha: which sweep's selection to read")
    ap.add_argument("--results-root", default="results",
                    help="only with --world-model-sha")
    args = ap.parse_args()

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/tasks/{args.task}.yaml",
                      ROOT / f"configs/methods/{args.method}.yaml")

    if args.world_model_sha:
        # Prints the sha and nothing else, or nothing at all when there is no selection yet --
        # which is the normal state before the world-model sweep has been selected, and must not
        # be an error, because that is also when `submit.sh tune` is used for the sweep itself.
        import json as _json

        from latentflow.utils.results import task_label
        from latentflow.utils.selected_wm import selected_path

        path = selected_path(args.results_root, args.experiment, task_label(cfg))
        if path.is_file():
            print(_json.loads(path.read_text()).get("world_model_git_sha") or "")
        return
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
