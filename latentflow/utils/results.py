"""Raw result files with provenance. Every number in the paper traces back to one of these.

Path: results/<experiment>/<task>/<method>/seed_<k>.json
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from .config import config_hash

REQUIRED_FIELDS = (
    "experiment", "task", "method", "seed", "metrics", "config", "config_hash",
    "git_sha", "git_dirty", "device", "slurm_job_id", "wall_time_s", "created",
)


def git_state(repo: str | Path = ".") -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                             cwd=repo, text=True).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", True
    return sha, dirty


def result_path(root: str | Path, experiment: str, task: str, method: str, seed: int) -> Path:
    return Path(root) / experiment / task / method / f"seed_{seed}.json"


def save_result(root: str | Path, experiment: str, task: str, method: str, seed: int,
                metrics: dict[str, Any], config: dict, device: str, wall_time_s: float,
                extra: dict | None = None) -> Path:
    sha, dirty = git_state()
    record = {
        "experiment": experiment, "task": task, "method": method, "seed": int(seed),
        "metrics": metrics, "config": config, "config_hash": config_hash(config),
        "git_sha": sha, "git_dirty": dirty, "device": device,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "host": platform.node(), "wall_time_s": float(wall_time_s),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        record["extra"] = extra
    path = result_path(root, experiment, task, method, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
    tmp.replace(path)
    return path


def load_results(root: str | Path, experiment: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(root, experiment).rglob("seed_*.json"))]


def check_record(record: dict) -> list[str]:
    """Return a list of provenance problems (empty list = OK). Used by VERIFY."""
    problems = [f"missing field {f}" for f in REQUIRED_FIELDS if f not in record]
    if record.get("git_dirty"):
        problems.append("git_dirty=true (not allowed for final runs)")
    if record.get("config") is not None and record.get("config_hash") != config_hash(record["config"]):
        problems.append("config_hash does not match config")
    return problems
