"""Config handling: layered YAML with dotted overrides, no external framework.

    cfg = load_config("configs/base.yaml", "configs/tasks/grn500.yaml",
                      "configs/methods/lf_gfn.yaml", overrides=["train.lr=1e-3", "seed=3"])

Later files and overrides win. `config_hash(cfg)` identifies a configuration (seed excluded)
so that VERIFY can check that all 10 seeds of a cell used the same configuration.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(text: str) -> Any:
    value = yaml.safe_load(text)
    if isinstance(value, str):  # YAML 1.1 reads "1e-3" as a string
        try:
            return float(value)
        except ValueError:
            pass
    return value


def apply_override(cfg: dict, item: str) -> dict:
    if "=" not in item:
        raise ValueError(f"override must be key=value, got {item!r}")
    key, value = item.split("=", 1)
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
        if not isinstance(node, dict):
            raise KeyError(f"cannot set {key}: {p} is not a mapping")
    node[parts[-1]] = _parse_value(value)
    return cfg


def load_config(*paths: str | Path, overrides: Iterable[str] = ()) -> dict:
    cfg: dict = {}
    for p in paths:
        with open(p) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for item in overrides:
        apply_override(cfg, item)
    return cfg


def config_hash(cfg: dict, exclude: Iterable[str] = ("seed", "run", "slurm")) -> str:
    clean = {k: v for k, v in cfg.items() if k not in set(exclude)}
    blob = json.dumps(clean, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
