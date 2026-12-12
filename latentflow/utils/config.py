"""Config handling: layered YAML with dotted overrides, no external framework.

    cfg = load_config("configs/base.yaml", "configs/tasks/grn500.yaml",
                      "configs/methods/lf_gfn.yaml", overrides=["train.lr=1e-3", "seed=3"])

Later files and overrides win. `config_hash(cfg)` identifies a configuration (seed excluded)
so that VERIFY can check that all 10 seeds of a cell used the same configuration.

**An override must name a key some config file declares.** It used to be allowed to create one,
and that cost us a tuning harness: `slurm/fir_tune_array.sbatch` passed
`protocol.budget_fraction=0.5` -- the real key is `protocol.tuning_budget_fraction` -- and
`tune.config_index=$J`, and both were silently added to a config nothing read. A `tune` array
would have run 20 identical full-budget jobs and called the winner tuned. A typo in an override
is now a crash, which is the only behaviour that makes a 60-GPU-hour mistake visible on the first
job instead of the last. Pass `strict=False` for a genuinely new key, and say why at the call
site.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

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


def _declared(cfg: dict, parts: list[str]) -> bool:
    node: Any = cfg
    for p in parts:
        if not isinstance(node, dict) or p not in node:
            return False
        node = node[p]
    return True


def apply_override(cfg: dict, item: str, strict: bool = True) -> dict:
    if "=" not in item:
        raise ValueError(f"override must be key=value, got {item!r}")
    key, value = item.split("=", 1)
    parts = key.split(".")
    if strict and not _declared(cfg, parts):
        raise KeyError(
            f"override {key!r} names a key no config file declares. Overrides set existing "
            f"settings; they do not create new ones, because a key nothing reads is silent. "
            f"Check the spelling, or declare it in the config that owns it.")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
        if not isinstance(node, dict):
            raise KeyError(f"cannot set {key}: {p} is not a mapping")
    node[parts[-1]] = _parse_value(value)
    return cfg


def load_config(*paths: str | Path, overrides: Iterable[str] = (),
                strict_overrides: bool = True) -> dict:
    cfg: dict = {}
    for p in paths:
        with open(p) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for item in overrides:
        apply_override(cfg, item, strict=strict_overrides)
    return cfg


def config_hash(cfg: dict, exclude: Iterable[str] = ("seed", "run", "slurm")) -> str:
    clean = {k: v for k, v in cfg.items() if k not in set(exclude)}
    blob = json.dumps(clean, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
