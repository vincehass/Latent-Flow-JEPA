"""The grouping in `scripts/rank_seed_spread.py`, which is the whole of what it claims.

The script's claim is "within one arm at ONE COMMIT, across seeds" -- so the two ways it can be
wrong are pooling records from different commits into one group, which would smuggle a cross-commit
difference into a number offered as within-commit, and pooling different arms, which would report
the difference between two objectives as seed scatter. Both are tested.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "rank_seed_spread", Path(__file__).resolve().parents[1] / "scripts" / "rank_seed_spread.py")
spread = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(spread)


def _write(root: Path, arm: str, seed: int, sha: str, rank: float, steps: int = 20000) -> None:
    path = root / arm / "GRN-500" / "world_model" / f"seed_{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "git_sha": sha,
        "metrics": {"val_effective_rank": rank, "val_decoder_r2": 0.25},
        "extra": {"tune": {"run_seed": seed, "wm_steps": steps}},
    }))


def test_two_commits_are_not_pooled_into_one_group(tmp_path):
    """A rank difference between commits must not be reported as seed scatter."""
    for seed, sha, rank in ((1, "aaaaaaa", 2.0), (2, "aaaaaaa", 2.1), (3, "aaaaaaa", 2.2),
                            (4, "bbbbbbb", 40.0), (5, "bbbbbbb", 41.0), (6, "bbbbbbb", 42.0)):
        _write(tmp_path, "armA", seed, sha, rank)
    got = spread.groups(str(tmp_path))
    assert len(got) == 2, "records from two commits were pooled into one group"
    ratios = sorted(round(max(r[1] for r in v) / min(r[1] for r in v), 3) for v in got.values())
    # 1.10 and 1.05, never the 21x that pooling the two would manufacture.
    assert ratios == [1.05, 1.1]


def test_two_arms_are_not_pooled_into_one_group(tmp_path):
    """Nor must the difference between two objectives be."""
    _write(tmp_path, "armA", 1, "aaaaaaa", 2.0)
    _write(tmp_path, "armA", 2, "aaaaaaa", 2.0)
    _write(tmp_path, "armA", 3, "aaaaaaa", 2.0)
    _write(tmp_path, "armB", 1, "aaaaaaa", 30.0)
    _write(tmp_path, "armB", 2, "aaaaaaa", 30.0)
    _write(tmp_path, "armB", 3, "aaaaaaa", 30.0)
    assert len(spread.groups(str(tmp_path))) == 2


def test_a_record_without_the_rank_column_is_skipped_not_defaulted(tmp_path):
    """A missing column must not become a zero: `val_effective_rank` absent means the run did not
    measure it, and a 0.0 would be the widest ratio in any group it joined."""
    _write(tmp_path, "armA", 1, "aaaaaaa", 2.0)
    _write(tmp_path, "armA", 2, "aaaaaaa", 2.0)
    path = tmp_path / "armA" / "GRN-500" / "world_model" / "seed_3.json"
    path.write_text(json.dumps({"git_sha": "aaaaaaa", "metrics": {"val_decoder_r2": 0.25},
                                "extra": {"tune": {"run_seed": 3, "wm_steps": 20000}}}))
    got = spread.groups(str(tmp_path))
    assert sum(len(v) for v in got.values()) == 2


def test_step_counts_are_not_pooled(tmp_path):
    """A half-budget run and a full-budget one are not seeds of one arm (F-17)."""
    _write(tmp_path, "armA", 1, "aaaaaaa", 2.0, steps=10000)
    _write(tmp_path, "armA", 2, "aaaaaaa", 2.0, steps=10000)
    _write(tmp_path, "armA", 3, "aaaaaaa", 20.0, steps=20000)
    assert len(spread.groups(str(tmp_path))) == 2
