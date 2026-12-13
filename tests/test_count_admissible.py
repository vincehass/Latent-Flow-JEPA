"""The admissible-plan counter, and the seed list that lets it reach the tuning seed.

The counter gates two separate things and the tests below keep them apart:

  * whether a seed's shards hold the 35,000 admissible plans `app:tasks` asks for -- phase 1 loads
    `n_train_plans` + `n_val_plans` from whichever seed it trains on, and the tuning seed is no
    exception (`protocol.tuning_budget_fraction` scales steps, not the dataset);
  * whether any held-out pair is stored at all, which for a shard generated with `--split-file`
    should be none, because that flag skips an inadmissible plan before paying for its rollout.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from latentflow.envs.grn_split import CompositionalSplit

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("count_admissible",
                                                  ROOT / "scripts/count_admissible.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CA = _load_script()


class _Args:
    """Only the fields `seeds_to_count` reads."""

    def __init__(self, seeds=10, seed_list=None, from_disk=None):
        self.seeds, self.seed_list, self.from_disk = seeds, seed_list, from_disk


def test_the_default_seed_set_is_still_the_ten_evaluation_seeds():
    assert CA.seeds_to_count(_Args()) == list(range(10))


def test_a_seed_list_replaces_the_range_rather_than_extending_it():
    # 100 is not in range(10), which is the whole reason the flag exists; and a list of one seed
    # must not silently also count 0-9, or the record would name seeds the run never read.
    assert CA.seeds_to_count(_Args(seed_list="100")) == [100]
    assert CA.seeds_to_count(_Args(seed_list="0,1,100")) == [0, 1, 100]


def test_the_seed_list_tolerates_spacing_and_a_trailing_comma():
    assert CA.seeds_to_count(_Args(seed_list="0, 1, 100,")) == [0, 1, 100]


def _split(tmp_path: Path) -> tuple[CompositionalSplit, Path]:
    """A tiny split over 6 genes with one held-out pair, {0, 1}."""
    comp = CompositionalSplit(n_genes=6, held_out_pairs=np.array([[0, 1]], dtype=np.int64))
    path = tmp_path / "split.npz"
    comp.save(path)
    return comp, path


def _write_shard(data_root: Path, seed: int, shard: int, plans: np.ndarray) -> None:
    d = data_root / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"shard_{shard}.npz", plans=plans)


def test_a_split_filtered_seed_stores_no_held_out_pair(tmp_path):
    comp, _ = _split(tmp_path)
    root = tmp_path / "data"
    # actions are gene+1, so [1, 2] knocks out genes 0 and 1 -- the held-out pair.
    admissible = np.array([[1, 3], [2, 4], [3, 5]], dtype=np.int64)
    _write_shard(root, 100, 0, admissible)
    n_shards, stored, kept = CA.admissible_on_disk(comp, str(root), 100)
    assert (n_shards, stored, kept) == (1, 3, 3)


def test_an_unfiltered_seed_stores_the_inadmissible_plans_too(tmp_path):
    comp, _ = _split(tmp_path)
    root = tmp_path / "data"
    mixed = np.array([[1, 3], [1, 2], [2, 4]], dtype=np.int64)   # [1, 2] is the held-out pair
    _write_shard(root, 0, 0, mixed)
    n_shards, stored, kept = CA.admissible_on_disk(comp, str(root), 0)
    assert (n_shards, stored, kept) == (1, 3, 2)


def test_from_disk_records_the_held_out_count_per_seed_and_in_total(tmp_path, capsys):
    comp, split_path = _split(tmp_path)
    root = tmp_path / "data"
    _write_shard(root, 100, 0, np.array([[1, 3], [2, 4]], dtype=np.int64))        # 0 held out
    _write_shard(root, 0, 0, np.array([[1, 2], [1, 2], [3, 5]], dtype=np.int64))  # 2 held out
    args = _Args(seed_list="0,100", from_disk=str(root))
    args.split_file = str(split_path)
    args.results_root = str(tmp_path / "results")
    CA.report_from_disk(comp, args)

    written = list((tmp_path / "results").rglob("seed_*.json"))
    assert len(written) == 1
    rec = json.loads(written[0].read_text())
    # named for the first seed counted, so the tuning-seed run cannot overwrite the eval one
    assert written[0].name == "seed_0.json"
    m = rec["metrics"]
    assert m["held_out_stored_seed0"] == 2
    assert m["held_out_stored_seed100"] == 0
    assert m["held_out_stored_total"] == 2
    # the record must name the seeds that were actually read, not a count
    assert rec["config"]["seeds"] == [0, 100]


def test_from_disk_refuses_a_seed_with_no_shards_instead_of_reporting_zero(tmp_path):
    comp, split_path = _split(tmp_path)
    root = tmp_path / "data"
    _write_shard(root, 100, 0, np.array([[1, 3]], dtype=np.int64))
    args = _Args(seed_list="100,7", from_disk=str(root))
    args.split_file = str(split_path)
    args.results_root = str(tmp_path / "results")
    with pytest.raises(SystemExit, match="no shards for seed 7"):
        CA.report_from_disk(comp, args)


def test_the_needed_threshold_is_the_sum_the_grn_task_config_asks_for():
    # 30,000 training + 5,000 validation. If grn500.yaml ever moves, this test is the alarm.
    import yaml
    task = yaml.safe_load((ROOT / "configs/tasks/grn500.yaml").read_text())["task"]
    assert CA.NEEDED == int(task["n_train_plans"]) + int(task["n_val_plans"])


def test_the_tuning_seed_record_does_not_overwrite_the_evaluation_seed_record(tmp_path):
    """Both runs used to land on seed_0.json, so whichever ran second won.

    The evaluation count and the tuning count answer different questions about different data and
    both are cited, so they need separate paths. Writing one over the other left a record whose
    `config.seeds` and whose numbers disagreed with every report that quoted it.
    """
    comp, split_path = _split(tmp_path)
    root = tmp_path / "data"
    _write_shard(root, 0, 0, np.array([[1, 3], [2, 4]], dtype=np.int64))
    _write_shard(root, 100, 0, np.array([[3, 5]], dtype=np.int64))
    results = tmp_path / "results"

    for seed_list in ("0", "100"):
        args = _Args(seed_list=seed_list, from_disk=str(root))
        args.split_file = str(split_path)
        args.results_root = str(results)
        CA.report_from_disk(comp, args)

    written = sorted(q.name for q in results.rglob("seed_*.json"))
    assert written == ["seed_0.json", "seed_100.json"]
    by_name = {q.name: json.loads(q.read_text()) for q in results.rglob("seed_*.json")}
    assert by_name["seed_0.json"]["config"]["seeds"] == [0]
    assert by_name["seed_100.json"]["config"]["seeds"] == [100]
    assert by_name["seed_0.json"]["metrics"]["stored_seed0"] == 2
    assert by_name["seed_100.json"]["metrics"]["stored_seed100"] == 1
