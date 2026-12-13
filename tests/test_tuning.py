"""The tuning protocol (`app:common`): 20 configurations, seed 100+j, half budget, validation.

These tests exist because the mechanism they cover did not: `slurm/fir_tune_array.sbatch` passed
`tune.config_index=$J` to code that never read it, so a tuning array would have trained 20
identical models at full budget and "selected" between their seeds. Nothing failed, nothing
warned, and the only visible symptom would have been twenty suspiciously similar numbers.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from latentflow.utils.config import load_config
from latentflow.utils.seed import tuning_seed
from latentflow.utils.tuning import (
    SELECTION_METRIC,
    config_overrides,
    grid_size,
    load_tuning_records,
    non_finite_records,
    sample_configs,
    sampler_seed,
    scale_budget,
    select_best,
)

ROOT = Path(__file__).resolve().parents[1]
SPACE = {"a": [1, 2, 3], "b": [0.1, 0.2], "c": ["x", "y", "z", "w"]}      # 24 points


def test_the_configuration_list_is_a_function_of_method_and_task_alone():
    """Fir and a laptop must draw the same 20, or a tuning run cannot be reproduced."""
    first = sample_configs(SPACE, 20, sampler_seed("lf_gfn", "grn500"))
    again = sample_configs(SPACE, 20, sampler_seed("lf_gfn", "grn500"))
    assert first == again
    assert first != sample_configs(SPACE, 20, sampler_seed("lf_cem", "grn500"))
    assert first != sample_configs(SPACE, 20, sampler_seed("lf_gfn", "maze2d"))


def test_twenty_configurations_are_distinct_and_lie_in_the_grid():
    configs = sample_configs(SPACE, 20, 7)
    assert len(configs) == 20
    assert len({tuple(sorted(c.items())) for c in configs}) == 20     # no repeats (D-36)
    for c in configs:
        assert set(c) == set(SPACE)
        for k, v in c.items():
            assert v in SPACE[k]


def test_a_grid_smaller_than_the_budget_is_enumerated_whole_rather_than_padded():
    """LF-CEM's grid holds 4 points and LF-Shoot's 1, so this is not hypothetical."""
    small = {"a": [1, 2], "b": [3, 4]}
    configs = sample_configs(small, 20, 0)
    assert len(configs) == grid_size(small) == 4
    assert len({tuple(sorted(c.items())) for c in configs}) == 4
    assert sample_configs({}, 20, 0) == [{}]           # a method with no tuned setting of its own


def test_every_methods_real_search_space_yields_the_configurations_it_claims():
    for path in sorted((ROOT / "configs/methods").glob("*.yaml")):
        method = path.stem
        cfg = load_config(ROOT / "configs/base.yaml", ROOT / "configs/tasks/grn500.yaml", path)
        space = cfg.get("search_space", {}) or {}
        n = int(cfg["protocol"]["tuning_configs"])
        configs = sample_configs(space, n, sampler_seed(method, "grn500"))
        assert len(configs) == min(n, grid_size(space)), method
        # every drawn value must be settable: an override naming an undeclared key now raises,
        # so this also pins that the search spaces address real config keys
        for item in config_overrides(configs[0]):
            load_config(ROOT / "configs/base.yaml", ROOT / "configs/tasks/grn500.yaml", path,
                        overrides=[item])


def test_the_tuning_seed_is_the_protocols_hundred_plus_j():
    assert [tuning_seed(j) for j in range(3)] == [100, 101, 102]


def test_half_budget_halves_both_phases_and_never_reaches_zero():
    assert scale_budget(20000, 0.5) == 10000
    assert scale_budget(2000, 0.5) == 1000
    assert scale_budget(1, 0.5) == 1              # a smoke budget must still run one step


def _record(index, value, seed=None, metric=SELECTION_METRIC):
    return {"seed": tuning_seed(index) if seed is None else seed,
            "metrics": {metric: value},
            "extra": {"tune": {"config_index": index}}}


def test_selection_takes_the_lowest_validation_relative_end_point_loss():
    best = select_best([_record(0, 0.8), _record(1, 0.4), _record(2, 0.6)])
    assert best["extra"]["tune"]["config_index"] == 1


def test_a_tie_goes_to_the_lower_configuration_index_so_selection_is_deterministic():
    best = select_best([_record(5, 0.4), _record(2, 0.4)])
    assert best["extra"]["tune"]["config_index"] == 2


def test_a_diverged_configuration_ranks_last_wherever_it_sits_in_the_list():
    """VERIFY report 017: `min()` over tuples beginning with NaN keeps whichever came **first**.

    Every comparison with NaN is False, so a diverged configuration 0 used to win the selection
    outright and its hyper-parameters would have gone into the ten final runs. Position in the
    list is the whole point of the test: the bug was invisible when the NaN happened to sit last.
    """
    for position in range(3):
        values = [0.4, 0.6, 0.9]
        values[position] = math.nan
        rows = [_record(i, v) for i, v in enumerate(values)]
        best = select_best(rows)
        assert math.isfinite(best["metrics"][SELECTION_METRIC]), position
        assert best["metrics"][SELECTION_METRIC] == min(v for v in values if math.isfinite(v))
    # +inf and -inf are both non-finite, and -inf is the dangerous one: it is the *smallest*
    # float, so a diverged run that overflows downwards would otherwise win on merit.
    for bad in (math.inf, -math.inf, math.nan):
        best = select_best([_record(0, bad), _record(1, 0.7)])
        assert best["extra"]["tune"]["config_index"] == 1, bad


def test_selection_refuses_when_every_configuration_diverged():
    """Ranking last cannot help when there is nothing finite to rank above."""
    with pytest.raises(ValueError, match="all 2 tuning records have a non-finite"):
        select_best([_record(0, math.nan), _record(1, math.inf)])


def test_the_diverged_configurations_can_be_counted_separately():
    """`select_best` ranks them last and still selects, so the count has to be reportable.

    One survivor out of 20 is a selection over one configuration, and `scripts/select_config.py`
    prints that as a warning rather than letting a tuned-looking cell through.
    """
    rows = [_record(0, math.nan), _record(1, 0.4), _record(2, math.inf)]
    assert [r["extra"]["tune"]["config_index"] for r in non_finite_records(rows)] == [0, 2]
    assert non_finite_records([_record(0, 0.4)]) == []


def test_selection_refuses_a_record_without_the_metric():
    """D-33: an empty validation split used to report 0.0, which reads as a perfect fit."""
    rows = [_record(0, 0.5), {"seed": 101, "metrics": {}, "extra": {"tune": {"config_index": 1}}}]
    with pytest.raises(ValueError, match="no 'val_end_point_relative'"):
        select_best(rows)
    with pytest.raises(ValueError, match="no tuning records"):
        select_best([])


def test_selection_refuses_records_trained_without_a_validation_split():
    """D-33's hazard, caught from the selection side as well as the metric side.

    A record written before `end_point_metrics` learned to refuse an empty split carries
    `val_end_point_relative: 0.0` for every configuration -- a zero relative error, which reads
    as a perfect fit -- so selection would quietly return configuration 0. The record carries the
    example count either way, so this check works whichever fix produced the file.
    """
    rows = []
    for j in range(3):
        r = _record(j, 0.0)
        r["metrics"]["n_val_examples"] = 0
        rows.append(r)
    with pytest.raises(ValueError, match="EMPTY validation"):
        select_best(rows)
    for value, r in zip((0.5, 0.3, 0.6), rows, strict=True):
        r["metrics"]["n_val_examples"] = 500         # with a real split, it selects as usual
        r["metrics"][SELECTION_METRIC] = value
    assert select_best(rows)["extra"]["tune"]["config_index"] == 1


def test_run_py_applies_the_configuration_halves_the_budget_and_checks_the_seed(tmp_path):
    """The whole mechanism, through the real CLI the sbatch template calls."""
    def run(*args):
        return subprocess.run([sys.executable, str(ROOT / "scripts/run.py"),
                               "--experiment", "t", "--task", "grn500", "--method", "lf_gfn",
                               *args], check=False, capture_output=True, text=True, cwd=ROOT)

    ok = run("--seed", "107", "--dry-run", "tune.config_index=7")
    assert ok.returncode == 0
    assert "tuning configuration 7 of 20" in ok.stdout

    wrong_seed = run("--seed", "3", "--dry-run", "tune.config_index=7")
    assert wrong_seed.returncode != 0
    assert "must run at seed 107" in wrong_seed.stderr + wrong_seed.stdout

    too_far = run("--seed", "140", "--dry-run", "tune.config_index=40")
    assert too_far.returncode != 0

    # the override the sbatch template used to pass, which named nothing
    bogus = run("--seed", "0", "--dry-run", "protocol.budget_fraction=0.5")
    assert bogus.returncode != 0
    assert "no config file declares" in bogus.stderr + bogus.stdout


def test_select_config_refuses_a_partial_array(tmp_path):
    # GRN-500, not grn500: a result is filed under the task's size (utils.results.task_label)
    cell = tmp_path / "t" / "GRN-500" / "lf_gfn"
    cell.mkdir(parents=True)
    for j in (0, 1):
        rec = _record(j, 0.5 - 0.1 * j)
        rec["metrics"]["n_val_examples"] = 5000
        (cell / f"seed_{tuning_seed(j)}.json").write_text(json.dumps(rec))
    assert len(load_tuning_records(tmp_path, "t", "GRN-500", "lf_gfn")) == 2
    out = subprocess.run([sys.executable, str(ROOT / "scripts/select_config.py"),
                          "--experiment", "t", "--task", "grn500", "--method", "lf_gfn",
                          "--results-root", str(tmp_path)],
                         check=False, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode != 0
    assert "2 of 20" in out.stderr + out.stdout

    allowed = subprocess.run([sys.executable, str(ROOT / "scripts/select_config.py"),
                              "--experiment", "t", "--task", "grn500", "--method", "lf_gfn",
                              "--results-root", str(tmp_path), "--allow-incomplete"],
                             check=False, capture_output=True, text=True, cwd=ROOT)
    assert allowed.returncode == 0, allowed.stderr
    written = json.loads((cell / "selected.json").read_text())
    assert written["selected_config_index"] == 1          # 0.4 beats 0.5
    assert written["n_records"] == 2 and written["expected_records"] == 20
