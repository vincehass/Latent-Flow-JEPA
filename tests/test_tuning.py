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
    PLANNER_SELECTION_METRIC,
    PLANNER_SELECTION_TIEBREAK,
    SELECTION_METRIC,
    config_overrides,
    grid_size,
    load_tuning_records,
    non_finite_records,
    sample_configs,
    sampler_seed,
    scale_budget,
    select_best,
    selection_is_degenerate,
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


def _record(index, value, seed=None, metric=SELECTION_METRIC, healthy=True):
    """A tuning record. `healthy` adds the latent diagnostics the validity floor screens on.

    Default True so that these tests stay about what they are about -- ranking, partial arrays,
    commit straddling -- rather than about the floor, which has its own file
    (`tests/test_wm_selection_floor.py`). A record written without them is **ineligible** under
    instruction 018 section 4, so a fixture that omitted them would make every selection refuse.
    """
    metrics = {metric: value}
    if healthy:
        metrics |= {"val_effective_rank": 40.0, "val_decoder_r2": 0.8, "val_latent_dim": 128,
                    "val_target_effective_rank": 40.0}
    return {"seed": tuning_seed(index) if seed is None else seed,
            "metrics": metrics,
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
    """The whole mechanism, through the real CLI the sbatch template calls.

    The 20-configuration sweep is `world_model`, not `lf_gfn`: instruction 013 tunes the
    `world_model` block once for all five LF methods, so each LF method's own sweep is its planner
    block alone and LF-GFN has 4 configurations, not 20. Both are exercised here, because the
    index check has to hold for a long sweep and a short one alike.
    """
    def run(method, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts/run.py"),
                               "--experiment", "t", "--task", "grn500", "--method", method,
                               "--results-root", str(tmp_path), *args],
                              check=False, capture_output=True, text=True, cwd=ROOT)

    # `--phase1-only` because that is how the world-model sweep is submitted, and because the
    # phase-1 selection gate below keys off that flag rather than off the method's name: a sweep
    # that builds a planner needs a selected world model whatever it is called (instruction 014).
    ok = run("world_model", "--seed", "107", "--dry-run", "--phase1-only",
             "tune.config_index=7")
    assert ok.returncode == 0, ok.stderr
    assert "tuning configuration 7 of 20" in ok.stdout

    # A PLANNER sweep needs the phase-1 selection, and the check runs before --dry-run returns:
    # that makes `--dry-run` a pre-flight for `slurm/submit.sh`, which can find out that the
    # world-model sweep has not been selected yet without queueing 20 array tasks to find out.
    missing = run("lf_gfn", "--seed", "103", "--dry-run", "tune.config_index=3")
    assert missing.returncode != 0
    assert "--phase1-only sweep selected" in missing.stdout + missing.stderr

    from latentflow.utils.selected_wm import selected_path
    chosen = selected_path(tmp_path, "t", "GRN-500")
    chosen.parent.mkdir(parents=True, exist_ok=True)
    chosen.write_text(json.dumps({
        "experiment": "t", "task": "grn500", "method": "world_model",
        "metric": "val_end_point_relative", "selected_config_index": 0, "selected_seed": 100,
        "selected_value": 0.0, "overrides": [],
        # Instruction 018 section 4: a selection with no validity-floor block is refused.
        "validity_floor": {"rank_fraction": 0.1, "r2_floor": 0.5, "winner_effective_rank": 40.0,
                           "winner_decoder_r2": 0.8, "winner_latent_dim": 128,
                           "n_eligible": 20, "n_rejected": 0, "rejected": []}}) + "\n")

    short = run("lf_gfn", "--seed", "103", "--dry-run", "tune.config_index=3")
    assert short.returncode == 0, short.stderr
    assert "tuning configuration 3 of 4" in short.stdout

    wrong_seed = run("world_model", "--seed", "3", "--dry-run", "tune.config_index=7")
    assert wrong_seed.returncode != 0
    assert "must run at seed 107" in wrong_seed.stderr + wrong_seed.stdout

    too_far = run("world_model", "--seed", "140", "--dry-run", "tune.config_index=40")
    assert too_far.returncode != 0

    # 4 configurations, so index 4 is out of range for LF-GFN even though it is fine for the
    # world-model sweep. This is the case that would silently run a planner sweep off the end.
    off_the_end = run("lf_gfn", "--seed", "104", "--dry-run", "tune.config_index=4")
    assert off_the_end.returncode != 0
    assert "has 4 configuration(s)" in off_the_end.stderr + off_the_end.stdout

    # the override the sbatch template used to pass, which named nothing
    bogus = run("lf_gfn", "--seed", "0", "--dry-run", "protocol.budget_fraction=0.5")
    assert bogus.returncode != 0
    assert "no config file declares" in bogus.stderr + bogus.stdout


def test_select_config_refuses_a_partial_array(tmp_path):
    # GRN-500, not grn500: a result is filed under the task's size (utils.results.task_label)
    cell = tmp_path / "t" / "GRN-500" / "world_model"
    cell.mkdir(parents=True)
    for j in (0, 1):
        rec = _record(j, 0.5 - 0.1 * j)
        rec["metrics"]["n_val_examples"] = 5000
        (cell / f"seed_{tuning_seed(j)}.json").write_text(json.dumps(rec))
    assert len(load_tuning_records(tmp_path, "t", "GRN-500", "world_model")) == 2
    out = subprocess.run([sys.executable, str(ROOT / "scripts/select_config.py"),
                          "--experiment", "t", "--task", "grn500",
                          "--method", "world_model", "--results-root", str(tmp_path)],
                         check=False, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode != 0
    assert "2 of 20" in out.stderr + out.stdout

    allowed = subprocess.run([sys.executable, str(ROOT / "scripts/select_config.py"),
                              "--experiment", "t", "--task", "grn500",
                              "--method", "world_model",
                              "--results-root", str(tmp_path), "--allow-incomplete"],
                             check=False, capture_output=True, text=True, cwd=ROOT)
    assert allowed.returncode == 0, allowed.stderr
    written = json.loads((cell / "selected.json").read_text())
    assert written["selected_config_index"] == 1          # 0.4 beats 0.5
    assert written["n_records"] == 2 and written["expected_records"] == 20
    # instruction 015 4: the file has to name the SEED whose world model was chosen, because that
    # seed is what the planner sweeps put in the cache key. Recomputing 100+index downstream would
    # work right up until the two disagreed, and then it would pick the wrong model in silence.
    assert written["selected_seed"] == 101 == 100 + written["selected_config_index"]
    # and it is loadable as the planner sweeps load it
    from latentflow.utils.selected_wm import load_world_model_selection
    selection = load_world_model_selection(tmp_path, "t", "GRN-500", "grn500")
    assert (selection.config_index, selection.seed, selection.for_spec) == (1, 101, 101)


# ------------------------------------------------- instruction 013: the shared world model
def test_a_sweep_whose_metric_sees_nothing_it_varied_is_refused_not_tie_broken():
    """ESC-008, and the reason `selection_is_degenerate` is not folded into `select_best`.

    Instruction 013 froze the world model and left each LF method's sweep varying its planner
    block alone, while `SELECTION_METRIC` is `val_end_point_relative` -- a phase-1 metric that no
    planner can move. Measured on a 60-gene smoke task: four LF-GFN configurations differing in
    `logz_lr` and `explore_eps` returned val_end_point_relative = 0.29459766032660406 to the last
    bit, sharing one world-model cache key, while `tb_loss_final` ranged over 15.9-25.4. Under
    `select_best`'s tie-break alone that sweep would return configuration 0 and look tuned.
    """
    identical = [_record(j, 0.29459766032660406) for j in range(4)]
    assert selection_is_degenerate(identical) == 0.29459766032660406
    # `select_best` keeps its documented contract: a tie goes to the lowest index. That is the
    # right answer for two configurations that merely score alike, and the wrong one here, which
    # is exactly why the check lives beside it rather than inside it.
    assert select_best(identical)["extra"]["tune"]["config_index"] == 0

    varied = [_record(0, 0.8), _record(1, 0.4), _record(2, 0.6)]
    assert selection_is_degenerate(varied) is None
    # a genuine tie between *different* numbers is not degenerate
    assert selection_is_degenerate([_record(0, 0.5), _record(1, 0.5), _record(2, 0.4)]) is None
    assert selection_is_degenerate([_record(0, 0.5)]) == 0.5      # one record: the caller decides


def test_select_config_refuses_a_sweep_that_distinguishes_nothing(tmp_path):
    """The same check through the CLI that actually selects a tuning array."""
    cell = tmp_path / "t" / "GRN-500" / "lf_gfn"
    cell.mkdir(parents=True)
    for j in range(4):
        rec = _record(j, 0.29459766032660406)
        rec["metrics"]["n_val_examples"] = 5000
        (cell / f"seed_{tuning_seed(j)}.json").write_text(json.dumps(rec))
    out = subprocess.run([sys.executable, str(ROOT / "scripts/select_config.py"),
                          "--experiment", "t", "--task", "grn500", "--method", "lf_gfn",
                          "--results-root", str(tmp_path)],
                         check=False, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode != 0
    assert "distinguishes none of them" in out.stderr + out.stdout
    assert "ESC-008" in out.stderr + out.stdout


def test_the_world_model_block_is_tuned_once_and_no_lf_method_tunes_it():
    """Instruction 013: one world model per (task, seed) for all five LF methods.

    If an LF method kept a `world_model.*` key in its own search space, five sweeps would each
    train their own world model and `tab:grn` would stop comparing planners on a common model --
    which is the one thing that table is for.
    """
    wm = load_config(ROOT / "configs/base.yaml", ROOT / "configs/methods/world_model.yaml",
                     ROOT / "configs/tasks/grn500.yaml", overrides=["seed=0"])
    assert set(wm["search_space"]) == {
        "world_model.ema", "world_model.decoder_weight_eta", "world_model.vc_gamma",
        "world_model.info_lambda", "world_model.info_sigma"}
    assert len(sample_configs(wm["search_space"], int(wm["protocol"]["tuning_configs"]),
                              sampler_seed("world_model", "grn500"))) == 20

    for method in ("lf_gfn", "lf_gfn_product", "lf_joint", "lf_cem", "lf_shoot"):
        cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/methods/{method}.yaml",
                          ROOT / "configs/tasks/grn500.yaml", overrides=["seed=0"])
        space = cfg.get("search_space", {}) or {}
        assert not [k for k in space if k.startswith("world_model.")], \
            f"{method} still tunes the world model"

    # and the external baselines keep their own, as published (instruction 013)
    for baseline in ("hwm", "sigreg_wm", "pldm", "latdiff"):
        cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/methods/{baseline}.yaml",
                          ROOT / "configs/tasks/grn500.yaml", overrides=["seed=0"])
        assert cfg.get("search_space"), f"{baseline} lost its search space"



def _planner_record(index: int, sr: float | None, distance: float) -> dict:
    """A planner-sweep record: it declares the rule, as scripts/run.py writes it."""
    rec = _record(index, 0.29459766032660406)      # the frozen world model's identical loss
    rec["metrics"]["n_val_examples"] = 5000
    rec["metrics"]["val_episode_distance_mean"] = distance
    if sr is not None:
        rec["metrics"]["val_episode_success_rate"] = sr
    rec["extra"]["tune"].update(selection_metric=PLANNER_SELECTION_METRIC,
                                selection_maximise=True,
                                selection_tiebreak=PLANNER_SELECTION_TIEBREAK)
    return rec


def test_select_config_refuses_a_planner_sweep_while_tau_does_not_exist(tmp_path):
    """ESC-008 names SR as the primary selection metric, and SR needs tau.

    tau is D-29's greedy oracle calibrated on 200 validation episodes per seed. ESC-003 is closed
    on the *method* and the number has never been computed, so `grn_metrics` leaves `success_rate`
    out and `val_episode_success_rate` is absent. The refusal must name tau and must NOT quietly
    fall through to the tie-break: mean final distance is not the pre-registered primary metric,
    and a cell selected on it would not be comparable with one selected on SR.
    """
    cell = tmp_path / "t" / "GRN-500" / "lf_gfn"
    cell.mkdir(parents=True)
    for j in range(4):
        rec = _planner_record(j, None, distance=10.0 + j)
        (cell / f"seed_{tuning_seed(j)}.json").write_text(json.dumps(rec))
    out = subprocess.run([sys.executable, str(ROOT / "scripts/select_config.py"),
                          "--experiment", "t", "--task", "grn500", "--method", "lf_gfn",
                          "--results-root", str(tmp_path)],
                         check=False, capture_output=True, text=True, cwd=ROOT)
    said = out.stderr + out.stdout
    assert out.returncode != 0
    assert "tau" in said and "ESC-008" in said
    assert not (cell / "selected.json").exists(), "it must not write a selection it refused"


def test_select_config_maximises_a_planner_sweep_once_the_success_rate_is_there(tmp_path):
    """And the ranking it prints is the ranking it uses, not the reverse of it."""
    cell = tmp_path / "t" / "GRN-500" / "lf_gfn"
    cell.mkdir(parents=True)
    rates = {0: 0.30, 1: 0.70, 2: 0.55, 3: 0.70}
    distances = {0: 1.0, 1: 9.0, 2: 1.0, 3: 2.0}     # config 3 wins the tie with config 1
    for j in range(4):
        rec = _planner_record(j, rates[j], distances[j])
        (cell / f"seed_{tuning_seed(j)}.json").write_text(json.dumps(rec))
    out = subprocess.run([sys.executable, str(ROOT / "scripts/select_config.py"),
                          "--experiment", "t", "--task", "grn500", "--method", "lf_gfn",
                          "--results-root", str(tmp_path)],
                         check=False, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "highest wins" in out.stdout
    selected = json.loads((cell / "selected.json").read_text())
    assert selected["metric"] == PLANNER_SELECTION_METRIC
    assert selected["selected_config_index"] == 3
    assert selected["selected_value"] == 0.70
    # the printed table is in selection order: the best configuration is listed first
    listed = [ln for ln in out.stdout.splitlines() if ln.strip().startswith("config ")]
    assert listed[0].split()[1] == "3"


def _select(tmp_path, records: dict) -> dict:
    """Write a world-model sweep's records and select over them; return the selected.json."""
    cell = tmp_path / "t" / "GRN-500" / "world_model"
    cell.mkdir(parents=True, exist_ok=True)
    for j, (value, sha) in records.items():
        rec = _record(j, value)
        rec["metrics"]["n_val_examples"] = 5000
        rec["git_sha"] = sha
        (cell / f"seed_{tuning_seed(j)}.json").write_text(json.dumps(rec))
    out = subprocess.run([sys.executable, str(ROOT / "scripts/select_config.py"),
                          "--experiment", "t", "--task", "grn500", "--method", "world_model",
                          "--results-root", str(tmp_path), "--allow-incomplete"],
                         check=False, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    return {**json.loads((cell / "selected.json").read_text()), "_stdout": out.stdout}


def test_the_selection_records_the_commit_its_world_models_were_trained_at(tmp_path):
    """Instruction 016 §6, VERIFY 031 note 1: the world-model cache key carries the git sha.

    A planner sweep reuses these models, so it has to run at this commit or all 20 of its lookups
    miss -- and `run.py` refuses a planner sweep on a miss, because the budget allows it zero
    world-model trainings. The sha was not in `selected.json` at all, so nothing downstream could
    check it; `slurm/submit.sh tune` reads this field and refuses before the array is queued.
    """
    sha = "c" * 40
    written = _select(tmp_path, {0: (0.5, sha), 1: (0.4, sha)})
    assert written["selected_config_index"] == 1             # 0.4 beats 0.5
    assert written["world_model_git_sha"] == sha
    assert written["git_shas_in_sweep"] == [sha]


def test_a_sweep_that_straddles_two_commits_says_so(tmp_path):
    """Every run's sha, not just the winner's. A sweep whose tasks ran across a commit has trained
    its models under two different cache keys, so a planner sweep can match at most one of them --
    and which one depends on which configuration happened to win. The winner's commit is still
    recorded, because it is the one a planner sweep must use; the warning is what stops that being
    read as "the sweep is fine"."""
    old, new = "d" * 40, "e" * 40
    written = _select(tmp_path, {0: (0.5, old), 1: (0.4, new), 2: (0.6, old)})
    assert written["world_model_git_sha"] == new             # the winner's
    assert written["git_shas_in_sweep"] == sorted([old, new])
    assert "span 2 commits" in written["_stdout"]
    assert "at most one" in written["_stdout"]
