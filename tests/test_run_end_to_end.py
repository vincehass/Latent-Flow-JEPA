"""One whole run through `scripts/run.py`, on a task small enough for the test suite.

The two bugs the first pilot hit -- an epoch with no batches, and a `torch.Generator` on the
wrong device -- were both in the *wiring*, which no unit test touched: each piece worked and the
assembly did not. This runs the real script, through the real CLI, on a 12-gene network with 20
micro-steps, and checks the provenance of the file it writes. It needs the SERGIO clone, because
`run.py` builds its graph the same way a Fir run does.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from latentflow.envs.sergio_loader import sergio_dir
from latentflow.utils.results import REQUIRED_FIELDS, check_record

ROOT = Path(__file__).resolve().parents[1]
requires_sergio = pytest.mark.skipif(not (sergio_dir() / "SERGIO" / "sergio.py").is_file(),
                                     reason="SERGIO clone absent (docs/DATA.md)")
# 60 genes, not 12: `sample_graph`'s 20 master regulators need a bigger network than that, and
# the point here is the wiring, which does not care how big the graph is. 20 micro-steps instead
# of 1,000 and 4 cells instead of 32 are what make it a test rather than a run.
TASK = ["task.n_genes=60", "task.micro_steps=20", "task.n_cells=4", "task.horizon=3",
        "task.split_file=null"]


def generate(data_root: Path, shard: int, n_plans: int) -> None:
    out = subprocess.run(
        [sys.executable, "scripts/gen_grn_data.py", "--mode", "data", "--graph-seed", "0",
         "--n-genes", "60", "--n-plans", str(n_plans), "--shard", str(shard),
         "--horizon", "3", "--micro-steps", "20", "--n-cells", "4", "--n-pool-cells", "8",
         "--data-root", str(data_root), "--results-root", str(data_root / "results")],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("rundata") / "grn60"
    generate(root, shard=0, n_plans=40)          # plan indices 0-39: training
    generate(root, shard=10000, n_plans=12)      # 120,000+: validation
    return root


def run_one(method: str, data_root: Path, results_root: Path, *extra: str) -> dict:
    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
         "--method", method, "--seed", "0", "--smoke", "--wm-steps", "20", "--tb-steps", "10",
         "--episodes", "2", "--data-root", str(data_root), "--results-root", str(results_root),
         *extra, *TASK, "timing.timed_calls=5", "timing.warmup_calls=2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    # rule B is its own method row, and so its own directory
    row = method + ("_ruleB" if "B" in extra and "--rule" in extra else "")
    path = results_root / "_smoke/e2e/GRN-60" / row / "seed_0.json"
    assert path.is_file(), out.stdout[-2000:]
    return json.loads(path.read_text())


@requires_sergio
# `pldm` since VERIFY report 057 note 1: the three LF methods do not cover the case the collapse
# columns below were added for. An EXTERNAL baseline trains its own phase 1 inside a full run and
# never appears in a `--phase1-only` sweep (D-67), which is exactly why it recorded none of the
# three -- so a guard parametrised over LF methods alone is one word wide. VERIFY measured the cost
# of the added case at 59 s.
@pytest.mark.parametrize("method", ["lf_gfn", "lf_cem", "lf_shoot", "pldm"])
def test_a_whole_run_writes_a_result_with_full_provenance(method, data_root, tmp_path):
    rec = run_one(method, data_root, tmp_path)
    assert all(f in rec for f in REQUIRED_FIELDS)
    # Two findings are the TEST ENVIRONMENT's rather than the record's, and both are filtered.
    # The tree is dirty in a test run, and a smoke result is allowed to be. And `host` is
    # `platform.node()`, which on a machine behind an institutional VPN is a fully-qualified
    # domain name -- flagged since instruction 104 section 4, correctly: such a record must not be
    # committed, and a `tmp_path` record is not committed. Everything else stays exact, and the
    # host limb has its own cases in `tests/test_record_secret_guard.py`, including one over the
    # whole committed corpus. Filtered on the finding's own words, not on the field's name, so a
    # future limb over `host` would still have to be looked at.
    problems = [c for c in check_record(rec) if "fully-qualified domain name" not in c]
    assert problems == ["git_dirty=true (not allowed for final runs)"] or problems == []
    m = rec["metrics"]
    for key in ("distance_mean", "log_reward_mean", "distance_ratio_to_start",
                "val_end_point_relative", "plan_seconds_median", "n_episodes"):
        assert key in m, key
    # `tab:collapse`'s three columns (instruction 034 section 3). A FULL run has to carry them,
    # not only a `--phase1-only` one: the four external baselines train their own phase 1 inside a
    # full run and never appear in a sweep (D-67), so without this the comparative audit could
    # only ever hold our own five rows -- the one shape an audit must not have.
    for key in ("val_effective_rank", "val_decoder_r2", "val_decoder_r2_rollout",
                "val_target_effective_rank"):
        assert key in m, f"{key} missing from a full run; tab:collapse reads it"
    assert m["n_episodes"] == 2
    assert "success_rate" not in m          # no tau until ESC-003 is answered
    assert "optimality_gap_log" not in m    # and no expert reward
    assert all(isinstance(v, (int, float)) for v in m.values()), \
        [k for k, v in m.items() if not isinstance(v, (int, float))]
    assert len(rec["extra"]["per_episode"]["distance"]) == 2
    assert rec["config"]["task"]["n_genes"] == 60


@requires_sergio
def test_the_two_execution_rules_give_two_result_files(data_root, tmp_path):
    """Rule B is a different method row (`tab:grn` lists LF-GFN (S) and (B) separately)."""
    run_one("lf_gfn", data_root, tmp_path)
    rec_b = run_one("lf_gfn", data_root, tmp_path, "--rule", "B")
    assert (tmp_path / "_smoke/e2e/GRN-60/lf_gfn/seed_0.json").is_file()
    assert (tmp_path / "_smoke/e2e/GRN-60/lf_gfn_ruleB/seed_0.json").is_file()
    assert rec_b["extra"]["rule"] == "B"


@requires_sergio
def test_the_diagnostics_are_opt_in_and_land_in_extra(data_root, tmp_path):
    rec = run_one("lf_shoot", data_root, tmp_path, "--replay-target", "--oracle-shoot", "4")
    assert rec["metrics"]["diagnostic_oracle_shoot_k"] == 4
    assert "log_reward_target_replay_mean" in rec["metrics"]
    assert len(rec["extra"]["diagnostic_oracle_shoot"]["distance"]) == 2
    plain = run_one("lf_shoot", data_root, tmp_path / "plain")
    assert "log_reward_target_replay_mean" not in plain["metrics"]
    assert "diagnostic_oracle_shoot" not in plain["extra"]


@requires_sergio
def test_phase_2_is_identical_on_a_cache_hit_and_a_cache_miss(data_root, tmp_path):
    """VERIFY report 019's blocking issue: sharing a world model must not change the result.

    Phase 1's training advances the global torch RNG and a cache hit advances nothing, so before
    `run.py` re-seeded phase 2 the planner was initialised from a different stream on the two
    paths. VERIFY measured LF-GFN's `distance_mean` at 19.917 when it trained its own world model
    and 21.093 when it loaded the identical weights, each exactly reproducible -- so a final
    number depended on which method reached the node first. LF-GFN because it is the method whose
    phase 2 is a training loop; CEM draws from its own generator and never showed the bug.

    `device=cpu` because this test is about bits and MPS phase 1 is not bit-reproducible (BUILD
    report 020 3.3, about 1e-7 relative). The two runs write to separate results roots so that
    neither can read the other's record, and share one cache directory so the second one hits.
    """
    cache = tmp_path / "cache"
    miss = run_one("lf_gfn", data_root, tmp_path / "miss", "--wm-cache", str(cache), "device=cpu")
    hit = run_one("lf_gfn", data_root, tmp_path / "hit", "--wm-cache", str(cache), "device=cpu")

    # Without this the test could pass by taking the same path twice.
    assert miss["extra"]["world_model_cache"]["hit"] is False
    assert hit["extra"]["world_model_cache"]["hit"] is True
    assert miss["extra"]["world_model_cache"]["key"] == hit["extra"]["world_model_cache"]["key"]
    assert hit["extra"]["world_model_cache"]["trained_by"] == "lf_gfn"

    # Everything but the clock. `plan_call_flops` is a count, so it stays in.
    compared = [k for k, v in miss["metrics"].items()
                if isinstance(v, (int, float)) and "seconds" not in k]
    assert "distance_mean" in compared and "tb_loss_final" in compared, compared
    differ = {k: (miss["metrics"][k], hit["metrics"][k]) for k in compared
              if hit["metrics"][k] != miss["metrics"][k]}
    assert differ == {}, differ

    # The per-episode arrays and the phase-2 series, which are where a one-bit difference in the
    # planner's initialisation would show up first.
    assert hit["extra"]["per_episode"] == miss["extra"]["per_episode"]
    assert hit["extra"]["phase2_curves"] == miss["extra"]["phase2_curves"]


@requires_sergio
def test_phase_1_only_writes_the_world_model_metrics_and_builds_no_planner(data_root, tmp_path):
    """The world-model sweep of instruction 013.

    `--phase1-only` is what makes "tuned on the world model's own validation objective, never on a
    planner's reward" structural rather than promised: the record it writes holds no planner metric
    at all, so no selection rule can reach for one by accident. It must also produce the *same*
    world model as a full run, or the sweep would be tuning something the final runs do not use --
    which is checked here against the cache key and the validation loss together.
    """
    # `device=cpu` on both: phase 1 is bit-reproducible on CPU and is **not** on MPS, where this
    # comparison came out 0.890153829052508 against 0.8901538850187678 -- a 6e-8 relative gap, the
    # same order as the MPS non-determinism already recorded. Pinning the device is what makes the
    # equality below a statement about the two code paths rather than about the backend.
    full = run_one("lf_gfn", data_root, tmp_path / "full", "--no-wm-cache", "device=cpu")

    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
         "--method", "lf_gfn", "--seed", "0", "--smoke", "--phase1-only", "--wm-steps", "20",
         "--data-root", str(data_root), "--results-root", str(tmp_path / "p1"),
         "--no-wm-cache", *TASK, "device=cpu"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    rec = json.loads((tmp_path / "p1" / "_smoke/e2e/GRN-60/lf_gfn/seed_0.json").read_text())

    m = rec["metrics"]
    assert rec["extra"]["phase1_only"] is True
    # the same world model, to the last bit: the sweep tunes what the final runs will load
    assert m["val_end_point_relative"] == full["metrics"]["val_end_point_relative"]
    assert m["train_end_point_relative"] == full["metrics"]["train_end_point_relative"]
    assert m["wm_steps"] == full["metrics"]["wm_steps"] == 20
    # The validity floor screens on these, and it screens the WHOLE sweep, so every phase-1 record
    # has to carry them -- a record without them is ineligible by definition (instruction 018
    # section 4, item 2, and `latent_floor_violations`). Asserted on a real run rather than on a
    # fixture, because the fixtures fill the block in themselves and would not notice the runner
    # failing to write it.
    for required in ("val_effective_rank", "val_target_effective_rank", "val_decoder_r2",
                     "val_latent_dim", "val_per_dim_std_min", "val_per_dim_std_median",
                     "val_per_dim_std_max", "val_target_var", "val_target_sq_norm"):
        assert required in m, f"{required} is missing from a phase-1 record"
    assert m["val_latent_dim"] == len(rec["extra"]["val_per_dim_std"])
    assert 1.0 <= m["val_effective_rank"] <= m["val_latent_dim"] + 1e-9
    # the record carries both denominators, so an offset-driven selection stays visible after the
    # fact: this is the comparison that identified the withdrawn configuration 3
    assert m["val_target_var"] <= m["val_target_sq_norm"] + 1e-9
    # and not one planner or evaluation number, so none can be selected on
    for forbidden in ("distance_mean", "log_reward_mean", "tb_loss_final", "log_z_final",
                      "plan_seconds_median", "n_episodes", "phase2_seconds", "eval_seconds"):
        assert forbidden not in m, f"{forbidden} reached a phase-1-only record"
    assert "per_episode" not in rec["extra"] and "phase2_curves" not in rec["extra"]



def _minimal_selection(results_root: Path) -> None:
    """The phase-1 selection a planner sweep now requires (instruction 015 4).

    Configuration 0 at seed 100 with no overrides, so the resolved world model is the method
    config's own and these tests stay about the episode set rather than about phase 1. They run
    with `--no-wm-cache`, so they also pass `--allow-wm-train-on-planner-sweep`: what the cache
    wiring does is checked by its own tests below, on a real cache.
    """
    from latentflow.utils.selected_wm import selected_path
    path = selected_path(results_root / "_smoke", "e2e", "GRN-60")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "experiment": "e2e", "task": "grn500", "method": "world_model",
        "metric": "val_end_point_relative", "selected_config_index": 0, "selected_seed": 100,
        "selected_value": 0.0, "overrides": [],
        # Instruction 018 section 4: a selection written before the validity floor is refused.
        "validity_floor": {"rank_fraction": 0.1, "r2_floor": 0.5, "winner_effective_rank": 40.0,
                           "winner_decoder_r2": 0.8, "winner_latent_dim": 128,
                           "n_eligible": 20, "n_rejected": 0, "rejected": []},
    }, indent=2, sort_keys=True) + "\n")


def _tuning_run(data_root: Path, results_root: Path, *extra: str) -> dict:
    """Configuration 0 of a tuning sweep: seed 100, half budget, validation episode set."""
    _minimal_selection(results_root)
    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
         "--method", "lf_gfn", "--seed", "100", "--smoke", "--wm-steps", "20", "--tb-steps", "10",
         "--data-root", str(data_root), "--results-root", str(results_root), "--no-wm-cache",
         # the fixture generates graph seed 0 only, and what is under test is which EPISODE set a
         # tuning run draws from, not which graph its data comes from. Pinning the tuning data
         # seed to 0 also means the two runs below share a graph and a start-state pool, so the
         # targets they produce differ because of the episode seed and nothing else.
         # before the positional overrides: argparse cannot resume collecting a `nargs="*"`
         # positional once an optional flag interrupts it
         "--allow-wm-train-on-planner-sweep",
         "tune.config_index=0", "tune.data_seed=0", "protocol.validation_episodes=2",
         *extra, *TASK,
         "timing.timed_calls=5", "timing.warmup_calls=2", "device=cpu"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    path = results_root / "_smoke/e2e/GRN-60/lf_gfn/seed_100.json"
    assert path.is_file(), out.stdout[-2000:]
    return json.loads(path.read_text())


@requires_sergio
def test_a_tuning_run_is_scored_on_the_validation_episode_set_not_the_test_one(data_root,
                                                                              tmp_path):
    """ESC-008 / instruction 014, the part that matters most: which episodes selection sees.

    A planner configuration chosen on the episodes it is later reported on is chosen on the test
    set. So a tuning run must draw its episodes and its target from `protocol.validation_seed`,
    and a final run must still draw them from `eval_seed`. Both halves are checked, because a
    change that pointed BOTH at the validation seed would satisfy the first on its own and would
    silently replace the paper's test set.
    """
    from latentflow.utils.config import load_config
    from latentflow.utils.tuning import PLANNER_SELECTION_METRIC, PLANNER_SELECTION_TIEBREAK
    cfg = load_config(ROOT / "configs/base.yaml", ROOT / "configs/methods/lf_gfn.yaml",
                      ROOT / "configs/tasks/grn500.yaml", overrides=["seed=0"])
    validation_seed = int(cfg["protocol"]["validation_seed"])
    eval_seed = int(cfg["eval_seed"])

    tuned = _tuning_run(data_root, tmp_path / "tune")
    tune = tuned["extra"]["tune"]
    assert tune["episode_set"] == "validation"
    assert tune["episode_seed"] == validation_seed != eval_seed
    # `--smoke` fixes the episode count for a tuning run and a final run alike, so this is the
    # smoke count and not `protocol.validation_episodes`. That the real budget is 50 against the
    # test set's 100 is pinned by
    # tests/test_selection_rule.py::test_the_validation_episode_budget_matches_the_half_budget_tuning_envelope
    # -- a config-level check, because running 50 real episodes here would not be a test.
    assert tune["n_episodes"] == len(tuned["extra"]["per_episode"]["distance"])
    # the rule travels with the record, so a selector cannot apply the world model's direction
    assert tune["selection_metric"] == PLANNER_SELECTION_METRIC
    assert tune["selection_maximise"] is True
    assert tune["selection_tiebreak"] == PLANNER_SELECTION_TIEBREAK

    # the selection keys exist under names that can only mean the validation set
    assert tuned["metrics"]["val_episode_distance_mean"] == tuned["metrics"]["distance_mean"]
    # tau does not exist yet (ESC-003 is closed on the method, not on the number), so
    # `grn_metrics` leaves `success_rate` out and the primary selection key is absent rather
    # than filled with a stand-in. When tau lands, this flips -- and the assertion says so.
    assert ("val_episode_success_rate" in tuned["metrics"]) == (
        "success_rate" in tuned["metrics"])

    # and a final run is still scored on the test episodes, with no validation key at all
    final = run_one("lf_gfn", data_root, tmp_path / "final", "--no-wm-cache", "device=cpu")
    assert "tune" not in final["extra"]
    assert "val_episode_distance_mean" not in final["metrics"]


@requires_sergio
def test_the_validation_and_test_episode_sets_do_not_share_a_target(data_root, tmp_path):
    """Disjoint seeds are only half of it: the two sets must actually differ.

    If they coincided, every planner configuration would be selected on the exact episodes it is
    reported on while every seed, every field and every log still read correctly.
    """
    tuned = _tuning_run(data_root, tmp_path / "tune")
    final = run_one("lf_gfn", data_root, tmp_path / "final", "--no-wm-cache", "device=cpu")
    assert tuned["extra"]["target_plan"] != final["extra"]["target_plan"]


# ------------------------------------------------------- tau and R* reach the metrics (ESC-009)
def _write_calibration(results_root: Path, tau: float, r_star: float) -> Path:
    """A calibration record where a `--smoke` run will look for it.

    `run.py` reads `<results_root>/_smoke/grn500-oracle/<task>/calibration/seed_0.json` on a smoke
    run, so a smoke run finds nothing unless a calibration was written into `_smoke` on purpose.
    That is deliberate: it keeps a real calibration from leaking into smoke runs and the reverse.
    """
    from latentflow.eval.calibration import CALIBRATION_METHOD
    from latentflow.utils.results import save_result
    return save_result(results_root / "_smoke", "grn500-oracle", "GRN-60", CALIBRATION_METHOD, 0,
                       {"tau": tau, "R_star": r_star, "n_episodes": 7},
                       {"seeds": [0, 1]}, "cpu", 0.0, {"tau_per_seed": [tau, tau]})


@requires_sergio
def test_without_a_calibration_success_rate_and_the_gap_stay_absent(data_root, tmp_path):
    """ESC-009's state, asserted at the level that matters: the record, not the function.

    A stand-in tau anywhere in the wiring would show up here as a `success_rate` key, and every
    downstream table would then carry a number no expert produced.
    """
    record = run_one("lf_gfn", data_root, tmp_path / "none", "--no-wm-cache", "device=cpu")
    assert "success_rate" not in record["metrics"]
    assert "tau" not in record["metrics"]
    assert "optimality_gap_log" not in record["metrics"]
    assert record["extra"]["calibration"] is None


@requires_sergio
def test_a_calibration_record_puts_tau_and_the_gap_into_the_metrics(data_root, tmp_path):
    """The other half: once the greedy oracle has run, the same run reports SR and the gap."""
    results_root = tmp_path / "with"
    # a threshold above any distance this tiny task produces, so SR is 1.0 and the assertion is
    # about the wiring rather than about how well a 20-step smoke planner does
    _write_calibration(results_root, tau=1e9, r_star=-5.0)
    record = run_one("lf_gfn", data_root, results_root, "--no-wm-cache", "device=cpu")
    metrics = record["metrics"]
    assert metrics["tau"] == 1e9
    assert metrics["success_rate"] == 1.0
    assert "optimality_gap_log" in metrics
    # and the record says which calibration it was scored under
    calibration = record["extra"]["calibration"]
    assert calibration["tau"] == 1e9
    assert calibration["r_star"] == -5.0
    assert calibration["n_episodes"] == 7
    assert calibration["seeds"] == [0, 1]
    assert calibration["experiment"] == "grn500-oracle"


@requires_sergio
def test_a_tuning_run_selects_on_success_rate_once_tau_exists(data_root, tmp_path):
    """The flip the ESC-008 test predicts: with tau present, the planner's selection key appears.

    This is what unblocks `select_config.py`'s refusal, and it is the one place where the two
    halves of instruction 015 section 1 meet.
    """
    results_root = tmp_path / "tune_tau"
    _write_calibration(results_root, tau=1e9, r_star=-5.0)
    tuned = _tuning_run(data_root, results_root)
    assert tuned["metrics"]["val_episode_success_rate"] == tuned["metrics"]["success_rate"] == 1.0
    assert tuned["extra"]["tune"]["selection_metric"] == "val_episode_success_rate"


# ------------------------------- a planner sweep reuses the selected world model (instr. 015 4)
def _phase1_run(data_root: Path, results_root: Path, wm_cache: Path, index: int = 0) -> dict:
    """One configuration of the `--phase1-only` world-model sweep, written to a shared cache."""
    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
         "--method", "world_model", "--seed", str(100 + index), "--smoke", "--wm-steps", "20",
         "--phase1-only", "--data-root", str(data_root), "--results-root", str(results_root),
         "--wm-cache", str(wm_cache), f"tune.config_index={index}", "tune.data_seed=0",
         *TASK, "device=cpu"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    path = results_root / f"_smoke/e2e/GRN-60/world_model/seed_{100 + index}.json"
    assert path.is_file(), out.stdout[-2000:]
    return json.loads(path.read_text())


def _write_selection(results_root: Path, phase1: dict) -> Path:
    """`selected.json` exactly as `scripts/select_config.py` writes it, for the run above."""
    from latentflow.utils.selected_wm import selected_path
    from latentflow.utils.tuning import config_overrides
    tune = phase1["extra"]["tune"]
    path = selected_path(results_root / "_smoke", "e2e", "GRN-60")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "experiment": "e2e", "task": "grn500", "method": "world_model",
        "metric": "val_end_point_relative", "selected_config_index": tune["config_index"],
        "selected_seed": phase1["seed"],
        "selected_value": phase1["metrics"].get("val_end_point_relative", 0.0),
        "overrides": config_overrides(tune["chosen"]),
        # Taken from the phase-1 record this selection is of, rather than invented, so that the
        # fixture is what `scripts/select_config.py` would really have written for that run
        # (instruction 018 section 4).
        "validity_floor": {
            "rank_fraction": 0.1, "r2_floor": 0.5,
            "winner_effective_rank": phase1["metrics"].get("val_effective_rank"),
            "winner_decoder_r2": phase1["metrics"].get("val_decoder_r2"),
            "winner_latent_dim": phase1["metrics"].get("val_latent_dim"),
            "n_eligible": 1, "n_rejected": 0, "rejected": []},
    }, indent=2, sort_keys=True) + "\n")
    return path


def _planner_sweep(data_root: Path, results_root: Path, wm_cache: Path, index: int,
                   *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
         "--method", "lf_gfn", "--seed", str(100 + index), "--smoke", "--wm-steps", "20",
         "--tb-steps", "10", "--data-root", str(data_root), "--results-root", str(results_root),
         "--wm-cache", str(wm_cache), f"tune.config_index={index}", "tune.data_seed=0",
         "protocol.validation_episodes=2", *extra, *TASK,
         "timing.timed_calls=5", "timing.warmup_calls=2", "device=cpu"],
        cwd=ROOT, capture_output=True, text=True, check=False)


@requires_sergio
def test_a_planner_sweep_refuses_to_run_without_the_phase1_selection(data_root, tmp_path):
    """The gate itself: no selected.json, no planner sweep."""
    out = _planner_sweep(data_root, tmp_path / "r", tmp_path / "cache", 1)
    assert out.returncode != 0
    assert "--phase1-only sweep selected" in out.stdout + out.stderr


@requires_sergio
def test_a_planner_sweep_refuses_a_hand_typed_world_model_override(data_root, tmp_path):
    results_root = tmp_path / "r"
    cache = tmp_path / "cache"
    _write_selection(results_root, _phase1_run(data_root, results_root, cache))
    out = _planner_sweep(data_root, results_root, cache, 1, "world_model.ema=0.9")
    assert out.returncode != 0
    assert "may not set the world model by hand" in out.stdout + out.stderr


@requires_sergio
def test_every_planner_configuration_hits_the_selected_world_models_cache_key(data_root,
                                                                             tmp_path):
    """Instruction 015 4, the test it asks for by name.

    Configurations 1 and 2 run at seeds 101 and 102. If either of those seeds reached the
    world-model cache key, the two would hold different keys, both would miss, and each planner
    would be scored on a world model trained for it alone -- 20 trainings where the budget has 0.
    So: one key, shared with the phase-1 run, and a hit on both.
    """
    results_root = tmp_path / "r"
    cache = tmp_path / "cache"
    phase1 = _phase1_run(data_root, results_root, cache)
    assert phase1["extra"]["world_model_cache"]["hit"] is False      # it trained the model
    phase1_key = phase1["extra"]["world_model_cache"]["key"]
    _write_selection(results_root, phase1)

    records = []
    for index in (1, 2):
        out = _planner_sweep(data_root, results_root, cache, index)
        assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
        path = results_root / f"_smoke/e2e/GRN-60/lf_gfn/seed_{100 + index}.json"
        assert path.is_file(), out.stdout[-2000:]
        records.append(json.loads(path.read_text()))

    keys = {r["extra"]["world_model_cache"]["key"] for r in records}
    assert keys == {phase1_key}, "a planner configuration's own seed reached the cache key"
    assert all(r["extra"]["world_model_cache"]["hit"] for r in records), "phase 1 was retrained"
    # the seed in the key is the selected model's, not the configuration's own 100+j
    for index, record in zip((1, 2), records, strict=True):
        assert record["seed"] == 100 + index
        assert record["extra"]["world_model_cache"]["spec"]["seed"] == 100
        selection = record["extra"]["tune"]["world_model_selection"]
        assert (selection["config_index"], selection["seed"]) == (0, 100)


# --------------------------------------------------------------- the chained run (instruction 016 3)
# `tests/test_checkpoint_resume.py` proves the training loops resume bit-exactly when they are
# called directly. This proves the same thing through the CLI, with a real signal and a real
# process boundary -- which is the only way the Fir chain will ever use it. The GPU queue starts a
# 10-minute job in about 15 minutes and a 2-hour job in 14 hours (ESC-011), so a 10-seed phase 1 at
# 1.373 GPU-h/seed has to be cut into short jobs; a job that is killed at its time limit must leave
# the next one able to carry on from the step it reached.
CHAIN_STEPS = 400          # long enough that the signal lands mid-training, short enough for CI
CHAIN_EVERY = 50


def _chain_cmd(data_root: Path, results_root: Path, state: Path) -> list:
    # `--no-wm-cache`, deliberately. The chain must be shown to work with the cache off, both
    # because that is the configuration VERIFY report 031 note 2 found broken and because a shared
    # cache would make the comparison below vacuous: the link that finishes phase 1 would cache it,
    # and the "uninterrupted" run compared against the chain would then load those very weights
    # instead of training its own, so the metrics would agree whether or not resumption works.
    # With the cache off there is nothing to share, and the only route from the first link to the
    # second is the checkpoint -- which is the claim.
    return [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
            "--method", "lf_gfn", "--seed", "0", "--smoke", "--wm-steps", str(CHAIN_STEPS),
            "--tb-steps", "10", "--episodes", "2", "--data-root", str(data_root),
            "--results-root", str(results_root), "--no-wm-cache", "--skip-if-done",
            "--checkpoint-dir", str(state), "--checkpoint-every", str(CHAIN_EVERY),
            *TASK, "timing.timed_calls=5", "timing.warmup_calls=2", "device=cpu"]


@requires_sergio
def test_a_run_killed_mid_phase_1_resumes_and_lands_on_the_same_numbers(data_root, tmp_path):
    """Kill phase 1 with SIGUSR1, let the next job finish it, and compare against one process.

    The record the chain writes has to be the record the uninterrupted run would have written --
    not merely a valid one. `distance_mean` and `log_reward_mean` come from the planner, which is
    initialised from the stream phase 1 leaves behind, so they move if the resumed run's RNG state
    is off by a single draw; `val_end_point_relative` moves if the weights are off at all. Equality
    of all three is the claim, and `device=cpu` is what makes equality exact (BUILD report 020
    3.3: MPS phase 1 is reproducible only to about 1e-7).

    The first job writes no record on purpose: it produced no result, and a `results/` tree where
    an interrupted job leaves a half-trained row would be worse than one where it leaves nothing.
    """
    import os
    import signal
    import time

    state = tmp_path / "state"
    chained_root = tmp_path / "chained"
    proc = subprocess.Popen(_chain_cmd(data_root, chained_root, state),
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    saved = state / "phase1" / "training_state.pt"
    deadline = time.time() + 300
    while not saved.is_file() and proc.poll() is None and time.time() < deadline:
        time.sleep(0.01)
    assert saved.is_file(), "no checkpoint appeared; phase 1 finished before the signal"
    os.kill(proc.pid, signal.SIGUSR1)           # what Slurm's --signal=B:USR1@60 sends
    first_out, first_err = proc.communicate(timeout=300)
    assert proc.returncode == 0, first_out[-3000:] + first_err[-3000:]
    assert "stopped at step" in first_out, first_out[-2000:]
    assert not list(chained_root.rglob("seed_*.json")), "an interrupted job wrote a record"
    assert saved.is_file(), "the stopped job did not leave its state behind"

    second = subprocess.run(_chain_cmd(data_root, chained_root, state),
                            cwd=ROOT, capture_output=True, text=True, check=False)
    assert second.returncode == 0, second.stdout[-3000:] + second.stderr[-3000:]
    # Cleared by run.py once the RECORD exists, not by phase 1 when it finishes (instruction 016
    # s7): until the record is written that state is the only thing between a killed link and an
    # hour of retraining.
    assert not saved.exists(), "a finished run left a checkpoint behind for the next one to find"
    chained = json.loads((chained_root / "_smoke/e2e/GRN-60/lf_gfn/seed_0.json").read_text())

    whole = subprocess.run(_chain_cmd(data_root, tmp_path / "whole", tmp_path / "unused"),
                           cwd=ROOT, capture_output=True, text=True, check=False)
    assert whole.returncode == 0, whole.stdout[-3000:] + whole.stderr[-3000:]
    plain = json.loads((tmp_path / "whole/_smoke/e2e/GRN-60/lf_gfn/seed_0.json").read_text())

    for key in ("val_end_point_relative", "distance_mean", "log_reward_mean"):
        assert chained["metrics"][key] == plain["metrics"][key], key

    # The trailing links. A chain is submitted with a link count that is an upper bound, so the
    # links after the one that finished must cost seconds and leave the record alone -- not
    # retrain the seed and overwrite it with a record carrying a later timestamp.
    trailing = subprocess.run(_chain_cmd(data_root, chained_root, state),
                              cwd=ROOT, capture_output=True, text=True, check=False)
    assert trailing.returncode == 0, trailing.stdout[-3000:] + trailing.stderr[-3000:]
    assert "already done" in trailing.stdout, trailing.stdout[-2000:]
    again = json.loads((chained_root / "_smoke/e2e/GRN-60/lf_gfn/seed_0.json").read_text())
    assert again == chained, "a trailing link rewrote a finished record"


@requires_sergio
def test_a_prepared_graph_is_used_and_changes_no_number(data_root, tmp_path):
    """Moving the 75 s of CPU work out of the GPU job must not move a single result.

    `scripts/prepare_graph.py` and `run.py` have to agree on the cache key, which they only do if
    both build the specification from the resolved task -- hence the same overrides are passed to
    both here. The comparison is against a run that built its own graph: a prepared graph that
    gave even slightly different numbers would be a silent fork in the results, visible only as a
    `graph_cache.hit` flag nobody reads.
    """
    cache = tmp_path / "graphs"
    prep = subprocess.run(
        [sys.executable, "scripts/prepare_graph.py", "--task", "grn500", "--seed", "0",
         "--graph-cache", str(cache), *TASK],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert prep.returncode == 0, prep.stdout[-2000:] + prep.stderr[-3000:]
    assert len(list(cache.rglob("*.npz"))) == 1, prep.stdout

    miss = run_one("lf_gfn", data_root, tmp_path / "miss",
                   "--no-wm-cache", "--no-graph-cache", "device=cpu")
    hit = run_one("lf_gfn", data_root, tmp_path / "hit",
                  "--no-wm-cache", "--graph-cache", str(cache), "device=cpu")
    assert miss["extra"]["graph_cache"]["hit"] is False
    assert hit["extra"]["graph_cache"]["hit"] is True
    assert hit["extra"]["graph_cache"]["key"] == miss["extra"]["graph_cache"]["key"], \
        "the prepared graph and the run's own graph are not the same specification"
    for key in ("val_end_point_relative", "distance_mean", "log_reward_mean",
                "distance_ratio_to_start"):
        assert hit["metrics"][key] == miss["metrics"][key], key


@requires_sergio
def test_two_tuning_configurations_do_not_share_a_checkpoint_directory(data_root, tmp_path):
    """The world-model sweep is 20 configurations of one method, now released as 20 chains.

    Both links of two different configurations would hit `--checkpoint-dir` with the same
    experiment, task, method and step count, and phase 1 of a sweep configuration looks exactly
    like phase 1 of any other -- so a shared directory would have one configuration resuming the
    other's weights with nothing to notice it. The configuration index is in the directory name,
    and in the spec, so even a hand-made collision fails loudly.
    """
    state = tmp_path / "state"
    for index in (1, 2):
        out = subprocess.run(
            [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
             "--method", "lf_gfn", "--seed", str(100 + index), "--smoke", "--phase1-only",
             "--wm-steps", "4", "--episodes", "1", "--data-root", str(data_root),
             "--results-root", str(tmp_path / "res"), "--no-wm-cache",
             "--checkpoint-dir", str(state), "--checkpoint-every", "2",
             f"tune.config_index={index}", "tune.data_seed=0",
             *TASK, "timing.timed_calls=2", "timing.warmup_calls=1", "device=cpu"],
            cwd=ROOT, capture_output=True, text=True, check=False)
        assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
        assert f"cfg{index}" in out.stdout, out.stdout[-2000:]
    # a finished run clears its own state, so what is checked is that the two paths differ
    assert {p.name for p in state.iterdir()} == {"cfg1", "cfg2"}


@requires_sergio
def test_a_link_with_no_time_for_the_episodes_stops_after_phase_1(data_root, tmp_path):
    """The thrash a chain falls into the moment phase 1 ends, and the line that prevents it.

    Phase 2 resumes; the 100-episode evaluation does not, and a completed phase-2 training clears
    its own checkpoint. So a ten-minute link that starts the episodes with eight minutes left
    spends its GPU, produces nothing, and hands the next link exactly the same job -- forever. The
    link must instead stop once phase 1 is cached, which costs nothing because the next link loads
    the world model from the cache.

    `SLURM_JOB_END_TIME` is set to a second from now, which is what a link out of time looks like
    from inside.
    """
    import os
    cache = tmp_path / "wm"
    cmd = [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
           "--method", "lf_gfn", "--seed", "0", "--smoke", "--wm-steps", "6", "--tb-steps", "4",
           "--episodes", "2", "--data-root", str(data_root), "--results-root", str(tmp_path),
           "--wm-cache", str(cache), "--checkpoint-dir", str(tmp_path / "state"),
           "--phase2-reserve", "900", *TASK, "timing.timed_calls=2", "timing.warmup_calls=1",
           "device=cpu"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False,
                         env={**os.environ, "SLURM_JOB_END_TIME": str(int(time.time()) + 1)})
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "stopping here so the next link starts them" in out.stdout, out.stdout[-2000:]
    assert not list(tmp_path.rglob("seed_*.json")), "a link that stopped early wrote a record"
    # what it did do: phase 1, cached, so the next link does not repeat it
    assert list(cache.rglob("*.pt")), "phase 1 was thrown away instead of cached"

    # the next link, with a full slot, finishes the run and reads that cached world model
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    record = json.loads((tmp_path / "_smoke/e2e/GRN-60/lf_gfn/seed_0.json").read_text())
    assert record["extra"]["world_model_cache"]["hit"] is True


@requires_sergio
def test_a_link_killed_in_phase_2_does_not_retrain_phase_1_without_the_cache(data_root, tmp_path):
    """Instruction 016 s7, through the CLI, with the cache off -- the exact case VERIFY 031 saw.

    `--no-wm-cache` used to be the one way to make a chain thrash forever. Phase 1 finished and
    cleared its own state; the finished model lived only in the cache, which was off; so the next
    link found nothing and trained phase 1 again from step 0, and so did every link after it. On an
    H100 those 20,000 steps are 68 minutes, longer than any link's time limit, so the chain could
    never get past phase 1 and would have spent the whole allocation writing no record.

    Phase 1 now keeps its final state until the run's record exists. The observable is the resume
    line: the second link must report `resumed from step N/N` for phase 1 rather than starting it.
    Comparing weights or metrics would prove nothing, because a retrained phase 1 is seeded
    identically and would reach the same numbers -- just an hour later.
    """
    import os
    import signal
    import time

    state = tmp_path / "state"
    results_root = tmp_path / "res"
    wm_steps, tb_steps = 20, 400
    cmd = [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
           "--method", "lf_gfn", "--seed", "0", "--smoke", "--wm-steps", str(wm_steps),
           "--tb-steps", str(tb_steps), "--episodes", "2", "--data-root", str(data_root),
           "--results-root", str(results_root), "--no-wm-cache", "--skip-if-done",
           "--checkpoint-dir", str(state), "--checkpoint-every", "20",
           *TASK, "timing.timed_calls=5", "timing.warmup_calls=2", "device=cpu"]

    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    phase2 = state / "phase2" / "training_state.pt"
    deadline = time.time() + 300
    while not phase2.is_file() and proc.poll() is None and time.time() < deadline:
        time.sleep(0.01)
    assert phase2.is_file(), "phase 2 never checkpointed; the kill would not have landed there"
    os.kill(proc.pid, signal.SIGUSR1)
    first_out, first_err = proc.communicate(timeout=300)
    assert proc.returncode == 0, first_out[-3000:] + first_err[-3000:]
    # phase 2's own wording, which is `train_tb`'s and not `train_world_model`'s -- asserted
    # exactly so that a kill landing in phase 1 instead could not pass this test
    assert "[tb] stopping at step" in first_out, first_out[-2000:]
    assert "phase 2 stopped on signal" in first_out, first_out[-2000:]
    assert not list(results_root.rglob("seed_*.json")), "an interrupted link wrote a record"

    # The point of the whole change: phase 1 is finished AND its state is still there.
    phase1 = state / "phase1" / "training_state.pt"
    assert phase1.is_file(), "phase 1 threw its state away, so the next link must retrain it"

    second = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert second.returncode == 0, second.stdout[-3000:] + second.stderr[-3000:]
    assert f"resumed from step {wm_steps}/{wm_steps}" in second.stdout, second.stdout[-3000:]
    assert list(results_root.rglob("seed_*.json")), "the finishing link wrote no record"
    # and once the record exists the state is a trap, not a safety net, so it goes
    assert not phase1.exists() and not phase2.exists(), \
        "a finished run left its checkpoints behind"


@requires_sergio
def test_a_run_that_requires_a_prepared_graph_refuses_to_build_its_own(data_root, tmp_path):
    """On LUMI a cache miss is not a lost 75 seconds, it is a different problem instance.

    Instruction 017 §2's parity check FAILS: the same seed gives a different `steady_state`,
    `edge_half` and start-state pool on LUMI than on Fir. Every structural array matches, so the
    graph is wired the same way and only the integrated expression differs -- which is precisely
    the kind of difference that would never announce itself in a result. `scripts/run.py` has
    always built the graph itself on a miss, and the cache key carries the commit, so one ordinary
    commit turns every prepared graph into a miss. Silently, on the cluster that must not build.

    The refusal has to come BEFORE the build, or it is a report of what already happened.
    """
    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "e2e-require", "--task", "grn500",
         "--method", "lf_gfn", "--seed", "0", "--smoke", "--wm-steps", "2", "--tb-steps", "2",
         "--episodes", "1", "--data-root", str(data_root),
         "--results-root", str(tmp_path / "results"),
         "--graph-cache", str(tmp_path / "empty-cache"), "--require-graph-cache",
         *TASK, "timing.timed_calls=2", "timing.warmup_calls=1"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode != 0, "a missing prepared graph was allowed to be built here"
    assert "--require-graph-cache" in out.stdout + out.stderr
    assert "prepare_graph.py" in out.stdout + out.stderr, "the refusal does not say how to fix it"
    # before the build: no graph was written, and the run never reached phase 1
    assert not list((tmp_path / "empty-cache").rglob("*.npz")), "it built the graph it refused"
    assert "[run] phase 1" not in out.stdout
    assert not list((tmp_path / "results").rglob("seed_*.json")), "it wrote a record anyway"


def test_requiring_and_disabling_the_graph_cache_is_refused_as_a_contradiction(tmp_path):
    """Together they would pass the check and then build anyway -- the exact outcome prevented."""
    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "e2e-contra", "--task", "grn500",
         "--method", "lf_gfn", "--seed", "0", "--smoke", "--require-graph-cache",
         "--no-graph-cache", "--results-root", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 2, out.stdout[-1500:] + out.stderr[-1500:]
    assert "opposite things" in out.stderr


@requires_sergio
def test_rank_fidelity_scores_the_reference_plans_through_the_real_cli(data_root, tmp_path):
    """ESC-014 §1 item 2 end to end: reference record in, `rank_*` metrics out.

    The wiring this checks is the join between two scripts. `scripts/esc014_references.py` writes
    the plans and their true distances; `scripts/run.py --rank-fidelity` rebuilds the target and
    the episodes from its own graph and scores those plans under its own world model. Each half has
    unit tests; what no unit test covers is that the halves agree about which episodes they are
    talking about, which is exactly the failure that would produce a full, well-formed, meaningless
    table.
    """
    results_root = tmp_path / "r"
    refs = subprocess.run(
        [sys.executable, "scripts/esc014_references.py", "--task", "grn500", "--seed", "0",
         "--episodes", "2", "--draws", "3", "--results-root", str(results_root),
         "--experiment", "refs", *TASK, "protocol.validation_episodes=2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert refs.returncode == 0, refs.stdout[-3000:] + refs.stderr[-3000:]
    record = results_root / "refs/GRN-60/references/seed_0.json"
    assert record.is_file(), refs.stdout[-2000:]

    stored = json.loads(record.read_text())["extra"]["per_episode"]
    assert len(stored["plans"]) == 2 and len(stored["plans"][0]) == 3

    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "rankfid", "--task", "grn500",
         "--method", "world_model", "--seed", "0", "--smoke", "--wm-steps", "20",
         "--phase1-only", "--rank-fidelity", str(record),
         "--data-root", str(data_root), "--results-root", str(results_root),
         *TASK, "protocol.validation_episodes=2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-3000:]

    written = json.loads((results_root / "_smoke/rankfid/GRN-60/world_model/seed_0.json").read_text())
    m = written["metrics"]
    assert m["rank_n_episodes"] == 2
    assert m["rank_n_plans_per_episode"] == 3
    assert -1.0 <= m["rank_spearman_mean"] <= 1.0 or m["rank_spearman_mean"] != m["rank_spearman_mean"]
    assert m["rank_top1_regret_mean"] >= 0.0
    assert m["rank_top1_true_rank_under_random_choice"] == 1.0          # (3 - 1) / 2
    per = written["extra"]["rank_fidelity"]
    assert per["n_episodes_scored"] == 2
    assert len(per["per_episode"]) == 2
    # the start-distance agreement check must have actually run and passed
    assert "start distances agree" in out.stdout


@requires_sergio
def test_rank_fidelity_scores_a_POOLED_reference_record_through_the_real_cli(data_root, tmp_path):
    """The path the 256-draw measurement actually takes, which the test above does not cover.

    That measurement is sharded across chunks of episodes -- 256 draws is ~22 CPU-minutes per
    episode -- so the file `--rank-fidelity` is pointed at is written by `--pool`, not by a single
    reference run. A pooling that carried the summary rows and dropped the drawn plans produces a
    record that looks complete and refuses at the far end with "carries no stored plans", hours
    after the array finished. Two chunks here, reassembled, then scored.
    """
    results_root = tmp_path / "rp"
    for start in (0, 1):
        refs = subprocess.run(
            [sys.executable, "scripts/esc014_references.py", "--task", "grn500", "--seed", "0",
             "--episodes", "2", "--draws", "3", "--episode-start", str(start),
             "--episode-count", "1", "--results-root", str(results_root),
             "--experiment", "refsp", *TASK, "protocol.validation_episodes=2"],
            cwd=ROOT, capture_output=True, text=True, check=False)
        assert refs.returncode == 0, refs.stdout[-3000:] + refs.stderr[-3000:]

    shards = sorted((results_root / "refsp/GRN-60/references").glob("shard_*.json"))
    assert len(shards) == 2, [p.name for p in shards]

    pooled_run = subprocess.run(
        [sys.executable, "scripts/esc014_references.py", "--task", "grn500", "--seed", "0",
         "--episodes", "2", "--pool", "--results-root", str(results_root),
         "--experiment", "refsp", *TASK, "protocol.validation_episodes=2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert pooled_run.returncode == 0, pooled_run.stdout[-3000:] + pooled_run.stderr[-3000:]

    pooled = results_root / "refsp/GRN-60/references/seed_0.json"
    assert pooled.is_file(), pooled_run.stdout[-2000:]
    stored = json.loads(pooled.read_text())["extra"]["per_episode"]
    assert len(stored["plans"]) == 2 and len(stored["plans"][0]) == 3
    assert len(stored["distances"]) == 2 and len(stored["distances"][0]) == 3

    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "rankfidp", "--task", "grn500",
         "--method", "world_model", "--seed", "0", "--smoke", "--wm-steps", "20",
         "--phase1-only", "--rank-fidelity", str(pooled),
         "--data-root", str(data_root), "--results-root", str(results_root),
         *TASK, "protocol.validation_episodes=2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-3000:]

    written = json.loads(
        (results_root / "_smoke/rankfidp/GRN-60/world_model/seed_0.json").read_text())
    m = written["metrics"]
    assert m["rank_n_episodes"] == 2
    assert m["rank_n_plans_per_episode"] == 3
    assert "start distances agree" in out.stdout


@requires_sergio
def test_rank_fidelity_refuses_a_record_from_another_seed_through_the_real_cli(data_root, tmp_path):
    """The guard, exercised the way a tired operator would trip it: wrong seed on the command."""
    results_root = tmp_path / "r2"
    refs = subprocess.run(
        [sys.executable, "scripts/esc014_references.py", "--task", "grn500", "--seed", "1",
         "--episodes", "2", "--draws", "2", "--results-root", str(results_root),
         "--experiment", "refs", *TASK, "protocol.validation_episodes=2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert refs.returncode == 0, refs.stdout[-2000:] + refs.stderr[-2000:]

    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "rankfid2", "--task", "grn500",
         "--method", "world_model", "--seed", "0", "--smoke", "--wm-steps", "20",
         "--phase1-only", "--rank-fidelity",
         str(results_root / "refs/GRN-60/references/seed_1.json"),
         "--data-root", str(data_root), "--results-root", str(results_root),
         *TASK, "protocol.validation_episodes=2"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode != 0
    assert "graph seed 1" in out.stdout + out.stderr
