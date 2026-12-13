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
@pytest.mark.parametrize("method", ["lf_gfn", "lf_cem", "lf_shoot"])
def test_a_whole_run_writes_a_result_with_full_provenance(method, data_root, tmp_path):
    rec = run_one(method, data_root, tmp_path)
    assert all(f in rec for f in REQUIRED_FIELDS)
    # the tree is dirty in a test run, and a smoke result is allowed to be
    assert check_record(rec) == ["git_dirty=true (not allowed for final runs)"] or \
           check_record(rec) == []
    m = rec["metrics"]
    for key in ("distance_mean", "log_reward_mean", "distance_ratio_to_start",
                "val_end_point_relative", "plan_seconds_median", "n_episodes"):
        assert key in m, key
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
    # and not one planner or evaluation number, so none can be selected on
    for forbidden in ("distance_mean", "log_reward_mean", "tb_loss_final", "log_z_final",
                      "plan_seconds_median", "n_episodes", "phase2_seconds", "eval_seconds"):
        assert forbidden not in m, f"{forbidden} reached a phase-1-only record"
    assert "per_episode" not in rec["extra"] and "phase2_curves" not in rec["extra"]



def _tuning_run(data_root: Path, results_root: Path, *extra: str) -> dict:
    """Configuration 0 of a tuning sweep: seed 100, half budget, validation episode set."""
    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "e2e", "--task", "grn500",
         "--method", "lf_gfn", "--seed", "100", "--smoke", "--wm-steps", "20", "--tb-steps", "10",
         "--data-root", str(data_root), "--results-root", str(results_root), "--no-wm-cache",
         # the fixture generates graph seed 0 only, and what is under test is which EPISODE set a
         # tuning run draws from, not which graph its data comes from. Pinning the tuning data
         # seed to 0 also means the two runs below share a graph and a start-state pool, so the
         # targets they produce differ because of the episode seed and nothing else.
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
