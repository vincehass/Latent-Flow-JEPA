"""The GPU-hour projection in `docs/BUDGET.md` is arithmetic a reader can re-run.

Instruction 017 §3's last bullet asks for the projected GPU-h of every remaining experiment at the
measured LUMI rate. The rule that shapes this script is `prompts/BUILD.md`'s first: never invent,
estimate or copy a number. A projection is not a result, but it is the number the whole GPU plan is
argued from, so the rates come from probe records, the run counts from the same code
`slurm/submit.sh` sizes its arrays with, and the budget shape from `configs/base.yaml`.

These tests are about the ways a projection can be quietly wrong: a rate borrowed from another
method or another task, a dirty record, a run count that disagrees with the array that will be
submitted, and cache hits that are not actually cheaper than the runs that train.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "budget_plan.py"
LF = ("lf_gfn", "lf_gfn_product", "lf_joint", "lf_cem", "lf_shoot")
BASE = ("hwm", "sigreg_wm", "pldm", "latdiff")


def plan(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), "--json", *args],
                          cwd=ROOT, capture_output=True, text=True, check=False)


def test_the_projection_runs_and_reports_the_measured_device():
    out = plan()
    assert out.returncode == 0, out.stderr[-2000:]
    d = json.loads(out.stdout)
    assert "MI250X" in d["device"], "the LUMI probe records are not the ones being read"
    assert d["budget_full"] == {"wm_steps": 20000, "tb_steps": 2000, "episodes": 100}
    assert d["budget_tuning"] == {"wm_steps": 10000, "tb_steps": 1000, "episodes": 50}


def test_a_missing_method_is_refused_rather_than_filled_in_from_another():
    """The H100 probe covers three methods. Reusing LF-GFN's rate for the other six would read as
    a measurement and be an assumption: HWM's evaluation episode is 43 % dearer than LF-GFN's on
    the same hardware, so the per-method differences are larger than the thing being projected."""
    out = plan("--probe-experiment", "g1-gpu-cost-probe")
    assert out.returncode != 0
    assert "will not substitute" in out.stderr


def test_a_task_with_no_probe_of_its_own_is_refused():
    """A Maze2D episode is a 2-D point mass and a GRN-500 episode is a 500-gene Langevin
    integration; evaluation is most of a run. GRN-500's rate says nothing about Maze2D's."""
    out = plan("--task", "maze2d")
    assert out.returncode != 0
    assert "another task's" in out.stderr


def test_the_run_counts_match_the_arrays_that_will_actually_be_submitted():
    """A budget that disagrees with `submit.sh`'s array size is budgeting runs nobody will run.

    `app:common` asks for 20 configurations and a method whose grid holds fewer has fewer --
    LF-Shoot has one (DEV-008, PAPER_TODO 29). Both numbers have to come from the same place.
    """
    d = json.loads(plan().stdout)
    total = 0
    for method in (*LF, *BASE):
        want = subprocess.run(
            [sys.executable, "scripts/tuning_plan.py", "--task", "grn500",
             "--method", method, "--count"],
            cwd=ROOT, capture_output=True, text=True, check=True)
        n = int(want.stdout.strip())
        assert d["per_method_gpu_h"][method]["n_tuning_configs"] == n, method
        total += n
    wm = subprocess.run(
        [sys.executable, "scripts/tuning_plan.py", "--task", "grn500",
         "--method", "world_model", "--count"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    assert d["tuning_runs"]["world_model_sweep_configs"] == int(wm.stdout.strip())
    assert d["tuning_runs"]["n_runs"] == total + int(wm.stdout.strip())


def test_the_final_run_counts_agree_with_the_cache_plan():
    """`scripts/wm_cache_plan.py` is the committed answer to how many world models Main-1 trains;
    the budget must not have a second opinion about it."""
    d = json.loads(plan().stdout)
    cache = json.loads(subprocess.run(
        [sys.executable, "scripts/wm_cache_plan.py", "--task", "grn500", "--final",
         "--baselines", "--json"], cwd=ROOT, capture_output=True, text=True,
        check=True).stdout)
    assert d["final_runs"]["n_runs"] == cache["n_runs"]
    assert d["final_runs"]["n_world_models"] == cache["n_world_models"]


def test_a_cache_hit_is_cheaper_than_training_for_every_method():
    """The entire saving D-42 claims is this inequality, so it is worth one assertion.

    It would fail if `wm_steps=0` stopped reaching `run_hours` -- the kind of edit that leaves a
    plausible number in place of a correct one.
    """
    d = json.loads(plan().stdout)
    for method, row in d["per_method_gpu_h"].items():
        assert row["cached_world_model"] < row["own_world_model"], method
        assert row["cached_world_model"] > 0, method


def test_the_projection_refuses_a_dirty_record(tmp_path):
    """A budget the GPU plan rests on should not carry an avoidable caveat."""
    src = ROOT / "results/_smoke/lumi-gpu-cost-probe"
    dst = tmp_path / "_smoke" / "lumi-gpu-cost-probe"
    for p in src.rglob("seed_0.json"):
        out = dst / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        record = json.loads(p.read_text())
        if p.parent.name == "lf_joint":
            record["git_dirty"] = True
        out.write_text(json.dumps(record))
    out = plan("--results-root", str(tmp_path / "_smoke"))
    assert out.returncode != 0
    assert "git_dirty" in out.stderr and "lf_joint" in out.stderr
