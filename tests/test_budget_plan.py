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


def _copy_probes(dst_root: Path, *, extra: dict | None = None) -> Path:
    """The four LF-GFN probe trees and the eight single-record ones, copied under `dst_root`.

    `extra` maps a repeat suffix (`-r9`) to a dict of metric overrides for LF-GFN, so a test can
    add a probe that was never run and see whether the projection notices it.
    """
    smoke = dst_root / "_smoke"
    for src in sorted(ROOT.glob("results/_smoke/lumi-gpu-cost-probe*")):
        for p in src.rglob("seed_0.json"):
            out = smoke / src.name / p.relative_to(src)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(p.read_text())
    base = json.loads((ROOT / "results/_smoke/lumi-gpu-cost-probe/grn500/lf_gfn/"
                       "seed_0.json").read_text())
    for suffix, overrides in (extra or {}).items():
        record = json.loads(json.dumps(base))
        record["metrics"].update(overrides)
        out = smoke / f"lumi-gpu-cost-probe{suffix}" / "grn500" / "lf_gfn" / "seed_0.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record))
    return smoke


def test_a_repeated_probe_is_read_at_its_worst_step_not_its_first():
    """VERIFY 032 note 3. Four LF-GFN probes span 0.01777-0.03203 s on the phase-1 step -- a 1.8x
    spread on a GCD -- while the eval rate agrees to 1 %. `docs/BUDGET.md` says planning uses the
    maximum as an upper bound, so the script has to actually take it: reading the first record
    would make that sentence false, and would plan the allocation on the fastest run observed."""
    out = plan()
    assert out.returncode == 0, out.stderr[-2000:]
    d = json.loads(out.stdout)
    records = sorted((ROOT / "results/_smoke").glob(
        "lumi-gpu-cost-probe*/grn500/lf_gfn/seed_0.json"))
    assert len(records) == 4, "this test is about the repeated probe; it was not found"
    metrics = [json.loads(p.read_text())["metrics"] for p in records]
    used = d["per_method_gpu_h"]["lf_gfn"]["rates"]
    for key, metric in (("s_wm", "seconds_per_world_model_step"),
                        ("s_tb", "seconds_per_planner_step"),
                        ("s_ep", "seconds_per_eval_episode"),
                        ("overhead", "fixed_overhead_seconds")):
        observed = [float(m[metric]) for m in metrics]
        assert used[key] == max(observed), (
            f"{key}: projection uses {used[key]}, the four probes' maximum is {max(observed)}")
    # Not vacuous only while the probes actually disagree on the step time.
    wm = [float(m["seconds_per_world_model_step"]) for m in metrics]
    assert max(wm) > min(wm) * 1.5, "the repeats no longer disagree; this test checks nothing"
    # And the maximum has to reach the GPU-hours, not just the rates block.
    cell = d["per_method_gpu_h"]["lf_gfn"]["own_world_model"]
    expected = (20000 * max(wm) + 2000 * used["s_tb"] + 100 * used["s_ep"]
                + used["overhead"]) / 3600
    assert abs(cell - expected) < 1e-4, f"own_world_model {cell} is not {expected}"


def test_a_slower_repeat_raises_the_projection():
    """Found by glob, not by a list a human maintains, so a fifth probe has to move the number."""
    import tempfile
    before = json.loads(plan().stdout)["total_gpu_h"]
    with tempfile.TemporaryDirectory() as td:
        smoke = _copy_probes(Path(td), extra={"-r9": {"seconds_per_world_model_step": 0.5}})
        after = json.loads(plan("--results-root", str(smoke)).stdout)
        assert after["per_method_gpu_h"]["lf_gfn"]["n_tuning_configs"] > 0
        assert after["total_gpu_h"] > before, (
            "a probe five times slower than any other changed nothing: the repeats are not being "
            "read")


def test_a_dirty_repeat_is_refused_like_a_dirty_first_record():
    """The repeats are rates too. A clean base record does not launder a dirty repeat."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        smoke = _copy_probes(Path(td))
        p = smoke / "lumi-gpu-cost-probe-r4" / "grn500" / "lf_gfn" / "seed_0.json"
        record = json.loads(p.read_text())
        record["git_dirty"] = True
        p.write_text(json.dumps(record))
        out = plan("--results-root", str(smoke))
        assert out.returncode != 0
        assert "git_dirty" in out.stderr and "r4" in out.stderr


def test_every_probe_record_behind_the_projection_is_named():
    """A projection that cannot say which measurements it used is not re-runnable. `docs/BUDGET.md`
    quotes this script's output, so the output has to carry its own provenance."""
    d = json.loads(plan().stdout)
    for method in (*LF, *BASE):
        cell = d["per_method_gpu_h"][method]
        assert cell["n_probe_records"] == len(cell["probe_records"]) >= 1
        for rel in cell["probe_records"]:
            assert (ROOT / "results/_smoke" / rel).is_file(), f"{method}: {rel} does not exist"
            assert f"/{method}/" in f"/{rel}", f"{method} cites another method's record: {rel}"
    assert d["per_method_gpu_h"]["lf_gfn"]["n_probe_records"] == 4
    assert all(d["per_method_gpu_h"][m]["n_probe_records"] == 1
               for m in (*LF[1:], *BASE)), "only LF-GFN was repeated"


def test_the_numbers_docs_budget_md_quotes_for_the_lf_tuning_sweep():
    """`docs/BUDGET.md`'s LF tuning row read 65 runs, 63 distinct world models and 2 saved for
    weeks, while this script printed 17, 4 and 13 to anyone who ran it.

    The row was arithmetic on `app:common`'s "20 configurations per (method, task)" rather than on
    the grids, which hold 4, 4, 4, 4 and 1 (DEV-029) -- and the prose beside it reasoned from the
    same false premise, concluding that a tuning sweep shares essentially nothing when it shares
    better than four to one. So this pins the three numbers the document quotes, not because they
    are interesting, but because a hand-copied figure drifted from its own tool and nothing went
    red. If a grid changes, this fails and `docs/BUDGET.md:8-14` is the file to open.
    """
    from latentflow.utils.tuning import sample_configs, sampler_seed
    from scripts.budget_plan import n_configs

    counts = {m: n_configs("grn500", m) for m in LF}
    assert counts == {"lf_gfn": 4, "lf_gfn_product": 4, "lf_joint": 4, "lf_cem": 4, "lf_shoot": 1}
    assert sum(counts.values()) == 17, "docs/BUDGET.md's LF tuning row quotes 17 runs"
    # `lf_shoot`'s 1 is the EMPTY configuration, which is a different claim from "none": the sweep
    # runs one lf_shoot cell and varies nothing in it. Both VERIFY and ORCHESTRATOR wrote "none".
    assert sample_configs({}, 20, sampler_seed("lf_shoot", "grn500")) == [{}]

    out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/wm_cache_plan.py"),
                          "--task", "grn500"], cwd=ROOT, capture_output=True, text=True,
                         check=True)
    assert "17 run(s) need 4 distinct world model(s)" in out.stdout
    assert "13 training run(s) saved" in out.stdout
    assert "shares almost nothing by construction" not in out.stdout, (
        "the note that the figures above it refute")
