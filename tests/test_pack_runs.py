"""Packing several cached planner runs into one GPU allocation (instruction 016 3).

The behaviour worth testing is the stopping rule. A packed job that starts a 14-minute run with 8
minutes left loses it outright -- phase 2 resumes, the 100-episode evaluation does not -- so the
script must refuse to start an item it cannot finish, and must say which items it left. Everything
here runs against a stub `run.py`, because what is under test is the scheduling, not the training.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stub(tmp_path: Path, body: str = 'import sys; print(" ".join(sys.argv[1:]))') -> Path:
    path = tmp_path / "stub_run.py"
    path.write_text(body + "\n")
    return path


def pack(tmp_path: Path, *args: str, env: dict | None = None, body: str | None = None):
    cmd = [sys.executable, "scripts/pack_runs.py", "--experiment", "e2e", "--task", "grn500",
           "--run-script", str(stub(tmp_path) if body is None else stub(tmp_path, body)), *args]
    import os
    # `SLURM_JOB_END_TIME` is dropped unless a test sets it. `deadline_from` prefers it over
    # `--max-seconds`, so inside a real Slurm job -- which is where the suite runs on a cluster --
    # the scheduler's own end time would override every deadline these tests construct, and the
    # tests about not starting an item that cannot finish would pass or fail by accident. Found by
    # running the suite on a LUMI compute node, where it fails; it cannot fail on the M1.
    base = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_END_TIME"}
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False,
                          env={**base, **(env or {})})


def summary(res) -> dict:
    """The JSON block the script prints last."""
    text = res.stdout[res.stdout.index("{"):]
    return json.loads(text)


def test_every_item_runs_when_there_is_time(tmp_path):
    res = pack(tmp_path, "--item", "lf_gfn:0", "--item", "lf_cem:0", "--max-seconds", "100000")
    assert res.returncode == 0, res.stderr[-2000:]
    out = summary(res)
    assert [d["method"] for d in out["done"]] == ["lf_gfn", "lf_cem"]
    assert out["skipped"] == []


def test_an_item_that_cannot_be_finished_is_not_started(tmp_path):
    """The whole point: 8 minutes left and a 15-minute item means stop, not try.

    `done` is empty rather than one-item-and-a-corpse, and the two items are reported as skipped
    with the time that was left, so the log says why a packed job ended early.
    """
    res = pack(tmp_path, "--item", "lf_gfn:0", "--item", "lf_cem:0",
               "--max-seconds", "480", "--reserve", "900")
    assert res.returncode == 0, res.stderr[-2000:]
    out = summary(res)
    assert out["done"] == []
    assert [s["method"] for s in out["skipped"]] == ["lf_gfn", "lf_cem"]
    assert all(s["seconds_left"] <= 480 for s in out["skipped"])


def test_slurms_own_end_time_is_what_is_believed(tmp_path):
    """`SLURM_JOB_END_TIME` comes from the scheduler, so it cannot disagree with the scheduler.

    A flag would have to be kept in step with `--time` by hand, and the day it was not, a packed
    job would start an item into the kill.
    """
    res = pack(tmp_path, "--item", "lf_gfn:0", "--reserve", "900",
               env={"SLURM_JOB_END_TIME": "1000"})          # long past
    out = summary(res)
    assert out["done"] == [] and len(out["skipped"]) == 1


def test_no_deadline_anywhere_means_run_everything(tmp_path):
    import os
    env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_END_TIME"}
    res = subprocess.run(
        [sys.executable, "scripts/pack_runs.py", "--experiment", "e2e", "--task", "grn500",
         "--run-script", str(stub(tmp_path)), "--item", "lf_gfn:0"],
        cwd=ROOT, capture_output=True, text=True, check=False, env=env)
    assert res.returncode == 0, res.stderr[-2000:]
    out = summary(res)
    assert out["deadline"] is None and len(out["done"]) == 1


def test_each_item_is_idempotent_and_resumable(tmp_path):
    """Two flags that have to reach every child: `--skip-if-done` and its own checkpoint dir.

    Without the first, a packed job re-run after a kill retrains the items it already finished and
    overwrites their records; without the second, an item killed mid-phase-2 starts over.
    """
    res = pack(tmp_path, "--item", "lf_gfn:3", "--checkpoint-root", str(tmp_path / "state"),
               "--max-seconds", "100000")
    assert res.returncode == 0, res.stderr[-2000:]
    line = next(ln for ln in res.stdout.splitlines() if "--skip-if-done" in ln)
    assert "--method lf_gfn --seed 3" in line
    assert str(tmp_path / "state/e2e/grn500/lf_gfn/seed3") in line


def test_a_tuning_configuration_index_is_passed_as_an_override(tmp_path):
    """`METHOD:SEED:CONFIG_INDEX`, because the planner sweep is 20 configurations, not 20 seeds."""
    res = pack(tmp_path, "--item", "lf_gfn:101:1", "--max-seconds", "100000")
    assert res.returncode == 0, res.stderr[-2000:]
    line = next(ln for ln in res.stdout.splitlines() if "--skip-if-done" in ln)
    assert "--seed 101" in line and "tune.config_index=1" in line


def test_overrides_reach_every_item(tmp_path):
    res = pack(tmp_path, "--item", "lf_gfn:0", "--item", "lf_cem:0", "--max-seconds", "100000",
               "task.n_genes=60", "device=cpu")
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("[pack] ")]
    assert len(lines) == 2
    assert all("task.n_genes=60" in ln and "device=cpu" in ln for ln in lines)


def test_one_failing_item_does_not_waste_the_rest_of_the_allocation(tmp_path):
    """The allocation is already paid for. A failure is still reported, and still fails the job."""
    body = 'import sys; sys.exit(1 if "lf_gfn" in sys.argv else 0)'
    res = pack(tmp_path, "--item", "lf_gfn:0", "--item", "lf_cem:0", "--max-seconds", "100000",
               body=body)
    out = summary(res)
    assert [f["method"] for f in out["failed"]] == ["lf_gfn"]
    assert [d["method"] for d in out["done"]] == ["lf_cem"]
    assert res.returncode == 1


def test_a_malformed_item_is_refused_before_anything_runs(tmp_path):
    for bad in ("lf_gfn", "lf_gfn:x", "lf_gfn:0:1:2"):
        res = pack(tmp_path, "--item", bad, "--max-seconds", "100000")
        assert res.returncode == 2, bad
        assert "METHOD:SEED" in res.stderr


def test_packing_nothing_is_an_error_not_a_silent_success(tmp_path):
    res = pack(tmp_path, "--max-seconds", "100000")
    assert res.returncode == 2
    assert "nothing to pack" in res.stderr
