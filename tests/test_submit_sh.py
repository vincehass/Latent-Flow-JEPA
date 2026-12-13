"""B0.2: slurm/submit.sh is the only path that passes --account, so it must actually submit.

VERIFY report 003 blocking issue 2: the old guard was `grep -q "<FIR_ACCOUNT>" slurm/fir.env`,
which always matched because `fir.env` itself contains that literal as a fallback, so every
submission exited 2. These tests run the script against a stub `sbatch`/`git` on PATH, in a
throwaway copy of `slurm/`, so the repo's own `fir.env.local` is never read or written.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
bash = shutil.which("bash")
requires_bash = pytest.mark.skipif(bash is None, reason="no bash")

pytestmark = requires_bash


def sandbox(tmp_path: Path, account: str | None) -> tuple[Path, dict]:
    """A repo-shaped temp dir holding slurm/, plus stub sbatch and git on PATH."""
    shutil.copytree(REPO / "slurm", tmp_path / "slurm")
    (tmp_path / "slurm" / "fir.env.local").unlink(missing_ok=True)
    if account is not None:
        (tmp_path / "slurm" / "fir.env.local").write_text(
            f'export FIR_ACCOUNT="{account}"\n'
            'export PROJECT_DIR="/tmp/proj"\nexport SCRATCH_DIR="/tmp/scratch"\n')
    stub = tmp_path / "bin"
    stub.mkdir()
    for name in ("sbatch", "git"):
        p = stub / name
        p.write_text(f'#!/bin/bash\necho "STUB-{name.upper()} $*"\n')
        p.chmod(0o755)
    # `submit.sh tune` sizes the array by asking scripts/tuning_plan.py how many configurations
    # the method has. The sandbox holds only slurm/, so the interpreter is stubbed to answer 7:
    # what is tested here is that submit.sh passes the answer through to sbatch. That the answer
    # is right for each real method is tests/test_tuning.py's job.
    for name in ("python3", "python"):
        p = stub / name
        p.write_text('#!/bin/bash\necho 7\n')
        p.chmod(0o755)
    env = dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}")
    return tmp_path, env


def run(tmp_path: Path, env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([bash, str(tmp_path / "slurm" / "submit.sh"), *args],
                          check=False, capture_output=True, text=True, env=env,
                          cwd=str(tmp_path))


def test_refuses_to_submit_when_fir_env_local_is_missing(tmp_path):
    root, env = sandbox(tmp_path, account=None)
    res = run(root, env, "one", "main1", "grn500", "lf_gfn")
    assert res.returncode == 2
    assert "fir.env.local" in res.stderr
    assert "STUB-SBATCH" not in res.stdout


def test_refuses_when_the_account_is_still_the_placeholder(tmp_path):
    root, env = sandbox(tmp_path, account="<FIR_ACCOUNT>")
    res = run(root, env, "one", "main1", "grn500", "lf_gfn")
    assert res.returncode == 2
    assert "STUB-SBATCH" not in res.stdout


@pytest.mark.parametrize(("kind", "args", "template"), [
    ("one", ("main1", "grn500", "lf_gfn", "", "3"), "fir_gpu.sbatch"),
    ("seeds", ("main1", "grn500", "lf_gfn", "ovr=1"), "fir_seeds_array.sbatch"),
    ("tune", ("main1", "grn500", "lf_gfn"), "fir_tune_array.sbatch"),
    ("probe", ("grn500", "lf_gfn", "det"), "fir_gpu_probe.sbatch"),
    ("cpu1", ("python scripts/count_admissible.py --from-disk /x",), "fir_cpu_one.sbatch"),
])
def test_each_kind_submits_its_template_with_the_account(tmp_path, kind, args, template):
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, kind, *args)
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--account=test-account" in line
    assert template in line


def test_the_tuning_array_is_sized_from_the_methods_configuration_count(tmp_path):
    """`app:common` asks for 20 configurations per (method, task); a method whose grid holds
    fewer has fewer, and a hard-coded `--array=0-19` would launch tasks that exit on an
    out-of-range index while the sweep looked complete."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "tune", "main1", "grn500", "lf_cem")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--array=0-6" in line                      # the stub interpreter answers 7
    assert "fir_tune_array.sbatch" in line


def test_a_tuning_array_is_not_submitted_when_the_count_cannot_be_computed(tmp_path):
    """Never fall back to 20: that is how a method gets a sweep it did not run."""
    root, env = sandbox(tmp_path, account="test-account")
    for name in ("python3", "python"):
        (root / "bin" / name).write_text('#!/bin/bash\necho "ImportError" >&2\nexit 1\n')
        (root / "bin" / name).chmod(0o755)
    res = run(root, env, "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode != 0
    assert "STUB-SBATCH" not in res.stdout


def test_cpu_kind_submits_an_array_for_the_grn_data_pilot(tmp_path):
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "cpu", "python scripts/gen_grn_data.py --graph-seed", "0-9")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--account=test-account" in line
    assert "--array=0-9" in line
    assert "fir_cpu_array.sbatch" in line
    assert "gen_grn_data.py" in line


def test_sbatch_extra_is_passed_through(tmp_path):
    root, env = sandbox(tmp_path, account="test-account")
    env = dict(env, SBATCH_EXTRA="--time=02:00:00 --mem=64G")
    res = run(root, env, "cpu", "python x.py")
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--time=02:00:00" in line and "--mem=64G" in line


def test_unknown_kind_is_rejected(tmp_path):
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "nonsense")
    assert res.returncode == 1
    assert "STUB-SBATCH" not in res.stdout


def test_the_probe_kind_passes_the_determinism_flag_through_as_an_env_var(tmp_path):
    """`det` is the fourth positional argument and becomes DET=1 in the job's environment.

    It is a positional rather than a flag because `slurm/submit.sh` reads its arguments by
    position throughout; what matters is that asking for the determinism repeat and not asking
    for it reach the template differently, since a probe run twice costs twice as much GPU time.
    """
    root, env = sandbox(tmp_path, account="test-account")
    with_det = run(root, env, "probe", "grn500", "lf_gfn", "det")
    without = run(root, env, "probe", "grn500", "lf_gfn")
    assert with_det.returncode == 0 and without.returncode == 0, with_det.stderr
    on = next(ln for ln in with_det.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    off = next(ln for ln in without.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "DET=1" in on and "DET=0" in off
    assert "METHOD=lf_gfn" in on and "TASK=grn500" in on


def test_the_single_cpu_template_appends_no_array_index(tmp_path):
    """The reason `fir_cpu_one.sbatch` exists at all.

    `fir_cpu_array.sbatch` runs `$CMD "$SLURM_ARRAY_TASK_ID"`, which is right for per-seed
    generation and wrong for `scripts/count_admissible.py --from-disk`, which takes no index and
    would exit 2 on an unrecognised positional argument.
    """
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "cpu1", "python scripts/count_admissible.py --from-disk /x")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--array" not in line
    assert "fir_cpu_one.sbatch" in line
    # Executable lines only: the template's own comment names $SLURM_ARRAY_TASK_ID to explain
    # which trap it exists to avoid, and a plain substring check reads that as the bug.
    body = [ln for ln in (root / "slurm" / "fir_cpu_one.sbatch").read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    assert not any("SLURM_ARRAY_TASK_ID" in ln for ln in body)


@pytest.mark.parametrize("template",
                         sorted(p.name for p in (REPO / "slurm").glob("*.sbatch")))
def test_every_template_pins_pythonpath_to_the_checkout_it_runs_from(template):
    """`latentflow` is installed editable into the shared venv with a finder pinned to ONE
    checkout, so a job submitted from a git worktree -- which is how the queued 8-hour pilot's
    checkout is left undisturbed -- imports the library from whatever branch that other checkout
    happens to be on, and the record's git_sha names a commit whose library code never ran.

    Parametrised over the directory rather than a list, because this was first fixed in the two
    new templates only and job 10369408 then failed in `fir_cpu_array.sbatch`, which nobody had
    thought about. It failed loudly only because the function it wanted did not exist on the other
    branch; had it existed the run would have silently produced a record attributing its numbers to
    the wrong commit. A template added later must not be able to miss this.
    """
    body = (REPO / "slurm" / template).read_text()
    assert 'export PYTHONPATH="$PWD' in body, (
        f"{template} does not pin PYTHONPATH, so a job submitted from a worktree would import "
        f"latentflow from another checkout")
    # after the venv is activated, or the activation would put its own path first
    lines = [ln.strip() for ln in body.splitlines()]
    assert lines.index('export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"') > \
        lines.index('source "$VENV/bin/activate"'), template



def test_the_tuning_array_passes_phase1_through_and_defaults_it_to_off(tmp_path):
    """PHASE1=1 is how the shared world-model sweep is launched (D-42/DEV-008).

    It has to default to 0, because every LF planner sweep and every baseline sweep goes through
    this same kind and must keep running both phases.
    """
    root, env = sandbox(tmp_path, account="test-account")
    off = run(root, env, "tune", "main1", "grn500", "lf_gfn")
    line = next(ln for ln in off.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "PHASE1=0" in line

    on = run(root, dict(env, PHASE1="1"), "tune", "main1", "grn500", "world_model")
    line = next(ln for ln in on.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "PHASE1=1" in line


def test_the_tuning_template_survives_phase1_unset_under_set_e(tmp_path):
    """`[ ... ] && arr+=(...)` would abort the job when PHASE1 is 0 or unset.

    The template runs under `set -euo pipefail`, so a bare failing test as the last command of a
    statement exits non-zero. That would have turned every ordinary two-phase sweep into an
    immediate failure while the phase-1 sweep worked, which is the worst possible way round.
    """
    template = (REPO / "slurm/fir_tune_array.sbatch").read_text()
    start = template.index("PHASE1_ARG=()")
    end = template.index("python scripts/run.py", start)
    snippet = template[start:end]
    for value in ("0", "1", None):
        env = dict(os.environ)
        env.pop("PHASE1", None)
        if value is not None:
            env["PHASE1"] = value
        res = subprocess.run(
            [bash, "-c", "set -euo pipefail\n" + snippet
             + '\necho "ARGS:${PHASE1_ARG[@]+${PHASE1_ARG[@]}}"'],
            check=False, capture_output=True, text=True, env=env)
        assert res.returncode == 0, f"PHASE1={value}: {res.stderr}"
        expected = "ARGS:--phase1-only" if value == "1" else "ARGS:"
        assert res.stdout.strip() == expected


def test_submit_sh_pins_pythonpath_before_it_sizes_a_tuning_array(tmp_path):
    """submit.sh runs tuning_plan.py on the login node, so it needs the same pin as the templates.

    `latentflow` is installed editable into the shared venv behind a finder pinned to ONE checkout.
    Without the pin the configuration count -- which decides how many array tasks a sweep gets --
    comes from whatever branch that other checkout is on, while every task runs this checkout's
    code. It showed up as ModuleNotFoundError only because the pinned branch happened to predate
    `latentflow.utils.tuning`.
    """
    text = (REPO / "slurm/submit.sh").read_text()
    export = text.index('export PYTHONPATH="$PWD')
    # anchor on the invocation, not the string "tuning_plan.py": the comment above the export
    # names the script too, and matching that made this test pass on the broken ordering
    sizing = text.index("N_CONFIGS=$(")
    assert export < sizing, "PYTHONPATH must be exported before the array is sized"
    # and before anything else that could import latentflow
    assert text.index("source slurm/fir.env") < export


def test_the_sizing_interpreter_sees_the_checkout_on_pythonpath(tmp_path):
    """Not just that the line is there: that the value reaches the interpreter submit.sh calls."""
    root, env = sandbox(tmp_path, account="test-account")
    # a stub that reports whether the repo copy is on PYTHONPATH, in place of the real count
    for name in ("python3", "python"):
        p = root / "bin" / name
        p.write_text('#!/bin/bash\ncase ":$PYTHONPATH:" in *":$PWD:"*) echo 7 ;; *) echo nope ;; esac\n')
        p.chmod(0o755)
    res = run(root, env, "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--array=0-6" in line, res.stderr
