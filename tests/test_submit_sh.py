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
