"""`slurm/lumi_launch.sh` must never print the project id or the username.

Its whole output is meant to be pasted back into a public thread, and instruction 017 section 0
keeps the LUMI project id and the username out of this repository. The masking is therefore the
script's load-bearing property, so it is tested behaviourally -- by running the script against a
stubbed `lumi-allocations` that prints a realistic id and asserting the id does not survive to
stdout -- rather than by grepping for a `mask` call, which would pass on a script that defines the
function and forgets to use it.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "slurm" / "lumi_launch.sh"
FAKE_ID = "project_999999123"
FAKE_USER = "zzqfakeuser"


def _stub(d: Path, name: str, body: str) -> None:
    p = d / name
    p.write_text(f"#!/bin/bash\n{body}\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)


@pytest.fixture(autouse=True)
def _protect_the_real_env_file():
    """Never let a test clobber a real `slurm/lumi.env.local`.

    The script writes that file when it is absent, and these tests run it with `cwd=REPO`, so
    without this fixture a suite run on the requester's own machine would replace his project id
    with a stub's and break every later submission -- and a leftover file also feeds back into the
    next test, which is how this was found: two later tests took the "named explicitly" branch
    because an earlier test had written the file.
    """
    real = REPO / "slurm" / "lumi.env.local"
    saved = real.read_bytes() if real.exists() else None
    if real.exists():
        real.unlink()
    try:
        yield
    finally:
        if saved is None:
            if real.exists():
                real.unlink()
        else:
            real.write_bytes(saved)
            real.chmod(0o600)


@pytest.fixture()
def stubbed_path(tmp_path: Path) -> str:
    d = tmp_path / "bin"
    d.mkdir()
    # A plausible two-project table, the second with more left -- the script must prefer it.
    # The username is in the stub's own output so that the masking has something to do: without
    # it the username assertion passes over an empty condition, and a sabotage of mask() leaves it
    # green. Checked by sabotage -- with `mask() { cat; }` both id and username limbs now redden.
    # A header line, then two projects, shaped like CSC's own table: GPU first, storage last.
    # The storage column holds the LARGER total on purpose -- an earlier parser took the largest
    # used/total pair and so read storage as GPU hours. The second project has fewer GPU hours
    # left than the first, so a correct parser prefers the FIRST, and a parser reading storage
    # prefers the second.
    _stub(d, "lumi-allocations",
          f'echo "Project   GPU   Storage   owner"\n'
          f'echo "{FAKE_ID}   10000/75000   90000/100000   owner={FAKE_USER}"\n'
          f'echo "project_999999456   99000/100000   10000/300000   owner={FAKE_USER}"')
    _stub(d, "lumi-quota", "echo 'quota line'")
    _stub(d, "sbatch", "echo 'Submitted batch job 12345'")
    _stub(d, "module", "true")
    for tool in ("bash", "sed", "awk", "grep", "git", "find", "id", "mkdir", "wc", "printf"):
        real = shutil.which(tool)
        if real:
            (d / tool).symlink_to(real)
    return f"{d}:{os.environ.get('PATH', '')}"


def _run(stubbed_path: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PATH=stubbed_path, USER=FAKE_USER)
    env.pop("LUMI_PROJECT", None)
    return subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)


def test_script_exists_and_parses() -> None:
    assert SCRIPT.is_file(), SCRIPT
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True, capture_output=True)


def test_never_prints_the_project_id(stubbed_path: str) -> None:
    r = _run(stubbed_path)
    out = r.stdout + r.stderr
    assert FAKE_ID not in out, f"the project id reached the output:\n{out}"
    assert "project_999999456" not in out, f"the project id reached the output:\n{out}"
    # Negative control: a run that masked nothing would also pass an assertion about an id that
    # never appeared, so require positive evidence that masking ran at all.
    assert "project_XXXX" in out, f"no masked id in the output, so masking never ran:\n{out}"


def test_never_prints_the_username(stubbed_path: str) -> None:
    """On the path that echoes the allocations table, the username must come out masked.

    The table is echoed only when the GPU column cannot be identified, so the stub here drops the
    header to force that path; on the success path the table is never printed and an assertion
    about the username would pass over an empty condition.
    """
    d = Path(stubbed_path.split(":")[0])
    _stub(d, "lumi-allocations", f'echo "{FAKE_ID}  10000/75000  owner={FAKE_USER}"')
    r = _run(stubbed_path)
    out = r.stdout + r.stderr
    assert FAKE_USER not in out, f"the username reached the output:\n{out}"
    assert "USER" in out, f"no masked username in the output, so masking never ran:\n{out}"
    assert "project_XXXX" in out, f"the table was printed unmasked:\n{out}"


def test_reads_the_gpu_column_and_not_the_storage_column(stubbed_path: str) -> None:
    """The project with the most GPU hours left wins, even when another leads on storage."""
    r = _run(stubbed_path)
    out = r.stdout + r.stderr
    assert "about 65000 GPU-hours left" in out, (
        "expected 75000-10000 from the GPU column; a storage read gives 10000 or 290000:\n" + out)


def test_refuses_to_guess_when_the_gpu_column_is_unidentifiable(stubbed_path: str) -> None:
    """No header, no named project: report it rather than invent a number."""
    d = Path(stubbed_path.split(":")[0])
    _stub(d, "lumi-allocations", f'echo "{FAKE_ID}  10000/75000"')
    r = _run(stubbed_path)
    out = r.stdout + r.stderr
    assert r.returncode != 0, f"should have stopped:\n{out}"
    # It stops on the earlier guard: with no identifiable GPU column no project is picked at all,
    # so the "could not read a project id" limb fires first. Either limb is correct -- what must
    # hold is that it stops and tells the reader the one line that unblocks it, rather than
    # inventing an hours figure.
    assert "LUMI_PROJECT=project_<digits>" in out, out
    assert "guess" in out or "could not read" in out, out


def test_the_repository_carries_no_real_project_id() -> None:
    """The committed script must hold no concrete id -- only the placeholder form."""
    text = SCRIPT.read_text()
    import re
    concrete = [m for m in re.findall(r"project_[0-9]+", text)]
    assert not concrete, f"a concrete project id is committed in the script: {concrete}"


# --------------------------------------------------------------------------------------------
# The branch no test reached. `module load` and `singularity exec` were the only commands whose
# output bypassed `mask`, and they sit inside `if [ "$DRY_RUN" -eq 0 ]`, which every test above
# avoids -- so six green masking tests said nothing about the path a first run on LUMI takes.
# `slurm/lumi.env:36` makes both $VENV and $PROJECT_DIR carry the project id and the username, so a
# failing pip printed both, directly under the closing line telling the reader nothing printed
# carries either. Found by VERIFY (report 164) and reproduced here before the fix.
# --------------------------------------------------------------------------------------------

PROJECT_PATH = f"/project/{FAKE_ID}/{FAKE_USER}/Latent-Flow-JEPA"


def _live_env(stubbed_path: str) -> dict:
    return dict(os.environ, PATH=stubbed_path, USER=FAKE_USER, PROJECT_DIR=PROJECT_PATH,
                SCRATCH_DIR="/tmp/lfj-test-scratch", FLASH_DIR="/tmp/lfj-test-flash",
                LUMI_SIF=str(Path(stubbed_path.split(":")[0]) / "module"))


def _run_live(stubbed_path: str) -> subprocess.CompletedProcess:
    env = _live_env(stubbed_path)
    env.pop("LUMI_PROJECT", None)
    return subprocess.run(["bash", str(SCRIPT)], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=180)


def test_a_failing_venv_build_leaks_neither_secret(stubbed_path: str) -> None:
    d = Path(stubbed_path.split(":")[0])
    _stub(d, "module", 'echo "module: loading Local-LAIF"')
    _stub(d, "singularity",
          f'echo "ERROR: could not create venv at {PROJECT_PATH}/.venv-lumi"\n'
          f'echo "pip: failed installing {PROJECT_PATH}"\n'
          "exit 1")
    r = _run_live(stubbed_path)
    out = r.stdout + r.stderr
    assert FAKE_ID not in out, f"the project id leaked from the venv build:\n{out}"
    assert FAKE_USER not in out, f"the username leaked from the venv build:\n{out}"
    # Non-vacuous: the container's own lines must still be shown, masked, or this would pass by
    # printing nothing at all.
    assert "could not create venv" in out, f"the build's output was swallowed:\n{out}"
    assert "project_XXXX" in out, f"the build's output was not masked:\n{out}"


def test_a_failing_venv_build_is_reported_and_not_swallowed(stubbed_path: str) -> None:
    """Under `set -e` the status line was never written, so the failure message never printed."""
    d = Path(stubbed_path.split(":")[0])
    _stub(d, "module", "true")
    _stub(d, "singularity", 'echo "pip: boom"\nexit 1')
    r = _run_live(stubbed_path)
    out = r.stdout + r.stderr
    assert r.returncode != 0, f"a failed build must not exit 0:\n{out}"
    assert "venv build failed" in out, f"the failure was not reported:\n{out}"
