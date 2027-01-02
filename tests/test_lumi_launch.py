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
import re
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

def _project_path(stubbed_path: str) -> str:
    """The tiers must be CREATABLE by whoever runs the suite, and still carry both secrets.

    The first version used the real `/project/{id}/{user}/...`. `mkdir -p` on that succeeds only as
    root, so section 3 killed the run two sections before the code these tests exercise -- red on
    CI, green here, and green for VERIFY, because both containers run as uid 0. The tests that
    "verified the repair" never reached the venv build on any normal account (VERIFY report 167,
    against their own report 165). Nothing about the script changes: `slurm/lumi.env` already honours
    a pre-set `PROJECT_DIR`, so the redirection is entirely the fixture's.

    The path keeps the project id and the username inside it, because that is what gives the
    masking something to do: a temp path with the secrets stripped out would make every leak
    assertion pass over an empty condition.
    """
    return str(Path(stubbed_path.split(":")[0]).parent / "project" / FAKE_ID / FAKE_USER
               / "Latent-Flow-JEPA")


def _live_env(stubbed_path: str) -> dict:
    root = Path(stubbed_path.split(":")[0]).parent
    return dict(os.environ, PATH=stubbed_path, USER=FAKE_USER,
                PROJECT_DIR=_project_path(stubbed_path),
                SCRATCH_DIR=str(root / "scratch"), FLASH_DIR=str(root / "flash"),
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
          f'echo "ERROR: could not create venv at {_project_path(stubbed_path)}/.venv-lumi"\n'
          f'echo "pip: failed installing {_project_path(stubbed_path)}"\n'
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


def test_every_container_call_carries_set_eu_in_its_own_body() -> None:
    """Per call, not a file-wide count.

    The first version asserted `text.count("set -eu") >= n_calls`, which passes with the fault
    fully reinstated: line 17's `set -euo pipefail` and the comment *explaining* this fault both
    match, giving two units of slack, so deleting both real ones still passed (VERIFY report 166).
    A count over a file cannot test a property of each call -- and the comment documenting the fix
    was holding up the count, which is the "what is searched for must not be what is being hidden"
    rule applied to a count. This parses each invocation's own body instead.
    """
    text = SCRIPT.read_text()
    bodies = re.findall(r"singularity exec \"\$LUMI_SIF\" bash -c '(.*?)'", text, re.S)
    assert bodies, "no container invocation found at all"

    # THE PATTERN IS A LITERAL, SO IT CANNOT SEE A CALL SPELLED DIFFERENTLY (VERIFY report 167).
    # A third call written `singularity exec --bind /scratch "$LUMI_SIF" bash -c '` with no
    # `set -eu` PASSED, because `assert bodies` is satisfied by the two that do match: the loop
    # below asserts a property of every MATCHING call, not the property this test names. Counting
    # the real calls and requiring the parse to cover all of them is what closes that -- the same
    # fault as the file-wide count it replaced, one level further out.
    calls = [ln for ln in text.splitlines()
             if "singularity exec" in ln and not ln.strip().startswith("#")]
    assert len(bodies) == len(calls), (
        f"the parse covers {len(bodies)} of {len(calls)} container calls; one is spelled in a way "
        f"this pattern does not match and so is not checked at all: {calls}")

    for body in bodies:
        assert "set -eu" in body, f"a container call has no `set -eu` in its own body:\n{body}"
        assert 'source "$VENV/bin/activate"' in body, (
            f"expand $VENV inside the container, as the sbatch templates do:\n{body}")


def test_no_login_shell_is_used_to_enter_the_container() -> None:
    """Match the INVOCATION, not any mention.

    The script's comment explaining this fault names the broken form, so a bare substring check
    reddens on the fixed file -- it did, the first time it was written.
    """
    bad = [ln for ln in SCRIPT.read_text().splitlines()
           if "singularity exec" in ln and "bash -lc" in ln]
    assert not bad, f"a login shell re-initialises the environment; use `bash -c`: {bad}"


def test_every_submission_names_the_cluster() -> None:
    """`slurm/submit.sh` defaults to fir, so a call without `--cluster lumi` dies on LUMI."""
    bad = [ln.strip() for ln in SCRIPT.read_text().splitlines()
           if "slurm/submit.sh" in ln and "--cluster lumi" not in ln
           and not ln.strip().startswith("#")]
    assert not bad, f"submit.sh defaults to fir; these calls do not name the cluster: {bad}"


def test_it_refuses_to_prepare_the_corpus_on_lumi() -> None:
    """D-51: "Fir prepares, LUMI consumes" -- and this script once generated here.

    SERGIO on LUMI reproduces the SIMULATED arrays only to ~5 ULP, and the protocol's comparison is
    paired across seeds, so a corpus prepared here is a different problem instance rather than a
    noisier measurement of the same one -- and nothing downstream would show it. An earlier version
    submitted `gen_grn_data.py` here and presented that as the way to avoid copying the corpus.
    """
    text = SCRIPT.read_text()
    submits = [ln for ln in text.splitlines()
               if "gen_grn_data" in ln and not ln.strip().startswith("#")]
    assert not submits, f"this script must never generate the corpus on LUMI (D-51): {submits}"
    assert "D-51" in text, "the refusal must cite the decision it rests on"


def test_it_does_not_run_an_identity_gate_that_cannot_pass_here() -> None:
    """The gate fails correct work on LUMI, which is worse than the count it replaced.

    `check_graph_identity.py` rebuilds each graph and compares nine fields; on LUMI the three
    simulated ones differ by construction (D-50/D-51, ESC-012), so the gate can never pass. Run as
    a blocking check it would stop every campaign. Measured on the real cluster: seed 0 gave OK on
    all six structural fields and DIFF on `steady_state_sha256`, `pool_sha256` and `x_star_sha256`.
    """
    live = [ln for ln in SCRIPT.read_text().splitlines()
            if "check_graph_identity" in ln and not ln.strip().startswith("#")]
    assert not live, f"this gate cannot pass on LUMI; do not run it here: {live}"


def test_an_absent_corpus_does_not_break_the_count() -> None:
    """`|| echo 0` fired on top of `wc -l`'s own zero under `pipefail` (VERIFY report 166).

    `have` became the two lines "0\\n0" and the `-ge` below printed `integer expression expected`.
    The fallback was never reachable for the case it was written for: `find` failing on a missing
    directory is exactly what `wc -l` already reports as 0. Third status-through-a-pipe fault here.
    """
    text = SCRIPT.read_text()
    assert "| wc -l || echo 0" not in text, "`|| echo 0` fires on top of wc -l's own zero"
    assert '[ -n "$have" ] || have=0' in text, "guard the empty case without a second zero"


def test_shard_check_is_a_question_and_not_a_launch() -> None:
    """--shard-check must answer and exit, never fall through into submitting work."""
    text = SCRIPT.read_text()
    block = text[text.index('if [ "$SHARD_CHECK" -eq 1 ]'):]
    block = block[:block.index("\n  fi\n")]
    assert "exit 0" in block, "--shard-check must exit rather than continue to submission"
    assert "shard_digest.py" in block, "it must run the byte-level check, not rebuild anything"
    assert "| mask" in block, "its output is pasted back, so it goes through the mask like the rest"


def test_an_unknown_flag_is_refused_rather_than_ignored() -> None:
    """`[ "${1:-}" = "--dry-run" ]` silently ignored a typo, so `--dry-runn` SUBMITTED."""
    # No stubs needed: the refusal happens at argument parsing, before any external command runs,
    # which is itself the property worth having -- a typo costs nothing and reaches nothing.
    r = subprocess.run(["bash", str(SCRIPT), "--dry-runn"], capture_output=True, text=True)
    assert r.returncode == 2, f"a typo must not submit; got {r.returncode}"
    assert "unknown argument" in r.stderr


# --- the experiment name, added when a SECOND set had to run beside a live one ---------------

def _run_with(stubbed_path: str, **extra) -> subprocess.CompletedProcess:
    # LUMI_SIF so the dry run reaches section 7: without it the script stops at section 4 on the
    # pinned container, which is correct behaviour and would make these tests pass over the code.
    #
    # The tier roots come from `_live_env`, which is where the redirection added for #150 lives.
    # Without it this helper took the REAL `/project/{id}/{user}/...`, `mkdir -p` succeeded only as
    # root, and section 3 killed the run two sections before the code under test: green as uid 0,
    # red on CI. That is the third appearance of the same fault, and the second time it read as a
    # local pass for VERIFY (reports 167 and 170). A helper that reaches section 3 must redirect.
    env = dict(_live_env(stubbed_path),
               # Section 6 refuses to go on without a corpus, correctly (D-51: this script must
               # never prepare one). The script's own knob is what lets the test reach section 7
               # without 240 stub files standing in for a measurement.
               CORPUS_FILES_EXPECTED="0", **extra)
    env.pop("LUMI_PROJECT", None)
    return subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)


def test_the_experiment_name_defaults_to_the_one_the_campaign_has_been_using() -> None:
    """`main1` by default, so the line he already ran keeps meaning what it meant."""
    text = SCRIPT.read_text()
    assert "EXP=${EXP:-main1}" in text
    assert 'tune "$EXP" grn500' in text, (
        "the override exists but the submission still passes a literal experiment, so setting EXP "
        "would change the message and not the job")


def test_a_second_set_can_be_given_its_own_experiment(stubbed_path: str) -> None:
    """Why this exists: a record's path is `<root>/<experiment>/<task>/<method>/seed_<n>.json`.

    Resubmitting at the same name writes the files the running jobs are still writing, and a reader
    can pick up a half-written record with nothing to flag it. This is the one-token difference
    between a safe parallel submission and corrupting a campaign that is 98 % training.
    """
    r = _run_with(stubbed_path, EXP="main1_curves")
    out = r.stdout + r.stderr
    assert "main1_curves" in out, f"the override never reached the output:\n{out}"


def test_a_name_that_is_not_a_directory_is_refused(stubbed_path: str) -> None:
    """An experiment name becomes a directory, so a slash would scatter records out of the root.

    Refused rather than sanitised: a silently rewritten name means the records land somewhere the
    person did not ask for and will not look.
    """
    for bad in ("main1/../etc", "main one", "main1;rm"):
        r = _run_with(stubbed_path, EXP=bad)
        out = r.stdout + r.stderr
        assert r.returncode != 0, f"EXP={bad!r} was accepted:\n{out}"
        assert "letters, digits" in out, f"EXP={bad!r} failed for the wrong reason:\n{out}"


def test_a_good_name_is_not_refused_by_that_check(stubbed_path: str) -> None:
    """The positive control, without which the test above passes on any script that always dies."""
    r = _run_with(stubbed_path, EXP="main1_curves-2")
    assert "letters, digits" not in (r.stdout + r.stderr), "a valid name was refused"


def test_an_absent_corpus_reaches_the_refusal_instead_of_dying_silently(stubbed_path: str) -> None:
    """The fault this caught: the script stopped after section 6's HEADER and explained nothing.

    `set -o pipefail` plus an absent directory made `find` exit 1, the pipeline inherited it, the
    assignment failed and `set -e` killed the run -- so the refusal that tells you to copy the
    corpus was unreachable in precisely the case it exists for. The surrounding comment had claimed
    a `|| true` that was not in the code, which is why reading the comment did not find it.

    `test_an_absent_corpus_does_not_break_the_count` passed throughout, because the earlier fault it
    was written for stopped the script before this one could fire.
    """
    # The scratch root must be CREATABLE and simply hold no corpus. The first version pointed it
    # at `/definitely/not/a/directory/here`, which section 3 tries to `mkdir -p`: that succeeds as
    # root, creating it at the filesystem root, and fails for anyone else -- so the test measured
    # the privileges of whoever ran it. `_live_env`'s scratch root is a temp directory with no
    # `data/grn500` under it, which is the condition this test is actually about.
    env = dict(_live_env(stubbed_path))
    env.pop("LUMI_PROJECT", None)
    r = subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    assert "== 6. the GRN-500 corpus ==" in out, out
    assert "no GRN-500 corpus here" in out, (
        "the script stopped at section 6 without saying why; the refusal naming the corpus is the "
        f"whole point of that section:\n{out}")
    assert "0 shards" in out, f"the count did not survive an absent directory:\n{out}"


def test_records_a_run_wrote_block_a_resubmit_and_committed_ones_do_not(stubbed_path: str,
                                                                       tmp_path: Path) -> None:
    """VERIFY report 169's residual: the dangerous name is a VALID one already in use.

    The guard cannot key on "the directory holds records", which was its first form: `results/main1`
    is COMMITTED, so it exists in every clone and that version fired always, making the documented
    default unusable. It broke seven tests in this file, which is how it was caught. The signal that
    separates the cases is whether a RUN wrote the records or git did -- a campaign superseding its
    own committed records is normal; overwriting what a running job wrote minutes ago is the hazard.

    Both limbs in one test, because either alone passes on a guard that is simply always off or
    always on.
    """
    exp = "guardtest_9fa3"
    live = REPO / "results" / exp / "GRN-500" / "world_model"
    live.mkdir(parents=True, exist_ok=True)
    record = live / "seed_0.json"
    try:
        # limb 1: nothing a run wrote -> accepted
        r = _run_with(stubbed_path, EXP=exp)
        assert "not committed" not in (r.stdout + r.stderr), "an empty experiment was refused"
        # limb 2: a record git has not got -> refused, and the way out is shown
        record.write_text("{}")
        r = _run_with(stubbed_path, EXP=exp)
        out = r.stdout + r.stderr
        assert r.returncode != 0, f"a live record did not stop the submission:\n{out}"
        assert "not committed" in out, out
        assert f"EXP={exp}_curves" in out, "the refusal does not show the way out of it"
        # limb 3: a deliberate continuation is still possible
        r = _run_with(stubbed_path, EXP=exp, EXP_APPEND="1")
        assert "not committed" not in (r.stdout + r.stderr), "EXP_APPEND=1 did not let it proceed"
    finally:
        record.unlink(missing_ok=True)
        for d in (live, live.parent, live.parent.parent):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()


def test_the_resubmit_guard_survives_a_worktree(tmp_path: Path) -> None:
    """`[ -d .git ]` is FALSE in a worktree, where `.git` is a FILE, so the guard vanished there.

    VERIFY report 170 demonstrated it rather than reasoning about it: the block was skipped entirely
    while `git status --porcelain` — the signal it needed — answered correctly two lines away. A
    worktree is a normal way to check this repo out, and a guard that disappears with no word is the
    shape pulled out of this file three times in one night.

    Asserted on the real thing, because the fault was precisely that a plausible test of `.git`
    disagreed with git itself.
    """
    wt = tmp_path / "wt"
    r = subprocess.run(["git", "worktree", "add", "--detach", "-q", str(wt)],
                       cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"could not create a worktree here: {r.stderr.strip()}")
    try:
        assert (wt / ".git").is_file(), "this worktree has a .git DIRECTORY, so it cannot show the "
        assert not (wt / ".git").is_dir(), "fault the test is about"
        inside = subprocess.run(["git", "rev-parse", "--git-dir"], cwd=wt,
                                capture_output=True, text=True)
        assert inside.returncode == 0, "git rev-parse --git-dir failed in a worktree"
        # CODE LINES ONLY. The first version of this assertion read the whole file and went red on
        # the COMMENT explaining the fault -- the same trap VERIFY report 166 found in the
        # invocation guard, where the comment describing a fault padded the count asserting its
        # absence. A textual guard has to exclude the prose, or the prose defeats it.
        code = [ln for ln in SCRIPT.read_text().splitlines() if not ln.strip().startswith("#")]
        assert any("git rev-parse --git-dir" in ln for ln in code), (
            "the script still keys the guard on something other than git's own answer")
        assert not any("[ -d .git ]" in ln for ln in code), (
            "`[ -d .git ]` is back in the code, and it is false in exactly this worktree")
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=REPO,
                       capture_output=True)


def test_it_says_so_when_it_cannot_run_the_guard_at_all(stubbed_path: str, tmp_path: Path) -> None:
    """Not a repository is a legitimate state; being silent about it is not."""
    text = SCRIPT.read_text()
    assert "the resubmit guard cannot run" in text, (
        "the script skips the guard without a word when this is not a checkout")
