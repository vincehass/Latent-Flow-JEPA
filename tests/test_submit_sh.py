"""B0.2: slurm/submit.sh is the only path that passes --account, so it must actually submit.

VERIFY report 003 blocking issue 2: the old guard was `grep -q "<FIR_ACCOUNT>" slurm/fir.env`,
which always matched because `fir.env` itself contains that literal as a fallback, so every
submission exited 2. These tests run the script against a stub `sbatch`/`git` on PATH, in a
throwaway copy of `slurm/`, so the repo's own `fir.env.local` is never read or written.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
bash = shutil.which("bash")
requires_bash = pytest.mark.skipif(bash is None, reason="no bash")

pytestmark = requires_bash


def sandbox(tmp_path: Path, account: str | None,
            lumi_project: str | None = None) -> tuple[Path, dict]:
    """A repo-shaped temp dir holding slurm/, plus stub sbatch and git on PATH."""
    shutil.copytree(REPO / "slurm", tmp_path / "slurm")
    # BOTH, unconditionally. The copy above brings whatever .env.local files this machine has, and
    # those hold the one thing that must never reach this repository -- the Fir account and the
    # LUMI project id. A test that read the real file would also assert against the real account,
    # so a leak would look like a pass.
    for name in ("fir.env.local", "lumi.env.local"):
        (tmp_path / "slurm" / name).unlink(missing_ok=True)
    if account is not None:
        (tmp_path / "slurm" / "fir.env.local").write_text(
            f'export FIR_ACCOUNT="{account}"\n'
            'export PROJECT_DIR="/tmp/proj"\nexport SCRATCH_DIR="/tmp/scratch"\n')
    if lumi_project is not None:
        # One line, as on the cluster: slurm/lumi.env derives every path from the project id, so
        # this also pins that the derivation works and not just the guard.
        (tmp_path / "slurm" / "lumi.env.local").write_text(
            f'export LUMI_PROJECT="{lumi_project}"\n')
    stub = tmp_path / "bin"
    stub.mkdir()
    for name in ("sbatch", "git"):
        p = stub / name
        p.write_text(f'#!/bin/bash\necho "STUB-{name.upper()} $*"\n')
        p.chmod(0o755)
    # `git rev-parse HEAD` has to answer with something sha-shaped, because submit.sh compares it
    # to the sha a planner sweep's selected.json recorded. `HEAD_SHA_ANSWER` lets a test make the
    # two agree or disagree on purpose.
    (stub / "git").write_text(
        '#!/bin/bash\n'
        'case "$*" in\n'
        '  "rev-parse HEAD") printf "%s\\n" "${HEAD_SHA_ANSWER:-0000000000000000000000000000000000000000}" ;;\n'
        '  *) echo "STUB-GIT $*" ;;\n'
        'esac\n')
    (stub / "git").chmod(0o755)
    # `submit.sh chain` reads each link's job id back out of sbatch's output to make the next
    # link depend on it, so the stub has to answer the way sbatch does -- and with a DIFFERENT id
    # each time, or a chain of nine links would all claim to depend on the same job and the test
    # could not tell a real chain from nine independent submissions. The STUB-SBATCH line stays
    # first, so every other test's `startswith` still finds it.
    (stub / "sbatch").write_text(
        '#!/bin/bash\necho "STUB-SBATCH $*"\n'
        'c="$(dirname "$0")/.jobid"\n'
        'n=$(( $(cat "$c" 2>/dev/null || echo 1000) + 1 ))\n'
        'echo "$n" > "$c"\necho "Submitted batch job $n"\n')
    (stub / "sbatch").chmod(0o755)
    # `submit.sh tune` sizes the array by asking scripts/tuning_plan.py how many configurations
    # the method has. The sandbox holds only slurm/, so the interpreter is stubbed to answer 7:
    # what is tested here is that submit.sh passes the answer through to sbatch. That the answer
    # is right for each real method is tests/test_tuning.py's job.
    # It answers `--count` with 7 and `--world-model-sha` with whatever `WM_SHA_ANSWER` holds
    # (empty by default, which is "no selection yet" -- the normal state before a world-model
    # sweep has been selected, and the state in which `tune` must submit as usual).
    # `WM_SHA_RC` makes that answer FAIL, which is how a traceback out of tuning_plan.py looks
    # from submit.sh: empty output and a non-zero status. Those two cases have to be told apart
    # (VERIFY report 032 note 4), so a test needs to be able to produce each one.
    for name in ("python3", "python"):
        p = stub / name
        p.write_text('#!/bin/bash\n'
                     'case "$*" in\n'
                     '  *--world-model-sha*) printf "%s\\n" "${WM_SHA_ANSWER:-}"\n'
                     '     [ -n "${WM_SHA_STDERR:-}" ] && printf "%s\\n" "$WM_SHA_STDERR" >&2\n'
                     '     exit "${WM_SHA_RC:-0}" ;;\n'
                     '  *) echo 7 ;;\n'
                     'esac\n')
        p.chmod(0o755)
    # `singularity`, because on LUMI submit.sh runs this repo's Python helpers INSIDE the
    # container: the venv's interpreter does not work outside it and a LUMI login node's
    # /usr/bin/python3 is 3.6.15, which cannot even parse `from __future__ import annotations`.
    # The stub drops everything up to the `_` placeholder -- i.e. `exec <sif> bash -c <script> _`
    # -- and runs the stub `python` on what follows, which is what the real call does by a longer
    # road. Without it the LUMI tuning tests exercise a code path the cluster never takes.
    # `module`, because the LUMI container is useless without the LAIF bind mounts: with no
    # `lumi-aif-singularity-bindings` loaded it cannot see /project, and the first thing it fails
    # on is `$VENV/bin/activate: No such file or directory` -- which reads as a missing venv
    # rather than a missing mount. On a real LUMI login node `module` is a shell function exported
    # into non-interactive shells; here it is an executable that records what it was asked for.
    mod = stub / "module"
    mod.write_text('#!/bin/bash\necho "$*" >> "$(dirname "$0")/.module_calls"\n')
    mod.chmod(0o755)
    sing = stub / "singularity"
    sing.write_text(
        '#!/bin/bash\n'
        # Recorded in a file, not on stderr: submit.sh now sends the helper's stderr to a temp
        # file and shows it only on failure, so a marker printed there would be invisible to a
        # passing test -- and on stdout it would be read as the answer.
        'echo "$*" >> "$(dirname "$0")/.singularity_calls"\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "_" ]; then shift; break; fi\n'
        '  shift\n'
        'done\n'
        'exec python "$@"\n')
    sing.chmod(0o755)
    # Every variable `slurm/fir.env` and `slurm/lumi.env` would set is REMOVED from the child's
    # environment. Both files use `${VAR:-<placeholder>}`, so a variable already exported in the
    # shell wins over the sandbox's .env.local -- and on a cluster login node that is exactly the
    # state, because the env file has been sourced there. The tests that would then pass for the
    # wrong reason are the ones that matter most: a submission with an unfilled account must be
    # refused, and a `--cluster lumi` submission must carry the DUMMY project id and not the real
    # one. Found by running this suite on a LUMI compute node, where seven of these tests fail and
    # cannot fail on the M1.
    env = dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}")
    for var in ("FIR_ACCOUNT", "LUMI_PROJECT", "LUMI_ACCOUNT", "LUMI_SIF", "LUMI_SIF_SHA256",
                "PROJECT_DIR", "SCRATCH_DIR", "FLASH_DIR", "VENV"):
        env.pop(var, None)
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
    # and before anything else that could import latentflow. The cluster's env file is sourced by
    # name now that --cluster exists (instruction 017 s2), so the anchor is the sourcing line
    # itself rather than Fir's filename.
    assert text.index('source "slurm/$CLUSTER.env"') < export


def test_the_sizing_interpreter_sees_the_checkout_on_pythonpath(tmp_path):
    """Not just that the line is there: that the value reaches the interpreter submit.sh calls."""
    root, env = sandbox(tmp_path, account="test-account")
    # a stub that reports whether the repo copy is on PYTHONPATH, in place of the real count
    for name in ("python3", "python"):
        p = root / "bin" / name
        # `--world-model-sha` answers empty, as the real script does when there is no selection;
        # only the sizing call reports whether the checkout is on PYTHONPATH, which is the point.
        p.write_text('#!/bin/bash\n'
                     'case "$*" in *--world-model-sha*) exit 0 ;; esac\n'
                     'case ":$PYTHONPATH:" in *":$PWD:"*) echo 7 ;; *) echo nope ;; esac\n')
        p.chmod(0o755)
    res = run(root, env, "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--array=0-6" in line, res.stderr


# ------------------------------------------------------------- the chained GPU run (instruction 016 3)
def _sbatch_lines(res) -> list:
    return [ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH")]


def test_the_chain_submits_one_link_per_slot_and_hangs_each_on_the_last(tmp_path):
    """A chain is links joined by afterany, and `afterany` is the load-bearing word.

    A link killed at its time limit has done its job -- it leaves a checkpoint for the next one --
    so `afterok` would cancel the remainder of the chain in exactly the case the chain exists for.
    The dependency has to name the previous link's own id, which `submit.sh` reads back out of
    sbatch's output; if that parse broke, every link would be submitted with no dependency and
    nine jobs would train the same seed at once.
    """
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "chain", "main1", "grn500", "lf_gfn", "0", "4")
    assert res.returncode == 0, res.stderr
    lines = _sbatch_lines(res)
    assert len(lines) == 4
    assert all("fir_gpu_chain.sbatch" in ln and "--account=test-account" in ln for ln in lines)
    assert "--dependency" not in lines[0]
    for i, line in enumerate(lines[1:], start=1):
        assert f"--dependency=afterany:{1000 + i}" in line, line
    assert "afterok" not in res.stdout


def test_the_last_link_of_a_chain_gets_the_longer_limit(tmp_path):
    """Phase 1 and phase 2 resume; the 100-episode evaluation does not.

    A cached-phase-1 link needs 14.3 measured minutes (phase 2 5.1, episodes 8.0), so a chain of
    ten-minute links alone would finish phase 1 and then thrash -- each later link retraining
    phase 2 from its own start and dying in the episodes again. The tail link is what stops that.
    """
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "chain", "main1", "grn500", "lf_gfn", "0", "3")
    lines = _sbatch_lines(res)
    assert [ln.count("--time=00:10:00") for ln in lines] == [1, 1, 0]
    assert "--time=00:20:00" in lines[-1]


def test_a_one_link_chain_is_all_tail(tmp_path):
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "chain", "main1", "grn500", "lf_gfn", "0", "1")
    assert res.returncode == 0, res.stderr
    assert _sbatch_lines(res) == [ln for ln in _sbatch_lines(res) if "--time=00:20:00" in ln]
    assert len(_sbatch_lines(res)) == 1


def test_the_chain_shapes_are_settable_so_both_can_be_measured(tmp_path):
    """Instruction 016 3 asks for the 10-minute and the 20-minute shape to be tested."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, dict(env, LINK_TIME="00:20:00", TAIL="00:40:00"),
              "chain", "main1", "grn500", "lf_gfn", "0", "2")
    lines = _sbatch_lines(res)
    assert "--time=00:20:00" in lines[0] and "--time=00:40:00" in lines[1]


@pytest.mark.parametrize("links", ["nine", "0", "-1"])
def test_a_chain_with_a_nonsense_link_count_submits_nothing(tmp_path, links):
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "chain", "main1", "grn500", "lf_gfn", "0", links)
    assert res.returncode != 0
    assert "STUB-SBATCH" not in res.stdout


def test_the_chain_template_asks_for_the_signal_and_passes_the_chaining_flags(tmp_path):
    """The three things that make a link resumable rather than merely short.

    Without `--signal=B:USR1@60` the job is killed with no warning and loses everything since the
    last periodic save; without `--checkpoint-dir` nothing is saved at all; without
    `--skip-if-done` the links after the one that finishes retrain the seed and overwrite its
    record. Each is one line, and each has been left out of a template before.
    """
    text = (REPO / "slurm/fir_gpu_chain.sbatch").read_text()
    assert "#SBATCH --signal=B:USR1@60" in text
    assert "--checkpoint-dir" in text and "--skip-if-done" in text
    assert "--dependency" not in text, "the dependency is submit.sh's job, not the template's"
    # one state directory per run, under scratch, keyed by the run's identity
    assert '$SCRATCH_DIR/state/${EXP}/${TASK}/${METHOD}/seed${SEED}' in text


@pytest.mark.parametrize(("name", "script"), [("fir_gpu_chain.sbatch", "scripts/run.py"),
                                              ("fir_gpu_pack.sbatch", "scripts/pack_runs.py")])
def test_the_fir_chain_templates_exec_python_so_slurm_can_signal_it(name, script):
    """Instruction 016 s7, after VERIFY report 031 note 1: parse the template and check.

    `--signal=B:USR1@60` delivers to the batch *shell*. A shell defers a signal until its
    foreground child exits, so Python never saw SIGUSR1 and the 60-second warning was thrown away;
    the link still stopped cleanly, but only because SIGTERM at the kill does the same thing with
    no warning at all, which leaves the periodic checkpoint as the only safety net. BUILD's own CLI
    test passed throughout, because it sends SIGUSR1 to Python directly -- which is exactly why
    this check has to be made against the template text.

    `exec` is the remedy instruction 016 s7 prefers over a trap, because it removes the shell
    rather than teaching it to forward: there is then nothing between Slurm and Python to defer
    anything.
    """
    text = (REPO / "slurm" / name).read_text()
    assert f"exec python {script}" in text, (
        f"{name} runs python as a child of the batch shell, so --signal=B:USR1 never reaches it")
    # and nothing live after it, or that code would silently never run. The exec'd command may
    # span several lines with trailing backslashes, so the continuation is consumed first.
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith(f"exec python {script}"))
    i = start
    while lines[i].rstrip().endswith("\\"):
        i += 1
    rest = [ln.strip() for ln in lines[i + 1:]]
    assert not [ln for ln in rest if ln and not ln.startswith("#")], \
        f"{name} has live code after the exec, which can never run: {rest!r}"


def test_the_pack_kind_passes_its_item_list_through(tmp_path):
    """One allocation, several cached runs. The item list is one env var, so it must survive
    quoting: `lf_gfn:0 lf_cem:0` reaching the job as two items and not as one nonsense item."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "pack", "main1", "grn500", "lf_gfn:0 lf_cem:0")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "fir_gpu_pack.sbatch" in line
    assert "ITEMS=lf_gfn:0 lf_cem:0" in line
    assert "--account=test-account" in line


def test_the_pack_template_never_trains_phase_1_by_accident(tmp_path):
    """Packing is for runs whose world model is already cached; a phase-1 run needs 1.373 GPU-h
    and belongs in a chain of short links. The template says so, and routes through pack_runs.py,
    which is where the stop-before-starting rule lives."""
    text = (REPO / "slurm/fir_gpu_pack.sbatch").read_text()
    assert "scripts/pack_runs.py" in text
    assert "--reserve" in text and "--checkpoint-root" in text
    assert "fir_gpu_chain.sbatch" in text, "the template should point phase-1 runs at the chain"


# ---------------------------------------------------------------------------
# --cluster lumi (instruction 017 s2). LUMI is the main GPU platform from 2026-12-14; Fir keeps
# the CPU work, so the default must stay `fir` and every command written before 017 must still
# mean what it said.
# ---------------------------------------------------------------------------

DUMMY_PROJECT = "project_1234567"      # instruction 010's dummy convention; never a real id


def test_the_default_cluster_is_still_fir(tmp_path):
    """No --cluster means Fir, with no lumi.env.local present at all.

    Every submission in slurm/README.md, in the reports and in the tau array's own docstring was
    written without the flag. If the default moved, those commands would start submitting GPU work
    to a cluster whose data had not been copied yet, or CPU work away from the machine whose
    scratch holds the shards the job reads.
    """
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "one", "main1", "grn500", "lf_gfn", "", "0")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "fir_gpu.sbatch" in line and "lumi" not in line


def test_the_cluster_flag_must_come_first(tmp_path):
    """Every other argument is positional, so a flag accepted anywhere would have to be filtered
    out of "$@" before the positional reads. Put after the kind, it is read AS a positional -- so
    this pins that it is refused rather than silently taken for an experiment name."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "one", "--cluster", "lumi", "main1", "grn500", "lf_gfn")
    # "--cluster" lands in EXP and "lumi" in TASK; what must not happen is a LUMI submission
    assert "lumi_gpu.sbatch" not in res.stdout


@pytest.mark.parametrize(("kind", "args", "template"), [
    ("one", ("main1", "grn500", "lf_gfn", "", "0"), "lumi_gpu.sbatch"),
    ("seeds", ("main1", "grn500", "lf_gfn"), "lumi_gpu.sbatch"),
    ("chain", ("main1", "grn500", "lf_gfn", "0", "1"), "lumi_gpu.sbatch"),
    ("pack", ("main1", "grn500", "lf_gfn:0 lf_cem:0"), "lumi_gpu_pack.sbatch"),
    ("cpu", ("python scripts/prepare_graph.py --task grn500 --seed", "0-9"), "lumi_cpu_array.sbatch"),
    ("probe", ("grn500", "lf_gfn", "det"), "lumi_gpu_probe.sbatch"),
    ("gpu1", ("python scripts/supervised_reference.py --data-root /x",), "lumi_gpu_one.sbatch"),
])
def test_each_lumi_kind_submits_a_lumi_template(tmp_path, kind, args, template):
    """Five templates serve seven kinds on LUMI, because that partition grants hours where Fir
    granted ten minutes: the single run, the ten-seed array and a chain link are the same file.
    What must never happen is a `--cluster lumi` submission reaching a `fir_*` template -- it would
    load Fir's modules, read Fir's scratch and charge Fir's account."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "--cluster", "lumi", kind, *args)
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert template in line, line
    assert "fir_" not in line, line
    assert f"--account={DUMMY_PROJECT}" in line, line


def test_the_lumi_seed_array_is_the_ten_seeds(tmp_path):
    """Fir's seeds template carries `#SBATCH --array=0-9`; LUMI's GPU template cannot, because the
    same file is also the single run. So submit.sh adds the array, and seeds 0-9 are the protocol's
    seeds -- an array of the wrong size is a silently incomplete experiment."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "--cluster", "lumi", "seeds", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--array=0-9" in line
    # and SBATCH_EXTRA still wins, for a rerun of one seed
    res = run(root, dict(env, SBATCH_EXTRA="--array=3"), "--cluster", "lumi",
              "seeds", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--array=3" in line and "--array=0-9" not in line


def test_the_one_command_gpu_kind_passes_the_command_and_no_seed(tmp_path):
    """`gpu1` is the GPU mirror of `cpu1`: one arbitrary command, no EXP/TASK/METHOD/SEED. A seed
    reaching it would be meaningless -- the command carries its own arguments -- and an empty CMD
    must fail at the template rather than run `python` with none."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    cmd = "python scripts/supervised_reference.py --data-root /x --methods ridge"
    res = run(root, env, "--cluster", "lumi", "gpu1", cmd)
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert f"CMD={cmd}" in line, line
    assert "SEED=" not in line, line
    text = (REPO / "slurm" / "lumi_gpu_one.sbatch").read_text()
    assert 'CMD:?' in text, "an absent CMD must stop the job, not run an empty command"


def test_the_one_command_gpu_kind_needs_a_command(tmp_path):
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "--cluster", "lumi", "gpu1")
    assert res.returncode != 0
    assert "STUB-SBATCH" not in res.stdout


def test_a_kind_with_no_lumi_template_fails_loudly_and_names_the_file(tmp_path):
    """`cpu1` has no LUMI template. The failure that matters is the quiet one: falling back to
    `fir_cpu_one.sbatch` would submit a job that loads Fir's modules on a LUMI node, or -- worse,
    if it ran -- charge the wrong allocation. So the lookup refuses, and says which file it wanted.

    `tune` was on this list until `slurm/lumi_tune_array.sbatch` was written for instruction 017
    s7's sweeps; it is covered by the test below instead. `cpu1` stays missing on purpose: LUMI's
    `small` partition is inside the `csc_security_response` reservation and has no usable nodes, so
    a single-CPU LUMI job has nowhere to run and should refuse rather than queue forever."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "--cluster", "lumi", "cpu1", "python scripts/count_admissible.py")
    assert res.returncode != 0, res.stdout
    assert "STUB-SBATCH" not in res.stdout
    assert "slurm/lumi_cpu_one.sbatch" in res.stderr


def test_a_lumi_tuning_sweep_is_submitted_with_its_own_template(tmp_path):
    """Not `fir_tune_array.sbatch` and not `lumi_gpu.sbatch`. A ten-seed array differs from one run
    only in the seed, which is why `tpl` maps `lumi:seeds_array` onto the single-run template; a
    tuning task differs in the seed AND the configuration index AND the budget, so reusing that
    template would run 20 full-budget final runs on seeds 0-19 and call them a sweep."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "--cluster", "lumi", "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "slurm/lumi_tune_array.sbatch" in line
    assert f"--account={DUMMY_PROJECT}" in line
    # sized from the method's own configuration count, like Fir's
    assert "--array=0-6" in line
    assert "METHOD=lf_gfn" in line and "PHASE1=0" in line


def test_the_lumi_world_model_sweep_passes_phase1_through(tmp_path):
    """PHASE1=1 is what makes one sweep serve all five LF methods (D-42/DEV-008). Dropped on the
    way to the template, the sweep would train 20 world models AND 20 planners, and the planner
    sweeps would then have nothing selected to load."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, dict(env, PHASE1="1"), "--cluster", "lumi",
              "tune", "main1", "grn500", "world_model")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "PHASE1=1" in line and "slurm/lumi_tune_array.sbatch" in line


def test_an_unknown_cluster_is_refused_before_anything_is_submitted(tmp_path):
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "--cluster", "narnia", "one", "main1", "grn500", "lf_gfn")
    assert res.returncode == 1
    assert "narnia" in res.stderr and "STUB-SBATCH" not in res.stdout


def test_a_missing_lumi_env_local_is_refused_and_names_that_file(tmp_path):
    """The Fir guard's lesson (VERIFY 003 blocking issue 2) applied to the second cluster: refuse
    on the VALUE, and tell the reader which git-ignored file to create."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=None)
    res = run(root, env, "--cluster", "lumi", "one", "main1", "grn500", "lf_gfn")
    assert res.returncode == 2
    assert "lumi.env.local" in res.stderr and "LUMI_PROJECT" in res.stderr
    assert "STUB-SBATCH" not in res.stdout


def test_the_lumi_templates_bill_one_eighth_of_a_node():
    """LUMI-G bills a job for the largest share of a node it ties up, over cores, memory and GCDs
    alike. A node is 8 GCDs, 56 allocatable cores and 480 GB, so one GCD's share is 7 cores and
    60 GB; an eighth core or one extra gigabyte doubles what the same run costs the allocation.
    These are ceilings set by the billing rule, which is why they are pinned rather than tuned.

    Found by asking the directory which templates request a GCD, not from a list of the two anyone
    had thought about -- the same reason the exec test below is parametrised. A template added
    later must not be able to miss this, and `lumi_tune_array.sbatch` was added later.
    """
    gpu_templates = [q for q in sorted((REPO / "slurm").glob("lumi_*.sbatch"))
                     if "--gpus-per-node" in q.read_text()]
    assert len(gpu_templates) >= 4, [q.name for q in gpu_templates]
    for q in gpu_templates:
        text, name = q.read_text(), q.name
        assert "#SBATCH --partition=small-g" in text, name
        assert "#SBATCH --gpus-per-node=1" in text, name
        assert "#SBATCH --cpus-per-task=7" in text, name
        assert "#SBATCH --mem=60G" in text, name


@pytest.mark.parametrize("name",
                         sorted(q.name for q in (REPO / "slurm").glob("lumi_*.sbatch")))
def test_the_lumi_templates_exec_python_so_slurm_can_signal_it(name):
    """VERIFY report 031 note 1. Slurm's `--signal=B:` reaches the batch *shell*, and a shell
    defers a signal until its foreground child exits, so run.py's SIGUSR1 handler never fired: the
    link stopped cleanly only because SIGTERM at the kill does the same thing, with no warning at
    all. On LUMI there are two shells between Slurm and Python -- the batch shell and the one
    inside `singularity exec` -- so both must be replaced.

    Parametrised over the directory rather than a list of names: the Fir version of this was first
    fixed in the two templates anyone had thought about, and job 10369408 then failed in a third.
    A template added later must not be able to miss this.
    """
    text = (REPO / "slurm" / name).read_text()
    assert "exec singularity exec" in text, name
    assert text.count("\n  exec ") >= 1, f"{name} does not exec inside the container"


@pytest.mark.parametrize("name",
                         sorted(q.name for q in (REPO / "slurm").glob("lumi_*.sbatch")))
def test_no_lumi_template_hard_codes_an_account_or_a_project_id(name):
    """The id is the secret (instruction 017 s0). It is passed as --account from submit.sh, which
    reads it from the git-ignored .env.local, and it must not be written in a committed file --
    including as an example, which is how the Fir account nearly got in."""
    text = (REPO / "slurm" / name).read_text()
    assert "#SBATCH --account" not in text, name
    import re as _re
    assert not _re.search(r"project_\d+", text), f"{name} holds a literal project id"


def test_the_lumi_probe_files_its_record_away_from_the_h100s():
    """The first LUMI probe overwrote the H100's record, and D-1 keeps that one.

    `result_path` is (experiment, task, method, seed) and carries no device, so two platforms
    probing the same method and seed collide. D-1 says every timing number in the paper comes from
    ONE GPU type and instruction 017 §3 keeps the H100 figure in `docs/BUDGET.md` as the
    cross-check on the GCD's -- which only works if both records exist. Nothing in the record's own
    fields prevents the collision, so the template has to.
    """
    text = (REPO / "slurm/lumi_gpu_probe.sbatch").read_text()
    assert "--experiment" in text, "the LUMI probe does not name its own experiment"
    assert "lumi-gpu-cost-probe" in text
    assert "g1-gpu-cost-probe" not in text, "the LUMI probe must not write the H100's path"
    # and the flag it relies on exists, with the H100's name still the default
    probe = (REPO / "scripts/probe_gpu_cost.py").read_text()
    assert 'ap.add_argument("--experiment", default="g1-gpu-cost-probe"' in probe


def test_the_lumi_probe_runs_with_nothing_but_an_account():
    """Every variable the probe hands its script has a default, so a bare submission works.

    `set -u` holds inside the container, so an un-set variable is not a mild default-to-empty: it
    aborts. The abort lands eight seconds after Slurm has committed a GCD to the job, with the
    reason -- `METHOD: unbound variable` -- printed twenty lines below a `rocm-smi` dump that looks
    like the real output. Jobs 24493264-24493266 died that way and were read as a GPU problem.

    An account is the one thing the template cannot supply: a bare `sbatch` on LUMI lands in
    `default_no_project`, whose MaxSubmit is 0, so it is refused at submission time rather than
    after an allocation -- a failure that announces itself, which is why it is not covered here.
    """
    text = (REPO / "slurm/lumi_gpu_probe.sbatch").read_text()
    body = text.split("singularity exec", 1)[1]
    # every `$NAME` the container body reads, minus the ones the environment or Slurm provides
    supplied = {"LUMI_SIF", "VENV", "PWD", "PYTHONPATH", "SCRATCH_DIR", "DET_FLAG"}
    needed = {m for m in re.findall(r'\$\{?([A-Z_][A-Z0-9_]*)\}?', body)} - supplied
    assert "METHOD" in needed, "the test is reading the wrong part of the template"
    for name in sorted(needed):
        assert re.search(rf'export [^\n]*\b{name}="\$\{{{name}:-', text), (
            f"{name} reaches the container with no default, so a bare submission aborts under "
            f"set -u after the GCD is allocated")


# ------------------------------------------- the sha pin on a planner sweep (instruction 016 §6)
# The world-model cache key carries the git sha (VERIFY 031 note 1, kept deliberately: dropping it
# would let a commit that changes phase 1 serve the old weights). A planner sweep reuses the
# models the --phase1-only sweep trained, so it has to run at that sweep's commit. Submitted from
# another, all 20 array tasks miss the cache and run.py refuses each one -- which is 20 failures
# discovered an hour later instead of one message before anything is queued.

WM_SHA = "a" * 40
OTHER_SHA = "b" * 40


def test_a_planner_sweep_from_the_wrong_commit_is_refused_before_anything_is_queued(tmp_path):
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, dict(env, WM_SHA_ANSWER=WM_SHA, HEAD_SHA_ANSWER=OTHER_SHA),
              "tune", "main1_tune", "grn500", "lf_gfn")
    assert res.returncode == 6, (res.returncode, res.stdout, res.stderr)
    assert "STUB-SBATCH" not in res.stdout, "it queued the sweep anyway"
    # both shas named, so the reader can tell which way round it is
    assert WM_SHA in res.stderr and OTHER_SHA in res.stderr
    # and the command it expects, which instruction 016 §6 asks for by name
    assert f"git worktree add ../Latent-Flow-JEPA-wt-planner {WM_SHA}" in res.stderr


def test_a_planner_sweep_from_the_right_commit_is_submitted(tmp_path):
    """The other half. A check that refused both ways would pass the test above and block all
    work, so the agreeing case has to be pinned too."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, dict(env, WM_SHA_ANSWER=WM_SHA, HEAD_SHA_ANSWER=WM_SHA),
              "tune", "main1_tune", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "fir_tune_array.sbatch" in line and "--array=0-6" in line


def test_the_world_model_sweep_itself_is_exempt(tmp_path):
    """PHASE1=1 *is* the sweep that trains the models, so there is nothing for it to reuse and no
    commit for it to match. Checking it would make the sweep unsubmittable from any commit once a
    previous selection existed -- including the re-run that a changed phase 1 requires."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, dict(env, PHASE1="1", WM_SHA_ANSWER=WM_SHA, HEAD_SHA_ANSWER=OTHER_SHA),
              "tune", "main1_tune", "grn500", "world_model")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "PHASE1=1" in line


def test_a_planner_sweep_with_no_selection_yet_is_submitted(tmp_path):
    """Before the world-model sweep has been selected there is no sha to match, and that is the
    normal state rather than an error. An empty answer must not be compared against HEAD."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, dict(env, WM_SHA_ANSWER="", HEAD_SHA_ANSWER=OTHER_SHA),
              "tune", "main1_tune", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    assert any(ln.startswith("STUB-SBATCH") for ln in res.stdout.splitlines())


@pytest.mark.parametrize("template", ["slurm/lumi_gpu.sbatch", "slurm/lumi_gpu_pack.sbatch"])
def test_every_lumi_template_that_runs_a_seed_requires_a_prepared_graph(template):
    """LUMI consumes graphs and never builds them, and the templates are where that is enforced.

    Instruction 017 §2's parity check fails: SERGIO on LUMI reproduces every structural array of a
    seed's graph bit for bit and its simulated output only to about 5 ULP. The size is not the
    argument -- the protocol's comparison is paired across seeds, so a seed whose start-state pool
    was built here is not the instance the Fir seeds are paired against. Before
    `--require-graph-cache` existed, a miss built the graph silently, and because the cache key
    carries the commit, a miss is what any ordinary commit produces.
    """
    text = (REPO / template).read_text()
    assert "--require-graph-cache" in text, (
        f"{template} can start a run that builds its own graph on the cluster whose graphs differ")
    run = (REPO / "scripts/run.py").read_text()
    assert '"--require-graph-cache", action="store_true"' in run, "the flag it passes does not exist"


def test_the_fir_templates_do_not_require_a_prepared_graph():
    """Fir is where graphs are prepared, so requiring one there would refuse the first run.

    The flag is about one cluster's SERGIO disagreeing with the other's, and Fir is the reference.
    Pinning this so the LUMI rule does not get copied across as a tidy symmetry.
    """
    for template in ("slurm/fir_gpu_chain.sbatch", "slurm/fir_gpu_pack.sbatch"):
        assert "--require-graph-cache" not in (REPO / template).read_text(), template


def test_a_sha_check_that_errors_refuses_the_sweep_instead_of_skipping_itself(tmp_path):
    """VERIFY report 032 note 4: the check used to run with `|| true`, so a traceback out of
    `tuning_plan.py` -- a malformed selected.json, an import error, a renamed field -- was
    indistinguishable from "no selection yet" and submitted the sweep the check exists to refuse.

    A guard that fails open is worse than no guard: it reads as a guarantee in the log. The two
    quiet outcomes have to be told apart, and only the exit-0-with-no-output one may pass."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, dict(env, WM_SHA_ANSWER="",
                         WM_SHA_STDERR="Traceback (most recent call last): KeyError", WM_SHA_RC="1"),
              "tune", "main1_tune", "grn500", "lf_gfn")
    assert res.returncode == 7, (res.returncode, res.stdout, res.stderr)
    assert "STUB-SBATCH" not in res.stdout, "it queued the sweep after the check failed"
    assert "Traceback" in res.stderr, "the error that caused the refusal is not shown"
    assert "exited 1" in res.stderr


def test_an_erroring_sha_check_still_exempts_the_world_model_sweep(tmp_path):
    """PHASE1=1 never reaches the check at all, so making the check fail must not block the one
    sweep that has nothing to reuse -- otherwise a broken selected.json would make the fix for it
    unsubmittable."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, dict(env, PHASE1="1", WM_SHA_ANSWER="boom", WM_SHA_RC="1"),
              "tune", "main1_tune", "grn500", "world_model")
    assert res.returncode == 0, res.stderr
    assert "STUB-SBATCH" in res.stdout


def test_lumi_sizes_its_tuning_array_through_the_container(tmp_path):
    """The LUMI login node cannot run this package's Python at all. `$VENV/bin/python` exists and
    is broken -- the venv was built inside the container against its 3.12, so outside it the shim
    falls through to /usr/bin/python3, which is 3.6.15 and fails on `from __future__ import
    annotations` in `latentflow/utils/device.py`. The symptom is a SyntaxError in a file with
    nothing to do with tuning, so it reads as a broken repository rather than the wrong
    interpreter; it is what the first real `submit.sh tune` on LUMI hit.

    Pinned by watching for the stub's marker on stderr: the sizing call must go through
    `singularity`, not through whatever `python3` the login node happens to have."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "--cluster", "lumi", "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    calls = tmp_path / "bin" / ".singularity_calls"
    assert calls.is_file(), "the sizing call did not go through the container"
    assert "tuning_plan.py" in calls.read_text()
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "--array=0-6" in line, "the container call did not produce a usable count"


def test_fir_does_not_go_through_a_container_to_size_its_array(tmp_path):
    """The other half. Fir has no container; routing it through one would break every Fir sweep,
    and a test that only checked LUMI would pass with `lf_python` unconditionally wrapping."""
    root, env = sandbox(tmp_path, account="test-account")
    res = run(root, env, "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    assert not (tmp_path / "bin" / ".singularity_calls").exists()
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "fir_tune_array.sbatch" in line and "--array=0-6" in line


def test_container_noise_on_stderr_is_not_mistaken_for_the_selected_commit(tmp_path):
    """The LUMI container writes `sysfs nodes path '/sys/class/kfd/...' does not exist` to stderr
    every time it starts. The check used to capture the helper with `2>&1`, so that warning became
    the value compared against HEAD: every planner sweep on this cluster would have been refused
    with a message naming a ROCm warning as the commit the world models were trained at.

    The quiet half matters as much: with a selection present and matching, noise on stderr must
    not turn an agreeing check into a mismatch."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    noise = "W20261215 03:41:58 agent.cpp:608] sysfs nodes path does not exist"
    # no selection yet, plus noise: still submits
    res = run(root, dict(env, WM_SHA_ANSWER="", WM_SHA_STDERR=noise),
              "--cluster", "lumi", "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    assert "STUB-SBATCH" in res.stdout, "noise on stderr blocked a sweep with nothing to match"
    # a selection that agrees with HEAD, plus noise: still submits
    res = run(root, dict(env, WM_SHA_ANSWER=WM_SHA, HEAD_SHA_ANSWER=WM_SHA, WM_SHA_STDERR=noise),
              "--cluster", "lumi", "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    assert "STUB-SBATCH" in res.stdout
    # and a real mismatch is still caught with the noise present
    res = run(root, dict(env, WM_SHA_ANSWER=WM_SHA, HEAD_SHA_ANSWER=OTHER_SHA, WM_SHA_STDERR=noise),
              "--cluster", "lumi", "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 6, (res.returncode, res.stderr)
    assert noise not in res.stderr.split("world models trained at:")[-1].splitlines()[0]


def test_lumi_loads_the_container_bindings_before_using_the_container(tmp_path):
    """Without `lumi-aif-singularity-bindings` the container cannot see /project, and the error it
    produces is `$VENV/bin/activate: No such file or directory` -- a missing venv, apparently, and
    not a missing mount. `-B /project` is not a substitute: /project is a symlink to /projappl, so
    binding it binds a symlink whose target is still outside the container. Both were tried on the
    cluster before this line was written."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, env, "--cluster", "lumi", "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode == 0, res.stderr
    calls = (tmp_path / "bin" / ".module_calls").read_text()
    assert "lumi-aif-singularity-bindings" in calls, calls


def test_a_lumi_submit_that_cannot_load_the_bindings_refuses(tmp_path):
    """And says what is wrong. Left to itself the next error is about a venv that is in fact
    there, on a cluster where the repository is fine and the mount is not."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    (tmp_path / "bin" / "module").write_text('#!/bin/bash\nexit 1\n')
    (tmp_path / "bin" / "module").chmod(0o755)
    res = run(root, env, "--cluster", "lumi", "tune", "main1", "grn500", "lf_gfn")
    assert res.returncode != 0
    assert "STUB-SBATCH" not in res.stdout
    assert "bindings" in res.stderr


@pytest.mark.parametrize("name",
                         sorted(q.name for q in (REPO / "slurm").glob("*.sbatch")))
def test_no_template_reads_a_variable_before_the_line_that_defaults_it(name):
    """A template that resolves `VAR="${VAR:-...}"` must not use `$VAR` on an earlier line.

    Twice now. `slurm/lumi_gpu_probe.sbatch` read `$METHOD` with no default and `set -u` killed
    jobs 24493264-24493266 eight seconds in, with the reason twenty lines below a rocm-smi dump.
    Then `slurm/lumi_gpu.sbatch` built `$STATE` from `$SEED` eleven lines ABOVE the line that
    resolves SEED from the array task id -- which works for a single run, where SEED arrives
    exported from `sbatch --export`, and kills every task of an array. All ten tasks of job
    24507423 died in four seconds that way.

    Both failures look identical from outside: a job that is allocated a GCD, prints a hardware
    dump, and exits non-zero before anything of the run has happened. Parametrised over the whole
    directory, Fir included, because the next one will be in a template nobody is thinking about.
    """
    import re as _re
    lines = (REPO / "slurm" / name).read_text().splitlines()
    code = [(i, ln) for i, ln in enumerate(lines) if not ln.lstrip().startswith("#")]
    # Every variable the template resolves for itself, in order of resolution.
    defaults = {}
    for i, ln in code:
        m = _re.match(r'^\s*(?:export\s+)?([A-Z_][A-Z0-9_]*)=.*\$\{\1(:[-?])', ln)
        if m and m.group(1) not in defaults:
            defaults[m.group(1)] = i
    for var, def_line in defaults.items():
        use = _re.compile(rf'\$\{{?{var}\b')
        earlier = [(i, ln) for i, ln in code if i < def_line and use.search(ln)]
        assert not earlier, (
            f"{name} reads ${var} on line {earlier[0][0] + 1} but only resolves it on line "
            f"{def_line + 1}:\n    {earlier[0][1].strip()}\n  Under `set -u` that aborts the job "
            f"before anything of the run has happened.")


# ------------------------------------------------------------------------------------------
# D-55 (instruction 021 section 1): a tuning array has to be runnable at another budget
# ------------------------------------------------------------------------------------------


def test_a_tuning_array_passes_extra_overrides_through(tmp_path):
    """D-55 re-runs the 20-configuration sweep at `protocol.tuning_budget_fraction=1.0`.

    Without this passthrough the only two ways to do that were to edit the template -- which
    changes the commit, and the prepared-graph cache key carries the commit (D-48(b)), so every
    task of the array would then miss a graph that LUMI is not allowed to build (D-50/D-51) -- or
    to hand-write the `sbatch --export` line, which is how array 24559623 filed twenty records
    under `main1_tune_tune`.
    """
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, dict(env, PHASE1="1"), "--cluster", "lumi", "tune", "main1", "grn500",
              "world_model", "protocol.tuning_budget_fraction=1.0")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "OVR=protocol.tuning_budget_fraction=1.0" in line


def test_a_tuning_array_with_no_overrides_still_exports_an_empty_OVR(tmp_path):
    """`set -u` is on in both templates, so a merely-unset OVR kills every task of the array --
    which is exactly how all ten tasks of job 24507423 died on an unbound SEED."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, dict(env, PHASE1="1"), "--cluster", "lumi", "tune", "main1", "grn500",
              "world_model")
    assert res.returncode == 0, res.stderr
    line = next(ln for ln in res.stdout.splitlines() if ln.startswith("STUB-SBATCH"))
    assert "OVR=" in line


@pytest.mark.parametrize("template", ["slurm/lumi_tune_array.sbatch",
                                      "slurm/fir_tune_array.sbatch"])
def test_both_tuning_templates_put_the_overrides_after_every_flag(template):
    """`scripts/run.py` reads bare key=value as a `nargs="*"` positional, and argparse cannot
    resume one: a flag after them is read as another override and the run dies on an unknown key.
    Both clusters, because a passthrough that works on one and is dropped on the other brings a
    sweep back at the wrong budget with nothing in the record to say so."""
    text = (REPO / template).read_text()
    assert "$OVR" in text
    line = next(ln for ln in text.splitlines() if "tune.config_index" in ln and "OVR" in ln)
    assert line.rstrip().endswith("$OVR")
    assert line.index("tune.config_index") < line.index("$OVR")


def test_a_tuning_array_refuses_an_override_of_its_configuration_index(tmp_path):
    """The array task id owns `tune.config_index`, and OVR is appended after it on the command
    line, so an override would win: one `--array=0-19` would run the SAME configuration under
    twenty seeds and every record would name the configuration the caller passed. Refused rather
    than documented, because all twenty records would be well-formed."""
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, dict(env, PHASE1="1"), "--cluster", "lumi", "tune", "main1", "grn500",
              "world_model", "tune.config_index=5")
    assert res.returncode == 8
    assert "array task id" in res.stderr
    assert "STUB-SBATCH" not in res.stdout


def test_the_configuration_index_refusal_also_catches_it_beside_another_override(tmp_path):
    root, env = sandbox(tmp_path, account="test-account", lumi_project=DUMMY_PROJECT)
    res = run(root, dict(env, PHASE1="1"), "--cluster", "lumi", "tune", "main1", "grn500",
              "world_model", "protocol.tuning_budget_fraction=1.0 tune.config_index=5")
    assert res.returncode == 8
    assert "STUB-SBATCH" not in res.stdout
