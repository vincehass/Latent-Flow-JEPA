import json

import numpy as np
import pytest

from latentflow.utils.config import apply_override, config_hash, deep_merge
from latentflow.utils.results import check_record, save_result
from latentflow.utils.seed import derive_seed, make_rng, seed_everything, tuning_seed


def test_seed_everything_reproducible():
    seed_everything(3)
    a = np.random.rand(3)
    seed_everything(3)
    assert np.allclose(a, np.random.rand(3))


def test_derive_seed_stable_and_distinct():
    assert derive_seed(0, "env") == derive_seed(0, "env")
    assert derive_seed(0, "env") != derive_seed(1, "env")
    assert make_rng(5, "x").integers(1 << 30) == make_rng(5, "x").integers(1 << 30)
    assert tuning_seed(0) == 100


def test_config_merge_override_hash():
    cfg = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}})
    assert cfg == {"a": {"b": 3, "c": 2}}
    apply_override(cfg, "a.b=1e-3")
    assert cfg["a"]["b"] == 1e-3
    h = config_hash({**cfg, "seed": 1})
    assert h == config_hash({**cfg, "seed": 2})  # seed excluded


def test_an_override_that_names_an_undeclared_key_is_an_error():
    """This test used to assert the opposite, and the old behaviour cost us a tuning harness.

    `slurm/fir_tune_array.sbatch` passed `protocol.budget_fraction=0.5` -- the declared key is
    `protocol.tuning_budget_fraction` -- and `tune.config_index=$J`, which nothing read. Both were
    accepted, so a tuning array would have trained 20 identical full-budget models and selected
    between their seeds. A silent key is the failure mode that a typo in a 60-GPU-hour submitter
    deserves least.
    """
    cfg = {"a": {"b": 1}}
    with pytest.raises(KeyError, match="no config file declares"):
        apply_override(cfg, "a.d=2")
    with pytest.raises(KeyError, match="no config file declares"):
        apply_override(cfg, "z.y=2")
    assert cfg == {"a": {"b": 1}}                      # and nothing was written on the way out
    apply_override(cfg, "a.d=2", strict=False)         # deliberate, and the caller has to say so
    assert cfg["a"]["d"] == 2


def test_save_result_roundtrip(tmp_path):
    p = save_result(tmp_path, "main1", "grn500", "lf_gfn", 0, {"sr": 0.5}, {"x": 1}, "cpu", 1.0)
    rec = json.loads(p.read_text())
    assert rec["seed"] == 0 and rec["metrics"]["sr"] == 0.5
    problems = check_record(rec)
    assert all("missing" not in q for q in problems)


def test_a_record_never_carries_the_cluster_account_in_a_path(monkeypatch):
    """`prompts/BUILD.md`'s security rule: no username or account reaches this public repo.

    `scripts/run.py` records the data root it loaded from. On Fir that resolves under `$SCRATCH`,
    which is `/scratch/<user>`, so without this the first Fir run to write a record would have
    committed the account name. The queued M1.5 pilot is that run.
    """
    from latentflow.utils.results import anonymise_path

    monkeypatch.setenv("USER", "someuser")
    monkeypatch.setenv("SCRATCH_DIR", "/scratch/someuser/Latent-Flow-JEPA")
    monkeypatch.setenv("HOME", "/home/someuser")

    out = anonymise_path("/scratch/someuser/Latent-Flow-JEPA/data/grn500")
    assert out == "$SCRATCH_DIR/data/grn500"          # still says which dataset
    assert "someuser" not in out

    # a path under $HOME, and one the variables do not cover: the user name still goes
    assert anonymise_path("/home/someuser/x") == "$HOME/x"
    assert "someuser" not in anonymise_path("/project/1234567/someuser/Latent-Flow-JEPA/d")
    assert anonymise_path(None) is None
    assert anonymise_path("/tmp/local/data") == "/tmp/local/data"   # nothing to hide, nothing lost


def test_anonymise_path_leaves_a_two_letter_user_name_alone(monkeypatch):
    """A short name would match inside half the words in a path, so it is left as it is.

    Dropping the substitution is the safe failure here: the prefix rules above still fire, and a
    two-letter login is not a realistic account on this cluster. Pinned so the behaviour is a
    decision rather than an accident of the `len > 2` test.
    """
    from latentflow.utils.results import anonymise_path

    monkeypatch.setenv("USER", "ab")
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    monkeypatch.delenv("SCRATCH", raising=False)
    monkeypatch.setenv("HOME", "/home/ab")
    assert anonymise_path("/home/ab/data/abalone") == "$HOME/data/abalone"


def test_peak_rss_is_read_in_the_right_unit_on_both_platforms(monkeypatch):
    """`ru_maxrss` is bytes on macOS and kibibytes on Linux (instruction 012 §5).

    `scripts/gen_maze_data.py` inlined the macOS reading, so its Maze2D peak RSS would have been
    1024x too small on Fir. One helper now serves both generators; this pins the unit, because
    the bug is invisible on the machine the code was written on -- on macOS the old expression
    and the new one are the same arithmetic.
    """
    import os as _os
    import resource as _resource

    from latentflow.utils.results import peak_rss_mb

    class Usage:
        ru_maxrss = 3 * 1024 * 1024            # 3 MB in bytes, or 3 GiB in kibibytes

    monkeypatch.setattr(_resource, "getrusage", lambda _who: Usage)
    monkeypatch.setattr(_os, "uname", lambda: type("U", (), {"sysname": "Darwin"})())
    assert peak_rss_mb() == pytest.approx(3.0)
    monkeypatch.setattr(_os, "uname", lambda: type("U", (), {"sysname": "Linux"})())
    assert peak_rss_mb() == pytest.approx(3072.0)


def test_a_record_never_carries_the_allocation_id_either(monkeypatch):
    """Job 10468399: the user name was masked and the **allocation id** was not.

    The prefix substitution only fires when the path starts with one of the variables *as that
    job saw them*, and `PROJECT_DIR` was not in that job's environment, so a worktree path under
    the project directory came back as `/project/<id>/$USER/...`. An allocation id names the
    group as surely as a login names the person, so it goes whatever the environment held.
    """
    from latentflow.utils.results import anonymise_path

    monkeypatch.setenv("USER", "someuser")
    monkeypatch.delenv("PROJECT_DIR", raising=False)
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    monkeypatch.delenv("SCRATCH", raising=False)

    out = anonymise_path("/project/1234567/someuser/Latent-Flow-JEPA-wt-oracle/scratch/g_0")
    assert "1234567" not in out
    assert "someuser" not in out
    assert out == "/project/$PROJECT_ID/$USER/Latent-Flow-JEPA-wt-oracle/scratch/g_0"


def test_anonymising_a_path_does_not_eat_a_directory_called_scratch(monkeypatch):
    """The part that carries information has to survive.

    A rule over `/scratch/<anything>` would also rewrite any directory named `scratch`, so
    `.../scratch/grn_graph_oracle_0` would come back as `.../scratch/$USER` -- masking which graph
    the workdir was for, which names nobody, while the allocation id went right past it.
    """
    from latentflow.utils.results import anonymise_path

    monkeypatch.setenv("USER", "someuser")
    monkeypatch.delenv("PROJECT_DIR", raising=False)
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    monkeypatch.delenv("SCRATCH", raising=False)

    out = anonymise_path("/project/1234567/someuser/repo/scratch/grn_graph_oracle_0")
    assert out.endswith("/scratch/grn_graph_oracle_0")
    assert "1234567" not in out and "someuser" not in out


@pytest.mark.parametrize("root", ["/project", "/projappl", "/scratch", "/flash"])
def test_a_record_never_carries_a_lumi_allocation_id_under_any_of_its_roots(monkeypatch, root):
    """LUMI writes the allocation as a path *segment*, `project_<digits>` (instruction 017 s0).

    Fir's rule is `/project/<digits>` -- the id is the segment *after* `/project`. LUMI mounts the
    same allocation under four roots and spells the id *as* the segment, so Fir's rule matches none
    of them: `/scratch/project_1234567/x` would have gone into a public record intact. The GPU work
    moves to LUMI, so from now on most records are written there.

    Parametrised over the four roots rather than written for the two the instruction names, because
    the rule is about the segment and not the root, and a fifth mount would otherwise be a silent
    leak. Dummy id throughout, per instruction 010.
    """
    from latentflow.utils.results import anonymise_path

    monkeypatch.setenv("USER", "someuser")
    for var in ("SCRATCH_DIR", "SCRATCH", "FLASH_DIR", "PROJECT_DIR"):
        monkeypatch.delenv(var, raising=False)
    out = anonymise_path(f"{root}/project_1234567/someuser/Latent-Flow-JEPA/data/grn500")
    assert "1234567" not in out and "someuser" not in out
    assert out == f"{root}/project_$PROJECT_ID/$USER/Latent-Flow-JEPA/data/grn500"
    assert out.endswith("/data/grn500")        # still says which dataset


def test_the_lumi_flash_root_is_substituted_like_scratch(monkeypatch):
    """`/flash` is LUMI's NVMe tier and is where a run's scratch goes, so it reaches records.

    `FLASH_DIR` sits in the prefix list between `SCRATCH` and `PROJECT_DIR`. The loop stops at the
    first prefix that matches, so this also pins that a flash path is reported as `$FLASH_DIR` and
    not left to the segment rule, which would keep the root and the depth of someone's directory.
    """
    from latentflow.utils.results import anonymise_path

    monkeypatch.setenv("USER", "someuser")
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    monkeypatch.delenv("SCRATCH", raising=False)
    monkeypatch.setenv("FLASH_DIR", "/flash/project_1234567/someuser")
    out = anonymise_path("/flash/project_1234567/someuser/wm_cache/abc123.pt")
    assert out == "$FLASH_DIR/wm_cache/abc123.pt"
    assert "1234567" not in out and "someuser" not in out


def test_a_directory_a_person_named_project_something_is_not_masked(monkeypatch):
    """The segment rule is digits-only, so it masks ids and not words.

    `project_notes` or `project_grn500` carries information about what a path holds and names
    nobody, and the point of this function is to keep that part. Pinned so that widening the rule
    to `project_\\w+` -- which would look like a safer rule -- fails here.
    """
    from latentflow.utils.results import anonymise_path

    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    monkeypatch.delenv("PROJECT_DIR", raising=False)
    monkeypatch.delenv("USER", raising=False)
    monkeypatch.delenv("LOGNAME", raising=False)
    assert anonymise_path("/data/project_grn500/shard_0.npz") == "/data/project_grn500/shard_0.npz"


def test_a_records_git_sha_is_the_tree_the_code_was_read_from(monkeypatch, tmp_path):
    """Job 10475095: a sha read at the END of a run describes the tree at the end of the run.

    That job started at 18:21:12 from a git worktree; at 18:23 the worktree was reset to a newer
    commit to launch another job, and the run finished at 19:00 and read the sha then. The record
    claimed a commit whose code had never run, and the proof was a path the newer commit would
    have anonymised and the older one did not -- so the one field a reviewer uses to know what
    produced a number was wrong, and only a second bug made it visible.

    `save_result` therefore uses the state captured when `latentflow.utils.results` was imported,
    which is before any run does work.
    """
    import json

    from latentflow.utils import results as results_mod

    # a tree that "moves" after import: live state changes, the captured one does not
    monkeypatch.setattr(results_mod, "_GIT_AT_IMPORT", ("aaaaaaa", False))
    monkeypatch.setattr(results_mod, "git_state", lambda *a, **k: ("bbbbbbb", True))

    path = results_mod.save_result(tmp_path, "e", "T", "m", 0, {"x": 1.0}, {}, "cpu", 0.0)
    record = json.loads(path.read_text())
    assert record["git_sha"] == "aaaaaaa", "the record took the sha the tree moved to"
    assert record["git_dirty"] is False


def test_the_world_model_cache_key_uses_the_same_captured_state(monkeypatch):
    """A checkpoint must not be keyed to a commit whose code did not train it, either."""
    from latentflow.utils import results as results_mod
    from latentflow.utils.wm_cache import world_model_spec

    monkeypatch.setattr(results_mod, "_GIT_AT_IMPORT", ("aaaaaaa", False))
    monkeypatch.setattr(results_mod, "git_state", lambda *a, **k: ("bbbbbbb", True))
    spec = world_model_spec("lf", {}, {}, {"steps": 1, "batch_size": 1, "lr": 1.0,
                                           "grad_clip": 1.0, "cosine_to_zero": False},
                            {}, 0, "cpu")
    assert spec["git"] == ["aaaaaaa", False]


@pytest.mark.parametrize("allocation", ["def-someone", "rrg-someone-ad", "ctb-someone",
                                        "rpp-someteam"])
def test_a_record_never_carries_firs_allocation_by_name(allocation, monkeypatch):
    """Fir names one allocation two ways, and only one of them was being masked.

    `/project/<digits>` is the real directory; `/project/<name>` is a symlink beside it, and
    instruction 017 section 0 forbids committing either. Whichever one a record carries is decided
    by whether the path reached `anonymise_path` resolved: `scripts/check_sergio_parity.py` stores
    a resolved SERGIO directory and so recorded the numeric form, which the digits rule caught --
    but `scripts/greedy_oracle.py` prints the path it was handed, and the oracle runs out of a
    worktree that is not `$PROJECT_DIR`, so neither the prefix substitution nor the digits rule
    fires and the sponsoring PI's name went to the terminal ready to be pasted into a report.
    """
    from latentflow.utils.results import anonymise_path

    monkeypatch.setenv("USER", "someuser")
    monkeypatch.delenv("PROJECT_DIR", raising=False)
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    masked = anonymise_path(f"/project/{allocation}/someuser/Latent-Flow-JEPA-wt-tau/results/x.json")
    assert allocation not in masked
    assert masked == "/project/$ALLOCATION/$USER/Latent-Flow-JEPA-wt-tau/results/x.json"
    # and under the *other* parent, which is the one Fir's own `PROJECT_DIR` uses: `projects`,
    # plural, below `$HOME`. A rule anchored on `/project/` passed the test above and still let
    # the name through on every path the cluster actually hands out.
    monkeypatch.setenv("HOME", "/home/someuser")
    home = anonymise_path(f"/home/someuser/projects/{allocation}/someuser/Latent-Flow-JEPA/.venv")
    assert allocation not in home
    assert home == "$HOME/projects/$ALLOCATION/$USER/Latent-Flow-JEPA/.venv"


def test_masking_the_allocation_name_does_not_eat_a_directory_that_merely_starts_with_def():
    """The rule has to be narrow enough to leave real directory names alone.

    `def` is a prefix of ordinary English words. The allocation shape always has a hyphen after
    the four-letter tag, so requiring it keeps `project/definitions` -- a directory that carries
    information and names nobody -- intact. Same argument as the `project_notes` case above.
    """
    from latentflow.utils.results import anonymise_path

    assert anonymise_path("/project/definitions/cell_types.json") == \
        "/project/definitions/cell_types.json"
    assert anonymise_path("/data/project/defaults") == "/data/project/defaults"
    # nor a name that merely *contains* the shape: the tag has to begin the segment
    assert anonymise_path("/results/grn500/edge-def-x.npy") == "/results/grn500/edge-def-x.npy"


def _throwaway_repo(tmp_path):
    """A real git repository with one code file and one committed result, clean at HEAD."""
    import subprocess

    repo = tmp_path / "repo"
    (repo / "results" / "e" / "T" / "m").mkdir(parents=True)
    (repo / "latentflow").mkdir()
    (repo / "latentflow" / "a.py").write_text("x = 1\n")
    (repo / "results" / "e" / "T" / "m" / "seed_0.json").write_text('{"seed": 0}\n')
    for cmd in (["init", "-q", "."], ["config", "user.email", "t@t"], ["config", "user.name", "t"],
                ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True)
    return repo


def test_a_run_writing_its_own_results_does_not_make_the_tree_dirty(tmp_path):
    """LUMI array 24563433: a sweep dirtied its own tree mid-flight and lost its cache key.

    Eighteen of twenty array tasks started while the tree was clean, prepared-graph key
    `d1f4a4905696`, and succeeded. Writing their records modified tracked files under `results/`,
    so by the time tasks 18 and 19 reached the front of the queue `git status` was non-empty, the
    key became `7e497aa3e11b` -- a key no graph was ever prepared for -- and both died on
    `--require-graph-cache`. Same commit, same configuration grid, same twenty seeds; the only
    thing that differed was how long they waited in the queue.

    `git_dirty` answers "was the code that produced this committed". A result JSON is the answer,
    not the code, so it does not count.
    """
    from latentflow.utils.results import git_state

    repo = _throwaway_repo(tmp_path)
    assert git_state(repo)[1] is False, "fixture is not clean"

    (repo / "results" / "e" / "T" / "m" / "seed_0.json").write_text('{"seed": 0, "n": 2}\n')
    assert git_state(repo)[1] is False, (
        "a run's own output made the tree dirty, which is what broke array 24563433")


def test_a_code_change_still_makes_the_tree_dirty(tmp_path):
    """The narrowing is to `results/` alone: the clean-tree rule for final runs is the point."""
    from latentflow.utils.results import git_state

    repo = _throwaway_repo(tmp_path)
    (repo / "latentflow" / "a.py").write_text("x = 2\n")
    assert git_state(repo)[1] is True


def test_a_code_change_shows_even_when_results_changed_too(tmp_path):
    """The exclusion must not swallow a real change that happens to share the diff."""
    from latentflow.utils.results import git_state

    repo = _throwaway_repo(tmp_path)
    (repo / "latentflow" / "a.py").write_text("x = 2\n")
    (repo / "results" / "e" / "T" / "m" / "seed_0.json").write_text('{"seed": 0, "n": 2}\n')
    assert git_state(repo)[1] is True


def test_staged_results_are_excluded_too_not_just_unstaged(tmp_path):
    """`git add results/` happens between a run and its commit, and must not flip the flag."""
    import subprocess

    from latentflow.utils.results import git_state

    repo = _throwaway_repo(tmp_path)
    (repo / "results" / "e" / "T" / "m" / "seed_1.json").write_text('{"seed": 1}\n')
    subprocess.run(["git", "add", "-A", "results"], cwd=repo, check=True)
    assert git_state(repo)[1] is False


def test_the_dirty_flag_is_read_from_the_top_of_the_tree_not_the_working_subdirectory(tmp_path):
    """`:/` and `exclude,top`: the answer cannot depend on which directory a runner was started in.

    Without the `top` magic the exclusion is resolved against the caller's subdirectory, so a run
    launched from `latentflow/` would exclude `latentflow/results` -- which does not exist -- and
    count the real one.
    """
    from latentflow.utils.results import git_state

    repo = _throwaway_repo(tmp_path)
    (repo / "results" / "e" / "T" / "m" / "seed_0.json").write_text('{"seed": 0, "n": 2}\n')
    assert git_state(repo / "latentflow")[1] is False
    (repo / "latentflow" / "a.py").write_text("x = 2\n")
    assert git_state(repo / "latentflow")[1] is True


def test_a_tree_that_is_not_a_repository_is_reported_dirty(tmp_path):
    """Unchanged behaviour, pinned: "cannot tell" is never "clean"."""
    from latentflow.utils.results import git_state

    plain = tmp_path / "plain"
    plain.mkdir()
    assert git_state(plain) == ("unknown", True)
