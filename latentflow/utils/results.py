"""Raw result files with provenance. Every number in the paper traces back to one of these.

Path: results/<experiment>/<task>/<method>/seed_<k>.json
"""
from __future__ import annotations

import json
import os
import platform
import re
import resource
import subprocess
import time
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from .config import config_hash

REQUIRED_FIELDS = (
    "experiment", "task", "method", "seed", "metrics", "config", "config_hash",
    "git_sha", "git_dirty", "device", "slurm_job_id", "wall_time_s", "created",
)


def peak_rss_mb() -> float:
    """Peak RSS of this process, in MB on either platform.

    `resource.getrusage().ru_maxrss` is **bytes** on macOS and **kibibytes** on Linux, so the
    same arithmetic is wrong by 1024x on one of them. It lived in `scripts/gen_grn_data.py`;
    `scripts/gen_maze_data.py` inlined the macOS reading and so recorded a Maze2D peak RSS 1024x
    too small on Fir (ORCHESTRATOR instruction 012 5). A script cannot import another script, so
    the one correct version lives here, where every generator and every run can reach it.
    """
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024**2) if os.uname().sysname == "Darwin" else raw / 1024


# The directory a run writes its OWN output into, excluded from the dirty flag below.
#
# `git_dirty` answers one question: was the code that produced this record committed? A result
# JSON is not code, it is the answer. Counting it made a sweep dirty its own tree *while it ran*:
# LUMI array 24563433 wrote `results/main1_tune/.../seed_1xx.json`, which are tracked files, so by
# the time its last two array tasks reached the front of the queue `git status` was no longer
# empty, the prepared-graph cache key (which carries `[sha, dirty]`) changed from d1f4a4905696 to
# 7e497aa3e11b, and both tasks died on `--require-graph-cache` with no prepared graph. Eighteen
# tasks of the same array, from the same commit, had just used the other key successfully.
#
# Narrowing this changes no key that has ever been used for a real run: on a fully clean tree both
# the old and the new spelling return False, so every cached graph and checkpoint keeps its key.
# What it changes is the case that previously *failed*. The clean-tree rule for final runs
# (PROTOCOL line 77) is untouched -- a code change still shows, which is what the rule is about.
RESULTS_DIR_FOR_DIRT = "results"


def git_state(repo: str | Path = ".") -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        # `:/` is the top of the tree, so the answer does not depend on which subdirectory the
        # caller happens to be in, and `:(exclude,top)results` drops the run's own output.
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no",
             "--", ":/", f":(exclude,top){RESULTS_DIR_FOR_DIRT}"],
            cwd=repo, text=True).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", True
    return sha, dirty


# Captured when this module is imported, which is before any run does work, and used by
# `save_result` and `world_model_spec` instead of the state at the moment the record is written.
#
# Job 10475095 is why. It started at 18:21:12 from a git worktree; at 18:23 that worktree was
# reset to a newer commit to launch another job, and the run finished at 19:00 and called
# `git_state()` then -- so the record claimed a `git_sha` whose code had never run, and the proof
# was a path the newer commit would have anonymised and the older one did not. A sha read at the
# end of a run describes the tree at the end of the run, which is not the question the field
# answers. This still cannot catch a tree reset *between* import and the work, but the import is
# the moment the library's own code is read, so it is the closest the record can get.
_GIT_AT_IMPORT: tuple[str, bool] | None = None


def git_state_at_import() -> tuple[str, bool]:
    """The repository state as of this module's import. See `_GIT_AT_IMPORT`."""
    global _GIT_AT_IMPORT
    if _GIT_AT_IMPORT is None:
        _GIT_AT_IMPORT = git_state()
    return _GIT_AT_IMPORT


def task_label(cfg: dict) -> str:
    """The directory a result is filed under: the task's **size**, not its config name.

    `scripts/run.py` files GRN runs under `GRN-<n_genes>`, so a 40-gene smoke run and the real
    500-gene task never share a directory. Anything that reads result files back -- aggregation,
    tuning selection -- has to spell it the same way, so it is spelled here once.
    """
    task = cfg.get("task", {})
    name = str(task.get("name", "task"))
    if name == "grn500":
        return f"GRN-{int(task['n_genes'])}"
    if name == "maze2d":
        # Maze2D's size is its agent count, exactly as GRN-500's is its gene count, so N goes in
        # the label for the same reason: N = 2 and N = 8 are different tasks and must not share a
        # directory. The spelling is `Maze2D-<N>` and not `maze2d-<N>` because that is the key
        # `scripts/make_tables.py` reads -- `tab:twoagent`'s columns say `task="Maze2D-2"` and
        # `cell_value` looks the summary up by it, so any other spelling leaves the whole group
        # `\TBD` however many runs are finished.
        # (`scripts/gen_maze_data.py` files its generation records under `maze2d-<N>`, which it
        # spells itself and which no table reads. Left alone: those records are already written,
        # they are data provenance rather than run results, and nothing aggregates them here.)
        return f"Maze2D-{int(task['n_agents'])}"
    if name == "pusht2":
        # The same hazard the comment above describes, and the reason it is spelled out twice:
        # `tab:twoagent`'s second group says `task="PushT-2"` and `cell_value` looks the summary up
        # by that string, so returning the config's own `pusht2` would leave the whole group
        # `\TBD` however many runs had finished. Unlike Maze2D-N and GRN-500 the size is NOT in
        # the label: `app:tasks` fixes two pushers and D-27 calibrated the friction so that one
        # cannot succeed, so there is no pusher-count axis to keep apart -- a run at another count
        # would be a different task (E-5), not another cell.
        return "PushT-2"
    return name


def anonymise_path(path: str | Path | None) -> str | None:
    """A filesystem path, fit to be committed to a **public** repository.

    Every result record is committed, and on a shared cluster an absolute path carries the
    account name: `$SCRATCH` resolves to `/scratch/<user>` and the project directory to
    `/project/<id>/<user>`. `prompts/BUILD.md`'s security rule is that no username or account
    reaches this repo, so the identifying prefix is replaced by the variable it came from, and
    any remaining occurrence of the current user name by `$USER`. What survives is the part that
    carries information -- which dataset, which shard -- and nothing that names a person.

    Not hypothetical tidying: `scripts/run.py` records the data root it loaded from, so the first
    Fir run to write a record would have put `/scratch/<user>/...` in a public repository. The
    queued M1.5 pilot is that run.

    The prefix substitution is **not enough on its own**, which job 10468399 showed: it only fires
    when the path starts with one of those variables as that job saw them, and `PROJECT_DIR` was
    not in that job's environment, so a worktree path under the project directory came back as
    `/project/<id>/$USER/...` -- the user name masked and the **allocation id** still in it. An
    allocation id names the group as surely as a login names the person. So any `/project/<digits>`
    segment is replaced unconditionally afterwards, whatever the environment held.

    LUMI spells an allocation the other way round (instruction 017 section 0). Its project id is a
    path *segment*, `project_<digits>`, and it appears under four different roots -- `/project`,
    `/projappl`, `/scratch` and `/flash` -- so a rule written per root would have to be written
    four times and would still miss the fifth. The segment itself is the identifier, so that is
    what is matched, wherever it sits. Fir's `/project/<digits>` and LUMI's `project_<digits>` are
    two shapes of the same secret and both rules always run: a record can be written on either
    cluster, and neither rule can tell which one it is on.
    """
    if path is None:
        return None
    text = str(path)
    for var in ("SCRATCH_DIR", "SCRATCH", "FLASH_DIR", "PROJECT_DIR", "HOME"):
        prefix = os.environ.get(var)
        if prefix and len(prefix) > 1 and text.startswith(prefix):
            text = f"${var}" + text[len(prefix):]
            break
    user = os.environ.get("USER") or os.environ.get("LOGNAME")
    if user and len(user) > 2:
        text = text.replace(user, "$USER")
    # Belt and braces, and independent of the environment this ran in. Only the allocation id,
    # and only where it is digits after `/project/`: a rule over `/scratch/<anything>` would also
    # rewrite any directory called `scratch`, and `.../scratch/grn_graph_oracle_0` would come back
    # as `.../scratch/$USER` -- masking the part that carries the information instead of the part
    # that names someone. The real scratch root is handled by the `$SCRATCH_DIR` prefix above.
    text = re.sub(r"/project/\d+", "/project/$PROJECT_ID", text)
    # LUMI: the segment, under whatever root. `/scratch/project_<digits>` and
    # `/flash/project_<digits>` are the two the instruction names; `/project` and `/projappl` are
    # the other two LUMI mounts of the same allocation, and this one rule covers all four, plus a
    # root nobody has thought of yet. Digits only, so a directory someone named `project_notes`
    # survives: it carries information and names no one.
    text = re.sub(r"project_\d+", "project_$PROJECT_ID", text)
    # Fir spells the same allocation twice: `/project/<digits>` is the real directory and
    # `<name>` -- the Alliance's RAPI shape, `def-`, `rrg-`, `ctb-` or `rpp-` followed by the
    # sponsoring PI's name -- is how a human writes it. Instruction 017 section 0 puts the
    # allocation *name* on the forbidden list next to the id, and the digits rule above cannot see
    # it: a path that arrived resolved is already numeric, but one taken from argv or from `$PWD`
    # is not, and the oracle runs out of a worktree that is not `$PROJECT_DIR`, so no prefix fires
    # either.
    #
    # Matched as a path *segment* under any parent, not under `/project/`, because Fir's own
    # `PROJECT_DIR` is `$HOME/projects/<name>/<user>/...` -- `projects`, plural, a third spelling
    # again. Narrowing to one parent means re-learning that lesson at the next spelling, and the
    # four-letter-tag-plus-hyphen shape is specific enough on its own: no file or directory in this
    # project is named `def-<something>`.
    text = re.sub(r"(?<=/)(?:def|rrg|ctb|rpp)-[A-Za-z0-9_.-]+(?=/|$)", "$ALLOCATION", text)
    return text



# The shapes a record must never carry into a public repository, independent of the environment the
# record was written in. `anonymise_path` is the *fix* for these; this is the *check*, and the two
# are deliberately separate: masking runs per call site (twenty-odd of them, each of which has to
# remember), while this runs over the finished record, which is the only thing actually committed.
# VERIFY report 073 asked for exactly this after a provenance dict carried an unmasked `data_root`
# three keys away from the masked copy of the same string -- the sibling looked right, so nothing
# caught it.
#
# Each pattern is a shape, not a value: the account name itself cannot be written down here (that
# is the point), so what is matched is the form an identifier takes.
_SECRET_SHAPES = (
    (re.compile(r"/project/\d+"), "a Fir allocation id (/project/<digits>)"),
    (re.compile(r"project_\d+"), "a LUMI project id (project_<digits>)"),
    (re.compile(r"(?<=/)(?:def|rrg|ctb|rpp)-[A-Za-z0-9_.-]+(?=/|$)"),
     "a Fir allocation name (def-/rrg-/ctb-/rpp-<pi>)"),
)


# `host` is `platform.node()`, a machine name this project records on purpose -- LUMI's
# `nid0050xx` is how a run is traced back to the node it ran on. The account-name limb is a plain
# substring test, so a short account name that happens to be a substring of the machine name is a
# false positive, and it fails on *every* record that machine writes rather than on one field: this
# project's own CI is the case, where `$USER` is `runner` and the runner VM's name contains it.
# Excluded from the substring limb only -- the shape rules still run over `host`, because an
# allocation id in a machine name would be a real finding whatever the field is called.
#
# Named as a field rather than inferred, and kept to one entry, because every exclusion here is a
# place a secret can hide: `device` carries a GPU model, which is not an identifier, and is not
# excluded because nothing has needed it to be.
_MACHINE_NAME_FIELDS = frozenset({"host"})

# Instruction 104 section 4, from the gap VERIFY and the requester both reached from different
# sides: the exemption above is right and no OTHER limb looks at `host` for an institutional name.
# `platform.node()` returns whatever the machine is called, and on a laptop behind an institutional
# VPN that is a fully-qualified domain name whose domain names the institution -- the same family of
# identifier as an account name. No committed record carries one; nothing stopped the next one.
#
# What is matched is the FORM, generically: a dot. What this project wants from the field is a bare
# node name (`nid005003`, `fc30569`, `uan02`, `rc4284`), and the domain is the part that identifies
# a site. Deliberately not a literal naming a site, a user or a machine: this file is committed to
# a public repository, so **what is searched for must not be what is being hidden** -- the same
# reason `scripts/draft_gate.sh` greps for `documentclass` rather than for a surname.
#
# The exemption is measured rather than assumed. Ten of the 1,462 committed records with a `host`
# already contain a dot, all of them `MacBook-Pro.local`: `.local` is mDNS and names no
# institution, so the heuristic's only false-positive class is the only class the corpus holds, and
# a limb without this exemption would flag the existing corpus on the day it landed.
_MDNS_SUFFIX = ".local"


def machine_name() -> str:
    """This machine's bare node label: `platform.node()` up to its first dot.

    The guard above catches a fully-qualified `host` in a record. This is the other half, and the
    half that matters on the machine the Mac-hour runs happen on: `platform.node()` there is
    currently `dyn<NN>-<NN>.<domain>`, an address the institutional VPN assigns, so EVERY record
    written behind that VPN carried a domain naming a site and could not be committed to a public
    repository. A guard nothing can satisfy stops the work it was written to protect.

    Truncating is not a weakening of the guard -- the guard still refuses any dotted `host`, from
    this writer or any other -- and it keeps what the field is for: the node label still separates
    `nid005003` from `fc30569` from this laptop, and the DOMAIN is the part that names a site.

    Applied to every host, `.local` included, so `MacBook-Pro.local` becomes `MacBook-Pro`. The
    exemption in the guard stays for the ten records already committed under the mDNS name, which
    are not rewritten: a corpus that changed when a writer changed would make the records depend on
    when they were read.
    """
    return platform.node().split(".", 1)[0]


def _walk_strings(node: Any, trail: str = "") -> Iterator[tuple[str, str]]:
    """Every string anywhere in a record, **keys included**, with the path that reaches it.

    A dict key is a string in the record and is yielded as one (VERIFY report 075). The first
    version of this walked values only and put the key in the trail, which made the guard blind to
    exactly the field it exists for: `shard_bytes_sha256`, added to the provenance one PR earlier,
    is a dict **keyed by shard file name**, and a version of it keyed by path -- the obvious next
    edit, and what a shard set read from `$SCRATCH` would produce -- would have put an allocation
    id in a key where nothing looked.
    """
    if isinstance(node, str):
        yield trail, node
    elif isinstance(node, dict):
        for k, v in node.items():
            here = f"{trail}.{k}" if trail else str(k)
            if isinstance(k, str):
                yield f"{here} (key)", k
            yield from _walk_strings(v, here)
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from _walk_strings(v, f"{trail}[{i}]")


def residual_secrets(record: dict) -> list[str]:
    """Identifiers that must not be committed, found anywhere in a finished record.

    Walks **every string at any depth, keys as well as values**, not a list of fields known to
    hold paths. That choice is
    the whole value of the function: the five faults VERIFY caught over cycles 28-35 were all a
    check narrower than the property it was named for, and a guard over `config.task.split_file`
    and `extra.data_root` would pass a record whose secret arrived in a field nobody had thought
    of -- which is how the `data_root` of report 073 got in, since it was a *new* field.

    Returns a list of problems, empty when the record is clean, and raises nothing: a run that has
    cost ten hours must not lose its record to a guard, and `check_record` is already how VERIFY
    is told a record is unfit. The caller that writes records in anger is `save_result`, which
    does not call this, deliberately -- see its docstring.

    The current user name is checked too when `$USER` is set, because that is the one identifier
    whose *shape* is unguessable; where it is unset (this project's CI, and any container) that
    limb silently cannot fire, so it is a supplement to the shape rules and never a substitute.
    """
    problems: list[str] = []
    user = os.environ.get("USER") or os.environ.get("LOGNAME")
    for trail, text in _walk_strings(record):
        for pattern, what in _SECRET_SHAPES:
            if pattern.search(text):
                problems.append(f"{trail or '<root>'} carries {what}")
        if user and len(user) > 2 and trail not in _MACHINE_NAME_FIELDS and user in text:
            problems.append(f"{trail or '<root>'} carries the current account name")
        if trail in _MACHINE_NAME_FIELDS and "." in text and not text.endswith(_MDNS_SUFFIX):
            problems.append(
                f"{trail} is {text.split('.', 1)[0]}.<domain>: a fully-qualified domain name, whose "
                f"domain names an institution. This field wants a bare node name; `{_MDNS_SUFFIX}` "
                f"is the one exempt suffix (mDNS, naming no institution)")
    return problems


_GIT_AT_IMPORT = git_state()


def result_path(root: str | Path, experiment: str, task: str, method: str, seed: int,
                stem: str = "seed") -> Path:
    """`<root>/<experiment>/<task>/<method>/seed_<k>.json`.

    `stem` exists so that a record indexed by something that is **not** a run seed -- a data
    shard, say -- cannot be picked up by `latentflow/stats/aggregate.py`, which globs
    `seed_*.json` (VERIFY report 006, note 4).
    """
    if stem not in ("seed", "shard"):
        raise ValueError(f"stem must be 'seed' or 'shard', not {stem!r}")
    return Path(root) / experiment / task / method / f"{stem}_{seed}.json"


def save_result(root: str | Path, experiment: str, task: str, method: str, seed: int,
                metrics: dict[str, Any], config: dict, device: str, wall_time_s: float,
                extra: dict | None = None, stem: str = "seed") -> Path:
    """Write one result record. **Masking is the caller's job, and deliberately so.**

    It is tempting to mask here instead -- one chokepoint every record passes through, against
    twenty-odd call sites that each have to remember `anonymise_path`. It is not done here because
    masking the config would move `config_hash`: the hash is taken over the config dict, which
    holds the split file's path, so masking before hashing changes the hash of every record and
    the 1,314 already committed stop matching a recomputation, while masking after hashing stores
    a hash that `check_record` then reports as not matching its own config. Either way the guard
    would be paid for in the one field whose job is to say two runs had the same configuration.

    So the fix stays at the call sites and the **check** lives in `check_record`, which nothing on
    this write path calls -- `save_result` is not the chokepoint for the check, and saying so would
    be the same mistake this guard is for. What covers the records is
    `tests/test_record_secret_guard.py::test_every_committed_record_is_clean`, run over the whole
    committed corpus, which reaches every record already written and not only the next one.
    """
    sha, dirty = git_state_at_import()
    record = {
        "experiment": experiment, "task": task, "method": method, "seed": int(seed),
        "index_kind": stem,
        "metrics": metrics, "config": config, "config_hash": config_hash(config),
        "git_sha": sha, "git_dirty": dirty, "device": device,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "host": machine_name(), "wall_time_s": float(wall_time_s),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if extra:
        record["extra"] = extra
    path = result_path(root, experiment, task, method, seed, stem=stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, default=float))
    tmp.replace(path)
    return path


def load_results(root: str | Path, experiment: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(root, experiment).rglob("seed_*.json"))]


def check_record(record: dict) -> list[str]:
    """Return a list of provenance problems (empty list = OK). Used by VERIFY."""
    problems = [f"missing field {f}" for f in REQUIRED_FIELDS if f not in record]
    if record.get("git_dirty"):
        problems.append("git_dirty=true (not allowed for final runs)")
    if record.get("config") is not None and record.get("config_hash") != config_hash(record["config"]):
        problems.append("config_hash does not match config")
    problems += residual_secrets(record)
    return problems
