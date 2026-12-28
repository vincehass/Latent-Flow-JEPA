"""A cell holds one configuration and one record per seed, `--allow-partial` or not.

E9 is why this exists: its seven arms are three CEM populations x two selection rules plus LF-GFN,
and six of them declare `method: lf_cem`, so the aggregator's `(task, method)` key pooled sixty
records from six configurations into one cell. Both guards that would have caught it sat behind
`--allow-partial`, whose documented purpose is incomplete SEEDS -- so the one flag a partial run
needs also switched off the check that has nothing to do with partiality.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _record(tmp: Path, experiment: str, method: str, seed: int, config_hash: str,
            sr: float = 0.0) -> None:
    path = tmp / experiment / "PushT-2" / method / f"seed_{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "task": "PushT-2", "method": method, "seed": seed, "config_hash": config_hash,
        "git_sha": "a" * 40, "metrics": {"success_rate": sr},
    }))


def _run(tmp: Path, experiment: str, *extra: str):
    return subprocess.run(  # noqa: PLW1510 -- the return code IS the assertion here
        [sys.executable, "scripts/aggregate.py", experiment, "--root", str(tmp),
         "--metrics", "success_rate", *extra],
        cwd=REPO, capture_output=True, text=True)


def test_one_cell_cannot_pool_two_configurations(tmp_path):
    for seed in range(10):
        _record(tmp_path, "e", "lf_cem", seed, "hash_pop32")
    for seed in range(10):
        path = tmp_path / "e" / "PushT-2" / "lf_cem" / f"seed_{seed}_b.json"
        path.write_text((tmp_path / "e" / "PushT-2" / "lf_cem" / f"seed_{seed}.json").read_text()
                        .replace("hash_pop32", "hash_pop512"))
    out = _run(tmp_path, "e")
    assert out.returncode != 0, out.stdout
    assert "config hashes" in out.stdout + out.stderr


def test_the_pooling_guard_is_not_relaxed_by_allow_partial(tmp_path):
    """The whole point: `--allow-partial` is about seeds and must not reach this."""
    _record(tmp_path, "e", "lf_cem", 0, "hash_a")
    path = tmp_path / "e" / "PushT-2" / "lf_cem" / "seed_0_b.json"
    path.write_text((tmp_path / "e" / "PushT-2" / "lf_cem" / "seed_0.json").read_text()
                    .replace("hash_a", "hash_b"))
    out = _run(tmp_path, "e", "--allow-partial")
    assert out.returncode != 0, out.stdout
    assert "config hashes" in out.stdout + out.stderr
    assert not (tmp_path / "e" / "summary.json").exists(), "a pooled cell was written out"


def test_a_repeated_seed_is_refused_and_named(tmp_path):
    """Reported separately from the hash check: "seed 0 twice" and "two configurations" send a
    reader to different places, even though one arm duplicated is both at once."""
    for seed in range(10):
        _record(tmp_path, "e", "lf_cem", seed, "same_hash")
    dup = tmp_path / "e" / "PushT-2" / "lf_cem" / "seed_0_again.json"
    dup.write_text((tmp_path / "e" / "PushT-2" / "lf_cem" / "seed_0.json").read_text())
    out = _run(tmp_path, "e", "--allow-partial")
    assert out.returncode != 0, out.stdout
    assert "appear more than once" in out.stdout + out.stderr


def test_a_clean_partial_cell_still_aggregates(tmp_path):
    """The flag must keep doing its job: three seeds, one configuration, no duplicate."""
    for seed in range(3):
        _record(tmp_path, "e", "lf_cem", seed, "one_hash", sr=0.5)
    out = _run(tmp_path, "e", "--allow-partial")
    assert out.returncode == 0, out.stdout + out.stderr
    summary = json.loads((tmp_path / "e" / "summary.json").read_text())
    assert summary["PushT-2"]["lf_cem"]["_seeds"] == [0, 1, 2]
    assert summary["PushT-2"]["lf_cem"]["success_rate"]["n_seeds"] == 3


def test_a_complete_clean_cell_still_aggregates(tmp_path):
    for seed in range(10):
        _record(tmp_path, "e", "lf_cem", seed, "one_hash", sr=0.5)
    out = _run(tmp_path, "e")
    assert out.returncode == 0, out.stdout + out.stderr


def test_an_incomplete_seed_set_is_refused_without_the_flag(tmp_path):
    """The premise the rest of this file rests on, and nothing was measuring it.

    `--allow-partial` exists to admit an incomplete SEED set; the two guards above were moved out
    from behind it on the ground that mixing configurations is a different question. That argument
    is only worth anything if the seed rule it is being separated from is actually enforced here.

    It was not tested. `aggregate.py`'s check can be replaced with `if False:` and the whole suite
    stays green, because the one test a grep for the message finds -- `test_a_cell_missing_a_seed
    _is_tbd` -- is asserting `make_tables.py`'s **separate copy** of the same rule, which marks a
    cell \\TBD instead of exiting. Two hand-maintained copies of one rule with the same message
    text, the tested copy not the one this change rearranges. (VERIFY report 110.)
    """
    for seed in (0, 1, 2, 3, 4, 5, 6, 7, 9):          # eight is missing
        _record(tmp_path, "e", "lf_cem", seed, "one_hash", sr=0.5)
    out = _run(tmp_path, "e")
    assert out.returncode != 0, out.stdout
    assert "!= 0..9" in out.stdout + out.stderr
    assert not (tmp_path / "e" / "summary.json").exists()
