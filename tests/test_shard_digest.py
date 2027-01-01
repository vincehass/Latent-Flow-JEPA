"""`scripts/shard_digest.py` asks whether a shard's bytes came from the preparing machine.

The question matters because `check_graph_identity.py` CANNOT answer it on LUMI: that gate rebuilds
the graph, and LUMI reproduces the simulated arrays only to ~5 ULP (D-50, D-51, ESC-012), so it
fails on a good corpus there -- measured on the real cluster, six structural fields OK and exactly
the three simulated ones DIFF. These tests pin the discrimination the replacement must have,
including at ONE ULP, which is smaller than the real cross-cluster gap.

The reference digests cannot be synthesised, so each test substitutes its own reference for a
synthetic shard. That tests the comparison, which is what this script is; the reference values
themselves are regenerated with `--emit-reference` on a machine that passes the nine-field check.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "shard_digest.py"
ROWS = 8


def _shard(path: Path, *, rows: int = ROWS, first_index: int = 0, **override) -> Path:
    rng = np.random.default_rng(0)
    payload = {
        "plan_index": np.arange(first_index, first_index + rows, dtype=np.int64),
        "plans": rng.integers(0, 501, size=(rows, 5)).astype(np.int16),
        "o_0": rng.random((rows, 500), dtype=np.float32),
        "o_T": rng.random((rows, 500), dtype=np.float32),
    }
    payload.update(override)
    np.savez_compressed(path, **payload)
    return path


def _run(shard: Path, reference: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the real script with its reference replaced, so the comparison is what is under test."""
    stub = (f"import sys\n"
            f"import importlib.util\n"
            f"spec = importlib.util.spec_from_file_location('sd', {str(SCRIPT)!r})\n"
            f"sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)\n"
            f"sd.REFERENCE = {{0: {reference!r}}}\n"
            f"sys.argv = ['sd', '--shard', {str(shard)!r}, '--seed', '0']\n"
            f"sys.exit(sd.main())\n")
    return subprocess.run([sys.executable, "-c", stub], capture_output=True, text=True)


def _digests(shard: Path) -> dict[str, str]:
    out = subprocess.run([sys.executable, str(SCRIPT), "--shard", str(shard),
                          "--emit-reference"], capture_output=True, text=True, check=True).stdout
    return dict(part.split(":", 1)[0].strip().strip('"') and
                (part.split(":", 1)[0].strip().strip('"'), part.split(":", 1)[1].strip().strip(' "'))
                for part in out.strip().split(", "))


def test_a_matching_shard_passes(tmp_path: Path) -> None:
    shard = _shard(tmp_path / "s.npz")
    r = _run(shard, _digests(shard))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SHARD-PROVENANCE-OK" in r.stdout


def test_one_ulp_in_the_simulated_output_is_caught(tmp_path: Path) -> None:
    """The real cross-cluster gap is ~5 ULP, so one ULP must already fail.

    And `plans` must still match: that is what distinguishes "built elsewhere" from "a different
    corpus", and the failure message leans on the distinction.
    """
    shard = _shard(tmp_path / "s.npz")
    reference = _digests(shard)
    with np.load(shard) as d:
        payload = dict(d)
    o = payload["o_T"].copy()
    o[0, 0] = np.nextafter(o[0, 0], np.float32(1e9))
    payload["o_T"] = o
    np.savez_compressed(shard, **payload)

    r = _run(shard, reference)
    assert r.returncode == 1
    assert "DIFF seed 0 o_T" in r.stdout
    assert "OK   seed 0 plans" in r.stdout, "one ULP of simulation must not disturb the plans"
    assert "OK   seed 0 o_0" in r.stdout


def test_the_wrong_shard_is_named_as_such_and_not_as_a_corpus_fault(tmp_path: Path) -> None:
    """Without the plan_index control, a wrong file reads exactly like a corrupt corpus.

    That is the failure mode this whole exercise came from: a check that cannot pass, read as
    evidence about the data.
    """
    shard = _shard(tmp_path / "right.npz")
    reference = _digests(shard)
    wrong = _shard(tmp_path / "wrong.npz", first_index=1750)

    r = _run(wrong, reference)
    assert r.returncode == 1
    assert "not shard 0" in r.stdout
    assert "DIFF" not in r.stdout, "it must not report field differences it cannot attribute"


def test_a_file_that_is_not_a_data_shard_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "n.npz"
    np.savez_compressed(path, plan_index=np.arange(ROWS))
    r = _run(path, {"plans": "x", "o_0": "y", "o_T": "z"})
    assert r.returncode != 0
    assert "missing" in (r.stdout + r.stderr)


def test_a_short_shard_is_refused_rather_than_compared_on_fewer_rows(tmp_path: Path) -> None:
    """Comparing 3 rows against a reference over 8 would pass a file holding different data."""
    shard = _shard(tmp_path / "s.npz", rows=3)
    r = _run(shard, {"plans": "x", "o_0": "y", "o_T": "z"})
    assert r.returncode != 0
    assert "fewer than" in (r.stdout + r.stderr)


def test_the_path_is_never_echoed(tmp_path: Path) -> None:
    """Its output is pasted into a public thread, and a path carries the account and the user."""
    secret = tmp_path / "project_12345" / "someuser"
    secret.mkdir(parents=True)
    shard = _shard(secret / "s.npz")
    r = _run(shard, _digests(shard))
    assert "project_12345" not in r.stdout + r.stderr
    assert "someuser" not in r.stdout + r.stderr


def test_an_incomplete_corpus_exits_2_rather_than_0(tmp_path: Path) -> None:
    """Everything present matched, but eight seeds were never looked at.

    Exit 0 there would let a caller that reads only the status treat an incomplete corpus as a
    verified one, and training reads every seed it finds -- so the unchecked seeds are exactly the
    ones that could be wrong. Three states, because "all ten matched" and "the two present matched"
    are different answers.
    """
    root = tmp_path / "corpus"
    for seed in (0, 3):
        (root / f"seed_{seed}").mkdir(parents=True)
        _shard(root / f"seed_{seed}" / "shard_0.npz")
    ref = _digests(root / "seed_0" / "shard_0.npz")

    stub = (f"import sys, importlib.util\n"
            f"spec = importlib.util.spec_from_file_location('sd', {str(SCRIPT)!r})\n"
            f"sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)\n"
            f"sd.REFERENCE = {{s: {ref!r} for s in range(10)}}\n"
            f"sys.argv = ['sd', '--data-root', {str(root)!r}]\n"
            f"sys.exit(sd.main())\n")
    r = subprocess.run([sys.executable, "-c", stub], capture_output=True, text=True)
    assert r.returncode == 2, f"incomplete must not exit 0 or 1; got {r.returncode}\n{r.stdout}"
    assert "INCOMPLETE" in r.stdout
    assert "SHARD-PROVENANCE-OK" in r.stdout, "what was present did match; say so as well"


def test_an_empty_root_is_refused_rather_than_called_ok(tmp_path: Path) -> None:
    """Nothing checked is not the same as nothing wrong -- the zero-that-means-the-instrument."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--data-root", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "nothing was checked" in (r.stdout + r.stderr)


def test_a_shard_without_its_seed_is_refused(tmp_path: Path) -> None:
    """The reference is per seed, so comparing against another seed's digests fails wrongly."""
    shard = _shard(tmp_path / "s.npz")
    r = subprocess.run([sys.executable, str(SCRIPT), "--shard", str(shard)],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "needs --seed" in (r.stdout + r.stderr)


def test_the_ten_references_are_all_distinct() -> None:
    """If two seeds shared digests the table would describe one graph ten times.

    This is the check that the reference itself honours the seed -- a property of the reference
    data, not of the comparison, and nothing else would catch a copy-paste between rows.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("sd", SCRIPT)
    sd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sd)
    assert len(sd.REFERENCE) == 10
    for field in sd.FIELDS:
        vals = [sd.REFERENCE[s][field] for s in sorted(sd.REFERENCE)]
        assert len(set(vals)) == 10, f"{field} repeats across seeds: {vals}"
