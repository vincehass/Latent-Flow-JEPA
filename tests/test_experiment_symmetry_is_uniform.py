"""An experiment directory must not mix the two Push-T-2 environments.

`task.symmetric` selects between the ordinary Push-T-2 task and E9's deliberately
mirror-symmetric variant (D-23). Both values are correct configurations, so nothing
flags either one, and `scripts/make_tables.py` reads records by experiment root --
which is what keeps the published tables safe today, and is the only thing that does.

The fault this guards against was found on 30 Dec 2026 by counting, not by any check:
every ten-seed record of ours on Push-T-2 sat at `symmetric: true` while both baselines
sat at `symmetric: false`, so the main results table had four baseline rows available and
five of ours empty, and the two halves were not the same environment. Nothing compared
the field across directories. If a later campaign writes a symmetric run into an
experiment that holds ordinary ones, a table built from that directory silently pools
two environments in one column -- worse than an empty cell, because the reader cannot
see it.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _records() -> dict[tuple[str, str], dict[bool, list[str]]]:
    """Map (experiment directory, task) -> {symmetric value: record paths}."""
    found: dict[tuple[str, str], dict[bool, list[str]]] = defaultdict(lambda: defaultdict(list))
    if not RESULTS.is_dir():
        return found
    for path in RESULTS.rglob("*.json"):
        rel = path.relative_to(RESULTS)
        if rel.parts[0] == "_smoke":
            continue
        try:
            record = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(record, dict):
            continue
        task = record.get("task")
        config = record.get("config")
        if not isinstance(config, dict):
            continue
        task_config = config.get("task")
        if not isinstance(task_config, dict):
            continue
        symmetric = task_config.get("symmetric")
        if not isinstance(symmetric, bool):
            continue
        found[(rel.parts[0], str(task))][symmetric].append(str(rel))
    return found


def test_the_listing_finds_the_records_it_is_meant_to_check() -> None:
    """Without this the test below passes over an empty set.

    Named populations rather than a bare count: both Push-T-2 campaigns must be present,
    or the guard is checking nothing and would not say so.
    """
    found = _records()
    assert found, "no records carry config.task.symmetric -- the selector is wrong"
    keys = set(found)
    assert ("main3", "PushT-2") in keys, sorted(keys)
    assert ("e9", "PushT-2") in keys, sorted(keys)
    assert found[("main3", "PushT-2")].keys() == {False}
    assert found[("e9", "PushT-2")].keys() == {True}


def test_no_experiment_directory_mixes_the_two_environments() -> None:
    mixed = {
        key: {value: sorted(paths)[:3] for value, paths in by_value.items()}
        for key, by_value in _records().items()
        if len(by_value) > 1
    }
    assert not mixed, (
        "an experiment directory holds both Push-T-2 environments; a table built from it "
        f"would pool them in one column: {mixed}"
    )


@pytest.mark.parametrize("planted", [True, False])
def test_the_check_can_fail(planted: bool) -> None:
    """The assertion is non-vacuous: a mixed directory is detected, a uniform one is not."""
    by_value: dict[bool, list[str]] = {False: ["a.json"]}
    if planted:
        by_value[True] = ["b.json"]
    assert (len(by_value) > 1) is planted
