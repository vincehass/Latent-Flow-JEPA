"""What instruction 105 §2 requires of every PushT-2 final record, asserted on the records.

Three requirements, and the first two are the reason the instruction exists: the per-episode
`log_reward` array (DEV-031), the corpus named, and the selected configuration traceable to the
sweep that chose it. Asserted over the committed corpus rather than over a fixture, because a
fixture can satisfy all three while the records do not -- which is the state instruction 105 found
the 48 tuning records in.

The third requirement is met by VALUE and not by name, and this file is where that is recorded: a
final run carries no `extra.tune` (`record_selection_keys` is a no-op for one, by design), so
nothing in the record names `selected.json`. What the record carries is the configuration itself,
and `test_each_final_runs_the_configuration_the_sweep_selected` checks it against the selection
file key by key. Naming the sweep would need a new field, which instruction 105 forbids in the same
breath as it states the requirement -- so this is the strongest form available, and it is strong
enough to catch a final run at a hand-typed configuration.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

EVAL_SEEDS = tuple(range(10))
ARMS = ("pldm",)                       # sigreg_wm joins when its re-tuned sweep's finals land
FINALS = ROOT / "results/main3/PushT-2"
SELECTIONS = ROOT / "results/main3_tune/PushT-2"


def _finals(arm: str) -> dict[int, dict]:
    out = {}
    for seed in EVAL_SEEDS:
        p = FINALS / arm / f"seed_{seed}.json"
        if p.exists():
            out[seed] = json.loads(p.read_text())
    return out


@pytest.mark.parametrize("arm", ARMS)
def test_every_final_record_carries_its_per_episode_log_reward(arm):
    """DEV-031's one array, one value per episode, and the recorded mean recovers from it.

    The equality is what makes the array an answer to the estimand question rather than a second
    number beside it: if the mean of the array were not the recorded `mean_log_reward`, the array
    would be measuring some other population and the squared-against-unsquared comparison in the
    report would be comparing two different things.
    """
    records = _finals(arm)
    if not records:
        pytest.skip(f"{arm}'s finals are not in this tree yet")
    for seed, rec in sorted(records.items()):
        values = ((rec.get("extra") or {}).get("per_episode") or {}).get("log_reward")
        assert values is not None, seed
        assert len(values) == int(rec["metrics"]["n_episodes"]) == 100, (seed, len(values))
        recomputed = sum(values) / len(values)
        assert recomputed == pytest.approx(rec["metrics"]["mean_log_reward"], rel=0, abs=1e-12), seed


@pytest.mark.parametrize("arm", ARMS)
def test_every_final_record_names_the_corpus_and_the_episode_set(arm):
    """F-22's fix and D-88's path rule, read off the record: which bytes, which episodes.

    `data_root` is `$HOME`-anonymised, so the assertion is on the tail -- and on `data/pusht2`
    rather than `data/pusht2_k192`, which is the corpus instruction 089's amendment fixed these
    baselines to and the one our own PushT-2 records were trained on.
    """
    records = _finals(arm)
    if not records:
        pytest.skip(f"{arm}'s finals are not in this tree yet")
    for seed, rec in sorted(records.items()):
        extra = rec["extra"]
        assert extra["data_root"].endswith("data/pusht2"), (seed, extra["data_root"])
        provenance = extra["data_provenance"]
        assert provenance["train"]["shard_sha256"], seed
        assert provenance["train"]["n_examples"] == 5000, seed
        assert extra["episodes"] == {"n": 100, "noise": "observation only, sd 0.01 (D-40)",
                                     "seed": 12345, "set": "test"}, (seed, extra["episodes"])


@pytest.mark.parametrize("arm", ARMS)
def test_each_final_runs_the_configuration_the_sweep_selected(arm):
    """The selection file's `chosen` block, key for key, in every final record's own config.

    This is §2's traceability requirement in the only form a record without a `tune` block can
    carry it. A hand-typed or stale configuration fails it: the values are compared, not counted.
    """
    records = _finals(arm)
    if not records:
        pytest.skip(f"{arm}'s finals are not in this tree yet")
    selection = json.loads((SELECTIONS / arm / "selected.json").read_text())
    chosen = selection["chosen"]
    assert chosen, selection
    for seed, rec in sorted(records.items()):
        for dotted, value in chosen.items():
            block, _, key = dotted.partition(".")
            assert rec["config"][block][key] == value, (seed, dotted)


@pytest.mark.parametrize("arm", ARMS)
def test_the_ten_finals_are_the_ten_evaluation_seeds_at_a_clean_tree(arm):
    """Ten records, seeds 0-9, `git_dirty` false, one commit: the protocol's own conditions.

    One commit across the ten is not in the protocol but is checked here because a campaign that
    straddles a commit trains its world models under two cache keys
    (`latentflow/utils/wm_cache.py`), and a ten-seed interval whose seeds ran against two phase-1
    populations is not the interval it reads as.
    """
    records = _finals(arm)
    if not records:
        pytest.skip(f"{arm}'s finals are not in this tree yet")
    assert sorted(records) == list(EVAL_SEEDS), sorted(records)
    assert {r["git_dirty"] for r in records.values()} == {False}
    assert len({r["git_sha"] for r in records.values()}) == 1, \
        sorted({r["git_sha"] for r in records.values()})
    assert all("." not in r["host"] for r in records.values()), \
        sorted({r["host"] for r in records.values()})
