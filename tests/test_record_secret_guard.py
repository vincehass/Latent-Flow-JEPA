"""`residual_secrets`: no committed record carries an account or allocation identifier.

VERIFY report 073 asked for this after a provenance dict carried an unmasked `data_root` three
keys away from a masked copy of the same string. The guard it replaced was narrower than the
property it was named for -- it tested separators, so a bare account name or an allocation name
would have passed it, which VERIFY noted at the time and this file is the answer to.

Every test here is stated against the *shape* of an identifier, because the identifiers themselves
must not be written down in this repository. Dummy values only (instruction 017 section 0).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from latentflow.utils.results import check_record, machine_name, residual_secrets

ROOT = Path(__file__).resolve().parents[1]


def test_every_committed_record_is_clean() -> None:
    """The empirical claim, over the whole corpus rather than a sample.

    This is the test that would have failed had any of the twenty-odd call sites forgotten
    `anonymise_path` on a cluster run -- and none did, so it passes today. It exists for the next
    field added, not for the ones already there.
    """
    records = sorted(ROOT.glob("results/**/*.json"))
    assert len(records) > 1000, f"expected the committed corpus, found {len(records)} records"
    dirty = {str(p.relative_to(ROOT)): residual_secrets(json.loads(p.read_text()))
             for p in records}
    assert {k: v for k, v in dirty.items() if v} == {}


@pytest.mark.parametrize("secret,what", [
    ("/scratch/project_462000123/run/split.json", "a LUMI project id"),
    ("/flash/project_462000123/cache", "a LUMI project id under another root"),
    ("/project/1234567/someone/Latent-Flow-JEPA", "a Fir allocation id"),
    ("/home/u/projects/def-somepi/u/wt", "a Fir allocation name"),
    ("/home/u/projects/rrg-somepi/u/wt", "another Alliance allocation tag"),
])
def test_a_secret_is_found_wherever_it_sits(secret: str, what: str) -> None:
    """The walk is over every string at any depth, not over a list of path-shaped fields.

    Each case puts the same secret somewhere no guard would have been written for by hand: inside
    a list, under a key invented for this test, and at the root of `metrics`. A guard enumerating
    `config.task.split_file` and `extra.data_root` passes all three.
    """
    assert residual_secrets({"config": {"task": {"split_file": secret}}}), what
    assert residual_secrets({"extra": {"a_field_nobody_wrote_a_guard_for": secret}}), what
    assert residual_secrets({"extra": {"shards": ["fine", {"deep": [secret]}]}}), what
    assert residual_secrets({"metrics": {"note": f"loaded from {secret}"}}), what


@pytest.mark.parametrize("secret", [
    "/scratch/project_462000123/run/shard_0.npz",
    "/project/1234567/someone/shard_0.npz",
])
def test_a_secret_in_a_dict_key_is_found(secret: str) -> None:
    """A key is a string in the record, and the guard was blind to keys (VERIFY report 075).

    Not hypothetical: `shard_bytes_sha256`, added to the GRN provenance one PR earlier, is a dict
    **keyed by shard file name**. Bare names today; keyed by path is the obvious next edit, and a
    shard set read from `$SCRATCH` would produce it. So the shape the walk missed is the shape the
    function exists to catch -- the same fault, one level down, as the narrow guards of cycles
    28-35, which is why this is stated for the key and not only for the value.
    """
    assert residual_secrets({"extra": {"shard_bytes_sha256": {secret: "abc"}}})
    assert residual_secrets({"extra": {secret: {"nested": {secret: 1}}}})
    assert residual_secrets({"config": {"task": {secret: "x"}}})


def test_a_bare_shard_name_as_a_key_is_clean() -> None:
    """The form `shard_bytes_sha256` actually has today must pass, or every GRN record fails."""
    assert residual_secrets({"extra": {"shard_bytes_sha256": {
        "shard_000.npz": "a" * 64, "shard_001.npz": "b" * 64}}}) == []


def test_the_trail_names_where_the_secret_is() -> None:
    """A finding that does not say which field it is in costs a grep over a 1,314-record corpus."""
    problems = residual_secrets({"extra": {"shards": ["ok", "/project/1234567/u/a"]}})
    assert len(problems) == 1
    assert problems[0].startswith("extra.shards[1] carries ")

    keyed = residual_secrets({"extra": {"m": {"/project/1234567/u/a": 1}}})
    assert len(keyed) == 1
    assert keyed[0].startswith("extra.m./project/1234567/u/a (key) carries ")


def test_a_masked_path_is_clean() -> None:
    """What `anonymise_path` produces must pass, or the guard fails every correct record.

    Both spellings, because a record can be written on either cluster and the writer cannot tell
    which one it is on.
    """
    assert residual_secrets({"config": {"a": "$SCRATCH/project_$PROJECT_ID/$USER/x/shard_0.npz"}}) == []
    assert residual_secrets({"config": {"a": "$PROJECT_DIR/project/$PROJECT_ID/$USER/wt"}}) == []
    assert residual_secrets({"extra": {"data_root": "$HOME/Documents/AIML/repos/data"}}) == []


def test_a_directory_whose_name_merely_resembles_one_is_kept() -> None:
    """The rules are over digits and over the four-letter tags, so information survives masking.

    `project_notes` and `.../scratch/grn_graph_oracle_0` are the two real cases
    `anonymise_path`'s own comments cite; a guard that flagged them would push someone to mask the
    part of a path that says *which dataset*, which is the opposite of the point.
    """
    assert residual_secrets({"extra": {"a": "/data/project_notes/grn/shard_0.npz"}}) == []
    assert residual_secrets({"extra": {"a": "$SCRATCH/scratch/grn_graph_oracle_0"}}) == []
    assert residual_secrets({"extra": {"a": "configs/tasks/default-grn.yaml"}}) == []


def test_the_account_name_limb_fires_only_where_the_environment_has_one(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Stated in both directions, because this limb is the one that silently cannot fire.

    `$USER` is unset in this project's CI and in any container, so the account-name check is a
    supplement to the shape rules and never a substitute -- a record written where `$USER` is
    unset is checked by shape alone. A test asserting only that it catches the name would read as
    a guarantee the guard does not give.
    """
    monkeypatch.setenv("USER", "someaccount")
    monkeypatch.delenv("LOGNAME", raising=False)
    assert residual_secrets({"extra": {"host_dir": "/data/someaccount/x"}})

    monkeypatch.delenv("USER")
    assert residual_secrets({"extra": {"host_dir": "/data/someaccount/x"}}) == []


def test_check_record_reports_a_secret_as_a_problem() -> None:
    """The wiring, asserted on `check_record`'s own output rather than on the key being present.

    VERIFY 073's second fix: a test that checks a value was *built* is not checking the value that
    was *written*. Here that means calling `check_record` and finding the finding in its list, not
    reading the source for a call to `residual_secrets`.
    """
    record = {"experiment": "e", "task": "t", "method": "m", "seed": 1, "metrics": {},
              "config": None, "config_hash": "x", "git_sha": "s", "git_dirty": False,
              "device": "cpu", "slurm_job_id": None, "wall_time_s": 1.0, "created": "now",
              "extra": {"data_root": "/scratch/project_462000123/d"}}
    problems = check_record(record)
    assert any("LUMI project id" in p for p in problems), problems
    record["extra"] = {"data_root": "$SCRATCH/project_$PROJECT_ID/d"}
    assert check_record(record) == []


def test_the_machine_name_is_not_read_as_an_account_name(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """`host` is a machine name recorded on purpose, and the account limb is a substring test.

    This project's CI is the case that found it: `$USER` is `runner` and the runner VM's name
    contains it, so every record written there was reported as carrying the account name. Excluded
    from the substring limb only — asserted here in both directions, because an exclusion is a
    place a secret can hide and this one must not become a hole.
    """
    monkeypatch.setenv("USER", "runner")
    monkeypatch.delenv("LOGNAME", raising=False)
    assert residual_secrets({"host": "runnervmabcdef", "device": "cpu"}) == []
    # The shape rules still run over `host`: a machine name is exempt from the substring limb, not
    # from the guard.
    assert residual_secrets({"host": "/project/1234567/node"})
    # And the exclusion is the field `host` alone, not any field holding a machine-like name.
    assert residual_secrets({"extra": {"host_dir": "/data/runnervmabcdef"}})


def test_a_real_cluster_node_name_is_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    """The shape LUMI actually writes, so the exclusion is not carrying the common case."""
    monkeypatch.setenv("USER", "someaccount")
    assert residual_secrets({"host": "nid005012", "device": "cuda:AMD Instinct MI250X"}) == []


def test_a_fully_qualified_host_is_flagged_and_mdns_is_not(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Instruction 104 section 4: `host` takes `platform.node()`, which on a laptop behind an
    institutional VPN is an FQDN whose domain names the institution.

    The limb is generic -- a dot -- because what this file may not contain is the thing it is
    looking for. `.local` is exempt: mDNS names no institution, and it is the only dotted form the
    committed corpus holds (ten of 1,462 records, all `MacBook-Pro.local`), so without the
    exemption the limb would flag the corpus on the day it landed.
    """
    monkeypatch.setenv("USER", "someaccount")
    assert residual_secrets({"host": "rc4284", "device": "cpu"}) == []
    assert residual_secrets({"host": "nid005012"}) == []
    assert residual_secrets({"host": "MacBook-Pro.local"}) == []
    flagged = residual_secrets({"host": "node17.example-cluster.example.org"})
    assert len(flagged) == 1, flagged
    assert flagged[0].startswith("host is node17.<domain>"), flagged
    assert "fully-qualified domain name" in flagged[0], flagged
    # It is the field, not every string: a dotted value elsewhere is not a hostname.
    assert residual_secrets({"extra": {"data_root": "data/pusht2/shard_0.npz"}}) == []
    assert residual_secrets({"metrics": {"note": "scipy 1.17.1, numpy 2.3.4"}}) == []


def test_the_fqdn_limb_passes_the_whole_committed_corpus() -> None:
    """The limb whose absence let instruction 104 section 4 be drafted on a false premise.

    Its first draft said no committed record's `host` contains a dot. Ten do. A heuristic whose
    pass rule is "the corpus passes" catches that before the limb lands rather than after it has
    failed a push; this asserts the FQDN finding specifically, so a corpus kept clean by some
    other limb could not stand in for it.
    """
    dirty = {}
    for p in sorted(ROOT.glob("results/**/*.json")):
        rec = json.loads(p.read_text())
        if not isinstance(rec, dict) or "host" not in rec:
            continue
        found = [m for m in residual_secrets({"host": rec["host"]})
                 if "fully-qualified domain name" in m]
        if found:
            dirty[str(p.relative_to(ROOT))] = found
    assert dirty == {}, dirty


def test_the_writer_emits_a_bare_node_label_on_this_machine(monkeypatch) -> None:
    """The other half of the limb (instruction 105): nothing dotted is WRITTEN in the first place.

    The limb catches a fully-qualified `host` in a record. On the machine every Mac-hour of this
    project runs on, `platform.node()` is `dyn<NN>-<NN>.<domain>` whenever the institutional VPN is
    up -- so the limb fired on every record the finals would write, and a guard nothing can satisfy
    blocks the work it protects rather than protecting it.

    `machine_name()` is asserted here against the real `platform.node()` AND against three
    substitutes, because the real one depends on whether the VPN happens to be connected while the
    suite runs: a test that only read the live value would pass vacuously off the VPN, which is
    precisely when the writer could regress unnoticed.
    """
    import platform

    assert "." not in machine_name(), machine_name()
    assert machine_name() == platform.node().split(".", 1)[0]
    for node, expected in (("dyn36-74.vpn.example.org", "dyn36-74"),
                           ("MacBook-Pro.local", "MacBook-Pro"),
                           ("nid005012", "nid005012")):
        monkeypatch.setattr(platform, "node", lambda node=node: node)
        assert machine_name() == expected, (node, machine_name())
        # And what the writer would put in the record passes the limb it has to pass.
        assert residual_secrets({"host": machine_name()}) == [], node
