"""A run record must identify the dataset by its bytes, not by the name of a split.

Build report 076 §6: the phase-1 training record carried only `config.task.split_file`'s path, so
configuration 19's 0.0912 decoder gap could not be attributed between the machine and the dataset
regenerated the night before. These tests pin the two halves of the fix -- the loader computes a
fingerprint of the shard bytes, and the GRN record paths carry it -- and the trap VERIFY report 072
named: `config_hash` agrees across exactly the substitution it looks like it would catch.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import numpy as np

from latentflow.data import load_grn_dataset
from latentflow.utils.config import config_hash

from tests.test_data_and_wm_training import write_shards

RUN_PY = Path(__file__).resolve().parents[1] / "scripts" / "run.py"


def _load(root, split="train"):
    return load_grn_dataset(root, 0, split, max_examples=None)


# ------------------------------------------------------------------- the loader's fingerprint

def test_the_per_shard_digests_are_the_files_own_sha256(tmp_path):
    root = write_shards(tmp_path)
    prov = _load(root).provenance
    for name, sha in prov["shard_bytes_sha256"].items():
        raw = (Path(root) / "seed_0" / name).read_bytes()
        assert sha == hashlib.sha256(raw).hexdigest(), name


def test_the_fingerprint_is_stable_across_reloads(tmp_path):
    root = write_shards(tmp_path)
    assert _load(root).provenance["data_fingerprint"] == _load(root).provenance["data_fingerprint"]


def test_the_fingerprint_moves_when_one_observation_changes(tmp_path):
    """The case the fix exists for: same path, same split, different simulated bytes."""
    root = write_shards(tmp_path)
    before = _load(root).provenance["data_fingerprint"]

    target = Path(root) / "seed_0" / "shard_0.npz"
    with np.load(target) as z:
        payload = {k: z[k] for k in z.files}
    payload["o_T"] = payload["o_T"] + np.float32(1e-6)      # one platform's worth of difference
    np.savez(target, **payload)

    after = _load(root).provenance["data_fingerprint"]
    assert after != before, "a changed observation left the fingerprint alone"


def test_both_splits_carry_the_same_fingerprint(tmp_path):
    """Train and validation read the same shard set, so the digest must not depend on the split."""
    root = write_shards(tmp_path)
    assert (_load(root, "train").provenance["data_fingerprint"]
            == _load(root, "validation").provenance["data_fingerprint"])


def test_config_hash_does_not_catch_what_the_fingerprint_catches(tmp_path):
    """VERIFY 072's point, pinned: the field that looks like a provenance check is not one.

    `config_hash` hashes the config dict, which holds the split file's *path*. Two different
    datasets written to the same path therefore hash identically -- it agrees across exactly the
    substitution a reader would expect it to detect. Only the byte fingerprint separates them.
    """
    root = write_shards(tmp_path)
    cfg = {"task": {"split_file": str(Path(root) / "split.npz"), "name": "GRN-500"}}
    before_hash, before_fp = config_hash(cfg), _load(root).provenance["data_fingerprint"]

    target = Path(root) / "seed_0" / "shard_1.npz"
    with np.load(target) as z:
        payload = {k: z[k] for k in z.files}
    payload["o_0"] = payload["o_0"] * np.float32(1.01)
    np.savez(target, **payload)

    assert config_hash(cfg) == before_hash, "the premise of this test no longer holds"
    assert _load(root).provenance["data_fingerprint"] != before_fp


# ------------------------------------------------------------------------------- the wiring

def _grn_record_extras() -> list[ast.Dict]:
    """Every `extra = {...}` literal in `run.py` that is reachable on the GRN path.

    Found by the key `phase1_only` (the phase-1 record) or `graph_n_edges` (the planning record),
    rather than by line number, which rots.
    """
    tree = ast.parse(RUN_PY.read_text())
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "extra" for t in node.targets):
            continue
        keys = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
        starred = [v for k, v in zip(node.value.keys, node.value.values) if k is None]
        for s in starred:
            for sub in ast.walk(s):
                if isinstance(sub, ast.Dict):
                    keys |= {k.value for k in sub.keys if isinstance(k, ast.Constant)}
        if {"phase1_only", "graph_n_edges"} & keys:
            out.append((node, keys))
    return out


def test_every_grn_record_carries_the_data_provenance():
    extras = _grn_record_extras()
    assert len(extras) >= 2, f"expected the phase-1 and planning records, found {len(extras)}"
    for node, keys in extras:
        assert "data_provenance" in keys, (
            f"the `extra` at line {node.lineno} writes a GRN record without data_provenance")


def test_the_provenance_written_covers_both_splits():
    """A phase-1 record's headline metrics are validation numbers, so training bytes alone
    cannot explain them."""
    tree = ast.parse(RUN_PY.read_text())
    built = [n for n in ast.walk(tree)
             if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "data_provenance" for t in n.targets)]
    assert len(built) == 1, f"expected one data_provenance assignment, found {len(built)}"
    keys = {k.value for k in built[0].value.keys if isinstance(k, ast.Constant)}
    assert keys == {"train", "validation"}, keys
