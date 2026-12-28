"""Every record names the bytes it was trained on, on every task.

Measured on 2026-12-28, over the 1,423 committed records carrying a `config` block:
`config.data` is **null in all 1,423** -- a key nothing has ever written -- and
`extra.data_provenance` sits on **71, every one of them a GRN task**. All four loaders build a
provenance dict and attach it to the dataset; only the GRN branch of `scripts/run.py` read it back
out, so no PushT-2, Maze2D or pixel Push-T record has ever said which corpus produced it.

It stops being cosmetic this week. Instruction 098 2 regenerates PushT-2 into `data/pusht2_steps`
beside the `data/pusht2` that every committed PushT-2 record was trained on, and DEV-025
contemplates a third root; the shard path is keyed on pusher count and shard alone, so records from
two corpora are indistinguishable in `results/`. The comparison D-85's arm rests on is exactly old
corpus against new.

The first case runs the whole path and opens the record, rather than grepping the runner: a key can
reach the source ahead of the record, which is how this gap survived a file that already asserts the
runner's record block by reading its text.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from latentflow.envs.pusht import HORIZON


def _shard(root: Path, n: int = 400, seed: int = 0, n_pushers: int = 2) -> Path:
    """`gen_pusht2_data.py`'s layout, small enough for a test."""
    d = root / f"n_{n_pushers}"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    width = 7 + 2 * n_pushers
    np.savez_compressed(
        d / "shard_0.npz",
        o_0=rng.normal(size=(n, width)).astype(np.float32),
        o_T=rng.normal(size=(n, width)).astype(np.float32),
        plans=rng.integers(0, 25, size=(n, HORIZON, n_pushers)).astype(np.int64),
        goals=rng.normal(size=(n, 2)).astype(np.float32),
        episode_index=np.arange(n, dtype=np.int64),
        is_train=(np.arange(n) < 300),
    )
    return root


# Deliberately NOT marked `slow`, which `pyproject.toml` deselects in CI. Measured at **16.7 s**
# against a suite that runs 16-20 minutes, and it is the only case here that opens a record
# rather than reading the runner's source -- marking it would leave the claim verified only on
# the machine of whoever remembers to pass `-m slow`.
@pytest.mark.parametrize("phase1_only", [False, True])
def test_a_pusht2_record_names_its_corpus_end_to_end(tmp_path, phase1_only):
    """Both record shapes, because they leave by different callers.

    `--phase1-only` is the shape of instruction 089's 48 baseline records -- the ones VERIFY report
    127 found carrying no provenance at all -- and it is the caller that passes `episode_seed=None`,
    so a fix placed after the selection-key branch would reach the planning record and miss it.
    Measured: the first sabotage against this file gated the phase-1 write and the planning case
    stayed green.
    """
    data = _shard(tmp_path / "data")
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run.py"),
         "--experiment", "_smoke/data-identity", "--task", "pusht2",
         "--method", "pldm" if phase1_only else "lf_cem",
         "--seed", "0", "--smoke", "--data-root", str(data),
         "--results-root", str(tmp_path / "res")]
        + (["--phase1-only"] if phase1_only else []),
        cwd=ROOT, capture_output=True, text=True, timeout=1800, check=False,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    written = list((tmp_path / "res").rglob("seed_0.json"))
    assert len(written) == 1, written
    extra = json.loads(written[0].read_text())["extra"]
    assert "data_root" in extra, (
        "a PushT-2 record still does not name its data root. Before report 101 the runner wrote "
        "this only `if is_grn`."
    )
    prov = extra["data_provenance"]
    assert set(prov) == {"train", "validation"}, prov
    # The shard hash is the part that survives a rename of the root, and it is what tells two
    # corpora apart when both sit at the same path on two machines.
    assert prov["train"]["shard_sha256"], prov["train"]
    assert prov["train"]["n_shards"] == 1


def test_the_hash_in_the_record_actually_changes_with_the_bytes(tmp_path):
    """Otherwise the field is present and says nothing.

    A provenance block that is recorded but constant would pass the test above while leaving the
    two corpora indistinguishable -- which is the whole failure it exists to prevent.
    """
    from latentflow.data.pusht2 import load_pusht2_dataset

    a = load_pusht2_dataset(_shard(tmp_path / "a", seed=0), 2, "train", max_examples=50)
    b = load_pusht2_dataset(_shard(tmp_path / "b", seed=1), 2, "train", max_examples=50)
    assert a.provenance["shard_sha256"] != b.provenance["shard_sha256"], (
        "two different corpora hashed the same"
    )
    again = load_pusht2_dataset(tmp_path / "a", 2, "train", max_examples=50)
    assert again.provenance["shard_sha256"] == a.provenance["shard_sha256"], (
        "the same bytes hashed differently twice, so the field cannot identify a corpus at all"
    )


def test_every_save_path_in_the_runner_carries_it(tmp_path):
    """Six `_write_record` callers, and the gap was that the GRN fall-through alone wrote it.

    Counted rather than reasoned about, because the next save path added will be the sixth and this
    is the only thing that will notice. BUILD's report 090 found the same arithmetic for D-43's
    selection keys -- four of five paths -- which is the shape, not a coincidence: a runner this
    size grows a branch per task and each one re-decides what a record says.
    """
    import inspect

    sys.path.insert(0, str(ROOT / "scripts"))
    import run as run_module

    params = inspect.signature(run_module._write_record).parameters
    assert "data_identity" in params, "`_write_record` no longer takes it"
    assert params["data_identity"].default is inspect.Parameter.empty, (
        "`data_identity` has acquired a default, so a new task branch can omit it and write a "
        "record that does not say which bytes produced it -- which is the whole defect. Required "
        "keyword, or a caller can forget in silence."
    )
    src = (ROOT / "scripts" / "run.py").read_text()
    assert src.count("save_result(") == 1, (
        "a second direct `save_result` call has appeared; every record goes through "
        "`_write_record`, which is what makes one assignment reach every task"
    )
    assert src.count("    data_identity = {") == 1, "assembled more than once"
    assert src.count("data_identity=data_identity") == src.count("_write_record(") - 1, (
        "a `_write_record` caller does not pass it"
    )


def test_the_root_is_masked_before_it_is_written(tmp_path, monkeypatch):
    """Every record is committed to a public repository, and on a shared cluster an absolute path
    carries the account name. The masking is `anonymise_path`'s job; this asserts the runner uses
    it rather than the raw path, at the one place that now writes it for every task."""
    from latentflow.utils.results import anonymise_path

    monkeypatch.setenv("SCRATCH_DIR", "/scratch/someone")
    assert anonymise_path("/scratch/someone/data/pusht2") == "$SCRATCH_DIR/data/pusht2"
    src = (ROOT / "scripts" / "run.py").read_text()
    i = src.index("    data_identity = {")
    assert "anonymise_path(data_root)" in src[i:i + 400], (
        "the common assembly writes the data root unmasked"
    )
