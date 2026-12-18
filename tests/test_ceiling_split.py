"""A ceiling is measured on the rows its runs held out, or it is not their ceiling.

VERIFY report 051, on PR #43. `scripts/decoder_ceiling.py` and `scripts/pca_ceiling.py` both called
`load_grn_dataset(..., "validation")` with **no** `split_file`, while every run they ceiling is
loaded with `configs/tasks/grn500.yaml`'s `split_file`. The two do not agree about which plans are
validation plans: `scripts/gen_grn_data.py` writes `is_train` off the RAW plan index, which has gaps
wherever an inadmissible plan was skipped, and `latentflow/data/grn.py` recomputes it by admissible
POSITION when a split file is passed. So a "validation" row to the unsplit call can be a row the run
trained on -- which inflates any ceiling measured there, in a direction nobody had examined.

These tests are deliberately about rows and records, not about the text of either script: what must
hold is that the split reaches the loader and changes which rows are scored, however that is spelled.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latentflow.data.grn import load_grn_dataset  # noqa: E402
from latentflow.envs.grn_split import make_compositional_split  # noqa: E402

N_GENES, N_PLANS, N_TRAIN, N_VAL = 60, 24, 8, 4


@pytest.fixture(scope="module")
def shard(tmp_path_factory):
    """One small generated shard, filtered against a split that really skips plans."""
    tmp = tmp_path_factory.mktemp("ceilingsplit")
    split = make_compositional_split(n_genes=N_GENES, n_held_out=88, seed=3)
    split_file = split.save(tmp / "split.npz")
    out = subprocess.run(
        [sys.executable, "scripts/gen_grn_data.py", "--mode", "data", "--graph-seed", "0",
         "--n-genes", str(N_GENES), "--n-plans", str(N_PLANS), "--n-shards", "1", "--shard", "0",
         "--micro-steps", "40", "--n-cells", "4", "--split-file", str(split_file),
         "--data-root", str(tmp / "data"), "--results-root", str(tmp / "res")],
        check=False, capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    return {"root": tmp / "data", "split_file": split_file, "fingerprint": split.fingerprint(),
            "out": tmp}


def _rows(ds):
    b = ds.batch(list(range(len(ds))))
    return b.xT.detach().cpu().numpy()


def test_the_two_load_paths_do_not_agree_about_validation(shard):
    """The bug class, in miniature: the split path and the bare path return different windows.

    On this shard the disagreement is total -- `gen_grn_data.py` writes `is_train` as
    `plan_index < 30_000` and every plan here is below that, so the bare call finds **no**
    validation rows at all, while the split call finds four. In production the threshold falls
    *inside* the stored positions, so the same disagreement is partial instead of total and a
    ceiling measured on the bare window silently scores rows the run trained on (VERIFY 051
    measured about three quarters of the window). Either way the two are not the same rows, which
    is the only thing a ceiling needs to be wrong.
    """
    kw = {"split_file": shard["split_file"], "n_train": N_TRAIN, "n_val": N_VAL}
    val_split = load_grn_dataset(str(shard["root"]), 0, "validation", max_examples=None, **kw)
    train_split = load_grn_dataset(str(shard["root"]), 0, "train", max_examples=None, **kw)
    val_bare = load_grn_dataset(str(shard["root"]), 0, "validation", max_examples=N_VAL)

    assert len(val_split) == N_VAL
    assert len(val_bare) != len(val_split), (
        "the two load paths agreed on this shard, so nothing here distinguishes them")
    # and the split path is clean, which is the property a ceiling actually needs
    trained_on = {r.tobytes() for r in _rows(train_split)}
    assert not any(r.tobytes() in trained_on for r in _rows(val_split))


def test_pca_ceiling_applies_the_split_and_records_which_one(shard, tmp_path, monkeypatch):
    """With the split, the record names it by sha.

    `K_VALUES` is narrowed to k = 2 for this shard: its four validation rows cannot support k = 43
    or k = 128, and the plumbing under test is which rows are loaded, not which k are reported.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import pca_ceiling
    # `ceiling_table` binds `ks=K_VALUES` as a default at definition time, so the module attribute
    # alone is not enough: both are narrowed, or k = 43 is still computed.
    table = pca_ceiling.ceiling_table
    monkeypatch.setattr(pca_ceiling, "K_VALUES", (2,))
    monkeypatch.setattr(pca_ceiling, "ceiling_table", lambda x, ks=(2,): table(x, ks=ks))

    args = ["--data-root", str(shard["root"]), "--graph-seed", "0",
            "--n-val", str(N_VAL), "--n-train", str(N_TRAIN),
            "--results-root", str(tmp_path / "res")]
    assert pca_ceiling.main(args + ["--split-file", str(shard["split_file"])]) == 0
    rec = json.loads(next((tmp_path / "res").rglob("*.json")).read_text())
    assert rec["config"]["provenance"]["split_sha256_applied"] == shard["fingerprint"]
    assert rec["config"]["pca"]["split_file"] == str(shard["split_file"])


def test_an_empty_split_file_is_not_silently_the_same_measurement(shard, tmp_path, monkeypatch):
    """`--split-file ""` still loads the bare window, and on this shard that window is empty.

    The point is not the exception: it is that the two spellings do not reach the same rows, so a
    record cannot have been written against the split while the loader ignored it.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import pca_ceiling
    table = pca_ceiling.ceiling_table
    monkeypatch.setattr(pca_ceiling, "K_VALUES", (2,))
    monkeypatch.setattr(pca_ceiling, "ceiling_table", lambda x, ks=(2,): table(x, ks=ks))

    with pytest.raises(ValueError, match="no evaluation rows"):
        pca_ceiling.main(["--data-root", str(shard["root"]), "--graph-seed", "0",
                          "--n-val", str(N_VAL), "--split-file", "",
                          "--results-root", str(tmp_path / "res2")])
