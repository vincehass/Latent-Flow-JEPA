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


# --------------------------------------------------------- instruction 036 §1: the untested script
def _stub_record(shard, cache_root: Path, key: str = "ab" + "0" * 30) -> dict:
    """A record `decoder_ceiling.main()` will drive all the way past the loader.

    Instruction 036 §1, on VERIFY report 056's sabotage: restoring the defective `load_kw` in
    `pca_ceiling.py` fails a test, and the same sabotage in `decoder_ceiling.py` leaves every test
    passing -- so the twelve records that were wrong belong to the script whose fix nothing checks.
    `tests/test_decoder_ceiling.py` drives `main()` only on its exit-3 and exit-2 paths, both of
    which return before the loader.

    The two things that cost something, which VERIFY named: a record whose `config` rebuilds a real
    architecture, and a checkpoint `load_state_dict(strict=True)` accepts. The second is free once
    the first exists -- the model's own `state_dict()` is by construction the one it accepts.
    """
    cfg = {
        "task": {"name": "grn500", "n_genes": N_GENES, "horizon": 2,
                 "split_file": str(shard["split_file"]),
                 "n_train_plans": N_TRAIN, "n_val_plans": N_VAL},
        "world_model": {"dim_static": 4, "dim_int": 4, "encoder_width": 8, "predictor_width": 8,
                        "encoder_layers": 1, "predictor_layers": 1, "info_lambda": 0.0,
                        "decode_online_eta": 0.0},
    }
    return {"seed": 0, "method": "lf_gfn", "config": cfg,
            "metrics": {"val_decoder_r2": 0.0},
            "extra": {"world_model_cache": {"key": key, "root": str(cache_root)}}}


def test_decoder_ceiling_scores_the_rows_the_split_holds_out(shard, tmp_path, monkeypatch):
    r"""`decoder_ceiling.py` driven past its loader, which no test did before.

    What it asserts is not the script's text but the two things a dropped split changes: the number
    of rows scored, and whether the dataset's own provenance carries the split's sha. The record's
    `extra.split_file` is written from the RECORD rather than from what was loaded, so it stays
    correct under the defect and is useless as a detector -- which is part of why the defect was
    invisible. `extra.provenance` comes from the loaded dataset and is not.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import decoder_ceiling

    key = "cd" + "1" * 30
    cache = tmp_path / "wmcache"
    rec = _stub_record(shard, cache, key)
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(rec))

    import torch
    model = decoder_ceiling.model_from_record(rec)
    ckpt = cache / "lf" / key[:2] / f"{key}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": decoder_ceiling.CACHE_VERSION, "state_dict": model.state_dict()}, ckpt)

    out = tmp_path / "res"
    assert decoder_ceiling.main(["--data-root", str(shard["root"]), "--record", str(rec_path),
                                 "--results-root", str(out)]) == 0
    written = json.loads(next(out.rglob("*.json")).read_text())

    assert written["metrics"]["n_rows"] == N_VAL, (
        f"scored {written['metrics']['n_rows']} rows, not the split's {N_VAL}")
    assert written["extra"]["provenance"]["split_sha256_applied"] == shard["fingerprint"], (
        "the dataset the ceiling scored does not carry the split's sha, so the split did not reach "
        "the loader")
    assert written["extra"]["split_file"] == str(shard["split_file"])


def test_a_record_with_no_split_file_is_a_different_measurement_and_says_so(shard, tmp_path):
    """The other branch of the same `if`: a record that names no split loads the bare window, and
    its own provenance has to say that rather than inherit the split run's."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import decoder_ceiling

    key = "ef" + "2" * 30
    cache = tmp_path / "wmcache"
    rec = _stub_record(shard, cache, key)
    rec["config"]["task"].pop("split_file")
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(rec))

    import torch
    model = decoder_ceiling.model_from_record(rec)
    ckpt = cache / "lf" / key[:2] / f"{key}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": decoder_ceiling.CACHE_VERSION, "state_dict": model.state_dict()}, ckpt)

    out = tmp_path / "res"
    # On this shard the bare window is EMPTY -- `gen_grn_data.py` writes `is_train` as
    # `plan_index < 30_000` and every plan here is below it, which
    # `test_the_two_load_paths_do_not_agree_about_validation` measures -- so the script refuses
    # loudly instead of scoring zero rows. That refusal IS the detector the sabotage below trips:
    # with the split dropped, `decoder_ceiling.py` on a split record takes exactly this path.
    with pytest.raises(ValueError, match="empty dataset has no evaluation rows"):
        decoder_ceiling.main(["--data-root", str(shard["root"]), "--record", str(rec_path),
                              "--results-root", str(out)])
    assert not list(out.rglob("*.json")), "a record was written for a window with no rows"
