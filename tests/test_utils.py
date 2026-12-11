import json

import numpy as np

from latentflow.utils.config import apply_override, config_hash, deep_merge
from latentflow.utils.results import check_record, save_result
from latentflow.utils.seed import derive_seed, make_rng, seed_everything, tuning_seed


def test_seed_everything_reproducible():
    seed_everything(3)
    a = np.random.rand(3)
    seed_everything(3)
    assert np.allclose(a, np.random.rand(3))


def test_derive_seed_stable_and_distinct():
    assert derive_seed(0, "env") == derive_seed(0, "env")
    assert derive_seed(0, "env") != derive_seed(1, "env")
    assert make_rng(5, "x").integers(1 << 30) == make_rng(5, "x").integers(1 << 30)
    assert tuning_seed(0) == 100


def test_config_merge_override_hash():
    cfg = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}})
    assert cfg == {"a": {"b": 3, "c": 2}}
    apply_override(cfg, "a.d=1e-3")
    assert cfg["a"]["d"] == 1e-3
    h = config_hash({**cfg, "seed": 1})
    assert h == config_hash({**cfg, "seed": 2})  # seed excluded


def test_save_result_roundtrip(tmp_path):
    p = save_result(tmp_path, "main1", "grn500", "lf_gfn", 0, {"sr": 0.5}, {"x": 1}, "cpu", 1.0)
    rec = json.loads(p.read_text())
    assert rec["seed"] == 0 and rec["metrics"]["sr"] == 0.5
    problems = check_record(rec)
    assert all("missing" not in q for q in problems)
