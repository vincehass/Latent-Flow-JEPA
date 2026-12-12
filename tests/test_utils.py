import json

import numpy as np
import pytest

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
    apply_override(cfg, "a.b=1e-3")
    assert cfg["a"]["b"] == 1e-3
    h = config_hash({**cfg, "seed": 1})
    assert h == config_hash({**cfg, "seed": 2})  # seed excluded


def test_an_override_that_names_an_undeclared_key_is_an_error():
    """This test used to assert the opposite, and the old behaviour cost us a tuning harness.

    `slurm/fir_tune_array.sbatch` passed `protocol.budget_fraction=0.5` -- the declared key is
    `protocol.tuning_budget_fraction` -- and `tune.config_index=$J`, which nothing read. Both were
    accepted, so a tuning array would have trained 20 identical full-budget models and selected
    between their seeds. A silent key is the failure mode that a typo in a 60-GPU-hour submitter
    deserves least.
    """
    cfg = {"a": {"b": 1}}
    with pytest.raises(KeyError, match="no config file declares"):
        apply_override(cfg, "a.d=2")
    with pytest.raises(KeyError, match="no config file declares"):
        apply_override(cfg, "z.y=2")
    assert cfg == {"a": {"b": 1}}                      # and nothing was written on the way out
    apply_override(cfg, "a.d=2", strict=False)         # deliberate, and the caller has to say so
    assert cfg["a"]["d"] == 2


def test_save_result_roundtrip(tmp_path):
    p = save_result(tmp_path, "main1", "grn500", "lf_gfn", 0, {"sr": 0.5}, {"x": 1}, "cpu", 1.0)
    rec = json.loads(p.read_text())
    assert rec["seed"] == 0 and rec["metrics"]["sr"] == 0.5
    problems = check_record(rec)
    assert all("missing" not in q for q in problems)
