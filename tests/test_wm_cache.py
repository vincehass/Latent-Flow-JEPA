"""The shared world model of item M2.2 (ORCHESTRATOR instruction 010 §1).

Phase 1 is the expensive half of a run and it does not depend on the planner, so the five LF
methods can train it once between them. The risk that buys is a wrong model served from a stale
or under-specified key, which would corrupt every number downstream without failing anything, so
these tests are about the key and the refusals rather than about the saving.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from latentflow.baselines import BASELINES
from latentflow.models.train import WMTrainConfig
from latentflow.models.world_model import WorldModel, WorldModelConfig, world_model_kwargs
from latentflow.utils.config import load_config
from latentflow.utils.wm_cache import (
    CACHE_VERSION,
    TRAIN_KEY_FIELDS,
    cache_key,
    cache_path,
    cache_root,
    load_world_model,
    model_class,
    save_world_model,
    world_model_spec,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_BLOCK = {"root": "$SCRATCH_DIR/data/grn500", "seed": 0, "split_file": "s.npz",
              "n_train": 30000, "n_val": 5000, "provenance": {}}
WM = {"obs_dim": 12, "dim_static": 8, "dim_int": 8, "action_sizes": [13],
      "predictor_layers": 2, "predictor_width": 16, "encoder_width": 16}


def _spec(**over) -> dict:
    base = {"cache_kind": "world_model", "model_class": "lf", "world_model": dict(WM),
            "baseline": {}, "train": {"steps": 100, "batch_size": 8, "lr": 3e-4,
                                      "grad_clip": 1.0, "cosine_to_zero": True},
            "data": {"root": "$SCRATCH_DIR/data/grn500", "seed": 0, "split_file": "s.npz",
                     "n_train": 1500, "n_val": 300, "provenance": {}},
            "seed": 0, "device_type": "cpu", "torch_version": torch.__version__,
            "git": ["0" * 40, False]}
    base.update(over)
    return base


def _model() -> WorldModel:
    return WorldModel(WorldModelConfig(**WM))


# ------------------------------------------------------------------------------- the key
def test_the_key_does_not_depend_on_dictionary_order():
    """Two specifications with the same contents must be one cache entry, not two."""
    a = _spec()
    b = {k: a[k] for k in reversed(list(a))}
    assert cache_key(a) == cache_key(b)


@pytest.mark.parametrize("change", [
    {"model_class": "hwm"},                                   # a baseline trains its own loss
    {"baseline": {"alpha": 4.0}},                             # and its coefficients reach phase 1
    {"seed": 1},                                              # init and shuffling
    {"device_type": "cuda"},                                  # float arithmetic does not agree
    {"torch_version": "0.0.0"},
    {"world_model": {**WM, "dim_int": 16}},
    {"train": {"steps": 100, "batch_size": 8, "lr": 1e-4, "grad_clip": 1.0,
               "cosine_to_zero": True}},
    {"data": {"root": "$SCRATCH_DIR/data/grn500", "seed": 100, "split_file": "s.npz",
              "n_train": 1500, "n_val": 300, "provenance": {}}},
    # PROTOCOL 4: a final run comes from a clean tree, and a world model trained from a dirty one
    # must not be loadable by it -- the record would say `git_dirty: false` about weights that
    # were not produced by committed code.
    {"git": ["0" * 40, True]},
    {"git": ["1" * 40, False]},
])
def test_every_component_of_the_specification_changes_the_key(change):
    """A key that misses one of these would serve a model trained under different settings."""
    assert cache_key(_spec(**change)) != cache_key(_spec())


def test_the_three_measurement_only_fields_are_not_in_the_key():
    """`eval_every`, `eval_batches` and `log_every` change what is measured, not the weights.

    `end_point_metrics` is `@torch.no_grad()`, restores the module's training flag and draws
    nothing from the generator, and `train_world_model` has no early stopping and keeps no best
    checkpoint -- so the validation split cannot reach a weight. Were they in the key, two runs
    that train the identical model would not share it, which is the whole point.
    """
    for field in ("eval_every", "eval_batches", "log_every"):
        assert field not in TRAIN_KEY_FIELDS
    assert set(TRAIN_KEY_FIELDS) <= set(WMTrainConfig.__dataclass_fields__)


def test_the_path_separates_model_classes_so_a_baseline_can_never_collide_with_ours():
    assert cache_path("/c", _spec())           .parts[-3] == "lf"
    assert cache_path("/c", _spec(model_class="pldm")).parts[-3] == "pldm"


def test_the_cache_root_falls_back_in_the_documented_order(monkeypatch, tmp_path):
    monkeypatch.delenv("LF_WM_CACHE", raising=False)
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    assert cache_root(None) == Path("data/wm_cache")
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path))
    assert cache_root(None) == tmp_path / "wm_cache"
    monkeypatch.setenv("LF_WM_CACHE", "/elsewhere")
    assert cache_root(None) == Path("/elsewhere")
    assert cache_root("/explicit") == Path("/explicit")       # the flag wins over both


# ------------------------------------------------------------------- round trip and refusals
def test_a_round_trip_returns_the_same_weights_and_the_stored_meta(tmp_path):
    trained = _model()
    with torch.no_grad():                        # make it distinguishable from a fresh init
        for p in trained.parameters():
            p.add_(0.25)
    save_world_model(tmp_path, _spec(), trained, {"steps": 100, "train_end_point_relative": 0.5})

    fresh = _model()
    before = {k: v.clone() for k, v in fresh.state_dict().items()}
    meta = load_world_model(tmp_path, _spec(), fresh)
    assert meta["steps"] == 100 and meta["train_end_point_relative"] == 0.5
    for k, v in trained.state_dict().items():
        assert torch.equal(fresh.state_dict()[k], v), k
    assert any(not torch.equal(before[k], fresh.state_dict()[k]) for k in before)


def test_a_miss_is_none_rather_than_an_error(tmp_path):
    assert load_world_model(tmp_path, _spec(), _model()) is None


def test_a_file_whose_specification_differs_is_refused_not_used(tmp_path):
    """The defence against a key that covers too little, or a hand-edited file.

    The stored specification is compared field by field, not by its hash, so a file that hashes
    alike but was trained under different settings stops the run instead of being served.
    """
    path = cache_path(tmp_path, _spec())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": CACHE_VERSION, "spec": _spec(seed=99), "meta": {},
                "state_dict": _model().state_dict()}, path)
    with pytest.raises(ValueError, match="not the one asked for"):
        load_world_model(tmp_path, _spec(), _model())


def test_a_checkpoint_from_an_older_cache_version_is_refused(tmp_path):
    path = cache_path(tmp_path, _spec())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": CACHE_VERSION - 1, "spec": _spec(), "meta": {},
                "state_dict": _model().state_dict()}, path)
    with pytest.raises(ValueError, match="cache version"):
        load_world_model(tmp_path, _spec(), _model())


def test_a_different_architecture_is_refused_by_the_strict_state_dict_load(tmp_path):
    """Belt and braces: even if a key ever did collide, the shapes have to agree."""
    save_world_model(tmp_path, _spec(), _model(), {})
    wider = WorldModel(WorldModelConfig(**{**WM, "predictor_width": 32}))
    with pytest.raises(RuntimeError):
        load_world_model(tmp_path, _spec(), wider)


def test_writing_leaves_no_temporary_file_behind(tmp_path):
    save_world_model(tmp_path, _spec(), _model(), {})
    assert [p.name for p in tmp_path.rglob("*.tmp")] == []
    assert len([p for p in tmp_path.rglob("*.pt")]) == 1


# --------------------------------------------------------------- the point of the whole thing
def _spec_of(method: str) -> dict:
    """The specification `scripts/run.py` would build for this method, at a fixed data block."""
    cfg = load_config(ROOT / "configs/base.yaml", ROOT / "configs/tasks/grn500.yaml",
                      ROOT / f"configs/methods/{method}.yaml")
    wm_cfg = WMTrainConfig.from_dict(cfg)
    n_genes, horizon = int(cfg["task"]["n_genes"]), int(cfg["task"]["horizon"])
    return world_model_spec(
        model_class(method, BASELINES),
        world_model_kwargs(cfg, n_genes, horizon),
        cfg.get("baseline", {}) if method in BASELINES else {},
        {k: getattr(wm_cfg, k) for k in TRAIN_KEY_FIELDS},
        DATA_BLOCK, 0, torch.device("cpu"))


@pytest.mark.parametrize("method", ["lf_gfn_product", "lf_joint", "lf_cem", "lf_shoot"])
def test_the_five_lf_methods_ask_for_one_world_model(method):
    """M2.2: "the five LF methods share one world model per configuration and seed".

    Built through the same `world_model_spec` the run uses, with the identical data block and
    seed, so what is asserted is that nothing planner-shaped reaches the key. The methods' configs
    differ in their `method` and `planner` blocks and in their search spaces; if any of that
    leaked in, the sharing would silently stop and the only symptom would be a larger GPU bill.
    """
    assert cache_key(_spec_of(method)) == cache_key(_spec_of("lf_gfn")), (
        f"{method} does not share LF-GFN's world model")
    assert _spec_of(method)["world_model"] == _spec_of("lf_gfn")["world_model"]
    assert _spec_of(method)["model_class"] == "lf"


@pytest.mark.parametrize("name", ["hwm", "sigreg_wm", "pldm", "latdiff"])
def test_an_external_baseline_never_shares_our_world_model(name):
    """Each baseline trains its own objective on the same encoder, so it is its own model."""
    spec = _spec_of(name)
    assert cache_key(spec) != cache_key(_spec_of("lf_gfn"))
    assert spec["model_class"] == name
    # and its loss coefficients are in the key, so two settings of them are two world models
    assert spec["baseline"], f"{name}'s baseline block must reach the key"
