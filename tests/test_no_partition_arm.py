"""`lf_no_partition`: the arm three tables and one prediction read, which nothing produced.

`world_model.partition` was declared in **no** config file -- zero occurrences across all 17 -- and
existed only as a dataclass default, while `scripts/make_tables.py` carries a `Row(..., "lf_no_partition")`
in three tables and `scripts/prediction_verdicts.py` wires `cipe_no_partition` to that key as an
input to **P2**, one of the seven pre-registered predictions. A table row with no arm reads as
cosmetic; a prediction with no arm does not.

These tests pin the arm's identity rather than its existence alone: it has to differ from `lf_gfn` in
exactly two places, because "No partition (same d)" is a one-component substitution and an arm that
quietly changed the width or the budget would answer a different question from the one the row asks.
"""
import pathlib

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
METHODS = ROOT / "configs/methods"


def _flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _load(stem):
    with open(METHODS / f"{stem}.yaml") as f:
        return yaml.safe_load(f)


def test_the_arm_has_a_config_file_at_the_key_the_tables_read():
    assert (METHODS / "lf_no_partition.yaml").exists()
    assert _load("lf_no_partition")["method"]["name"] == "lf_no_partition"


def test_it_differs_from_lf_gfn_in_exactly_the_name_and_the_partition():
    """The substitution is one component. Anything else is a different experiment.

    Stated as an exact set, not a subset: a test that only checks `partition is False` passes for an
    arm that also halved the latent, and "same `d`" is in the row's own label.
    """
    base, arm = _flat(_load("lf_gfn")), _flat(_load("lf_no_partition"))
    differing = {k for k in set(base) | set(arm) if base.get(k) != arm.get(k)}
    assert differing == {"method.name", "world_model.partition"}, sorted(differing)
    assert arm["world_model.partition"] is False
    assert base["world_model.partition"] is True


def test_the_latent_is_the_same_width_because_the_row_says_same_d():
    base, arm = _flat(_load("lf_gfn")), _flat(_load("lf_no_partition"))
    for key in ("world_model.dim_static", "world_model.dim_int"):
        assert arm[key] == base[key]
    assert arm["world_model.dim_static"] + arm["world_model.dim_int"] == 128


def test_the_partition_key_is_now_settable_from_the_command_line():
    """The thing that was actually broken: `apply_override` refuses an undeclared key.

    Checked through `apply_override` itself rather than by grepping the YAML, because the YAML is
    the input to the question and not the answer to it.
    """
    from latentflow.utils.config import apply_override, load_config

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / "configs/tasks/grn500.yaml",
                      ROOT / "configs/methods/lf_gfn.yaml")
    for item in ("world_model.partition=false", "world_model.vc_std_target=2.0",
                 "world_model.info_sigma=0.2"):
        apply_override(dict(cfg), item)          # raises KeyError if undeclared

    with pytest.raises(KeyError):
        apply_override(dict(cfg), "world_model.not_a_real_key=1")


def test_declaring_the_keys_changed_no_resolved_value():
    """The whole point of declaring at the default: every model built from these files is the model
    it was. Compared against the dataclass, which is where the old value came from."""
    from latentflow.models.world_model import WorldModelConfig, world_model_kwargs
    from latentflow.utils.config import load_config

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / "configs/tasks/grn500.yaml",
                      ROOT / "configs/methods/lf_gfn.yaml")
    kw = world_model_kwargs(cfg, 500, 5)
    for key in ("partition", "vc_std_target", "info_sigma"):
        assert kw[key] == WorldModelConfig.__dataclass_fields__[key].default, key


def test_every_method_file_declares_the_three_keys_so_no_arm_is_left_out():
    """Parametrised in one assertion so the message names every file that is short, not just the
    first: an arm whose file lacks the key cannot be the one the override is applied to."""
    short = {}
    for path in sorted(METHODS.glob("*.yaml")):
        wm = _load(path.stem).get("world_model")
        if wm is None:
            continue
        missing = sorted({"partition", "vc_std_target", "info_sigma"} - set(wm))
        if missing:
            short[path.name] = missing
    assert not short, short
