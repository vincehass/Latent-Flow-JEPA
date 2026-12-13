"""Equal treatment, checked mechanically on the config files (`app:common`).

"Same tuning budget, encoder size, data and evaluation episodes for every method" is the kind of
rule that is easy to state and easy to break by editing one file. These tests read the configs
that `scripts/run.py` actually loads.
"""
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
METHOD_FILES = sorted((ROOT / "configs/methods").glob("*.yaml"))
LF_METHODS = [p for p in METHOD_FILES if p.name.startswith("lf_")]


def load(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def test_every_lf_method_shares_one_world_model_block():
    """The LF variants are "single-component substitutions" (main.tex, Methods): only the planner
    differs, so an edit to one method's encoder or lambda would make the comparison meaningless."""
    assert len(LF_METHODS) >= 5
    reference = load(ROOT / "configs/methods/lf_gfn.yaml")["world_model"]
    for path in LF_METHODS:
        assert load(path)["world_model"] == reference, f"{path.name} has its own world model"


def test_the_world_model_block_is_the_prelim_column_of_tab_hparams():
    wm = load(ROOT / "configs/methods/lf_gfn.yaml")["world_model"]
    assert wm["dim_static"] == wm["dim_int"] == 64          # "dim z_s = dim z_i = 64"
    assert wm["predictor"] == {"layers": 3, "width": 256, "activation": "gelu"}
    assert wm["info_lambda"] == 0.1 and wm["info_k"] == 64   # "prelim. 1e-1"; "K=64"
    assert wm["ema"] == 0.996 and wm["variance_head"] is False


def test_the_gfn_variants_differ_only_in_the_variant_field():
    base = load(ROOT / "configs/methods/lf_gfn.yaml")
    for name, variant in (("lf_gfn_product", "product"), ("lf_joint", "joint")):
        cfg = load(ROOT / f"configs/methods/{name}.yaml")
        assert cfg["method"]["variant"] == variant
        assert cfg["method"]["name"] == name
        assert cfg["planner"] == base["planner"]
        assert cfg["search_space"] == base["search_space"]
        assert {k: v for k, v in cfg["method"].items() if k not in ("name", "variant")} == \
               {k: v for k, v in base["method"].items() if k not in ("name", "variant")}


def test_the_protocol_block_is_the_pre_registered_one():
    cfg = load(ROOT / "configs/base.yaml")
    p = cfg["protocol"]
    assert p["eval_seeds"] == list(range(10))               # app:common: seeds 0-9
    assert p["episodes_per_seed"] == 100                     # "100 test episodes per seed"
    assert p["n_boot"] == 10000                              # "10,000 resamples"
    assert p["tuning_configs"] == 20 and p["tuning_budget_fraction"] == 0.5
    assert cfg["train"]["optimizer"] == "adam" and cfg["train"]["lr"] == 3.0e-4
    assert cfg["train"]["batch_size"] == 256 and cfg["train"]["grad_clip"] == 1.0
    assert cfg["timing"]["timed_calls"] == 1000 and cfg["timing"]["warmup_calls"] == 10


def test_the_step_budgets_are_one_number_for_everyone():
    """D-21: a step count is a budget, so it is the same for every method.

    The budget is phase 2's, so it applies to the methods that *have* a phase 2. LF-CEM and
    LF-Shoot do not -- they pay their search per episode -- and since D-39 they carry a `planner`
    block anyway, for the reward flag, so the filter is on `planner.steps` and not on the block.
    Which methods have no phase 2 is asserted, so that a missing budget cannot hide here.
    """
    assert load(ROOT / "configs/base.yaml")["train"]["steps"] == 20000
    steps = {p.name: load(p).get("planner", {}).get("steps") for p in LF_METHODS}
    assert {k for k, v in steps.items() if v is None} == {"lf_cem.yaml", "lf_shoot.yaml"}, steps
    assert {v for v in steps.values() if v is not None} == {2000}, steps


def test_every_method_on_grn500_is_given_the_same_model_reward():
    """D-39 / DEV-004: equal treatment is about the reward each method is *given*.

    `planner.log_reward_per_gene` has to be declared, and `true`, in **every** method config and
    not only the three LF-GFN ones -- the instruction that answered ESC-006 named those three,
    but a GRN-500 table whose rows were scored by two different reward functions would not be
    comparable whichever of them the planner happens to be invariant to.
    """
    flags = {p.name: load(p).get("planner", {}).get("log_reward_per_gene") for p in METHOD_FILES}
    assert set(flags) == {p.name for p in METHOD_FILES}
    assert all(v is True for v in flags.values()), flags


@pytest.mark.parametrize("method", [p.stem for p in METHOD_FILES])
def test_run_py_resolves_every_method_config(method):
    """`--dry-run` loads base + task + method and builds the device; it must work for each."""
    out = subprocess.run(
        [sys.executable, "scripts/run.py", "--experiment", "cfg-check", "--task", "grn500",
         "--method", method, "--seed", "0", "--dry-run"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert method in out.stdout
