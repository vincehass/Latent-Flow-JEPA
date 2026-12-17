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


# ---------------------------------------------------------------- the task layer (instruction 012)
TASK_FILES = sorted((ROOT / "configs/tasks").glob("*.yaml"))
# The one key the task layer is meant to take back from the method layer. Every method config
# declares it `true` because GRN-500 is where all nine methods are scored; Maze2D-N and PushT-2
# have no gene count to divide by, so their task config turns it off (instruction 012 §2).
INTENDED_OVERRIDES = {("planner", "log_reward_per_gene")}


def _leaves(node, prefix=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, (*prefix, k))
    else:
        yield prefix


def test_the_task_layer_and_the_method_layer_do_not_overlap():
    """`scripts/run.py` loads base, then the method, then the task, so the task wins.

    That order only matters where the two layers collide, and the collision has to be a decision
    somebody took rather than an accident: a method config quietly overriding a task's horizon,
    or a task config quietly overriding one method's learning rate, would break equal treatment
    in a way no results check could see. So the overlap is pinned to exactly the key that
    instruction 012 §2 needs, and every other collision fails this test.
    """
    method_keys = {k for p in METHOD_FILES for k in _leaves(load(p))}
    task_keys = {k for p in TASK_FILES for k in _leaves(load(p))}
    assert method_keys & task_keys == INTENDED_OVERRIDES, method_keys & task_keys


@pytest.mark.parametrize("task", [p.stem for p in TASK_FILES])
@pytest.mark.parametrize("method", [p.stem for p in METHOD_FILES])
def test_the_per_gene_reward_is_on_for_grn500_and_off_for_every_other_task(task, method):
    """Resolved the way `run.py` resolves it, for all 9 x |tasks| pairs, not read off one file."""
    from latentflow.planners import per_gene_reward
    from latentflow.utils.config import load_config
    cfg = load_config(ROOT / "configs/base.yaml", ROOT / f"configs/methods/{method}.yaml",
                      ROOT / f"configs/tasks/{task}.yaml")
    assert per_gene_reward(cfg) is (task == "grn500"), (task, method)


def test_a_per_gene_reward_on_a_task_that_never_measured_it_is_refused():
    """The guard behind the config, for the case where a future task config loses the line.

    VERIFY blocks any Maze2D or PushT-2 record with the flag set; a run that cannot write such a
    record is the stronger guarantee, so `per_gene_reward` raises instead of returning True.
    """
    from latentflow.planners import PER_GENE_TASKS, per_gene_reward
    assert PER_GENE_TASKS == ("grn500",)
    cfg = {"planner": {"log_reward_per_gene": True}, "task": {"name": "maze2d"}}
    with pytest.raises(SystemExit, match="observation width"):
        per_gene_reward(cfg)
    # off, or absent, is fine on any task
    assert per_gene_reward({"planner": {"log_reward_per_gene": False},
                            "task": {"name": "maze2d"}}) is False
    assert per_gene_reward({"task": {"name": "pusht2"}}) is False


def _coefficients_the_loss_reads():
    """The `WorldModelConfig` fields `WorldModel.loss` actually reads, found in its source.

    Parsed rather than listed so that a term added to the objective cannot quietly stay off this
    list -- which is the whole point of the test below.
    """
    import ast
    import inspect
    import textwrap

    from latentflow.models.world_model import WorldModel, WorldModelConfig

    tree = ast.parse(textwrap.dedent(inspect.getsource(WorldModel.loss)))
    read = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        base = node.value
        is_local_alias = isinstance(base, ast.Name) and base.id == "c"
        is_self_cfg = isinstance(base, ast.Attribute) and base.attr == "cfg"
        if is_local_alias or is_self_cfg:
            read.add(node.attr)
    return read & set(WorldModelConfig.__dataclass_fields__)


def _declared_world_model_keys(path):
    wm = load(path)["world_model"]
    declared = set(wm)
    if "predictor" in wm:                      # `world_model_kwargs` flattens this one block
        declared |= {"predictor_layers", "predictor_width"}
    return declared


@pytest.mark.parametrize("path", METHOD_FILES, ids=lambda p: p.name)
def test_every_coefficient_the_objective_reads_is_declared_in_the_config(path):
    """A loss term nobody can address is a term nobody can turn on.

    `latentflow/utils/config.py` refuses an override that "names a key no config file declares",
    on the sound ground that "a key nothing reads is silent". The mirror image is just as silent
    and is not checked anywhere else: a coefficient can be a `WorldModelConfig` field, reach
    `world_model_kwargs`, reach the cache key and change the loss, and still be unreachable from
    the command line because no YAML names it. Tests that construct `WorldModelConfig` directly
    all pass; only a real run fails, at argument-parsing time, before anything is logged.

    That is exactly how D-64's `decode_online_eta` reached LUMI as six jobs that each died in
    eleven seconds (report 044). Parametrised over every method file because a baseline that
    pins our term to 0.0 has to be able to say so.
    """
    if "world_model" not in load(path):
        pytest.skip(f"{path.name} declares no world model block")
    missing = sorted(_coefficients_the_loss_reads() - _declared_world_model_keys(path))
    assert not missing, (
        f"{path.name}'s world_model block does not declare {missing}, so "
        f"`--method {path.stem} world_model.{missing[0]}=...` cannot be set from the command line")
