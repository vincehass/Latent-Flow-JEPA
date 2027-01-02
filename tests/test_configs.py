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
    differs, so an edit to one method's encoder or lambda would make the comparison meaningless.

    **The exception is DEV-023, not this docstring.** It was recorded here alone until VERIFY's
    required fix on PR #90: a register rule with a code-level exception the register does not know
    about, which is DEV-020 inverted. Read the entry, not this paragraph.

    **`lf_no_partition` is excluded, and the exclusion is the arm's whole content.** It is
    `tab:cipe`'s "No partition (same d)" row and P2's `cipe_no_partition` input: a row that exists
    precisely to change one world-model field, so it cannot share the block by definition, and it
    needs its own phase-1 selection rather than the shared `selected.json` (report 077). Excluded
    by name rather than by a pattern, so that a second LF method cannot drift out of the comparison
    by being named to match.
    """
    assert len(LF_METHODS) >= 5
    reference = load(ROOT / "configs/methods/lf_gfn.yaml")["world_model"]
    for path in LF_METHODS:
        if path.stem == "lf_no_partition":
            continue
        assert load(path)["world_model"] == reference, f"{path.name} has its own world model"


def test_the_no_partition_arm_differs_from_the_shared_block_in_exactly_one_field():
    """The other half of the exclusion above, without which it is a hole rather than a carve-out.

    Skipping a file in a sameness test and asserting nothing about it is how an arm drifts. This
    says what the difference is allowed to be, as an exact set.
    """
    reference = load(ROOT / "configs/methods/lf_gfn.yaml")["world_model"]
    arm = load(ROOT / "configs/methods/lf_no_partition.yaml")["world_model"]
    differing = {k for k in set(reference) | set(arm) if reference.get(k) != arm.get(k)}
    assert differing == {"partition"}, sorted(differing)
    assert arm["partition"] is False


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


# Fields the model reads that NO config file declares, so they cannot be set from the command line.
# Measured, not guessed: `partition` and `vc_std_target` are absent from all eleven method files and
# from `configs/base.yaml`, and `info_sigma` from five. **`partition` is the worst of them** -- it is
# the switch for `tab:cipe`'s "LF, no partition (same d)" row, a row the paper reports, and it cannot
# be set without editing a YAML by hand.
#
# They are listed rather than fixed here because declaring a key changes `world_model_kwargs`, which
# **is** the world-model cache key (`latentflow/utils/wm_cache.py` hashes `dict(wm_kwargs)`), and
# `world_model_kwargs`'s own docstring records that "a key present with its default value is a
# *different* cache key from a key absent". It also moves `GRN500_KWARGS`, which
# `tests/test_task_dims.py` pins precisely so the movement is visible.
#
# **What that cost is NOT, measured rather than assumed:** it is not M1 retraining time. The cache
# key already carries `git_state_at_import()`, so **every commit invalidates it anyway** -- this
# change invalidates nothing a commit did not. The real cost is to comparability of the recorded
# kwargs, which is a decision about records and not about compute. An earlier draft of this comment
# said "the one-line fix retrains every cached world model"; that was wrong and is corrected here
# rather than deleted, because the wrong version is the one that makes the gap look expensive to
# close and so the one that would have kept it open.
#
# `predictor_residual` and `predictor_norm` came off this list on 2026-12-27 when Vincent answered
# the card: they are declared in all eleven method files so the probe can be launched. The three
# that remain are a separate question nobody has asked him.
#
# The list is asserted to be MINIMAL below, so an entry cannot rot into a blanket exemption.
# **Empty since report 077, and that is the point of keeping the list.** The three it held --
# `partition`, `vc_std_target`, `info_sigma` -- are declared in all eleven method files at the values
# they already resolved to, so `world_model.partition=false` can be set from the command line and
# `tab:cipe`'s no-partition row has a runnable arm. Kept as an empty frozenset rather than deleted
# with its tests: the next field read one call deep from `loss` needs somewhere to be recorded, and
# an empty list with a minimality test is a weaker exemption than a deleted mechanism.
KNOWN_UNDECLARED: frozenset[str] = frozenset()


def _config_fields_the_model_reads():
    """Every `WorldModelConfig` field reachable from `loss`, following calls on `self`.

    `_coefficients_the_loss_reads` walks the source of `WorldModel.loss` **and stops there**, so a
    field read by a method that `loss` *calls* is invisible to it. That is the same silence the test
    below exists to prevent, one call deep, and it is not hypothetical: `predictor_residual` is read
    in `step`, which `rollout` calls, which `loss` calls, and the lexical rule reported nothing.
    Measured difference on 2026-12-27 -- lexical gives 5 fields, the closure gives 10, and the five
    it adds are `dim_static`, `info_sigma`, `partition`, `predictor_residual` and `vc_std_target`.

    **What this still does not cover, stated rather than special-cased.** A field read only at
    construction is invisible here: `predictor_norm` is read in `__init__` to build a `LayerNorm`
    and as `self.cfg.predictor_norm` nowhere else, so the closure cannot see it. Including
    `__init__` was tried and is too broad in the other direction -- it pulls in `obs_dim`,
    `action_sizes`, `encoder_width` and five more, which `world_model_kwargs` sets from the task's
    own dimensions and which no YAML should declare. There is no scope that is right for both.

    **This paragraph said the construction-time case was "on `KNOWN_UNDECLARED` by name", and that
    was false twice over:** `KNOWN_UNDECLARED` is the empty frozenset six lines above, and
    `predictor_norm` has been declared in every method file since report 076, so the example it
    cites is not an exemption either. It also implied the gap was covered, and it was not --
    `encoder_frozen`, read in `__init__` alone, merged in #107 declared nowhere and reachable from
    no entry point, which is precisely the case this sentence claimed was handled. The scope
    problem is real and the answer is a second test over the whole dataclass with its exemptions
    carrying reasons: `test_every_dataclass_field_is_declared_or_carries_a_reason` and
    `UNDECLARED_BY_DESIGN` at the end of this file.
    """
    import ast
    import inspect
    import textwrap

    from latentflow.models.world_model import WorldModel, WorldModelConfig

    def scan(fn):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        read, calls = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                base = node.value
                if ((isinstance(base, ast.Name) and base.id == "c")
                        or (isinstance(base, ast.Attribute) and base.attr == "cfg")):
                    read.add(node.attr)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"):
                calls.add(node.func.attr)
        return read, calls

    seen, queue, found = {"loss"}, ["loss"], set()
    while queue:
        fn = getattr(WorldModel, queue.pop(), None)
        if not callable(fn):
            continue
        try:
            read, calls = scan(fn)
        except (OSError, TypeError):
            continue
        found |= read
        for name in calls:
            if name not in seen and callable(getattr(WorldModel, name, None)):
                seen.add(name)
                queue.append(name)
    return found & set(WorldModelConfig.__dataclass_fields__)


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


@pytest.mark.parametrize("path", METHOD_FILES, ids=lambda p: p.stem)
def test_every_field_the_model_reads_is_declared_or_on_the_known_list(path):
    """The rule one call deeper than `test_every_coefficient_the_objective_reads_...`.

    That test reads only `WorldModel.loss`'s own source, which is why `predictor_residual` --
    read in `step`, called by `rollout`, called by `loss` -- was added, reached the cache key and
    changed the rollout while being refused from the command line, with the test green. The gap is
    the test's SCOPE being narrower than its name, which is the fault it was written to catch.

    New gaps fail here. **`KNOWN_UNDECLARED` is now empty** -- report 077 declared the three it held
    (`partition`, `vc_std_target`, `info_sigma`) in all eleven method files at the values they
    already resolved to, so there is no standing exemption and
    `test_the_known_undeclared_list_is_minimal` keeps it that way. The sentence this replaces said
    *five* pre-existing gaps were on the list; it was written when the list held three and left
    standing when report 077 emptied it, so it contradicted the definition six lines above in both
    the count and the fact. Caught while merging main into this branch after #89 squashed.
    """
    if "world_model" not in load(path):
        pytest.skip(f"{path.name} declares no world model block")
    gap = _config_fields_the_model_reads() - _declared_world_model_keys(path) - KNOWN_UNDECLARED
    assert not gap, (
        f"{path.name}'s world_model block does not declare {sorted(gap)}, so it cannot be set from "
        f"the command line. Declare it, or add it to KNOWN_UNDECLARED with a reason.")


def test_the_known_undeclared_list_is_minimal():
    """An exemption that no longer exempts anything must not stay on the list.

    Without this, `KNOWN_UNDECLARED` becomes a blanket the next field hides under: a name on it is
    never checked again, and nothing notices when the gap it names has been closed.
    """
    declared_everywhere = set.intersection(
        *[set(_declared_world_model_keys(p)) for p in METHOD_FILES if "world_model" in load(p)])
    stale = sorted(KNOWN_UNDECLARED & declared_everywhere)
    assert not stale, f"{stale} is declared by every method file now; take it off KNOWN_UNDECLARED"


def test_the_closure_sees_more_than_the_lexical_rule():
    """The positive control on the closure itself.

    `_config_fields_the_model_reads` returning exactly `_coefficients_the_loss_reads` would mean the
    call-following did nothing, and every test above would still pass. This is the case that fails.
    """
    lexical = _coefficients_the_loss_reads()
    closure = _config_fields_the_model_reads()
    assert lexical < closure, "the closure found no field the lexical rule missed"
    assert "predictor_residual" in closure and "predictor_residual" not in lexical


# Every `WorldModelConfig` field that no config file declares, with the reason it does not, written
# as a map rather than a list so that each exemption has to say which of three different things it
# is. VERIFY report 123 2 asked for this after `encoder_frozen` and `multistep_eta` both shipped
# declared nowhere: the tests above walk the fields `loss` READS, so a field nothing in `loss`
# touches is invisible to them, and `encoder_frozen` is read in `__init__` alone.
#
# **The three groups are not one gap.** The first two are correct and must stay; only the third is
# a gap, and recording it as one is the point.
UNDECLARED_BY_DESIGN: dict[str, str] = {
    # 1. The task's own dimensions. `world_model_kwargs` sets these from `task_dims`, and a YAML
    #    that declared them could disagree with the data the run is reading.
    "obs_dim": "task dimension, from task_dims",
    "action_sizes": "task dimension, from task_dims",
    "horizon": "task dimension, from task_dims",
    "measure_dim": "task dimension, from task_dims; absent rather than defaulted (D-58)",
    # 2. Declared, but one level down. `world_model.predictor.{layers,width}` IS in every method
    #    file and IS settable -- `apply_override(cfg, "world_model.predictor.layers=7")` returns 7 --
    #    so these are reachable under a different name, not unreachable.
    "predictor_layers": "declared as world_model.predictor.layers",
    "predictor_width": "declared as world_model.predictor.width",
    # 3. **Genuinely unreachable: six architecture widths no config file declares and no override
    #    can set.** Every run ever recorded used their dataclass defaults, so a `tab:hparams` or
    #    `app:impl` figure for any of them is quoting a Python default and not a configuration.
    #    **Counted, not inferred (VERIFY report 125): they appear in 0 of the 221 records carrying a
    #    `config.world_model` block.** So anyone sweeping an encoder width has no prior value in the
    #    corpus to compare against, which is the part that would otherwise be found out late.
    #    Left as they are rather than declared: adding them to the thirteen files changes nothing a
    #    run does, and nothing in the project needs to vary them. Recorded so that the next person
    #    who wants to sweep an encoder width finds out here rather than from a silent refusal.
    "encoder": "architecture, dataclass default only",
    "encoder_layers": "architecture, dataclass default only",
    "encoder_width": "architecture, dataclass default only",
    "action_embed_dim": "architecture, dataclass default only",
    "info_critic_width": "architecture, dataclass default only",
    "variance_head_width": "architecture, dataclass default only",
}


def test_every_dataclass_field_is_declared_or_carries_a_reason():
    """The whole dataclass, not the fields `loss` happens to read.

    `encoder_frozen` (#107) and `multistep_eta` (#108) both merged declared in no config file, so
    `apply_override` refused them by name and the arms could be reached only by editing source. The
    tests above could not see either: they walk the call closure of `WorldModel.loss`, and
    `encoder_frozen` is read in `__init__`. **A scope narrower than the question is the fault those
    tests were themselves written about, one level up.**

    Measured on 2026-12-28: 29 fields, 17 declared in the merged config, 12 not -- of which four are
    task dimensions, two are declared one level down under `world_model.predictor`, and six are
    architecture widths that no entry point can set.

    **Three files answer three different questions about a new field, and all three must be run.**
    This one asks whether it is DECLARED; `test_encoder_frozen.py` whether the arm is REACHABLE and
    usable; `test_task_dims.py` whether it is PINNED in the kwargs dict the world-model cache keys
    on. With `encoder_frozen` undeclared they fail 1, 2 and 2. They are not three copies of one
    predicate, which is why the way to find them is to grep a sibling coefficient's name rather than
    to remember which files they are (`PROTOCOL.md` item 24).
    """
    from latentflow.models.world_model import WorldModelConfig
    from latentflow.utils.config import load_config

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / "configs/methods/world_model.yaml",
                      ROOT / "configs/tasks/grn500.yaml")
    block = cfg["world_model"]
    fields = set(WorldModelConfig.__dataclass_fields__)
    undeclared = {f for f in fields if f not in block}

    unexplained = sorted(undeclared - set(UNDECLARED_BY_DESIGN))
    assert not unexplained, (
        f"{unexplained} is a WorldModelConfig field that no config file declares, so "
        f"`--probe-override world_model.{unexplained[0]}=...` is refused by name and the only way "
        f"to set it is to edit source. Declare it in all thirteen method files, or add it to "
        f"UNDECLARED_BY_DESIGN with which of the three reasons applies.")

    stale = sorted(set(UNDECLARED_BY_DESIGN) - undeclared)
    assert not stale, f"{stale} is declared now; take it off UNDECLARED_BY_DESIGN"


def test_the_two_fields_declared_one_level_down_really_are_settable():
    """Group 2 of `UNDECLARED_BY_DESIGN` is the one claim in that map that can be checked rather
    than asserted, and it is the one that would otherwise excuse a real gap: "it is declared
    somewhere else" is exactly what a wrong exemption says."""
    from latentflow.utils.config import apply_override, load_config

    cfg = load_config(ROOT / "configs/base.yaml", ROOT / "configs/methods/world_model.yaml",
                      ROOT / "configs/tasks/grn500.yaml")
    for field, override in (("predictor_layers", "world_model.predictor.layers"),
                            ("predictor_width", "world_model.predictor.width")):
        assert "declared as" in UNDECLARED_BY_DESIGN[field]
        out = apply_override(cfg, f"{override}=7")
        assert out["world_model"]["predictor"][override.rsplit(".", 1)[1]] == 7


# ------------------------------------------------------------- the VICReg-WM arm (2 Jan 2027)
def test_the_vicreg_arm_differs_from_the_shared_block_in_exactly_the_two_fields_it_claims():
    """The whole value of this arm is attributability, and attributability is this assertion.

    Its file says a difference in any diagnostic is attributable to `partition` and `info_lambda`
    and to nothing else. That sentence is only true while every other field matches the shared
    block, so it is asserted rather than trusted: a later edit to width, depth or the EMA would
    leave the caption claiming an attribution the config no longer supports.
    """
    shared = load(ROOT / "configs/methods/lf_gfn.yaml")["world_model"]
    arm = load(ROOT / "configs/methods/vicreg_wm.yaml")["world_model"]

    assert set(arm) == set(shared), (
        f"the arm declares a different set of fields: only in arm {set(arm) - set(shared)}, "
        f"only in shared {set(shared) - set(arm)}")
    differing = {k for k in shared if arm[k] != shared[k]}
    assert differing == {"partition", "info_lambda"}, (
        f"the arm differs from the shared block in {sorted(differing)}, but its file claims "
        f"exactly partition and info_lambda")

    # And the direction of each, since "differs" alone would be satisfied by the opposite arm.
    assert arm["partition"] is False and shared["partition"] is True
    assert arm["info_lambda"] == 0.0 and shared["info_lambda"] > 0.0
    # The term the arm is named for must still be ON, or it is a different experiment entirely.
    assert arm["vc_gamma"] > 0.0


def test_the_vicreg_arm_is_not_in_the_baselines_tuple():
    """Its file gives a reason: a BASELINES member must supply a paper's own planner.

    If somebody adds it there to get a planning row, `build_baseline` will be asked for a model it
    has no branch for. The config is not the place that decision gets made, so the claim that it is
    absent is pinned here where a reader of either file will meet it.
    """
    from latentflow.baselines import BASELINES

    assert "vicreg_wm" not in BASELINES
    assert "sigreg_wm" in BASELINES, "positive control: the tuple is the one that holds baselines"


def test_the_vicreg_arm_does_not_share_a_world_model_cache_key_with_the_shared_block():
    """A cache collision here would hand the new arm another arm's trained model, silently.

    `cache_key` digests the whole specification, so in principle any field difference moves it.
    In principle is not the assertion wanted: the two fields this arm is defined by must each move
    the key on their own, or an arm differing in only one of them would load the other's weights and
    report a number that belongs to a different model. Both limbs, separately.

    Measured alongside this: both arms really do train (200 smoke steps on PushT-2, 6.6 s) and give
    different end points -- 0.9598658 against 0.9606716 -- so the fields are live in the loss and
    not merely present in a file.
    """
    from latentflow.utils.wm_cache import cache_key

    shared = load(ROOT / "configs/methods/lf_gfn.yaml")["world_model"]
    arm = load(ROOT / "configs/methods/vicreg_wm.yaml")["world_model"]
    assert cache_key({"world_model": arm}) != cache_key({"world_model": shared})

    for field in ("partition", "info_lambda"):
        one_field_changed = {**shared, field: arm[field]}
        assert cache_key({"world_model": one_field_changed}) != cache_key({"world_model": shared}), (
            f"changing {field} alone does not move the cache key, so an arm differing only in it "
            f"would load the shared block's weights")

    # The positive control: an identical spec must give an identical key, or the test above would
    # pass on a key that is simply random.
    assert cache_key({"world_model": shared}) == cache_key({"world_model": dict(shared)})

    # AND THE GAP VERIFY FOUND IN THE THREE ASSERTIONS ABOVE: they hold of a specification built
    # here by hand, while the pipeline builds one through `world_model_spec`, which DROPS every
    # name in `PLANNER_ONLY_WM_FIELDS` before hashing. So a key can move in this test and not move
    # in the product. Measured: adding `info_lambda` to that tuple -- one word, and arguable, since
    # a coefficient weighting an information objective could be talked into "fields only the planner
    # reads" -- leaves all 114 tests in this file passing while the arm silently loads the shared
    # block's weights. Exactly the failure the docstring above names.
    #
    # Asserted against the constant rather than by building a real spec, because that says what is
    # meant in one line and does not need a device, a dataset or a seed to say it.
    from latentflow.utils.wm_cache import PLANNER_ONLY_WM_FIELDS

    for field in ("partition", "info_lambda"):
        assert field not in PLANNER_ONLY_WM_FIELDS, (
            f"{field} is filtered out of the cached specification, so the key does not move with "
            f"it and this arm would load the shared block's trained weights")
    assert "latent_reward" in PLANNER_ONLY_WM_FIELDS, (
        "positive control: the constant is the one that filters fields out of the cache key")
