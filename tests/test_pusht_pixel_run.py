"""`tab:robust`'s grid under D-59 to D-61, and the consistency check instruction 022 §2 requires.

The test this file exists for is
`test_the_two_halves_of_tab_robust_share_one_cell_and_must_agree`: D-59 was chosen over the
"hardest corner" alternative *because* it gives the table an internal check, and a check nobody
enforces is not a check.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pytest

from latentflow.data.pusht_pixel import (
    MEASUREMENTS,
    N_VAL_DEMONSTRATIONS,
    load_pusht_pixel_dataset,
)
from latentflow.envs.pusht import N_ACTIONS, grid_action
from latentflow.envs.pusht_pixel import (
    ACTION_NOISE_LEVELS,
    DEMO_COUNTS,
    PIXEL_CHANNELS,
    PIXEL_RESOLUTION,
)
from latentflow.eval.robust_sweep import (
    AXES,
    LEFT_HALF_DEMOS,
    RIGHT_HALF_SIGMA,
    RobustCell,
    axes_of,
    cells,
    left_half,
    metric_key,
    metric_suffixes,
    right_half,
    shared_cell,
)
from scripts.make_tables import TABLES

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _tab_robust():
    return TABLES["tab:robust"]


# ------------------------------------------------------------------ D-59, the shared cell
def test_the_two_halves_of_tab_robust_share_one_cell_and_must_agree():
    """ORCHESTRATOR instruction 022 §2: "Add a test that asserts those two cells agree."

    They agree by construction rather than by coincidence: both printed columns name the SAME
    `RobustCell`, so one run fills both and there is no second number to disagree. This asserts
    that identity, which is the only way two printed cells can be guaranteed equal.
    """
    cell = shared_cell()
    assert cell == RobustCell(sigma=0.0, n_demos=500)

    left = [c for c in left_half() if c.sigma == 0.0]
    right = [c for c in right_half() if c.n_demos == 500]
    assert len(left) == 1 and len(right) == 1
    assert left[0] == right[0] == cell, (
        "the left half's sigma = 0 column and the right half's 500 column are the same "
        "configuration under D-59; if they are not, tab:robust has lost its only internal check")

    # And the two printed columns of the table really are the two keys this one cell fills.
    assert metric_key(cell, "sigma") == "success_rate_sigma0.0"
    assert metric_key(cell, "demos") == "success_rate_demos500"


def test_the_shared_cell_is_run_once_not_twice():
    """Twelve printed configurations, eleven distinct runs. If the shared cell were run twice it
    could disagree with itself across seeds, which is exactly what D-59 buys protection from."""
    assert len(left_half()) + len(right_half()) == 12
    assert len(cells()) == 11
    assert len(set(cells())) == 11
    assert cells().count(shared_cell()) == 1


def test_the_shared_cell_is_derived_from_the_two_halves_not_written_out():
    """A regression guard with teeth: move either axis off the other's grid and `shared_cell`
    must fail loudly rather than return a configuration the table never prints."""
    import latentflow.eval.robust_sweep as rs
    original = rs.LEFT_HALF_DEMOS
    try:
        rs.LEFT_HALF_DEMOS = 250          # not in DEMO_COUNTS
        with pytest.raises(AssertionError, match="share exactly one cell"):
            rs.shared_cell()
    finally:
        rs.LEFT_HALF_DEMOS = original
    assert rs.shared_cell() == RobustCell(0.0, 500)


def test_the_halves_run_at_the_values_d59_fixed():
    assert LEFT_HALF_DEMOS == 500
    assert RIGHT_HALF_SIGMA == 0.0
    assert {c.n_demos for c in left_half()} == {500}
    assert {c.sigma for c in right_half()} == {0.0}


def test_the_sweep_covers_every_level_app_tasks_states():
    """The grid is `app:tasks`'s own sweep, not a subset someone chose."""
    assert tuple(c.sigma for c in left_half()) == tuple(float(s) for s in ACTION_NOISE_LEVELS)
    assert tuple(c.n_demos for c in right_half()) == tuple(int(n) for n in DEMO_COUNTS)


# ------------------------------------------------------------------ the keys the table reads
@pytest.mark.parametrize("axis", AXES)
def test_every_printed_column_of_tab_robust_is_filled_by_some_cell(axis):
    """The generated table reads `success_rate_sigma0.1`-style keys. A cell whose key does not
    match a declared column prints \\TBD with every seed present, which is the silent failure."""
    declared = {c.metric for c in _tab_robust().columns if axis[:5] in c.metric}
    produced = {metric_key(c, axis) for c in cells()}
    assert declared <= produced, declared - produced


def test_the_table_prints_a_subset_of_the_sweep_and_names_no_cell_that_is_not_run():
    produced = {metric_key(c, a) for c in cells() for a in AXES}
    declared = {c.metric for c in _tab_robust().columns}
    assert declared <= produced, declared - produced


def test_an_unknown_axis_is_refused():
    with pytest.raises(ValueError, match="is not one of"):
        metric_key(shared_cell(), "noise")


# ------------------------------------------------------------------ D-61
def test_the_validation_set_is_the_same_in_every_cell_and_outside_the_demo_count():
    """D-61: 1,000 held-out demonstrations, fixed across all twelve columns, never counted."""
    assert {c.n_val_demos for c in cells()} == {N_VAL_DEMONSTRATIONS}
    assert N_VAL_DEMONSTRATIONS == 1_000
    assert N_VAL_DEMONSTRATIONS not in {c.n_demos for c in cells()}, (
        "the validation count must not double as a demonstration count")


def test_the_one_demonstration_column_really_is_one_demonstration():
    """The point of taking the validation set out of the count: the smallest column is honest."""
    smallest = min(cells(), key=lambda c: c.n_demos)
    assert smallest.n_demos == 1
    assert smallest.n_val_demos == 1_000


# ------------------------------------------------------------------ D-60
def test_a_cell_carries_its_own_sigma_to_the_data_it_is_trained_on():
    """D-60: the demonstrations for a cell are drawn at that cell's own sigma, so the override a
    run is given must name it rather than defaulting."""
    for cell in cells():
        ovr = cell.overrides()
        assert ovr["task.action_sigma"] == cell.sigma
        assert ovr["task.n_demonstrations"] == cell.n_demos


def test_the_right_half_is_noise_free_so_d60_only_bites_on_the_left():
    assert all(c.overrides()["task.action_sigma"] == 0.0 for c in right_half())
    assert {c.overrides()["task.action_sigma"] for c in left_half()} == {
        float(s) for s in ACTION_NOISE_LEVELS}


# ------------------------------------------------------------------ D-58
def test_the_measurement_is_pusht2_s_state_and_the_image_is_not_the_reward():
    """D-58 settles ESC-017 item 1. `measurement()` still refuses to have a default: the ruling
    names "state" and the run path passes it explicitly, so a caller cannot get the other one by
    forgetting to choose."""
    assert MEASUREMENTS == ("state", "image")
    import inspect

    from latentflow.data.pusht_pixel import PixelPushTEndPointDataset
    sig = inspect.signature(PixelPushTEndPointDataset.measurement)
    assert sig.parameters["which"].default is inspect.Parameter.empty, (
        "ESC-017 item 1 is ruled, but a default would still let a caller pick by accident")


# ------------------------------------------------------------------ the cell itself
def test_a_cell_refuses_a_negative_noise_level():
    with pytest.raises(ValueError, match="cannot be negative"):
        RobustCell(-0.1, 500)


def test_a_cell_refuses_an_empty_training_set():
    with pytest.raises(ValueError, match="at least one demonstration"):
        RobustCell(0.0, 0)


def test_a_cell_is_hashable_so_the_sweep_can_deduplicate():
    assert len({RobustCell(0.0, 500), RobustCell(0.0, 500)}) == 1


# ------------------------------------------ the config's mirrored episode counts (item 8)
#
# `configs/tasks/pusht_pixel.yaml` states the counts so a run can be checked against the table it
# feeds, and says in as many words that the modules are the source of truth and that these tests
# fail if the two drift apart. That promise is only worth the line if the tests exist.

def _pixel_cfg() -> dict:
    from latentflow.utils.config import load_config

    return load_config("configs/base.yaml", "configs/methods/world_model.yaml",
                       "configs/tasks/pusht_pixel.yaml")


def _pixel_task() -> dict:
    return _pixel_cfg()["task"]


def test_the_configs_validation_count_mirrors_the_data_module():
    assert _pixel_task()["n_val_demonstrations"] == N_VAL_DEMONSTRATIONS


def test_the_configs_training_count_is_the_top_of_the_demo_axis():
    """D-59 runs the left half at this count, so it has to BE `max(demo_counts)`.

    If it were anything else the left half's sigma = 0 column and the right half's 500 column
    would stop being one configuration, and `tab:robust` would lose the internal check D-59 was
    chosen for over the hardest-corner alternative.
    """
    task = _pixel_task()
    assert task["n_train_demonstrations"] == max(DEMO_COUNTS) == LEFT_HALF_DEMOS


def test_the_configs_horizon_and_pusher_count_mirror_the_environment():
    from latentflow.envs.pusht_pixel import PixelPushTConfig

    base, task = PixelPushTConfig().base, _pixel_task()
    assert task["horizon"] == base.horizon
    assert task["n_pushers"] == base.n_pushers


def test_the_mirrored_counts_agree_with_the_widths_the_world_model_is_built_at():
    """The config's `n_pushers` and `task_dims`'s `measure_dim` must not be able to disagree.

    `measure_dim` is `7 + 2N` (D-58). It is derived from the environment, and `n_pushers` here is
    mirrored from the same object, so this asserts the mirror rather than re-deriving it -- the
    failure it guards against is someone "fixing" a drift by editing the config instead of the
    module.
    """
    from latentflow.utils.task_dims import task_dims

    cfg = _pixel_cfg()
    dims = task_dims(cfg)
    assert dims.measure_dim == 7 + 2 * cfg["task"]["n_pushers"]
    assert dims.horizon == cfg["task"]["horizon"]


# ------------------------------------------------------ the run path's cell selection (item 8)
#
# `scripts/run.py::load_pixel_splits` turns `--action-sigma` and `--demos` into one cell's two
# splits. The failures it has to prevent are quiet ones: a cell reported in the wrong column, a
# demo axis that is not nested, and a validation set that moves with the column.


def _write_cell(root, sigma, seed, n, n_train):
    """A sigma's shard, with `n_train` of its `n` episodes marked training."""
    folder = root / f"sigma_{float(sigma):g}" / f"seed_{int(seed)}"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(round(float(sigma) * 1000) + seed)
    idx = rng.integers(0, N_ACTIONS, size=(n, 16, 1))
    res, chan = PIXEL_RESOLUTION, PIXEL_CHANNELS
    np.savez(folder / "shard_0.npz",
             start_image=rng.integers(0, 256, size=(n, res, res, chan), dtype=np.uint8),
             end_image=rng.integers(0, 256, size=(n, res, res, chan), dtype=np.uint8),
             end_state=rng.normal(size=(n, 9)),
             plan_continuous=np.stack([[[grid_action(int(a[0]))] for a in p] for p in idx]),
             plan_index=idx, goal=rng.normal(size=(n, 2)),
             success=rng.random(n) < 0.5, log_reward=-rng.random(n),
             episode_index=np.arange(n),
             is_train=np.arange(n) < n_train)


class _Args:
    def __init__(self, **kw):
        self.action_sigma, self.demos, self.seed = None, None, 0
        self.__dict__.update(kw)


def _split_loader():
    from scripts.run import load_pixel_splits

    return load_pixel_splits


def _cfg_and_root(tmp_path, sigma=0.0, n=1200, n_train=200):
    """One sigma on disk, with `N_VAL_DEMONSTRATIONS` validation episodes after the training ones."""
    from latentflow.data.pusht_pixel import N_VAL_DEMONSTRATIONS

    _write_cell(tmp_path, sigma, 0, n_train + N_VAL_DEMONSTRATIONS, n_train)
    return tmp_path


def test_a_cell_off_the_pre_registered_sigma_grid_is_refused(tmp_path):
    root = _cfg_and_root(tmp_path)
    with pytest.raises(SystemExit, match="is not one of app:tasks's"):
        _split_loader()(_Args(action_sigma=0.15, demos=5), {}, root, lambda *_: None)


def test_a_cell_off_the_pre_registered_demo_grid_is_refused(tmp_path):
    root = _cfg_and_root(tmp_path)
    with pytest.raises(SystemExit, match="is not one of app:tasks's"):
        _split_loader()(_Args(action_sigma=0.0, demos=7), {}, root, lambda *_: None)


def test_neither_axis_has_a_default(tmp_path):
    """Defaulting either is how a cell gets reported in the wrong column, with no error."""
    root = _cfg_and_root(tmp_path)
    for args in (_Args(action_sigma=0.0), _Args(demos=5), _Args()):
        with pytest.raises(SystemExit, match="neither axis has a default"):
            _split_loader()(args, {}, root, lambda *_: None)


def test_the_demo_axis_nests_so_the_right_half_is_one_sweep(tmp_path):
    """D-61: the 1-demo run trains on the demonstration the 500-demo run starts with.

    Seven independent samples would make the right half seven experiments rather than one sweep,
    and a non-monotone column could then be sampling noise instead of a data-efficiency effect.
    """
    root = _cfg_and_root(tmp_path, n_train=200)
    load = _split_loader()
    small, _, _ = load(_Args(action_sigma=0.0, demos=5), {}, root, lambda *_: None)
    big, _, _ = load(_Args(action_sigma=0.0, demos=100), {}, root, lambda *_: None)
    assert len(small) == 5 and len(big) == 100
    assert np.array_equal(small.episode_index.numpy(), big.episode_index.numpy()[:5])


def test_the_validation_split_does_not_move_with_the_demo_count(tmp_path):
    from latentflow.data.pusht_pixel import N_VAL_DEMONSTRATIONS

    root = _cfg_and_root(tmp_path, n_train=200)
    load = _split_loader()
    _, val_small, _ = load(_Args(action_sigma=0.0, demos=5), {}, root, lambda *_: None)
    _, val_big, _ = load(_Args(action_sigma=0.0, demos=100), {}, root, lambda *_: None)
    assert len(val_small) == len(val_big) == N_VAL_DEMONSTRATIONS
    assert np.array_equal(val_small.episode_index.numpy(), val_big.episode_index.numpy())


def test_a_short_validation_split_is_refused_rather_than_reported(tmp_path):
    """A column selected on fewer held-out demonstrations is not comparable with the others."""
    _write_cell(tmp_path, 0.0, 0, 220, 200)          # only 20 validation episodes
    with pytest.raises(SystemExit, match="D-61 fixes"):
        _split_loader()(_Args(action_sigma=0.0, demos=5), {}, tmp_path, lambda *_: None)


def test_a_short_training_split_is_refused_rather_than_silently_shrunk(tmp_path):
    from latentflow.data.pusht_pixel import N_VAL_DEMONSTRATIONS

    _write_cell(tmp_path, 0.0, 0, 20 + N_VAL_DEMONSTRATIONS, 20)
    with pytest.raises(SystemExit, match="the shards for this sigma are short|shards for this"):
        _split_loader()(_Args(action_sigma=0.0, demos=500), {}, tmp_path, lambda *_: None)


def test_the_split_file_is_none_because_the_holdout_axis_is_the_demo_count(tmp_path):
    """D-22's compositional holdout is GRN-500's; this task holds out demonstrations."""
    root = _cfg_and_root(tmp_path)
    _, _, split_file = _split_loader()(_Args(action_sigma=0.0, demos=5), {}, root,
                                       lambda *_: None)
    assert split_file is None


def test_two_sigmas_loaded_through_the_run_path_are_different_data(tmp_path):
    from latentflow.data.pusht_pixel import N_VAL_DEMONSTRATIONS

    for sigma in (0.0, 0.1):
        _write_cell(tmp_path, sigma, 0, 200 + N_VAL_DEMONSTRATIONS, 200)
    load = _split_loader()
    a, _, _ = load(_Args(action_sigma=0.0, demos=100), {}, tmp_path, lambda *_: None)
    b, _, _ = load(_Args(action_sigma=0.1, demos=100), {}, tmp_path, lambda *_: None)
    assert len(a) == len(b) == 100
    assert a.provenance["shard_sha256"] != b.provenance["shard_sha256"]
    assert not np.array_equal(a.end_state.numpy(), b.end_state.numpy())


def test_load_pusht_pixel_dataset_is_what_the_run_path_calls(tmp_path):
    """Guards against the loader growing a second copy of the prefix rule."""
    root = _cfg_and_root(tmp_path, n_train=200)
    direct = load_pusht_pixel_dataset(root, 0.0, 0, "train", max_examples=20)
    through, _, _ = _split_loader()(_Args(action_sigma=0.0, demos=20), {}, root, lambda *_: None)
    assert np.array_equal(direct.episode_index.numpy(), through.episode_index.numpy())


# ------------------------------------------------- what the RECORD carries, not what names exist
#
# `test_every_printed_column_of_tab_robust_is_filled_by_some_cell` above asserts that the declared
# columns are a subset of the keys `metric_key` can produce. That is a statement about a naming
# function. **It passed while `scripts/run.py` wrote none of those keys**, so every column of
# `tab:robust` would have printed \TBD with all ten seeds present -- the exact failure that test's
# docstring names. These tests assert the emission instead: what a cell's record is given.
#
# PROTOCOL.md item 15. The tests below are read off `scripts/run.py`'s own metrics literal via the
# AST, not off a mirror kept here, for the reason report 052 gives: a hand-kept mirror of the
# dispatch is satisfied by a comment.

def _pixel_metrics_literal():
    """The pixel branch's `metrics = {...}` node.

    Identified by the one call only this branch makes -- `phase2_seconds` and `n_start_latents`
    are carried by three task branches, so keys do not single it out. If the literal stops calling
    `pusht_pixel_metrics` at all this raises, which is itself the failure.
    """
    import ast
    tree = ast.parse((ROOT / "scripts/run.py").read_text())
    found = [n for n in ast.walk(tree) if isinstance(n, ast.Dict)
             and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                     and c.func.id == "pusht_pixel_metrics" for c in ast.walk(n))]
    assert len(found) == 1, (
        f"expected exactly one metrics literal calling pusht_pixel_metrics, found {len(found)}")
    return found[0]


def _suffixed_call_argument():
    """Resolve what the suffixed `pusht_pixel_metrics(outcome, X)` is actually passed as X.

    Returns `(iterable_function_name, argument_is_the_loop_variable)`.

    **Asserted on the dataflow, not on the presence of a name.** A commit that calls
    `metric_suffixes` and then discards its value -- `for s in [x and "" for x in
    metric_suffixes(cell)]` -- writes only bare metrics while every name a shallower test looks
    for is still in the source. That sabotage passed the first version of this test.
    """
    import ast
    for comp in (n for n in ast.walk(_pixel_metrics_literal())
                 if isinstance(n, (ast.DictComp, ast.GeneratorExp, ast.ListComp))):
        for gen in comp.generators:
            if not isinstance(gen.target, ast.Name):
                continue
            inner = [c for c in ast.walk(comp)
                     if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                     and c.func.id == "pusht_pixel_metrics" and len(c.args) == 2]
            if not inner:
                continue
            arg = inner[0].args[1]
            iterable = gen.iter
            name = (iterable.func.id if isinstance(iterable, ast.Call)
                    and isinstance(iterable.func, ast.Name) else None)
            return name, isinstance(arg, ast.Name) and arg.id == gen.target.id
    return None, False


def test_the_pixel_record_is_given_suffixed_metrics_and_not_only_bare_ones():
    """The wiring itself: the suffix passed to the metrics call comes from `metric_suffixes`.

    Asserted on the source rather than on a run because a full pixel run trains a world model.
    Reverting the wiring removes the call; keeping the call and discarding the suffix changes the
    iterable, and both fail here.
    """
    iterable, arg_is_loop_var = _suffixed_call_argument()
    assert iterable == "metric_suffixes", (
        "the suffix the pixel record is built with does not come straight from "
        f"robust_sweep.metric_suffixes (iterable: {iterable!r}), so the record may carry only the "
        "bare metric and every tab:robust column would print TBD with all ten seeds present")
    assert arg_is_loop_var, (
        "pusht_pixel_metrics is not passed the suffix the comprehension binds, so the suffixes "
        "are computed and then not used")


@pytest.mark.parametrize("cell", cells(), ids=lambda c: f"s{c.sigma}_d{c.n_demos}")
def test_each_cell_is_named_on_its_own_halves_only(cell):
    """A left-half cell sits at 500 demonstrations but is NOT the 500-demonstration column.

    This is the wrong-column failure `_pixel_splits` refuses to allow by defaulting an axis, and
    emitting both keys for every cell would reintroduce it at the metric level.
    """
    axes = axes_of(cell)
    if cell == shared_cell():
        assert axes == AXES, axes
    elif cell in left_half():
        assert axes == ("sigma",), axes
        assert all("demos" not in s for s in metric_suffixes(cell)), metric_suffixes(cell)
    else:
        assert axes == ("demos",), axes
        assert all("sigma" not in s for s in metric_suffixes(cell)), metric_suffixes(cell)


def test_a_cell_outside_the_pre_registered_grid_is_named_on_no_axis():
    """E-5: an unregistered cell gets no column, rather than borrowing one."""
    assert axes_of(RobustCell(0.3, 7)) == ()
    assert metric_suffixes(RobustCell(0.3, 7)) == ()


def test_every_declared_column_is_emitted_by_exactly_one_cell():
    """The claim the older test only looked like it made, now over the emitted keys.

    Each printed column must be produced by one cell and no more, or the table would print one
    configuration's number in two places without D-59's guarantee that they agree.
    """
    from collections import Counter
    emitted = Counter(f"success_rate{s}" for c in cells() for s in metric_suffixes(c))
    declared = {c.metric for c in _tab_robust().columns}
    missing = declared - set(emitted)
    assert not missing, f"no cell emits {sorted(missing)}"
    doubled = {k: n for k, n in emitted.items() if k in declared and n > 1}
    assert not doubled, doubled


def test_the_suffix_and_the_column_name_cannot_drift():
    """`metric_suffixes` is derived from `metric_key`, so the two agree by construction."""
    for cell in cells():
        for axis, suffix in zip(axes_of(cell), metric_suffixes(cell)):
            assert metric_key(cell, axis) == f"success_rate{suffix}"


# ------------------------------------------- the combinations both earlier guards let through
#
# VERIFY 082's required fix. `_pixel_splits` refuses an off-grid value on EITHER axis and then
# accepts any on-grid combination: 5 sigmas x 7 demonstration counts = 35 pairs pass it, and
# `cells()` names 11 of them. The other 24 -- sigma 0.1 with 1 demonstration, say -- trained,
# wrote the bare metric alone and printed \TBD with every seed present. **This PR's own failure
# moved one step out**, accepted by the guard whose SystemExit says defaulting an axis is how a
# cell is reported in the wrong column while the run succeeds.

def _grid_pairs():
    return [(float(s), int(d)) for s in ACTION_NOISE_LEVELS for d in DEMO_COUNTS]


def test_the_named_and_nameless_combinations_are_counted():
    """11 of the 35 on-grid combinations are cells; the arithmetic is asserted, not assumed."""
    named = [g for g in _grid_pairs() if metric_suffixes(RobustCell(*g))]
    assert len(_grid_pairs()) == 35, len(_grid_pairs())
    assert len(named) == len(cells()) == 11, (len(named), len(cells()))
    assert len(_grid_pairs()) - len(named) == 24


def test_the_run_path_refuses_an_on_grid_combination_that_is_no_cell():
    """The guard itself, read off `scripts/run.py` rather than by running it.

    Asserted on the source for the same reason as the wiring test: a pixel run trains a world
    model. What is asserted is that the pixel branch raises on an empty `metric_suffixes`, which
    is the only thing that distinguishes the 24 from the 11.
    """
    import ast
    tree = ast.parse((ROOT / "scripts/run.py").read_text())
    guards = [n for n in ast.walk(tree)
              if isinstance(n, ast.If) and isinstance(n.test, ast.UnaryOp)
              and isinstance(n.test.op, ast.Not)
              and isinstance(n.test.operand, ast.Call)
              and isinstance(n.test.operand.func, ast.Name)
              and n.test.operand.func.id == "metric_suffixes"
              and any(isinstance(b, ast.Raise) for b in n.body)]
    assert guards, (
        "scripts/run.py does not refuse a cell with no metric suffixes, so 24 of the 35 on-grid "
        "(sigma, demos) combinations would train and write no column's key")
    # And it must be asked about THIS run's cell, not a constant one: `metric_suffixes(
    # RobustCell(0.0, 500))` keeps every shape above and never fires. The name it is passed must be
    # the one assigned from `RobustCell(args...)`, and the same name the record's metrics are
    # built from, so guard and wiring cannot come apart.
    arg = guards[0].test.operand.args[0]
    assert isinstance(arg, ast.Name), ast.dump(arg)
    assigned = {tgt.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
                for tgt in n.targets if isinstance(tgt, ast.Name)
                and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                and n.value.func.id == "RobustCell"
                and any(isinstance(a, ast.Call) for a in n.value.args)}
    assert arg.id in assigned, (
        f"the guard asks about {arg.id!r}, which is not assigned from RobustCell(<the run's own "
        f"axes>); names so assigned: {sorted(assigned)}")
    literal_args = {a.args[0].id for c in ast.walk(_pixel_metrics_literal())
                    if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                    and c.func.id == "metric_suffixes" and isinstance(c.args[0], ast.Name)
                    for a in [c]}
    assert arg.id in literal_args, (
        f"the guard checks {arg.id!r} but the record is built from {sorted(literal_args)}")


@pytest.mark.parametrize("pair", [(0.1, 1), (0.5, 50), (0.2, 5), (0.3, 100)])
def test_these_combinations_are_on_both_grids_and_are_still_not_cells(pair):
    """Named cases of the 24, so the count above cannot pass on an empty set."""
    sigma, demos = pair
    assert any(abs(sigma - float(s)) < 1e-12 for s in ACTION_NOISE_LEVELS)
    assert demos in set(DEMO_COUNTS)
    assert metric_suffixes(RobustCell(sigma, demos)) == ()


def test_the_printed_table_is_a_proper_subset_of_the_pre_registered_sweep():
    """`scripts/make_tables.py` says this in prose above `TAB_ROBUST` and nothing tested it:
    "the appendix's printed table shows three of the five noise levels and three of the seven demo
    counts; the full sweep is run and lands in the record".

    **So the cells no column prints are not surplus -- they are the pre-registered sweep**, and
    running only the printed five would be a scope cut under E-5. The invariant is the subset
    relation, in both directions: every printed column is emitted by a cell, and the sweep is
    strictly larger than what is printed.
    """
    printed = {c.metric for c in _tab_robust().columns}
    emitted = {f"success_rate{s}" for c in cells() for s in metric_suffixes(c)}
    assert printed < emitted, (printed - emitted, len(printed), len(emitted))
    unprinted = [c for c in cells()
                 if not ({f"success_rate{s}" for s in metric_suffixes(c)} & printed)]
    assert len(unprinted) == 6, sorted((c.sigma, c.n_demos) for c in unprinted)
