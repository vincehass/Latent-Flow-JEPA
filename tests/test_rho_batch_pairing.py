"""The InfoNCE positive action belongs to the batch that produced `z0`.

`WorldModel.info_nce(z0, rho_action, rho_negatives)` applies `rho_action` to the batch's own `z0`
and asks a critic to pick it out of `info_k` candidates. `train_world_model` used to call
`rho_samples(torch.arange(batch_size), ...)`, which is the **first rows of the dataset** -- so the
positive came from a fixed slice, the same at every step of every run, while the negatives were
drawn uniformly over the whole action table. Nothing raised: the shapes agree and the bound is
still a bound, which is exactly why this needs a test rather than an assertion.

These tests pin the pairing itself. `EndPointBatch.rows` is how a batch says which rows it is, and
the two things that must stay true of it are that it survives `.to(device)` and that it never
reaches `WorldModel.loss`.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from latentflow.data.grn import EndPointBatch, GRNEndPointDataset
from latentflow.data.maze import MazeEndPointDataset
from latentflow.models.train import WMTrainConfig, train_world_model
from latentflow.models.world_model import WorldModel, WorldModelConfig

N, GENES, ACTIONS, HORIZON = 600, 12, 31, 2


def _dataset(seed: int = 0) -> GRNEndPointDataset:
    rng = np.random.default_rng(seed)
    plans = rng.integers(0, ACTIONS, size=(N, HORIZON))
    return GRNEndPointDataset(
        o0=rng.normal(size=(N, GENES)).astype(np.float32), plans=plans,
        oT=rng.normal(size=(N, GENES)).astype(np.float32), plan_index=np.arange(N))


def test_a_batch_says_which_rows_it_is():
    ds = _dataset()
    idx = torch.tensor([7, 3, 400, 11])
    b = ds.batch(idx)
    assert b.rows is not None
    assert torch.equal(b.rows, idx)


def test_the_rho_positive_is_the_batch_s_own_first_action():
    """The property the bug broke, stated directly."""
    ds = _dataset()
    g = torch.Generator().manual_seed(0)
    for b in ds.iter_batches(64, generator=g):
        rho = ds.rho_samples(b.rows, ACTIONS, info_k=8, generator=g)
        assert torch.equal(rho["rho_action"], b.plan[:, 0, :])
        break


def test_a_shuffled_batch_is_not_the_first_rows_of_the_dataset():
    """Without this the test above would pass on the buggy code for the first batch of an
    unshuffled epoch, which is the one case where the two agree."""
    ds = _dataset()
    g = torch.Generator().manual_seed(0)
    b = next(ds.iter_batches(64, generator=g))
    assert not torch.equal(b.rows, torch.arange(64))
    old = ds.rho_samples(torch.arange(64), ACTIONS, info_k=8, generator=g)
    assert not torch.equal(old["rho_action"], b.plan[:, 0, :])


def test_rows_survive_a_move_to_a_device_and_stay_on_the_cpu():
    """They index the dataset's CPU tensors; moving them would break `rho_samples`."""
    ds = _dataset()
    b = ds.batch(torch.arange(8)).to("cpu")
    assert b.rows is not None and b.rows.device.type == "cpu"


def test_rows_never_reach_the_loss():
    """`as_dict` is the loss payload. An extra key there would be a silent argument to `loss`."""
    ds = _dataset()
    b = ds.batch(torch.arange(8))
    assert "rows" not in b.as_dict()
    assert sorted(b.as_dict()) == ["o0", "oT", "plan", "xT"]


def test_a_batch_built_by_hand_without_rows_is_still_valid():
    """`rows` is optional, so nothing that constructs a batch positionally had to change."""
    t = torch.zeros(4, GENES)
    b = EndPointBatch(t, torch.zeros(4, HORIZON, 1, dtype=torch.long), t, t)
    assert b.rows is None
    assert b.to("cpu").rows is None


def test_the_maze_dataset_reports_its_rows_too():
    """Main-3 trains the same world model on this dataset through the same loop."""
    rng = np.random.default_rng(0)
    n, agents = 40, 2
    ds = MazeEndPointDataset(
        o0=rng.normal(size=(n, 4 * agents)).astype(np.float32),
        plans=rng.integers(0, 4, size=(n, HORIZON, agents)),
        oT=rng.normal(size=(n, 4 * agents)).astype(np.float32),
        goals=rng.normal(size=(n, 2 * agents)).astype(np.float32),
        episode_index=np.arange(n), n_agents=agents)
    idx = torch.tensor([9, 2, 30])
    b = ds.batch(idx)
    assert b.rows is not None and torch.equal(b.rows, idx)
    rho = ds.rho_samples(b.rows, 4, info_k=4, generator=torch.Generator().manual_seed(0))
    assert torch.equal(rho["rho_action"], b.plan[:, 0, :])


def test_training_feeds_the_batch_s_own_actions_to_the_info_term():
    """End to end through `train_world_model`, which is where the bug lived.

    The check is on `WorldModel.loss`'s payload rather than on a number: a loss value could match
    for the wrong reason, but the positive action either is this batch's or it is not.
    """
    ds = _dataset()
    cfg = WorldModelConfig(obs_dim=GENES, dim_static=8, dim_int=8, action_sizes=(ACTIONS,),
                           horizon=HORIZON, info_lambda=0.1, info_k=8)
    model = WorldModel(cfg)
    seen = []
    real_loss = model.loss

    def spy(batch):
        if "rho_action" in batch:
            seen.append((batch["plan"][:, 0, :].clone(), batch["rho_action"].clone()))
        return real_loss(batch)

    model.loss = spy
    train_world_model(model, ds, WMTrainConfig(steps=4, batch_size=32, log_every=0),
                      generator=torch.Generator().manual_seed(0))
    assert len(seen) == 4
    for plan_first, positive in seen:
        assert torch.equal(plan_first, positive)


def test_the_info_term_is_not_fed_a_constant_positive_across_steps():
    """The sharpest symptom of the bug: before it, every step's positive was the same slice."""
    ds = _dataset()
    cfg = WorldModelConfig(obs_dim=GENES, dim_static=8, dim_int=8, action_sizes=(ACTIONS,),
                           horizon=HORIZON, info_lambda=0.1, info_k=8)
    model = WorldModel(cfg)
    positives = []
    real_loss = model.loss

    def spy(batch):
        if "rho_action" in batch:
            positives.append(batch["rho_action"].clone())
        return real_loss(batch)

    model.loss = spy
    train_world_model(model, ds, WMTrainConfig(steps=6, batch_size=32, log_every=0),
                      generator=torch.Generator().manual_seed(0))
    assert len(positives) == 6
    assert any(not torch.equal(positives[0], p) for p in positives[1:])


@pytest.mark.parametrize("info_lambda", [0.0, 0.1])
def test_training_runs_either_way(info_lambda):
    """`rho_samples` is only called when the term is on; neither path may raise."""
    ds = _dataset()
    cfg = WorldModelConfig(obs_dim=GENES, dim_static=8, dim_int=8, action_sizes=(ACTIONS,),
                           horizon=HORIZON, info_lambda=info_lambda, info_k=8)
    out = train_world_model(WorldModel(cfg), ds,
                           WMTrainConfig(steps=3, batch_size=32, log_every=0),
                           generator=torch.Generator().manual_seed(0))
    assert out["steps"] == 3


def test_a_dataset_that_does_not_set_rows_is_fatal_rather_than_falling_back_to_arange():
    """The arange fallback *is* the bug this file exists for, and it failed silently.

    A dataset whose `batch()` leaves `rows` at None used to get `arange(batch_size)` handed to
    `rho_samples` with nothing raised. Two of the four datasets on main did exactly that
    (`pusht_pixel`, `perturbseq`, both fixed alongside this test), so the fallback was one
    `info_lambda` away from reintroducing report 037's defect on a new task. It now raises, and
    the message names the dataset and the one-line fix. VERIFY report 045.
    """
    ds = _dataset()

    class NoRows:
        """Wraps a working dataset and strips `rows` from every batch it yields."""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __len__(self):
            return len(self._inner)

        def _strip(self, b):
            return EndPointBatch(o0=b.o0, plan=b.plan, oT=b.oT, xT=b.xT)

        def batch(self, idx):
            return self._strip(self._inner.batch(idx))

        def iter_batches(self, *a, **k):
            for b in self._inner.iter_batches(*a, **k):
                yield self._strip(b)

    cfg = WorldModelConfig(obs_dim=GENES, dim_static=8, dim_int=8, action_sizes=(ACTIONS,),
                           horizon=HORIZON, info_lambda=0.1, info_k=8)
    with pytest.raises(ValueError, match="does not set EndPointBatch.rows"):
        train_world_model(WorldModel(cfg), NoRows(ds),
                          WMTrainConfig(steps=1, batch_size=32, log_every=0),
                          generator=torch.Generator().manual_seed(0))

    # With the term off the rows are never needed, so the same dataset must still train.
    cfg_off = WorldModelConfig(obs_dim=GENES, dim_static=8, dim_int=8, action_sizes=(ACTIONS,),
                               horizon=HORIZON, info_lambda=0.0, info_k=8)
    out = train_world_model(WorldModel(cfg_off), NoRows(ds),
                            WMTrainConfig(steps=1, batch_size=32, log_every=0),
                            generator=torch.Generator().manual_seed(0))
    assert out["steps"] == 1


def test_every_dataset_on_main_sets_rows():
    """The fatal error above is a backstop; no dataset in the repo may need it."""
    import inspect

    from latentflow.data import maze, perturbseq, pusht_pixel
    from latentflow.data import grn as grn_mod

    for mod in (grn_mod, maze, pusht_pixel, perturbseq):
        for name, obj in vars(mod).items():
            if not (inspect.isclass(obj) and hasattr(obj, "batch")
                    and obj.__module__ == mod.__name__):
                continue
            src = inspect.getsource(obj.batch)
            assert "rows=" in src, (
                f"{mod.__name__}.{name}.batch() does not set EndPointBatch.rows; "
                "InfoNCE on this dataset would pair against the wrong rows"
            )
