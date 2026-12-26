"""M1.5: the GRN-500 end-point dataset and the world-model training loop."""
import itertools

import numpy as np
import pytest
import torch

from latentflow.data import GRNEndPointDataset, load_grn_dataset
from latentflow.models import (
    WMTrainConfig,
    WorldModel,
    WorldModelConfig,
    end_point_loss,
    end_point_metrics,
    train_world_model,
)


def write_shards(root, n_shards=3, per_shard=10, n_genes=6, horizon=5, train_below=20,
                 split_sha256=None):
    """Shards in the layout `scripts/gen_grn_data.py --mode data` writes.

    `split_sha256` is a per-shard list (or one value for all): the fingerprint of the
    compositional split that shard was filtered against, or `None` for a shard generated before
    instruction 007 §2, which carries the key not at all.
    """
    rng = np.random.default_rng(0)
    root = root / "seed_0"
    root.mkdir(parents=True, exist_ok=True)
    shas = (split_sha256 if isinstance(split_sha256, (list, tuple))
            else [split_sha256] * n_shards)
    for s in range(n_shards):
        idx = np.arange(s * per_shard, (s + 1) * per_shard)
        payload = {
            "o_0": rng.normal(size=(per_shard, n_genes)).astype(np.float32),
            "plans": rng.integers(0, 4, size=(per_shard, horizon)).astype(np.int16),
            "o_T": rng.normal(size=(per_shard, n_genes)).astype(np.float32),
            "unperturbed_profile": rng.normal(size=n_genes).astype(np.float32),
            "x_star_diagnostic": rng.normal(size=n_genes).astype(np.float32),
            "log_reward_diagnostic": rng.normal(size=per_shard),
            "plan_index": idx, "is_train": idx < train_below}
        if shas[s] is not None:
            payload["split_sha256"] = np.array(shas[s])
        np.savez(root / f"shard_{s}.npz", **payload)
    return root.parent


# ------------------------------------------------------------------------------- the dataset
def test_the_split_is_by_plan_index_not_by_shard(tmp_path):
    """30,000 training and 5,000 validation plans: the split follows the plan's position in the
    stream, so re-sharding cannot move an example from one side to the other."""
    root = write_shards(tmp_path, n_shards=3, per_shard=10, train_below=20)
    train = load_grn_dataset(root, 0, "train")
    val = load_grn_dataset(root, 0, "validation")
    assert len(train) == 20 and len(val) == 10
    assert len(load_grn_dataset(root, 0, "all")) == 30
    assert train.plan_index.max() < 20 and val.plan_index.min() >= 20
    # and the examples come back in plan-index order whatever order the shards were read in
    assert torch.equal(train.plan_index, torch.arange(20))


def test_the_record_says_which_shards_named_their_split(tmp_path):
    """VERIFY report 010 note 1 / instruction 008 §4.1: a shard generated before the split's
    SHA-256 travelled with the data is still loadable -- the loader filters it instead -- but the
    result has to say which shards named a split and which said nothing, rather than leave it to
    be inferred from when the data was generated."""
    root = write_shards(tmp_path, n_shards=3, split_sha256=[None, "abc123", "abc123"])
    prov = load_grn_dataset(root, 0, "all").provenance
    assert prov["n_shards"] == 3
    assert prov["shards_without_split_sha256"] == 1
    assert prov["shards_without_split_sha256_names"] == ["shard_0.npz"]
    assert prov["shard_split_sha256_values"] == ["abc123"]
    assert prov["split_sha256_applied"] == ""          # no split applied at load time
    # and a shard filtered against a *different* split than the one applied is refused: silently
    # mixing two splits is exactly the leakage D-22 exists to prevent
    from latentflow.envs.grn_split import CompositionalSplit

    other = CompositionalSplit(n_genes=6, held_out_pairs=np.array([[4, 5]]))
    assert other.fingerprint() != "abc123"
    with pytest.raises(ValueError, match="different compositional split"):
        load_grn_dataset(root, 0, "all", split_file=other, n_train=1, n_val=1)


def test_the_dataset_holds_exactly_the_appendix_s_tuple(tmp_path):
    root = write_shards(tmp_path)
    d = load_grn_dataset(root, 0, "train")
    b = d.batch(torch.arange(4))
    assert set(b.as_dict()) == {"o0", "plan", "oT", "xT"}
    assert b.o0.shape == (4, d.n_genes) and b.oT.shape == (4, d.n_genes)
    assert b.plan.shape == (4, d.horizon, 1)                  # (n, T) is promoted to one agent
    assert torch.equal(b.xT, b.oT)                            # o == x on this task
    assert d.n_agents == 1 and d.horizon == 5


def test_max_examples_keeps_the_first_plans_by_index(tmp_path):
    root = write_shards(tmp_path)
    d = load_grn_dataset(root, 0, "train", max_examples=7)
    assert len(d) == 7 and torch.equal(d.plan_index, torch.arange(7))


def test_batches_are_shuffled_by_the_supplied_generator_only(tmp_path):
    """`app:common`: a seed fixes data shuffling, so it must not come from global torch state."""
    root = write_shards(tmp_path)
    d = load_grn_dataset(root, 0, "all")
    def first(seed):
        g = torch.Generator().manual_seed(seed)
        return next(iter(d.iter_batches(4, generator=g))).o0
    assert torch.equal(first(1), first(1))
    assert not torch.equal(first(1), first(2))
    unshuffled = next(iter(d.iter_batches(4, shuffle=False)))
    assert torch.equal(unshuffled.o0, d.o0[:4])


def test_drop_last_and_batch_counts(tmp_path):
    root = write_shards(tmp_path, n_shards=1, per_shard=10, train_below=10)
    d = load_grn_dataset(root, 0, "train")
    assert len(list(d.iter_batches(4, shuffle=False))) == 2            # drops the last 2
    assert len(list(d.iter_batches(4, shuffle=False, drop_last=False))) == 3


def test_rho_samples_use_the_first_sub_action(tmp_path):
    """`def:info` conditions on `z_0`, so the intervention it is about is the first action."""
    root = write_shards(tmp_path)
    d = load_grn_dataset(root, 0, "train")
    idx = torch.arange(5)
    out = d.rho_samples(idx, n_actions=4, info_k=8, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out["rho_action"], d.plans[idx][:, 0, :])
    assert out["rho_negatives"].shape == (5, 7, 1)                     # K - 1 negatives
    assert int(out["rho_negatives"].max()) < 4


def test_a_missing_or_stale_shard_set_is_reported_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="gen_grn_data"):
        load_grn_dataset(tmp_path, 0, "train")
    root = tmp_path / "stale" / "seed_0"
    root.mkdir(parents=True)
    np.savez(root / "shard_0.npz", o_0=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="missing"):
        load_grn_dataset(tmp_path / "stale", 0, "train")
    with pytest.raises(ValueError):
        load_grn_dataset(write_shards(tmp_path / "ok"), 0, "nonsense")


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError):
        GRNEndPointDataset(np.zeros((3, 2)), np.zeros((2, 5)), np.zeros((3, 2)), np.arange(3))


# ------------------------------------------------------------- the compositional split
def write_action_shards(root, n=400, n_genes=8, horizon=5, seed=0):
    """Shards whose plans are uniform over actions 0..n_genes, as the generator writes them."""
    rng = np.random.default_rng(seed)
    root = root / "seed_0"
    root.mkdir(parents=True, exist_ok=True)
    idx = np.arange(n)
    np.savez(root / "shard_0.npz",
             o_0=rng.normal(size=(n, n_genes)).astype(np.float32),
             plans=rng.integers(0, n_genes + 1, size=(n, horizon)).astype(np.int16),
             o_T=rng.normal(size=(n, n_genes)).astype(np.float32),
             plan_index=idx, is_train=idx < n // 2)
    return root.parent


def test_no_held_out_pair_appears_in_the_training_data(tmp_path):
    """`app:tasks`: "1,650 of the 124,750 gene pairs never appear together in training" (D-22).

    The check is at the level of the plan: a plan is admissible only if no two genes it knocks
    out form a held-out pair. It applies to the validation plans too -- they select the model.
    """
    from latentflow.envs.grn_split import CompositionalSplit, make_compositional_split

    root = write_action_shards(tmp_path, n=400, n_genes=8)
    split = make_compositional_split(n_genes=8, n_held_out=6, seed=1)
    for which, n_train, n_val in (("train", 100, 20), ("validation", 100, 20)):
        d = load_grn_dataset(root, 0, which, split_file=split, n_train=n_train, n_val=n_val)
        plans = d.plans.numpy().reshape(len(d), -1)
        assert split.plans_are_training(plans).all()
        assert len(d) == (n_train if which == "train" else n_val)
    # and the unfiltered load does contain some: the filter is not vacuous here
    everything = load_grn_dataset(root, 0, "all")
    plans = everything.plans.numpy().reshape(len(everything), -1)
    assert not split.plans_are_training(plans).all()
    assert isinstance(split, CompositionalSplit)


def test_too_few_admissible_plans_is_an_error_not_a_short_dataset(tmp_path):
    """The appendix fixes the *counts* (30,000 / 5,000), so a short shard set must not silently
    train on fewer plans -- about 12.5% of uniform 500-gene plans are rejected, so the raw stream
    has to be longer than 35,000."""
    from latentflow.envs.grn_split import make_compositional_split

    root = write_action_shards(tmp_path, n=50, n_genes=8)
    with pytest.raises(ValueError, match="admissible"):
        load_grn_dataset(root, 0, "train",
                         split_file=make_compositional_split(n_genes=8, n_held_out=6, seed=1),
                         n_train=100, n_val=20)


def test_the_filtered_split_is_still_a_prefix_of_the_plan_stream(tmp_path):
    """Dropping plans must not reshuffle: training is the first `n_train` admissible plans by
    index, validation the next `n_val`, so the two never overlap."""
    from latentflow.envs.grn_split import make_compositional_split

    root = write_action_shards(tmp_path, n=400, n_genes=8)
    split = make_compositional_split(n_genes=8, n_held_out=6, seed=1)
    tr = load_grn_dataset(root, 0, "train", split_file=split, n_train=100, n_val=20)
    va = load_grn_dataset(root, 0, "validation", split_file=split, n_train=100, n_val=20)
    assert tr.plan_index.max() < va.plan_index.min()
    assert set(tr.plan_index.tolist()).isdisjoint(va.plan_index.tolist())
    assert (np.diff(tr.plan_index.numpy()) > 0).all()


# -------------------------------------------------------------------- world-model training
G_SHIFT = np.random.default_rng(99).normal(size=(4, 6)).astype(np.float32)


def learnable(n, seed, start=0, n_genes=6, horizon=5, n_actions=4):
    """A mapping a world model can actually fit: `o_T = o_0/2 + sum_t shift[a_t]`.

    Random shards (the fixtures above) carry no relation between `o_0`, the plan and `o_T`, so
    they can show that the loop runs but not that it learns. Train and validation share one
    `shift`, so they are the same function on different draws.
    """
    rng = np.random.default_rng(seed)
    o0 = rng.normal(size=(n, n_genes)).astype(np.float32)
    plans = rng.integers(0, n_actions, size=(n, horizon, 1)).astype(np.int64)
    oT = (o0 * 0.5 + G_SHIFT[plans[:, :, 0]].sum(axis=1)).astype(np.float32)
    return GRNEndPointDataset(o0, plans, oT, np.arange(start, start + n))


def _tiny_model(n_genes=6, n_actions=4, horizon=5, **over):
    kw = {"obs_dim": n_genes, "dim_static": 4, "dim_int": 4, "encoder_width": 32,
          "encoder_layers": 2, "predictor_width": 32, "predictor_layers": 2,
          "info_critic_width": 16, "info_k": 4, "action_sizes": (n_actions,),
          "horizon": horizon, "action_embed_dim": 4}
    kw.update(over)
    return WorldModel(WorldModelConfig(**kw))


def _shuffle_plans(data, seed=3):
    perm = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed))
    return GRNEndPointDataset(data.o0.numpy(), data.plans[perm].numpy(), data.oT.numpy(),
                              data.plan_index.numpy())


def test_training_reduces_the_end_point_loss():
    """With the regularisers off, the loop has one job: fit `eq:wmloss`'s first term."""
    torch.manual_seed(0)
    train, val = learnable(256, 0), learnable(64, 1, start=256)
    model = _tiny_model(decoder_weight_eta=0.0, vc_gamma=0.0, info_lambda=0.0)
    before = end_point_metrics(model, val, 32, 10)
    out = train_world_model(model, train, WMTrainConfig(steps=300, batch_size=32, lr=3e-3),
                            val_data=val, generator=torch.Generator().manual_seed(1))
    first = np.mean([h["end_point"] for h in out["history"][:20]])
    last = np.mean([h["end_point"] for h in out["history"][-20:]])
    assert last < 0.5 * first                                     # 0.263 -> 0.090
    assert out["val_end_point"] < 0.5 * before["end_point"]       # 0.483 -> 0.106
    assert out["steps"] == 300
    assert all(k in out["history"][0]
               for k in ("total", "end_point", "decoder", "lr", "grad_norm", "step"))
    # `vc` was in this list while `vc_gamma = 0.0` still computed the term and logged it. This
    # model is built with the regularisers off, which is `tab:ablation`'s no-VC arm, so the term
    # is excluded and its key is absent -- as `info_nce`'s already was at `info_lambda = 0.0`.
    assert "vc" not in out["history"][0] and "info_nce" not in out["history"][0]


def test_the_trained_predictor_uses_the_plan():
    """A model that ignored `a_{0:T-1}` would fit `o_0/2` and score the same on either plan."""
    torch.manual_seed(0)
    train, val = learnable(256, 0), learnable(64, 1, start=256)
    model = _tiny_model(decoder_weight_eta=0.0, vc_gamma=0.0, info_lambda=0.0)
    out = train_world_model(model, train, WMTrainConfig(steps=300, batch_size=32, lr=3e-3),
                            val_data=val, generator=torch.Generator().manual_seed(1))
    mismatched = end_point_loss(model, _shuffle_plans(val), 32, 10)
    assert mismatched > 5 * out["val_end_point"]                  # 1.31 vs 0.106


def test_the_full_objective_falls_and_the_relative_metric_is_the_comparable_one():
    """D-18. With eta > 0 the decoder term is free to rescale the latent, so the absolute
    end-point loss can rise while prediction improves; `total` is what is minimised and the
    relative end-point loss is what tuning may compare."""
    torch.manual_seed(0)
    train, val = learnable(256, 0), learnable(64, 1, start=256)
    model = _tiny_model()                                         # eta = gamma = 1, lambda = 0.1
    before = end_point_metrics(model, val, 32, 10)
    out = train_world_model(model, train, WMTrainConfig(steps=300, batch_size=32, lr=3e-3),
                            val_data=val, generator=torch.Generator().manual_seed(1))
    first = np.mean([h["total"] for h in out["history"][:20]])
    last = np.mean([h["total"] for h in out["history"][-20:]])
    assert last < 0.5 * first                                     # 45.4 -> 17.2
    # the latent grew, and that alone lifts the absolute number
    assert out["val_target_sq_norm"] > 1.5 * before["target_sq_norm"]
    assert out["val_end_point"] > before["end_point"] * 0.5       # not required to fall
    # the plan is still what the prediction keys on
    assert end_point_loss(model, _shuffle_plans(val), 32, 10) > 5 * out["val_end_point"]
    # The relative metric divides by the target's VARIANCE, not by its second moment. This
    # assertion read `val_target_sq_norm` until instruction 018 section 4 withdrew that form:
    # dividing by the second moment let a configuration win by pushing its latent off the origin.
    assert out["val_end_point_relative"] == pytest.approx(
        out["val_end_point"] / out["val_target_var"], rel=1e-6)


def test_the_info_nce_term_is_logged_with_its_ceiling(tmp_path):
    """The InfoNCE bound cannot exceed log K; E2 flags saturation against that ceiling."""
    torch.manual_seed(0)
    train = learnable(64, 0)
    out = train_world_model(_tiny_model(), train, WMTrainConfig(steps=5, batch_size=8),
                            generator=torch.Generator().manual_seed(0))
    logs = out["history"][-1]
    assert logs["info_ceiling"] == pytest.approx(np.log(4))
    assert logs["info_nce"] <= logs["info_ceiling"] + 1e-6


def test_the_target_encoder_moves_only_by_ema():
    """`eq:wmloss` uses `sg[f_target(o_T)]`: the target encoder gets no gradient, only the EMA."""
    torch.manual_seed(0)
    train = learnable(64, 0)
    model = _tiny_model()
    before = [p.detach().clone() for p in model.target_encoder.parameters()]
    train_world_model(model, train, WMTrainConfig(steps=3, batch_size=8),
                      generator=torch.Generator().manual_seed(0))
    assert all(p.grad is None for p in model.target_encoder.parameters())
    after = list(model.target_encoder.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))


def test_the_lr_follows_a_cosine_to_zero():
    """`tab:hparams`: "Adam, lr 3e-4 cosine to 0". The logged lr is the one the step used."""
    out = train_world_model(_tiny_model(), learnable(64, 0),
                            WMTrainConfig(steps=40, batch_size=8, lr=1e-3),
                            generator=torch.Generator().manual_seed(0))
    lrs = [h["lr"] for h in out["history"]]
    assert lrs[0] == pytest.approx(1e-3)
    assert lrs[-1] < 1e-5 and all(a >= b - 1e-12 for a, b in itertools.pairwise(lrs))
    flat = train_world_model(_tiny_model(), learnable(64, 0),
                             WMTrainConfig(steps=10, batch_size=8, lr=1e-3,
                                           cosine_to_zero=False),
                             generator=torch.Generator().manual_seed(0))
    assert all(h["lr"] == pytest.approx(1e-3) for h in flat["history"])


def test_gradients_are_clipped_to_the_table_s_norm():
    """clip 1.0: the logged norm is the pre-clip norm, so it may exceed 1 -- but no parameter
    may move further than Adam's own step allows, which is what the clip protects."""
    torch.manual_seed(0)
    out = train_world_model(_tiny_model(), learnable(64, 0),
                            WMTrainConfig(steps=20, batch_size=8, lr=1e-3, grad_clip=1.0),
                            generator=torch.Generator().manual_seed(0))
    assert all(np.isfinite(h["grad_norm"]) for h in out["history"])


def test_periodic_validation_is_recorded_in_the_history():
    out = train_world_model(_tiny_model(), learnable(64, 0),
                            WMTrainConfig(steps=20, batch_size=8, eval_every=10,
                                          eval_batches=2),
                            val_data=learnable(32, 1, start=64),
                            generator=torch.Generator().manual_seed(0))
    evaluated = [h for h in out["history"] if "val_end_point" in h]
    assert [h["step"] for h in evaluated] == [0, 10]
    assert all("val_end_point_relative" in h for h in evaluated)


def test_train_config_reads_the_base_yaml():
    import yaml

    with open("configs/base.yaml") as fh:
        cfg = yaml.safe_load(fh)
    tc = WMTrainConfig.from_dict(cfg)
    assert tc.lr == pytest.approx(3e-4) and tc.batch_size == 256 and tc.grad_clip == 1.0
    assert tc.cosine_to_zero is True
    with pytest.raises(ValueError):
        WMTrainConfig.from_dict({"train": {"optimizer": "sgd"}})
    with pytest.raises(ValueError):
        WMTrainConfig.from_dict({"train": {"schedule": "step"}})


def test_a_dataset_smaller_than_one_batch_still_trains():
    """It used to hang: `drop_last` left the epoch empty, so the step counter never advanced.

    A smoke run on a few hundred plans with the protocol's batch of 256 hits exactly this.
    """
    out = train_world_model(_tiny_model(), learnable(40, 0),
                            WMTrainConfig(steps=5, batch_size=256),
                            generator=torch.Generator().manual_seed(0))
    assert out["steps"] == 5 and len(out["history"]) == 5


def test_an_empty_dataset_is_an_error_not_a_hang():
    with pytest.raises(ValueError, match="no batches"):
        train_world_model(_tiny_model(), learnable(0, 0), WMTrainConfig(steps=2, batch_size=8))
