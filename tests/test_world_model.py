"""M1.2: eq. (wmloss) and the reward of `prop:endpoint`(c) / `ex:bias`.

The four structural claims eq. (wmloss) makes, each as its own test (prompts/BUILD.md section 6):
  * InfoNCE gradient w.r.t. the encoder output is zero on z_s
  * the target encoder receives no gradient
  * the VC term covers both blocks
  * the variance-aware reward picks the 0.9 plan of `ex:bias`; the mean reward picks 1
"""
import math

import pytest
import torch

from latentflow.models.world_model import WorldModel, WorldModelConfig

B, T, K = 16, 3, 64


def make_cfg(**kw) -> WorldModelConfig:
    base = {"obs_dim": 12, "measure_dim": 12, "dim_static": 8, "dim_int": 8,
            "action_sizes": (7,), "horizon": T, "info_k": K, "encoder_layers": 1,
            "encoder_width": 32, "predictor_width": 32, "info_critic_width": 32,
            "variance_head_width": 32}
    base.update(kw)
    return WorldModelConfig(**base)


def make_batch(cfg: WorldModelConfig, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    n = cfg.action_sizes[0]
    return {
        "o0": torch.randn(B, cfg.obs_dim, generator=g),
        "oT": torch.randn(B, cfg.obs_dim, generator=g),
        "xT": torch.randn(B, cfg.x_dim, generator=g),
        "plan": torch.randint(0, n, (B, T, cfg.n_agents), generator=g),
        "rho_action": torch.randint(0, n, (B, cfg.n_agents), generator=g),
        "rho_negatives": torch.randint(0, n, (B, K - 1, cfg.n_agents), generator=g),
    }


# ------------------------------------------------- eq. (wmloss): InfoNCE touches only z_int
def test_infonce_gradient_is_exactly_zero_on_the_static_block():
    """main.tex section 5: "Its gradients reach the encoder only through z_int."

    This is the subtle one. z_tilde_int = Pi g(z, A) is a function of the WHOLE z, so a naive
    implementation leaks gradient into z_s through the predictor. The static block must be
    detached before that predictor call.
    """
    torch.manual_seed(0)
    cfg = make_cfg()
    wm = WorldModel(cfg)
    batch = make_batch(cfg)

    z = wm.encode(batch["o0"]).detach().requires_grad_(True)
    info = wm.info_nce(z, batch["rho_action"], batch["rho_negatives"])
    (grad,) = torch.autograd.grad(info, z)

    g_static, g_int = grad[:, : cfg.dim_static], grad[:, cfg.dim_static :]
    assert torch.count_nonzero(g_static) == 0, "InfoNCE leaked gradient into z_s"
    assert g_int.abs().sum() > 0, "InfoNCE must still train z_int"


def test_infonce_without_partition_reaches_the_whole_latent():
    """"LF, no partition (same d)" applies Pi = identity, so the whole latent is trained.

    This is what keeps the no-partition row distinct from the lambda=0 row in `tab:cipe`.
    """
    torch.manual_seed(0)
    cfg = make_cfg(partition=False)
    wm = WorldModel(cfg)
    batch = make_batch(cfg)

    z = wm.encode(batch["o0"]).detach().requires_grad_(True)
    info = wm.info_nce(z, batch["rho_action"], batch["rho_negatives"])
    (grad,) = torch.autograd.grad(info, z)
    assert grad[:, : cfg.dim_static].abs().sum() > 0
    assert grad[:, cfg.dim_static :].abs().sum() > 0


def test_infonce_respects_the_log_k_ceiling():
    """The InfoNCE bound "can never exceed log K" (main.tex section 2)."""
    torch.manual_seed(0)
    cfg = make_cfg()
    wm = WorldModel(cfg)
    batch = make_batch(cfg)
    info = wm.info_nce(z := wm.encode(batch["o0"]), batch["rho_action"], batch["rho_negatives"])
    assert z.shape[1] == cfg.latent_dim
    assert float(info.detach()) <= math.log(K) + 1e-5


# ------------------------------------------------------- eq. (wmloss): the target encoder
def test_target_encoder_receives_no_gradient():
    torch.manual_seed(0)
    cfg = make_cfg(variance_head=True)
    wm = WorldModel(cfg)
    loss, _ = wm.loss(make_batch(cfg))
    loss.backward()
    assert all(p.grad is None for p in wm.target_encoder.parameters())
    assert all(not p.requires_grad for p in wm.target_encoder.parameters())
    assert any(p.grad is not None for p in wm.encoder.parameters())


def test_ema_update_moves_target_towards_encoder_at_the_configured_rate():
    torch.manual_seed(0)
    cfg = make_cfg(ema=0.9)
    wm = WorldModel(cfg)
    with torch.no_grad():
        for p in wm.encoder.parameters():
            p.add_(1.0)                       # make encoder and target differ by exactly 1
    before = [t.clone() for t in wm.target_encoder.parameters()]
    wm.ema_update()
    for b, t, s in zip(before, wm.target_encoder.parameters(), wm.encoder.parameters()):
        assert torch.allclose(t, 0.9 * b + 0.1 * s, atol=1e-6)


# ------------------------------------------------------------ eq. (wmloss): the VC penalty
def test_vc_penalty_covers_both_blocks():
    """"applied to the WHOLE latent, so that neither block can collapse" (main.tex section 4)."""
    torch.manual_seed(0)
    cfg = make_cfg()
    wm = WorldModel(cfg)
    d, ds = cfg.latent_dim, cfg.dim_static
    healthy = torch.randn(256, d)

    collapsed_static = healthy.clone()
    collapsed_static[:, :ds] = 0.0
    collapsed_int = healthy.clone()
    collapsed_int[:, ds:] = 0.0

    base = float(wm.vc_loss(healthy))
    assert float(wm.vc_loss(collapsed_static)) > base, "collapse in z_s must be penalised"
    assert float(wm.vc_loss(collapsed_int)) > base, "collapse in z_int must be penalised"


def test_vc_gradient_reaches_every_latent_coordinate():
    torch.manual_seed(0)
    wm = WorldModel(make_cfg())
    z = torch.randn(256, wm.cfg.latent_dim, requires_grad=True)
    (grad,) = torch.autograd.grad(wm.vc_loss(z), z)
    per_coord = grad.abs().sum(dim=0)
    assert (per_coord > 0).all(), "some latent coordinate is unregularised"


# ----------------------------------------------------------- eq. (wmloss): the decoder term
def test_decoder_is_trained_only_by_its_own_term_on_the_target_embedding():
    """eq. (wmloss) term 2 is `D sg[f_target(o_T)]` vs x_T, so with eta = 0 D gets no gradient.

    The end-point term compares latents, not decoded values, so it must not train D.
    """
    torch.manual_seed(0)
    cfg = make_cfg(decoder_weight_eta=0.0, info_lambda=0.0, vc_gamma=1.0)
    wm = WorldModel(cfg)
    loss, _ = wm.loss(make_batch(cfg))
    loss.backward()
    assert wm.decoder.weight.grad is None or torch.count_nonzero(wm.decoder.weight.grad) == 0

    torch.manual_seed(0)
    wm2 = WorldModel(make_cfg(decoder_weight_eta=1.0, info_lambda=0.0))
    loss2, _ = wm2.loss(make_batch(wm2.cfg))
    loss2.backward()
    assert wm2.decoder.weight.grad.abs().sum() > 0


def test_rollout_is_the_predictor_applied_t_times():
    torch.manual_seed(0)
    cfg = make_cfg()
    wm = WorldModel(cfg)
    batch = make_batch(cfg)
    z0 = wm.encode(batch["o0"])
    z = z0
    for t in range(T):
        z = wm.step(z, batch["plan"][:, t])
    assert torch.allclose(z, wm.rollout(z0, batch["plan"]), atol=1e-6)


def test_loss_terms_are_all_present_and_finite():
    torch.manual_seed(0)
    cfg = make_cfg(variance_head=True)
    wm = WorldModel(cfg)
    _, logs = wm.loss(make_batch(cfg))
    for key in ("end_point", "decoder", "vc", "info_nce", "variance_nll", "total"):
        assert key in logs and math.isfinite(logs[key]), key


# --------------------------------------- prop:endpoint (c) / ex:bias: variance-aware reward
def bias_example_model() -> WorldModel:
    """`ex:bias`: one step, scalar outcome, target x* = 1.

    d = 2 with D = [1, 0] so that the decoded quantity is the first latent coordinate, which
    lets the example's means and variances be set exactly rather than trained.
    """
    cfg = make_cfg(obs_dim=2, measure_dim=1, dim_static=1, dim_int=1, variance_head=True)
    wm = WorldModel(cfg)
    with torch.no_grad():
        wm.decoder.weight.copy_(torch.tensor([[1.0, 0.0]]))
    return wm


def test_ex_bias_mean_reward_prefers_the_noisy_plan_and_variance_aware_does_not():
    wm = bias_example_model()
    x_star = torch.tensor([[1.0], [1.0]])
    # plan a = 1 -> mean 1.0, variance 1 ; plan a = 0.9 -> mean 0.9, variance 0
    z_T = torch.tensor([[1.0, 0.0], [0.9, 0.0]])
    sigma = torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    log_mean = wm.log_reward(z_T, x_star)
    log_mean = log_mean.detach()
    assert float(log_mean[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(log_mean[1]) == pytest.approx(-0.01, abs=1e-6)
    assert torch.argmax(log_mean).item() == 0, "the mean model must prefer a = 1"

    log_var = wm.log_reward(z_T, x_star, sigma_diag=sigma).detach()
    assert float(log_var[0]) == pytest.approx(-1.0, abs=1e-6)
    assert float(log_var[1]) == pytest.approx(-0.01, abs=1e-6)
    assert torch.argmax(log_var).item() == 1, "the variance-aware reward must prefer a = 0.9"


def test_prop_endpoint_c_bound_holds_and_is_tight_on_ex_bias():
    """E[log R | a*] - E[log R | a_m] <= max_a tr(D Sigma D^T) - min_a tr(.).

    `ex:bias` says the bound is tight here: the gap is 0.99 and the variance range is 1.
    """
    wm = bias_example_model()
    x_star = torch.tensor([[1.0], [1.0]])
    z_T = torch.tensor([[1.0, 0.0], [0.9, 0.0]])
    sigma = torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    s = wm.log_reward(z_T, x_star).detach()                      # -(D mu - x*)^2
    v = wm.variance_penalty(sigma).detach()                      # tr(D Sigma D^T)
    true_value = s - v                                           # E[log R | X]

    a_m = int(torch.argmax(s))                                   # best for the mean term alone
    a_star = int(torch.argmax(true_value))                       # best overall
    gap = float(true_value[a_star] - true_value[a_m])
    bound = float(v.max() - v.min())

    assert (a_m, a_star) == (0, 1)
    assert gap == pytest.approx(0.99, abs=1e-6)
    assert bound == pytest.approx(1.0, abs=1e-6)
    assert gap <= bound + 1e-9

    # and the example's "100x better": true expected squared errors are 1 and 0.01
    assert float(-true_value[0]) / float(-true_value[1]) == pytest.approx(100.0, rel=1e-6)


def test_variance_penalty_matches_the_trace_formula():
    """tr(D Sigma D^T) for diagonal Sigma, checked against a dense computation."""
    torch.manual_seed(0)
    wm = WorldModel(make_cfg(variance_head=True))
    d = wm.cfg.latent_dim
    sigma = torch.rand(4, d) + 0.1
    got = wm.variance_penalty(sigma)
    D = wm.decoder.weight.detach()
    want = torch.stack([torch.trace(D @ torch.diag(s) @ D.T) for s in sigma])
    assert torch.allclose(got, want, atol=1e-5)


# ------------------------------------------------------------------ the pixel encoder's input
#
# `tab:hparams` fixes a 64x64x3 ConvNet, and `PixelPushTEndPointDataset.batch()` hands the model a
# flat `(B, 12288)` row -- the same shape `EndPointBatch`, `obs_dim`, the world-model cache key,
# `end_point_metrics` and `latent_health` all speak. Before item 8 the conv encoder took only
# `(B, C, H, W)`, so the first pixel Push-T run would have died in `conv2d` on the first batch.
# These tests pin both halves: the flat row is accepted, and it means the same thing as the frame.

PIXEL_OBS_DIM = 3 * 64 * 64


def pixel_cfg(**kw) -> WorldModelConfig:
    return make_cfg(obs_dim=PIXEL_OBS_DIM, measure_dim=9, action_sizes=(25,),
                    encoder="conv", **kw)


def test_the_conv_encoder_takes_the_flat_row_the_batch_actually_carries():
    wm = WorldModel(pixel_cfg())
    z = wm.encode(torch.zeros(4, PIXEL_OBS_DIM))
    assert z.shape == (4, wm.cfg.latent_dim)


def test_flattening_a_frame_does_not_change_what_the_encoder_sees():
    """The reshape must be the inverse of the flatten, not merely a shape that fits.

    A `.reshape` to the wrong axis order gives a tensor of exactly the right shape and a different
    picture, which trains without complaint. Encoding the same frame both ways is what catches it.
    """
    wm = WorldModel(pixel_cfg())
    frame = torch.rand(4, 3, 64, 64)
    both = wm.encode(frame), wm.encode(frame.reshape(4, -1))
    assert torch.equal(*both), "flat and framed encodings of one frame differ"


def test_a_flat_row_of_the_wrong_width_is_refused_and_says_why():
    wm = WorldModel(pixel_cfg())
    with pytest.raises(ValueError, match="cannot be a 3x64x64 frame"):
        wm.encode(torch.zeros(4, PIXEL_OBS_DIM - 1))


def test_a_rank_three_batch_is_refused_rather_than_guessed_at():
    wm = WorldModel(pixel_cfg())
    with pytest.raises(ValueError, match=r"expected a flat"):
        wm.encode(torch.zeros(4, 3, 64 * 64))


def test_the_resolution_comes_from_obs_dim_so_the_64_is_written_once():
    from latentflow.models.world_model import conv_resolution

    assert conv_resolution(PIXEL_OBS_DIM) == 64
    wm = WorldModel(pixel_cfg())
    assert wm.encoder.resolution == 64 and wm.encoder.obs_dim == PIXEL_OBS_DIM


def test_an_observation_that_is_not_a_square_frame_is_refused():
    """A width that is not `C * s * s` must fail, not round to the nearest side and train anyway."""
    from latentflow.models.world_model import conv_resolution

    with pytest.raises(ValueError, match="not a square frame"):
        conv_resolution(3 * 35)          # 35 per channel: divides by 3, is not a square


def test_grn500s_width_is_refused_too_rather_than_read_as_a_picture():
    """500 genes must not quietly become a frame if someone sets `encoder: conv` on GRN-500."""
    from latentflow.models.world_model import conv_resolution

    with pytest.raises(ValueError, match="not 3 equal channels"):
        conv_resolution(500)


def test_the_conv_head_is_sized_from_the_resolution_not_a_written_in_four():
    """Four stride-2 blocks take `s` to `s/16`; the old head had the 4 for 64x64 written in."""
    from latentflow.models.world_model import ConvEncoder

    enc = ConvEncoder(16, resolution=32)
    assert enc(torch.zeros(2, 3 * 32 * 32)).shape == (2, 16)
    assert enc.head.in_features == 32 * 8 * (32 // 16) ** 2


def test_a_resolution_four_stride_two_blocks_cannot_halve_cleanly_is_refused():
    from latentflow.models.world_model import ConvEncoder

    with pytest.raises(ValueError, match="multiple of 16"):
        ConvEncoder(16, resolution=40)


def test_the_mlp_path_is_untouched_by_any_of_this():
    """GRN-500 is the task with results on disk; its encoder must still be the MLP it was."""
    wm = WorldModel(make_cfg())
    assert not hasattr(wm.encoder, "resolution")
    assert wm.encode(torch.zeros(4, 12)).shape == (4, wm.cfg.latent_dim)
