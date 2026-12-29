"""The four external baselines of item M2.1.

Each test holds one claim that would otherwise be a comment: that the baseline really is the
paper's method and not a relabelled copy of ours, and that equal treatment
(`prompts/BUILD.md` 4) is structural rather than promised.
"""
from __future__ import annotations

import pathlib
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from latentflow.baselines import (
    BASELINES,
    HierarchicalPlanner,
    HWMPlanConfig,
    baseline_plan_fn,
    build_baseline,
    epps_pulley,
    n_macro_steps,
    sigreg,
)
from latentflow.models.world_model import WorldModel, WorldModelConfig

N_GENES = 24
N_GENES_GRN = 500       # the real task's G, for the places where its scale is the point
HORIZON = 5
SHARED_WM = {"obs_dim": N_GENES, "dim_static": 8, "dim_int": 8, "action_sizes": [N_GENES + 1],
             "predictor_layers": 3, "predictor_width": 32, "encoder_width": 32}


def _cfg(**baseline) -> dict:
    return {"world_model": dict(SHARED_WM), "baseline": baseline}


def _batch(n: int = 16, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"o0": torch.randn(n, N_GENES, generator=g),
            "oT": torch.randn(n, N_GENES, generator=g),
            "xT": torch.randn(n, N_GENES, generator=g),
            "plan": torch.randint(0, N_GENES + 1, (n, HORIZON, 1), generator=g)}


def _episode(seed: int = 0) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    return SimpleNamespace(o_0=rng.normal(size=N_GENES).astype("float32"))


# --------------------------------------------------------------------------- equal treatment
@pytest.mark.parametrize("name", BASELINES)
def test_every_baseline_shares_our_encoder_and_read_out(name):
    """`app:impl`: "re-implemented with our encoder size". Not approximately -- identically."""
    ours = WorldModel(WorldModelConfig(**SHARED_WM))
    theirs = build_baseline(name, _cfg())

    def shape_map(module):
        return {k: tuple(v.shape) for k, v in module.state_dict().items()}

    assert shape_map(theirs.encoder) == shape_map(ours.encoder)
    assert shape_map(theirs.decoder) == shape_map(ours.decoder)
    assert shape_map(theirs.action_embed) == shape_map(ours.action_embed)
    assert theirs.cfg.latent_dim == ours.cfg.latent_dim


@pytest.mark.parametrize("name", BASELINES)
def test_every_baseline_trains_and_plans(name):
    model = build_baseline(name, _cfg())
    loss, logs = model.loss(_batch())
    loss.backward()
    assert torch.isfinite(loss)
    assert logs["total"] == pytest.approx(float(loss.detach()), rel=1e-6)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert any(float(g.abs().sum()) > 0 for g in grads), "no parameter received gradient"

    cfg = _cfg(high_samples=32, high_iterations=2, low_samples=16, low_iterations=2,
               n_samples=32, iterations=2, population=32)
    g = torch.Generator().manual_seed(3)
    plan = baseline_plan_fn(name, model, np.zeros(N_GENES, dtype="float32"), cfg, HORIZON,
                            (N_GENES + 1,), generator=g)(_episode())
    assert plan.shape == (HORIZON, 1)
    assert plan.min() >= 0 and plan.max() <= N_GENES


@pytest.mark.parametrize("name", BASELINES)
def test_a_baseline_plans_the_same_way_twice_from_the_same_seed(name):
    """Paired seeds are the protocol's basis for Welch tests; a planner that drifts breaks it."""
    model = build_baseline(name, _cfg())
    cfg = _cfg(high_samples=32, high_iterations=2, low_samples=16, low_iterations=2,
               n_samples=32, iterations=2, population=32)
    x_star = np.zeros(N_GENES, dtype="float32")
    plans = []
    for _ in range(2):
        g = torch.Generator().manual_seed(11)
        torch.manual_seed(11)                 # LatDiff's reverse process draws noise too
        plans.append(baseline_plan_fn(name, model, x_star, cfg, HORIZON, (N_GENES + 1,),
                                      generator=g)(_episode()))
    assert np.array_equal(plans[0], plans[1])


# ------------------------------------------------------------------------------- SIGReg-WM
def test_sigreg_is_near_zero_on_a_standard_normal_and_large_otherwise():
    """Cramer-Wold, `maes2026lewm` Sec. 3.1: the penalty vanishes exactly at `N(0, I)`.

    The absolute bar below is stated **per sample**, which it was not before instruction 104
    section 3 put the reference implementation's sample-count factor back into the statistic. What
    vanishes at `N(0, I)` is the population quantity; `N * T` is the one with a fixed null
    distribution, and at 4096 samples the empirical value on a standard normal is O(1) by
    construction rather than near zero. Asserting `< 1e-3` on the factored statistic would be
    asserting that the normalisation is absent.

    The limb that carries the test's meaning is the ratio, and it is unchanged and far clearer
    than before: 1651x on a collapsed batch, 3292x scaled, 5425x shifted, at 4096 x 16 with
    M = 256.
    """
    g = torch.Generator().manual_seed(0)
    normal = torch.randn(4096, 16, generator=g)
    at_target = float(sigreg(normal, n_projections=256, generator=g))
    shifted = float(sigreg(normal + 3.0, n_projections=256, generator=g))
    collapsed = float(sigreg(torch.zeros_like(normal), n_projections=256, generator=g))
    scaled = float(sigreg(normal * 5.0, n_projections=256, generator=g))
    assert at_target / 4096 < 1e-3
    for other, label in ((shifted, "shifted"), (collapsed, "collapsed"), (scaled, "scaled")):
        assert other > 20 * max(at_target, 1e-9), f"{label} is not penalised: {other}"


def test_the_epps_pulley_statistic_grows_with_the_distance_from_the_standard_normal():
    g = torch.Generator().manual_seed(1)
    h = torch.randn(2048, 1, generator=g)
    nodes = torch.linspace(0.2, 4.0, 32)
    stats = [float(epps_pulley(h + shift, nodes, 0.1)) for shift in (0.0, 0.5, 1.0, 2.0)]
    assert stats == sorted(stats), stats


def test_sigreg_wm_has_no_target_network_and_no_ema():
    """Sec. 3.1, verbatim: "We do not employ stop-gradient, exponential moving averages"."""
    model = build_baseline("sigreg_wm", _cfg())
    before = model.target_encoder.state_dict()["0.weight"].clone()
    model.loss(_batch())[0].backward()
    model.ema_update()
    assert torch.equal(model.target_encoder.state_dict()["0.weight"], before)
    obs = torch.randn(4, N_GENES)
    assert torch.allclose(model.prediction_target(obs), model.encode(obs).detach())


def test_sigreg_wm_carries_neither_of_our_two_structural_terms():
    """The baseline exists to test "isotropy is not intervention information". If it had our
    VICReg term or our InfoNCE term, the comparison would be vacuous."""
    model = build_baseline("sigreg_wm", _cfg())
    _, logs = model.loss(_batch())
    assert "sigreg" in logs
    assert "vc" not in logs and "info_nce" not in logs


# ------------------------------------------------------------------------------------ PLDM
def test_pldm_reports_the_five_terms_of_its_published_objective_and_no_sixth():
    """`sobal2025pldm` v2 App. C.1.1, verbatim:

        L_JEPA = L_sim + alpha L_var + beta L_cov + delta L_time-sim + omega L_IDM

    Five terms. An earlier version of this module added a sixth, `lambda L_time-var`, which no
    version of the paper has; VERIFY report 012 caught it. This test pins the absence as well as
    the presence, because an extra regulariser makes the row a different method and the table's
    PLDM column would be measuring something nobody published.
    """
    model = build_baseline("pldm", _cfg())
    _, logs = model.loss(_batch())
    for term in ("end_point", "var", "cov", "time_sim", "idm"):
        assert term in logs, term
    assert "time_var" not in logs
    assert not hasattr(model, "lambda_time_var")


def test_pldms_similarity_loss_is_a_squared_l2_norm_following_v4():
    r"""The norm changed between versions, so this test says which one the code follows.

    * v4 eq. (3), verbatim: `\|\hat{Z}^{k}_{t,b}-Z_{t,b}\|^{2}_{2}` -- squared.
    * v2 eq. (3.3), verbatim: `\|\hat{Z}_{t,b}-Z_{t,b}\|_{2}` -- not squared.

    We follow v4, the latest. The previous test here pinned the v2 form; squaring changes the
    gradient's scale by an order of magnitude at our latent width, so the two are not
    interchangeable and the choice has to be visible.
    """
    model = build_baseline("pldm", _cfg(alpha=0.0, beta=0.0, delta=0.0, omega=0.0))
    model.cfg.decoder_weight_eta = 0.0
    batch = _batch(n=8)
    with torch.no_grad():
        z0 = model.encode(batch["o0"])
        z_hat = model.rollout(z0, batch["plan"])
        y = model.encode(batch["oT"])
        want = ((z_hat - y) ** 2).sum(dim=-1).mean()
        unsquared = (z_hat - y).norm(dim=-1).mean()
    got, _ = model.loss(batch)
    assert float(got.detach()) == pytest.approx(float(want), rel=1e-5)
    assert float(want) != pytest.approx(float(unsquared), rel=1e-3)   # the choice is observable


def test_the_pldm_variance_hinge_is_silent_on_unit_variance_and_bites_on_collapse():
    from latentflow.baselines.pldm import PLDMWorldModel
    g = torch.Generator().manual_seed(2)
    unit = torch.randn(4, 2048, 16, generator=g)
    assert float(PLDMWorldModel._var_hinge(unit, dim=1)) < 0.05
    assert float(PLDMWorldModel._var_hinge(unit * 0.01, dim=1)) > 0.9


def test_mppi_moves_its_proposal_towards_the_actions_that_score_well():
    """MPPI's update is the exponentially weighted average of the sampled plans; a planner whose
    proposal does not move is doing random shooting under another name."""
    from latentflow.baselines.pldm import MPPIConfig, MPPIPlanner
    target = torch.tensor([3, 1, 4, 1, 2])

    def score(plans):                      # one nat per step that matches the target
        return (plans[:, :, 0] == target.reshape(1, -1)).sum(dim=-1).float()

    cfg = MPPIConfig(horizon=HORIZON, n_agents=1, action_sizes=(N_GENES + 1,), n_samples=512,
                     iterations=8, temperature=0.25, explore_mix=0.05)
    g = torch.Generator().manual_seed(5)
    out = MPPIPlanner(cfg).plan(score, generator=g)
    hits = int((out["plan"][:, 0] == target).sum())
    assert hits >= 4, f"MPPI recovered only {hits}/5 steps"


def test_mppi_refuses_a_continuous_action_space_rather_than_guessing():
    from latentflow.baselines.pldm import MPPIConfig, MPPIPlanner
    cfg = MPPIConfig(space="gaussian")
    with pytest.raises(NotImplementedError, match="M3.1"):
        MPPIPlanner(cfg).plan(lambda p: torch.zeros(p.shape[0]))


# ------------------------------------------------------------------------------------- HWM
@pytest.mark.parametrize(("horizon", "length", "want"), [(5, 1, 5), (5, 2, 3), (5, 3, 2),
                                                         (5, 5, 1), (4, 2, 2)])
def test_a_plan_is_cut_into_the_right_number_of_macro_actions(horizon, length, want):
    assert n_macro_steps(horizon, length) == want


def test_the_macro_action_encoder_reads_the_order_of_the_primitive_actions():
    """A macro-action that ignored order would make the hierarchy a bag of genes, and GRN-500's
    intervention order matters (the horizon is a sequence, not a set)."""
    model = build_baseline("hwm", _cfg(macro_length=5))
    plan = torch.tensor([[[1], [2], [3], [4], [5]]])
    flipped = torch.tensor([[[5], [4], [3], [2], [1]]])
    with torch.no_grad():
        a, b = model.macro_actions(plan), model.macro_actions(flipped)
        same = model.macro_actions(plan)
    assert torch.allclose(a, same)
    assert not torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("length", [1, 2, 3])
def test_the_hierarchical_planner_returns_a_full_length_plan_at_every_macro_length(length):
    """Horizon 5 is divisible by none of 2 and 3, so the last segment is short; a planner that
    returned the padded length would hand the environment actions it never planned."""
    model = build_baseline("hwm", _cfg(macro_length=length))
    cfg = HWMPlanConfig(horizon=HORIZON, action_sizes=(N_GENES + 1,), macro_length=length,
                        high_samples=32, high_iterations=2, low_samples=16, low_iterations=2,
                        high_elites=4, low_elites=4)
    from latentflow.baselines import latent_log_reward
    g = torch.Generator().manual_seed(7)
    z0 = torch.randn(1, model.cfg.latent_dim)
    out = HierarchicalPlanner(model, cfg).plan(
        z0, latent_log_reward(model, np.zeros(N_GENES, dtype="float32")), generator=g)
    assert out["plan"].shape == (HORIZON, 1)
    assert out["macros"].shape == (n_macro_steps(HORIZON, length), cfg.macro_dim)


def test_on_start_end_data_hwms_two_loss_coefficients_act_identically():
    """`zhang2026hwm` eqs. (1) and (2) differ only in which prefix is supervised, and GRN-500
    supervises one: the end. The config keeps them apart for M3.1's full trajectories, and this
    test records that on *this* task they are the same knob -- so a tuning run that picks
    between them is picking noise, which docs/DEVIATIONS.md says out loud."""
    batch = _batch(n=8)
    torch.manual_seed(0)
    tf_only = build_baseline("hwm", _cfg(gamma_tf=1.0, gamma_roll=0.0))
    torch.manual_seed(0)
    roll_only = build_baseline("hwm", _cfg(gamma_tf=0.0, gamma_roll=1.0))
    with torch.no_grad():
        a = float(tf_only.loss(batch)[0])
        b = float(roll_only.loss(batch)[0])
    assert a == pytest.approx(b, rel=1e-6)


# --------------------------------------------------------------------------------- LatDiff
def test_latdiff_predicts_the_end_latent_in_one_query_whatever_the_horizon():
    """The paper's claim is "future modeling beyond step-by-step rollout". The cost of a
    prediction must therefore not grow with the horizon, which is what makes it a different
    system from every other row of `tab:grn`."""
    model = build_baseline("latdiff", _cfg(k_train=10, n_infer=3))
    calls = {"n": 0}
    inner = model.eps_net.forward

    def counting(x):
        calls["n"] += 1
        return inner(x)

    model.eps_net.forward = counting
    z0 = torch.randn(2, model.cfg.latent_dim)
    for horizon in (2, 16):
        calls["n"] = 0
        model.rollout(z0, torch.randint(0, N_GENES + 1, (2, horizon, 1)))
        assert calls["n"] == 3, f"horizon {horizon} took {calls['n']} denoising calls"


def test_the_cosine_schedule_runs_from_one_down_to_almost_zero():
    model = build_baseline("latdiff", _cfg(k_train=30))
    bars = model.alpha_bar
    assert float(bars[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(bars[-1]) < 1e-3
    assert bool((bars[1:] <= bars[:-1]).all())


def test_latdiffs_loss_is_a_noise_mse_at_the_latent_width():
    """An epsilon-prediction model at initialisation predicts about zero, so the loss starts at
    `E||eps||^2 = d`. That is the check that the target really is the noise and not the latent."""
    model = build_baseline("latdiff", _cfg(k_train=30))
    model.cfg.decoder_weight_eta = 0.0
    torch.manual_seed(0)
    _, logs = model.loss(_batch(n=256))
    assert logs["diffusion"] == pytest.approx(model.cfg.latent_dim, rel=0.25)


def test_latdiff_conditions_on_the_plan():
    """If the denoiser ignored its conditioning, every plan would get the same reward and the
    planner would be choosing at random."""
    model = build_baseline("latdiff", _cfg(k_train=10, n_infer=3))
    z0 = torch.randn(1, model.cfg.latent_dim)
    a = torch.zeros(1, HORIZON, 1, dtype=torch.long)
    b = torch.full((1, HORIZON, 1), 7, dtype=torch.long)
    with torch.no_grad():
        ca, cb = model.conditioning(z0, a), model.conditioning(z0, b)
    assert not torch.allclose(ca, cb, atol=1e-5)


def test_the_latdiff_sampler_stays_on_the_scale_of_the_latents_it_was_trained_on():
    """The regression test for build report 015's divergence.

    A strided reverse process divides by `sqrt(alpha_bar(k))`, about 1e-2 at the top of the
    cosine schedule, so an unclipped `x^(0)` estimate is amplified ~30x per pass and compounds.
    The first GRN-40 smoke measured a relative end-point error of 3.2e16 that way. Whitening the
    target and clipping `x^(0)` to `+-clip_denoised` standard deviations is what bounds it, and
    this test fails if either is removed.
    """
    model = build_baseline("latdiff", _cfg(k_train=30, n_infer=3))
    torch.manual_seed(0)
    # pretend training has seen latents of a definite scale
    model.train()
    for _ in range(5):
        model.update_statistics(torch.randn(64, model.cfg.latent_dim) * 3.0 + 1.0)
    model.eval()
    z0 = torch.randn(32, model.cfg.latent_dim)
    out = model.rollout(z0, torch.randint(0, N_GENES + 1, (32, HORIZON, 1)))
    assert torch.isfinite(out).all()
    # every coordinate inside clip_denoised standard deviations of the training mean, by
    # construction of the clip; the generous factor leaves room for the last reverse step's noise
    reach = ((out - model.z_mean).abs() / model.z_std).max()
    assert float(reach) < 3 * model.diff.clip_denoised, f"sampler reached {float(reach):.1f} sd"


def test_latdiff_whitening_is_the_identity_round_trip():
    model = build_baseline("latdiff", _cfg())
    model.train()
    y = torch.randn(128, model.cfg.latent_dim) * 2.5 - 0.7
    model.update_statistics(y)
    assert torch.allclose(model.unwhiten(model.whiten(y)), y, atol=1e-4)


# ----------------------------------------------------------------------------------- GEARS
def test_a_plan_becomes_the_condition_string_gears_expects():
    from latentflow.baselines.gears_adapter import plan_to_condition
    names = ["g0", "g1", "g2", "g3"]
    assert plan_to_condition(np.array([[0], [0]]), names) == "ctrl"
    assert plan_to_condition(np.array([[2], [0]]), names) == "g1+ctrl"
    assert plan_to_condition(np.array([[2], [2], [0]]), names) == "g1+ctrl"   # repeats collapse
    assert plan_to_condition(np.array([[3], [1]]), names) == "g0+g2"
    assert plan_to_condition(np.array([[1], [3]]), names) == "g0+g2"          # order is lost
    # three distinct knockouts have no GEARS condition: the format has two slots
    assert plan_to_condition(np.array([[1], [2], [3]]), names) is None


def test_the_gears_adapter_counts_what_it_had_to_drop():
    """`app:extra`'s Main-2 setup trains GEARS "on single-gene and seen-pair data", so plans with
    three or more knockouts are out of GEARS' reach by its own interface. The count has to reach
    the record rather than be reconstructed later."""
    pytest.importorskip("anndata")
    from latentflow.baselines.gears_adapter import to_anndata
    from latentflow.data.grn import GRNEndPointDataset
    n, g = 6, 4
    plans = np.array([[[0], [0], [0]],      # ctrl
                      [[1], [0], [0]],      # single
                      [[2], [2], [0]],      # single, repeated
                      [[1], [3], [0]],      # pair
                      [[1], [2], [3]],      # three -> dropped
                      [[4], [3], [2]]])     # three -> dropped
    data = GRNEndPointDataset(o0=np.zeros((n, g), dtype="float32"), plans=plans,
                              oT=np.ones((n, g), dtype="float32"),
                              plan_index=np.arange(n))
    adata, report = to_anndata(data)
    assert report["n_plans_dropped_over_two_genes"] == 2
    assert report["n_single_gene_conditions"] == 2
    assert report["n_pair_conditions"] == 1
    # the all-no-op plan is a control, not a one-gene perturbation
    assert report["n_perturbed_cells"] == 3
    assert report["n_control_cells"] == n + 1
    assert report["n_cells"] == 4 + n          # the four expressible plans, plus every control
    # the three columns new_data_process checks for by name
    for col in ("condition", "cell_type"):
        assert col in adata.obs.columns
    assert "gene_name" in adata.var.columns


def test_both_gears_naming_options_stay_on_the_record_with_the_ruling():
    """GEARS' perturbation graph is Gene Ontology, keyed by real human symbols, and
    `utils.make_GO` raises KeyError on a gene it does not know, so running it on GRN-500's
    simulated genes needed a ruling (D-34). Instruction 009 4 chose *real-symbols*; both options
    stay documented, because the appendix row and the ruling have to be legible side by side."""
    from latentflow.baselines.gears_adapter import naming_strategies
    options = naming_strategies()
    assert set(options) == {"real-symbols", "co-express-pert-graph"}
    assert all(len(v) > 80 for v in options.values())
    assert "this is the one used" in options["real-symbols"]
    assert "never a replacement" in options["co-express-pert-graph"]


def test_the_real_symbol_mapping_is_deterministic_and_fails_loudly_without_the_go_map():
    """D-34(a) gives GEARS real gene symbols so it can build its published GO graph. The labels
    are arbitrary by construction -- that is what the table note must say -- but they have to be
    *reproducible*, or two runs would hand GEARS two different priors and the paired seeds of
    `app:common` would stop being paired."""
    import pickle

    from latentflow.baselines.gears_adapter import real_symbol_names

    with pytest.raises(FileNotFoundError, match="docs/DATA.md"):
        real_symbol_names(5, "/nonexistent/gene2go_all.pkl")

    tmp = pathlib.Path(tempfile.mkdtemp()) / "gene2go_all.pkl"
    # a stand-in GO map; the real one comes from Harvard Dataverse (docs/DATA.md)
    fake = {sym: {"GO:1"} for sym in ("TP53", "MYC", "AHR", "KLF1", "CEBPA", "GATA1")}
    with tmp.open("wb") as f:
        pickle.dump(fake, f)
    first = real_symbol_names(4, tmp)
    assert first == sorted(fake)[:4]
    assert first == real_symbol_names(4, tmp), "the mapping is not reproducible"
    with pytest.raises(ValueError, match="were asked for"):
        real_symbol_names(99, tmp)


# ------------------------------------------------------------------- D-39: the per-gene reward
@pytest.mark.parametrize("name", BASELINES)
def test_every_baseline_is_offered_the_same_per_gene_reward_as_ours(name):
    """D-39 / DEV-004: equal treatment is about the reward each method is *given*.

    `baseline_plan_fn` must accept `per_gene` and must still produce a legal plan under it, or
    the GRN-500 table would compare rows scored by two different reward functions.
    """
    model = build_baseline(name, _cfg())
    cfg = _cfg(high_samples=32, high_iterations=2, low_samples=16, low_iterations=2,
               n_samples=32, iterations=2, population=32)
    g = torch.Generator().manual_seed(3)
    torch.manual_seed(3)
    plan = baseline_plan_fn(name, model, np.zeros(N_GENES, dtype="float32"), cfg, HORIZON,
                            (N_GENES + 1,), generator=g, per_gene=True)(_episode())
    assert plan.shape == (HORIZON, 1)
    assert plan.min() >= 0 and plan.max() <= N_GENES


def test_the_per_gene_reward_is_the_plain_one_divided_by_the_number_of_genes():
    """D-39: `log R_hat = -||D z_T - x*||^2 / G`, G the observation width, and nothing else."""
    from latentflow.baselines import latent_log_reward
    from latentflow.planners.interface import model_log_reward
    model = WorldModel(WorldModelConfig(**SHARED_WM))
    x_star = np.zeros(N_GENES, dtype="float32")
    g = torch.Generator().manual_seed(5)
    z0 = torch.randn(1, model.cfg.latent_dim, generator=g)
    plans = torch.randint(0, N_GENES + 1, (12, HORIZON, 1), generator=g)

    plain = model_log_reward(model, x_star)(z0, plans)
    scaled = model_log_reward(model, x_star, per_gene=True)(z0, plans)
    assert torch.allclose(scaled, plain / N_GENES, atol=1e-6)
    # a strictly monotone transform, so every plan's rank is identical
    assert torch.equal(plain.argsort(), scaled.argsort())

    # and HWM's latent-space version is scaled the same way, or its two levels would disagree
    z = torch.randn(7, model.cfg.latent_dim, generator=g)
    assert torch.allclose(latent_log_reward(model, x_star, per_gene=True)(z),
                          latent_log_reward(model, x_star)(z) / N_GENES, atol=1e-6)


def test_the_per_gene_reward_leaves_rank_based_planners_alone_and_moves_pldms():
    """D-39's caveat, measured rather than argued.

    Every planner here that reads the reward only through a **rank** -- CEM's elite set, HWM's
    two levels, LF-Shoot's and rule B's argmax -- cannot move under a strictly monotone transform
    of the reward, and that is what makes the GRN-500 table comparable across rows.

    PLDM's MPPI is the exception: it weights plans by `exp(log R_hat / temperature)`, so dividing
    the reward by `G` is exactly a `G`-fold rise in its temperature, and **its plan does change**
    -- measured here, on a 24-gene model, it changes outright. What makes the effect invisible at
    GRN-500's own scale is the reward *spread* there (about 380 nats), which saturates MPPI's
    softmax at both of PLDM's grid temperatures under either reading; the second half of this
    test is that separate fact. It is a property of the spread, not of the method, so it has to
    be re-checked on the real task and PLDM's tuned `temperature` grid must be read in the units
    the reward is now in.
    """
    x_star = np.zeros(N_GENES, dtype="float32")
    cfg = _cfg(n_samples=64, iterations=3, population=64)

    def plan_under(name, per_gene, model):
        gen = torch.Generator().manual_seed(21)
        torch.manual_seed(21)
        return baseline_plan_fn(name, model, x_star, cfg, HORIZON, (N_GENES + 1,),
                                generator=gen, per_gene=per_gene)(_episode())

    for name in ("sigreg_wm", "hwm"):
        model = build_baseline(name, _cfg())
        assert np.array_equal(plan_under(name, False, model), plan_under(name, True, model)), (
            f"{name} is rank-based, so D-39's reward must not move its plan")

    pldm = build_baseline("pldm", _cfg())
    assert not np.array_equal(plan_under("pldm", False, pldm), plan_under("pldm", True, pldm)), (
        "MPPI is a softmax over plans, not a rank: if this ever passes, either MPPI stopped "
        "weighting by the reward or the spread saturated it, and D-39's caveat needs re-reading")

    # the separate fact: at GRN-500's measured spread both readings saturate the softmax
    gen = torch.Generator().manual_seed(22)
    scores = torch.randn(256, generator=gen) * 95.0          # ~380 nats peak to peak
    for temperature in (0.0025, 0.005):                      # both of PLDM's grid values
        plain = torch.softmax(scores / temperature, dim=0)
        scaled = torch.softmax(scores / N_GENES_GRN / temperature, dim=0)
        assert float(plain.max()) > 0.99 and float(scaled.max()) > 0.99, temperature
    # and where the softmax is not saturated, the same division changes the weights outright
    assert not torch.allclose(torch.softmax(scores / 400.0, dim=0),
                              torch.softmax(scores / N_GENES_GRN / 400.0, dim=0), atol=1e-4)


def test_pldms_temperature_grid_is_a_superset_of_its_two_published_values():
    """ORCHESTRATOR instruction 013 widened the grid; the published values must survive it.

    Widening a baseline's search range is the kind of change that can quietly turn "tuned in the
    ranges the paper gives" into a claim that is not true, so what is pinned here is that the
    paper's own two temperatures are still in the grid and that the two added ones are the ones
    DEV-003 says they are. The budget is unchanged at 20 configurations, so this costs no GPU
    time -- it changes which 20 are drawn.
    """
    from latentflow.utils.config import load_config
    from latentflow.utils.tuning import sample_configs, sampler_seed

    root = pathlib.Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/base.yaml", root / "configs/methods/pldm.yaml",
                      root / "configs/tasks/grn500.yaml", overrides=["seed=0"])
    grid = cfg["search_space"]["baseline.temperature"]
    assert 0.0025 in grid and 0.005 in grid, "a published temperature was dropped"
    assert sorted(grid) == [0.0025, 0.005, 0.05, 0.5]
    configs = sample_configs(cfg["search_space"], int(cfg["protocol"]["tuning_configs"]),
                             sampler_seed("pldm", "grn500"))
    assert len(configs) == 20
    # Every value must actually be reachable, or widening the grid bought nothing: a sweep that
    # never draws 0.05 or 0.5 is the degenerate two-point sweep under a longer name.
    assert set(grid) == {c["baseline.temperature"] for c in configs}


def test_the_added_temperatures_are_where_the_mppi_softmax_stops_being_an_argmax():
    """The measurement DEV-003 cites as the reason for the two added values.

    The published pair is checked just above to saturate at GRN-500's spread. This checks the
    other half of the claim -- that 0.05 and 0.5 do not -- because the justification for widening
    the grid is precisely that the softmax becomes non-degenerate there. If this ever fails, the
    two added values tune nothing either and DEV-003's reasoning has to be rewritten rather than
    the grid kept.

    What is pinned here is the **ordering and the degeneracy**, not the effective sample sizes
    themselves: those depend on the reward distribution, and on this synthetic stand-in they come
    out smaller than on the real task. The measured GRN-500 figures -- ESS 1.00, 1.08, 17.7, 473.3
    of 500 -- are in `results/_smoke/tb-scale-mppi/`, written by
    `scripts/diagnose_tb_scale.py --mode mppi`, and nothing here should be quoted in their place.
    """
    gen = torch.Generator().manual_seed(22)
    scores = torch.randn(500, generator=gen) * 95.0          # ~380 nats peak to peak
    per_gene = scores / N_GENES_GRN
    ess = {}
    for temperature in (0.0025, 0.005, 0.05, 0.5):
        w = torch.softmax(per_gene / temperature, dim=0)
        ess[temperature] = float(1.0 / (w * w).sum())        # effective sample size of 500
    assert ess[0.0025] < 1.5 and ess[0.005] < 1.5, ess       # an argmax: one plan takes it all
    assert ess[0.05] > 2.0, ess                              # more than one plan carries weight
    assert ess[0.5] > 100.0, ess                             # a broad softmax over the 500
    # `<=` at the saturated end on purpose: both published temperatures put the whole weight
    # on one plan, so their effective sample sizes are both exactly 1.0 and cannot be
    # ordered. That they are indistinguishable is the finding, not a defect in the test.
    assert ess[0.0025] <= ess[0.005] < ess[0.05] < ess[0.5]



# ---------------------------------------------------------------------------------------------
# VERIFY report 054 note 4, ruled by ORCHESTRATOR instruction 032 §5. `check_agent_count` catches
# a baseline built at the wrong agent count -- but restoring the literal `"n_agents": 1` in
# `baseline_plan_fn`'s CEM branch left 100 of 100 tests passing, because no test built a baseline
# at a multi-agent `action_sizes` and CI never reached the guard. A guard CI cannot reach is a
# guard that is counted and not held.

TWO_AGENT_SIZES = (5, 5)        # Maze2D-2's, from latentflow/utils/task_dims.py


def _two_agent_cfg(**baseline) -> dict:
    """A world model whose action space is Maze2D-2's, not GRN-500's."""
    wm = dict(SHARED_WM, action_sizes=list(TWO_AGENT_SIZES))
    return {"world_model": wm, "baseline": baseline}


@pytest.mark.parametrize("name", BASELINES)
def test_every_baseline_plans_for_both_agents_on_a_two_agent_task(name):
    """The plan's own shape, because that is what `tab:twoagent` would have been built from.

    A baseline pinned to one agent does not raise: it returns a `(horizon, 1)` plan, the episode
    loop steps it, the record is written and the cell is filled. The number would be of a
    one-agent policy on a two-agent task, for four of the nine methods in the table.
    """
    model = build_baseline(name, _two_agent_cfg())
    cfg = _two_agent_cfg(high_samples=32, high_iterations=2, low_samples=16, low_iterations=2,
                         n_samples=32, iterations=2, population=32)
    g = torch.Generator().manual_seed(5)
    plan = baseline_plan_fn(name, model, np.zeros(N_GENES, dtype="float32"), cfg, HORIZON,
                            TWO_AGENT_SIZES, generator=g)(_episode())
    assert plan.shape == (HORIZON, len(TWO_AGENT_SIZES)), (
        f"{name} planned for {plan.shape[1]} agent(s) on a {len(TWO_AGENT_SIZES)}-agent task")
    assert plan.min() >= 0 and plan.max() < min(TWO_AGENT_SIZES)


@pytest.mark.parametrize("name", BASELINES)
def test_the_task_s_agent_count_wins_over_a_stray_one_in_the_config(name):
    """`baseline_plan_fn` derives `n_agents` from `action_sizes` and puts it AFTER `**b`.

    So a `baseline.n_agents` left in a config -- a plausible leftover, since four of the five
    planner configs carry the field -- cannot quietly re-point a baseline at one agent. Written
    after the obvious version of this test ("a mismatched count is refused") turned out to be
    unreachable: there is no way to reach `check_agent_count` through this function, because this
    function never gets the count wrong. That is the stronger property, so it is the one pinned.
    """
    model = build_baseline(name, _two_agent_cfg())
    cfg = _two_agent_cfg(n_agents=1, population=32, n_samples=32, iterations=2,
                         high_samples=32, high_iterations=2, low_samples=16, low_iterations=2)
    g = torch.Generator().manual_seed(7)
    plan = baseline_plan_fn(name, model, np.zeros(N_GENES, dtype="float32"), cfg, HORIZON,
                            TWO_AGENT_SIZES, generator=g)(_episode())
    assert plan.shape == (HORIZON, len(TWO_AGENT_SIZES))
