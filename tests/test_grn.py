"""M1.1: GRN-500 dynamics. appendix section Tasks.

The load-bearing test is `test_production_rates_match_sergio_exactly`: this module integrates the
dynamics itself (SERGIO's `simulate()` cannot express "knock a gene out, then advance 1,000
micro-steps" -- see the module docstring), so the production-rate term, where all the model
content lives, is checked against SERGIO's own `calculate_prod_rate_` gene by gene.
"""
import contextlib
import io
import itertools

import numpy as np
import pytest

from latentflow.envs.grn import (
    DT,
    N_CELLS,
    GRNGraph,
    action_to_gene,
    draw_start_cells,
    hill,
    initial_cells,
    integrate,
    log_reward,
    production_rates,
    profile,
    reward,
    rollout_plan,
    sample_graph,
    sample_uniform_plan,
    start_state_pool,
)
from latentflow.envs.sergio_loader import sergio_dir

has_clone = (sergio_dir() / "SERGIO" / "sergio.py").is_file()
requires_sergio = pytest.mark.skipif(not has_clone, reason="SERGIO clone absent (docs/DATA.md)")

SMALL = {"n_genes": 60, "n_mr": 5, "mean_in_degree": 3, "n_cells": 5, "sampling_state": 3}


@pytest.fixture(scope="module")
def small_graph(tmp_path_factory) -> GRNGraph:
    return sample_graph(0, workdir=tmp_path_factory.mktemp("grn"), **SMALL)


# -------------------------------------------------------------- the model is SERGIO's model
@requires_sergio
def test_production_rates_match_sergio_exactly(tmp_path):
    """Our vectorised P_i(x) equals SERGIO's `calculate_prod_rate_` for every gene.

    Driven by a real SERGIO object: its gene concentrations are set to a random state and its own
    production-rate routine is called. Both sides read the *same* simulated network, so the only
    thing under test is the rate arithmetic -- not whether two SERGIO runs calibrate alike.
    """
    from latentflow.envs.grn import _graph_from_sim, _write_sergio_inputs
    from latentflow.envs.sergio_loader import load_sergio
    from latentflow.utils.seed import make_rng

    sergio_cls = load_sergio()
    t_f, r_f = tmp_path / "t.txt", tmp_path / "r.txt"
    _write_sergio_inputs(t_f, r_f, SMALL["n_genes"], SMALL["mean_in_degree"], SMALL["n_mr"],
                         (2.0, 4.0), make_rng(0, "grn-graph"))
    sim = sergio_cls(number_genes=SMALL["n_genes"], number_bins=1, number_sc=SMALL["n_cells"],
                     noise_params=1.0, decays=0.8, sampling_state=SMALL["sampling_state"],
                     noise_type="dpd", dt=DT)
    with contextlib.redirect_stdout(io.StringIO()):
        sim.build_graph(input_file_taregts=str(t_f), input_file_regs=str(r_f), shared_coop_state=0)
        sim.simulate()                      # fills the half-responses
    graph = _graph_from_sim(sim, SMALL["n_genes"])

    state = np.random.default_rng(7).uniform(0.0, 12.0, SMALL["n_genes"])
    # Plant `state` in SERGIO's gene objects and rewind their step counter: calculate_prod_rate_
    # reads `regGene_allBins[bIdx].Conc[bin_list[0].simulatedSteps_]`.
    # `level2verts_` is a dict {level: [[gene per bin] per gene at that level]}.
    for level_genes in sim.level2verts_.values():
        for gene_bins in level_genes:
            for gb in gene_bins:
                gb.Conc = [float(state[gb.ID])]
                gb.simulatedSteps_ = 0

    ours = production_rates(state, graph)
    checked = 0
    for level, level_genes in sim.level2verts_.items():
        for gene_bins in level_genes:
            gb = list(gene_bins)
            gid = int(gb[0].ID)
            theirs = float(np.asarray(sim.calculate_prod_rate_(gb, level)).reshape(-1)[0])
            assert ours[gid] == pytest.approx(theirs, rel=1e-9, abs=1e-12), f"gene {gid}"
            checked += 1
    assert checked == SMALL["n_genes"]      # every gene, not a subset


@requires_sergio
def test_graph_is_reproducible_from_the_seed(tmp_path):
    """Two calls with the same `graph_seed` give the same network, including the half-responses.

    SERGIO uses numpy's global RNG, so this only holds because `sample_graph` seeds it.
    """
    a = sample_graph(3, workdir=tmp_path / "a", **SMALL)
    b = sample_graph(3, workdir=tmp_path / "b", **SMALL)
    for k in ("edge_reg", "edge_target", "edge_k_abs", "edge_hill", "edge_half", "basal",
              "steady_state"):
        assert np.allclose(getattr(a, k), getattr(b, k)), k


@requires_sergio
def test_graph_matches_the_appendix_spec(tmp_path):
    g = sample_graph(1, workdir=tmp_path, **SMALL)
    assert g.n_genes == SMALL["n_genes"]
    assert 2.0 <= g.edge_hill.min() and g.edge_hill.max() <= 4.0      # Hill in [2,4]
    assert (g.edge_reg < g.edge_target).all()                          # DAG, as SERGIO needs
    assert g.is_mr.sum() == SMALL["n_mr"]
    assert (g.basal[g.is_mr] > 0).all()
    assert np.isfinite(g.steady_state).all() and (g.steady_state >= 0).all()
    assert (g.edge_k_abs > 0).all()


def test_graph_save_load_roundtrip(small_graph, tmp_path):
    import dataclasses

    p = small_graph.save(tmp_path / "g.npz")
    back = GRNGraph.load(p)
    for f in dataclasses.fields(small_graph):
        assert np.array_equal(np.asarray(getattr(small_graph, f.name)),
                              np.asarray(getattr(back, f.name))), f.name


# ------------------------------------------------------------------------------ hill function
def test_hill_zero_concentration_matches_sergios_special_case():
    z = np.zeros(2)
    half, coop = np.full(2, 3.0), np.full(2, 2.0)
    out = hill(z, half, coop, np.array([False, True]))
    assert out[0] == 0.0 and out[1] == 1.0        # activating -> 0, repressive -> 1


def test_hill_is_monotone_and_half_at_the_half_response():
    half = np.full(5, 3.0)
    coop = np.full(5, 2.0)
    rep = np.zeros(5, dtype=bool)
    at_half = hill(half, half, coop, rep)
    assert np.allclose(at_half, 0.5)
    vals = hill(np.array([0.5, 1.0, 3.0, 9.0, 100.0]), half, coop, rep)
    assert np.all(np.diff(vals) > 0) and vals[-1] < 1.0


def test_repressive_is_one_minus_activating():
    c = np.array([0.5, 2.0, 7.0])
    half, coop = np.full(3, 3.0), np.full(3, 2.5)
    a = hill(c, half, coop, np.zeros(3, dtype=bool))
    r = hill(c, half, coop, np.ones(3, dtype=bool))
    assert np.allclose(a + r, 1.0)


# --------------------------------------------------------------------------- knockout semantics
def test_knockout_zeroes_the_production_rate_of_that_gene_only(small_graph):
    x = small_graph.steady_state.copy()
    ko = np.zeros(small_graph.n_genes, dtype=bool)
    target = int(np.flatnonzero(~small_graph.is_mr)[0])
    ko[target] = True
    base, with_ko = production_rates(x, small_graph), production_rates(x, small_graph, ko)
    assert with_ko[target] == 0.0
    others = np.ones(small_graph.n_genes, dtype=bool)
    others[target] = False
    assert np.allclose(base[others], with_ko[others])


def test_knockout_decays_the_gene_away_within_the_1000_micro_steps(small_graph):
    """1,000 micro-steps at dt=0.01 is ~10 time units, so a knocked-out gene (decay 0.8) is gone.

    This is why the appendix's "1,000 integration micro-steps" is enough for a knockout to take
    effect rather than being an arbitrary number.
    """
    target = int(np.flatnonzero(~small_graph.is_mr & (small_graph.steady_state > 1.0))[0])
    ko = np.zeros(small_graph.n_genes, dtype=bool)
    ko[target] = True
    rng = np.random.default_rng(0)
    x, _ = integrate(small_graph.steady_state.copy(), small_graph, 1000, rng, ko)
    assert x[target] < 0.05 * small_graph.steady_state[target]


def test_action_encoding():
    assert action_to_gene(0) is None          # no-op
    assert action_to_gene(1) == 0
    assert action_to_gene(500) == 499


# -------------------------------------------------------------------------------- integration
def test_state_stays_non_negative_as_sergio_clips(small_graph):
    rng = np.random.default_rng(3)
    x, trace = integrate(np.zeros(small_graph.n_genes), small_graph, 200, rng, record_every=20)
    assert (x >= 0).all() and np.isfinite(x).all()
    assert trace.shape == (10, small_graph.n_genes) and (trace >= 0).all()


def test_rollout_is_deterministic_given_the_rng_seed(small_graph):
    plan = np.array([[1], [0], [7], [0], [3]])
    a, _ = rollout_plan(small_graph, plan, np.random.default_rng(5), micro_steps=50)
    b, _ = rollout_plan(small_graph, plan, np.random.default_rng(5), micro_steps=50)
    assert np.array_equal(a, b)


def test_knockouts_persist_across_the_plan(small_graph):
    """A gene knocked out at step t must stay knocked out: the plan is a set of interventions."""
    target = int(np.flatnonzero(~small_graph.is_mr & (small_graph.steady_state > 1.0))[0])
    plan = np.array([[target + 1], [0], [0], [0], [0]])     # knock out once, then no-ops
    cells, _ = rollout_plan(small_graph, plan, np.random.default_rng(1), micro_steps=400,
                            n_cells=4)
    assert profile(cells)[target] < 0.05 * small_graph.steady_state[target]


def test_unperturbed_rollout_stays_near_the_steady_state(small_graph):
    """All no-ops: the state should wander around x_0, not drift away. Sanity on the calibration."""
    plan = np.zeros((5, 1), dtype=int)
    cells, _ = rollout_plan(small_graph, plan, np.random.default_rng(2), micro_steps=200,
                            n_cells=8)
    x0 = small_graph.steady_state
    rel = np.abs(profile(cells) - x0) / np.maximum(x0, 1e-6)
    assert float(np.median(rel)) < 0.5


# ---------------------------------------------------------------------------- cell population
def test_batched_rates_equal_the_single_cell_rates(small_graph):
    """The cell axis is a pure broadcast: adding cells must not change any rate."""
    rng = np.random.default_rng(11)
    one = rng.uniform(0.0, 10.0, small_graph.n_genes)
    many = np.stack([one, rng.uniform(0.0, 10.0, small_graph.n_genes)])
    ko = np.zeros(small_graph.n_genes, dtype=bool)
    ko[int(np.flatnonzero(~small_graph.is_mr)[0])] = True
    assert np.allclose(production_rates(many, small_graph, ko)[0],
                       production_rates(one, small_graph, ko))


def test_rollout_returns_a_cell_population_and_profile_averages_it(small_graph):
    cells, _ = rollout_plan(small_graph, np.zeros((5, 1), dtype=int),
                            np.random.default_rng(4), micro_steps=20)
    assert cells.shape == (N_CELLS, small_graph.n_genes)
    assert np.allclose(profile(cells), cells.mean(axis=0))
    assert profile(cells[0]).shape == (small_graph.n_genes,)      # 1-D passes through


def test_population_reaches_stationarity_within_one_segment(small_graph):
    """`initial_cells` starts every cell at x_0, so the spread must be built by the integration.

    One 1,000-micro-step segment has to be enough (1/lambda = 1.25 time units = 125 steps),
    otherwise the appendix's schedule would not give a usable population for the DE test.
    """
    x = initial_cells(small_graph, n_cells=64)
    assert np.allclose(x.std(axis=0), 0.0)                        # starts with no spread
    rng = np.random.default_rng(6)
    after_1, _ = integrate(x, small_graph, 1000, rng)
    after_2, _ = integrate(after_1, small_graph, 1000, rng)
    s1, s2 = after_1.std(axis=0).mean(), after_2.std(axis=0).mean()
    assert s1 > 0.1
    assert abs(s1 - s2) / s2 < 0.25                               # no further growth


def test_averaging_cells_shrinks_the_profile_noise(small_graph):
    """The reason an observation is a mean over cells: it is the profile, not one noisy cell."""
    rng = np.random.default_rng(8)
    cells, _ = rollout_plan(small_graph, np.zeros((5, 1), dtype=int), rng, micro_steps=300,
                            n_cells=64)
    per_cell = np.linalg.norm(cells - small_graph.steady_state, axis=1).mean()
    pooled = np.linalg.norm(profile(cells) - small_graph.steady_state)
    assert pooled < 0.5 * per_cell


# ----------------------------------------------------------------------------- start states
def test_start_states_vary_across_episodes(small_graph):
    """D-17: `o_0` is a draw from the unperturbed stationary distribution, not one fixed profile.

    `app:tasks` stores `(o_0, a_{0:4}, o_5)` per plan and says the expert "depends only on `o_0`
    and the fixed graph"; `app:metrics` averages CJAS over "1,000 test start states". All three
    need `o_0` to vary.
    """
    pool = start_state_pool(small_graph, 0, n_pool=128, burn_in=300)
    assert pool.shape == (128, small_graph.n_genes)
    assert pool.std(axis=0).mean() > 0.1                   # the pool has spread
    rng = np.random.default_rng(0)
    a, b = draw_start_cells(pool, rng, 32), draw_start_cells(pool, rng, 32)
    assert a.shape == b.shape == (32, small_graph.n_genes)
    assert not np.array_equal(a, b)
    rel = np.linalg.norm(profile(a) - profile(b)) / np.linalg.norm(profile(a))
    assert 0.01 < rel < 0.5                                # different, but the same system


def test_start_state_pool_is_deterministic_given_the_seed(small_graph):
    a = start_state_pool(small_graph, 3, n_pool=64, burn_in=100)
    b = start_state_pool(small_graph, 3, n_pool=64, burn_in=100)
    c = start_state_pool(small_graph, 4, n_pool=64, burn_in=100)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_draw_start_cells_refuses_to_oversample_the_pool(small_graph):
    pool = start_state_pool(small_graph, 0, n_pool=16, burn_in=50)
    with pytest.raises(ValueError):
        draw_start_cells(pool, np.random.default_rng(0), n_cells=17)


def test_a_rollout_from_a_drawn_start_state_keeps_the_gene_count(small_graph):
    pool = start_state_pool(small_graph, 0, n_pool=64, burn_in=100)
    start = draw_start_cells(pool, np.random.default_rng(1), 8)
    cells, _ = rollout_plan(small_graph, np.zeros((5, 1), dtype=int),
                            np.random.default_rng(2), x0=start, micro_steps=50, n_cells=8)
    assert cells.shape == (8, small_graph.n_genes)
    with pytest.raises(ValueError):
        rollout_plan(small_graph, np.zeros((5, 1), dtype=int), np.random.default_rng(2),
                     x0=np.zeros((8, small_graph.n_genes + 1)), micro_steps=5)


# ------------------------------------------------------------------------------------- reward
def test_reward_definition():
    x_star = np.array([1.0, 2.0])
    assert reward(x_star, x_star) == pytest.approx(1.0)
    assert log_reward(x_star, x_star) == pytest.approx(0.0)
    x = np.array([1.5, 2.0])
    assert log_reward(x, x_star) == pytest.approx(-0.25)
    assert reward(x, x_star) == pytest.approx(np.exp(-0.25))
    assert reward(np.array([5.0, 5.0]), x_star) <= 1.0      # def:setting needs R in (0,1]


def test_uniform_plan_shapes_and_two_agent_split():
    rng = np.random.default_rng(0)
    p = sample_uniform_plan(rng, n_genes=500, horizon=5)
    assert p.shape == (5, 1) and p.min() >= 0 and p.max() <= 500

    p2 = sample_uniform_plan(rng, n_genes=500, horizon=5, n_agents=2)
    assert p2.shape == (5, 2)
    a1, a2 = p2[:, 0], p2[:, 1]
    # GRN-500-2A: genes 1-250 to agent 1, 251-500 to agent 2 (0 is the shared no-op)
    assert np.all((a1 == 0) | ((a1 >= 1) & (a1 <= 250)))
    assert np.all((a2 == 0) | ((a2 >= 251) & (a2 <= 500)))


# --------------------------------------------- GRN-500-2A: what the two-agent rollout costs and is
# Instruction 020 item 5 (Main-3). `rollout_plan` flattens its plan, which for two agents means the
# two moves at step t are applied in sequence with a full 1,000-micro-step relaxation between them,
# and a horizon-5 plan therefore buys 10,000 micro-steps rather than 5,000. Both facts have
# consequences -- one for the budget, one for whether NashConv's simultaneous-move game is the game
# being played -- so both are pinned here rather than left to be rediscovered.

def test_a_two_agent_plan_integrates_twice_as_often_as_a_one_agent_plan(small_graph):
    """The budget fact. `docs/BUDGET.md`'s GRN-500-2A row scales the measured per-plan cost by this.

    If `rollout_plan` ever stops flattening -- applying both agents' actions and integrating once --
    this fails, and that row's 773.6 CPU-h halves. It is the only thing the projection rests on.
    """
    import latentflow.envs.grn as grn_mod

    calls = {"n": 0}
    original = grn_mod.integrate

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    x0 = initial_cells(small_graph, 4)
    seen = {}
    grn_mod.integrate = counting
    try:
        for n_agents in (1, 2):
            calls["n"] = 0
            grn_mod.rollout_plan(small_graph, np.zeros((5, n_agents), dtype=int),
                                 np.random.default_rng(1), x0=x0, micro_steps=2, n_cells=4)
            seen[n_agents] = calls["n"]
    finally:
        grn_mod.integrate = original
    assert seen == {1: 5, 2: 10}, f"expected 5 and 10 integrations, got {seen}"


def test_both_agents_knockouts_land_whichever_way_the_plan_is_read(small_graph):
    """The semantic fact: flattening loses no intervention.

    Knockouts persist and are a set, so the sequential reading and the simultaneous one reach the
    same knocked-out set. That is why the schedule can only act through the extra relaxation time,
    and `docs/BUDGET.md`'s GRN-500-2A row reports that effect as 0.97x the CLE noise floor at the
    real 500 genes and 1,000 micro-steps -- too small to separate from noise, as D-47's ESC-010
    finding predicts. Measuring that here would cost minutes; this pins the part that is exact.
    """
    import latentflow.envs.grn as grn_mod

    # the fixture's graph has 60 genes, so these stand in for the 1-250 / 251-500 halves; the
    # point is that both columns of a row land, not where the split falls
    plan = np.array([[1, 31], [2, 32]])
    knocked = []
    original = grn_mod.integrate

    def capture(x, graph, micro_steps, rng, knocked_mask, *args, **kwargs):
        knocked.append(np.flatnonzero(knocked_mask).tolist())
        return original(x, graph, micro_steps, rng, knocked_mask, *args, **kwargs)

    grn_mod.integrate = capture
    try:
        grn_mod.rollout_plan(small_graph, plan, np.random.default_rng(0),
                             x0=initial_cells(small_graph, 4), micro_steps=1, n_cells=4)
    finally:
        grn_mod.integrate = original
    # four actions, four integrations, and the set only grows
    assert len(knocked) == 4
    assert knocked[-1] == [0, 1, 30, 31], knocked[-1]      # action_to_gene is 1-based
    for earlier, later in itertools.pairwise(knocked):
        assert set(earlier) <= set(later), "a knockout was undone"
