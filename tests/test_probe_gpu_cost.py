"""The arithmetic behind Gate G1's GPU-hour projection.

`scripts/probe_gpu_cost.py` is the only thing that turns a short run's measured seconds into the
full-budget figure G1 re-plans against, so the scaling is pinned here rather than checked by
reading the output and nodding. The first test below is the one that matters most: it fails if
the budget keys move, which is how the first draft of the script came to read a
`world_model.steps` that does not exist (phase 1's step count lives in the `train` block).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("probe_gpu_cost",
                                              ROOT / "scripts/probe_gpu_cost.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def record(wall: float, wm_s: float, wm_steps: int, p2_s: float, eval_s: float,
           episodes: int) -> dict:
    return {"wall_time_s": wall,
            "metrics": {"wm_train_seconds": wm_s, "wm_steps": wm_steps,
                        "phase2_seconds": p2_s, "eval_seconds": eval_s,
                        "n_episodes": episodes, "plan_seconds_median": 0.01}}


@pytest.mark.parametrize("method", ["lf_gfn", "lf_cem", "hwm", "pldm"])
def test_the_full_budget_is_read_from_the_configs_that_run_py_loads(method):
    """Every key the projection scales by must exist in the resolved config, for every method.

    A missing key is not a small bug here: `int(cfg[...])` raises, so the probe dies on the
    cluster after the GPU has already been allocated and queued for.
    """
    budget = probe.full_budget(method, "grn500")
    assert budget["world_model_steps"] == 20_000          # app:common phase 1
    assert budget["eval_episodes"] == 100                 # 100 test episodes per seed
    assert budget["seeds"] == 10                          # seeds 0-9, paired
    assert budget["planner_steps"] >= 0


def test_the_lf_methods_have_a_training_planner_and_the_external_baselines_do_not():
    """Which decides whether phase 2 is scaled by a step count or carried across once."""
    assert probe.full_budget("lf_gfn", "grn500")["planner_steps"] == 2_000
    for baseline in ("hwm", "pldm", "latdiff"):
        assert probe.full_budget(baseline, "grn500")["planner_steps"] == 0


def test_each_phase_is_scaled_by_its_own_measured_rate():
    budget = {"world_model_steps": 20_000, "planner_steps": 2_000, "eval_episodes": 100,
              "seeds": 10}
    # 100 phase-1 steps in 10 s, 50 phase-2 steps in 5 s, 4 episodes in 2 s, 20 s wall:
    # the remaining 3 s is fixed overhead.
    out = probe.project(record(20.0, 10.0, 100, 5.0, 2.0, 4), budget, tb_steps=50,
                        shared_world_model=True)
    assert out["seconds_per_world_model_step"] == pytest.approx(0.1)
    assert out["seconds_per_planner_step"] == pytest.approx(0.1)
    assert out["seconds_per_eval_episode"] == pytest.approx(0.5)
    assert out["fixed_overhead_seconds"] == pytest.approx(3.0)
    assert out["projected_phase1_seconds"] == pytest.approx(2_000.0)
    assert out["projected_phase2_seconds"] == pytest.approx(200.0)
    assert out["projected_eval_seconds"] == pytest.approx(50.0)
    assert out["projected_seconds_per_seed"] == pytest.approx(2_253.0)
    assert out["projected_gpu_h_per_seed"] == pytest.approx(2_253.0 / 3600)
    assert out["projected_gpu_h_all_seeds"] == pytest.approx(22_530.0 / 3600)
    assert out["is_projection"] is True


def test_the_fixed_overhead_is_carried_across_and_not_dropped():
    """On a short run the overhead -- importing torch, loading 35,000 plans -- is most of the
    wall time. Dropping it would make the projection predict a run faster than itself."""
    budget = {"world_model_steps": 20_000, "planner_steps": 2_000, "eval_episodes": 100,
              "seeds": 10}
    out = probe.project(record(100.0, 10.0, 100, 5.0, 2.0, 4), budget, tb_steps=50,
                        shared_world_model=True)
    assert out["fixed_overhead_seconds"] == pytest.approx(83.0)
    assert out["projected_seconds_per_seed"] == pytest.approx(2_333.0)


def test_a_planner_that_does_not_train_carries_phase_2_across_unscaled():
    """An external baseline has no `planner.steps`. Multiplying its measured phase-2 seconds by
    a step count of zero would delete a real cost; the setup is paid once per run either way."""
    budget = {"world_model_steps": 20_000, "planner_steps": 0, "eval_episodes": 100,
              "seeds": 10}
    out = probe.project(record(20.0, 10.0, 100, 5.0, 2.0, 4), budget, tb_steps=0,
                        shared_world_model=True)
    assert out["phase2_scales_with_the_budget"] is False
    assert out["seconds_per_planner_step"] == 0.0
    assert out["projected_phase2_seconds"] == pytest.approx(5.0)
    assert out["projected_seconds_per_seed"] == pytest.approx(3.0 + 2_000.0 + 5.0 + 50.0)


def test_the_shared_world_model_figure_excludes_phase_1_entirely():
    """Instruction 013: the five LF methods share one world model per (task, seed), so four of
    the five rows pay no phase 1 at all. That is the figure the budget re-plan needs."""
    budget = {"world_model_steps": 20_000, "planner_steps": 2_000, "eval_episodes": 100,
              "seeds": 10}
    out = probe.project(record(20.0, 10.0, 100, 5.0, 2.0, 4), budget, tb_steps=50,
                        shared_world_model=True)
    assert out["projected_gpu_h_per_seed_without_phase1"] == pytest.approx(253.0 / 3600)
    assert (out["projected_gpu_h_per_seed"]
            > out["projected_gpu_h_per_seed_without_phase1"])
    assert out["shared_world_model_assumed"] is True


def test_two_identical_checkpoints_compare_bit_exact_and_a_perturbed_one_does_not(tmp_path):
    """The CUDA bit-exactness check (VERIFY 019 note 2) must be able to fail, not just pass.

    The perturbation is **one ULP**, not a fixed 1e-7, and the draw is seeded. Both matter, and
    the reason is a measured flake rather than tidiness: this test used an unseeded
    `torch.randn` and nudged by an absolute 1e-7, and float32's spacing at |x| >= 2 is 2.38e-07,
    so a 1e-7 nudge there is **below half the spacing and rounds away to nothing**. The weight
    then compared bit-identical and `bit_exact` came back True. P(|N(0,1)| >= 2) = 4.55 %, and
    2,000 trials put the no-op rate at 4.3 % -- so this failed roughly one run in twenty-three,
    with no change to the code it tests. It was caught in the full suite of build report 049.

    `torch.nextafter` is the right perturbation for what the test is for: it is the smallest
    change that is still a different float, at any magnitude, so the assertion is now the
    strongest form of the claim -- the check detects a one-ULP difference -- instead of a
    weaker claim that silently stopped holding for a twentieth of the real line.
    """
    torch = pytest.importorskip("torch")
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    gen = torch.Generator().manual_seed(0)
    weights = {"enc.weight": torch.randn(4, 4, generator=gen),
               "enc.bias": torch.randn(4, generator=gen)}
    for d in (a, b, c):
        d.mkdir()
    torch.save({"state_dict": weights}, a / "wm.pt")
    torch.save({"state_dict": {k: v.clone() for k, v in weights.items()}}, b / "wm.pt")
    nudged = {k: v.clone() for k, v in weights.items()}
    one_ulp_up = torch.nextafter(nudged["enc.weight"][0, 0],
                                 torch.tensor(float("inf"), dtype=nudged["enc.weight"].dtype))
    assert one_ulp_up != nudged["enc.weight"][0, 0], "the perturbation must change the bits"
    nudged["enc.weight"][0, 0] = one_ulp_up
    torch.save({"state_dict": nudged}, c / "wm.pt")

    same = probe.compare_checkpoints(a, b)
    assert same["bit_exact"] is True
    assert same["n_bit_identical"] == same["n_tensors"] == 2
    assert same["max_abs_diff"] == 0.0

    differs = probe.compare_checkpoints(a, c)
    assert differs["bit_exact"] is False
    assert differs["n_bit_identical"] == 1
    assert differs["worst_tensor"] == "enc.weight"
    assert 0.0 < differs["max_abs_diff"] < 1e-6
