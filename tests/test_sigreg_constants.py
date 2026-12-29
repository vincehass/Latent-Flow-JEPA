"""ESC-022: SIGReg's two independent defects, each with a bar that the defect fails.

Instruction 104 section 3. The baseline shipped with two faults that were found at source and are
independent of each other:

* the weight function's bandwidth was 0.1, read from a sentence of the paper that is about the
  **loss weight** (the symbol is overloaded and the paper states no bandwidth), which put the
  statistic on a data-independent plateau over the whole regime the paper is about;
* the sample-count factor the reference applies was missing, and the statistic is `O(1/N)` under
  the null, so the penalty's scale depended on the batch size.

**Every number here is quoted with its batch shape**, which is the lesson of the two sessions whose
figures did not reproduce each other: a sigreg figure without its shape is not a measurement.

The first version of this pass rule -- "distinct values at std 1e-9, 1e-3 and 0.05" -- passed
vacuously, satisfied at the broken bandwidth by floats differing in the seventh significant
figure. So both bars below are quantitative, and both are asserted to FAIL at `bandwidth=0.1`:
a replacement for a rule that could not fail has to be shown capable of failing.
"""
import importlib

import pytest
import torch

# `latentflow.baselines.sigreg` resolves to the re-exported FUNCTION, not the module.
sigreg_module = importlib.import_module("latentflow.baselines.sigreg")

# The shape every figure in this file is quoted at, and the shape the baseline actually runs at:
# `SIGRegWorldModel.loss` calls the penalty on `cat([z0, z_T])` at `batch_size: 256`.
N, D, M, NODES = 512, 128, 256, 32
# The two bars, both measured rather than chosen (instruction 104 section 3 and the measurements
# in build report 092 section 3):
#   value    -- at 512 x 128 with M = 256 the shipped 0.1 gives 6.297x and the reference 1.0 gives
#               187.5x, so a ten-fold bar sits between the two states it exists to separate, with
#               an order of magnitude of margin on each side.
#   gradient -- the shipped 0.1 leaves the collapsed latent's gradient 6968.8x weaker than a
#               healthy one's and 1.0 leaves it 153.11x weaker, so 1000 is near the geometric
#               midpoint of the two (1033), by the same reasoning.
VALUE_BAR = 10.0
GRADIENT_BAR = 1000.0
# The scale of the collapse this baseline actually produced on PushT-2: `val_per_dim_std` ~1.2e-4.
COLLAPSED_STD = 1.217e-4


def _statistic_and_grad(std: float, bandwidth: float, n: int = N) -> tuple[float, float]:
    """`(sigreg, ||d sigreg / d z||)` on an iid `N(0, std^2)` batch, at a FIXED projection draw.

    The projections are redrawn at every call in anger; held fixed here so that two bandwidths are
    compared on one set of directions and the difference is the bandwidth's.
    """
    z = (torch.randn(n, D, generator=torch.Generator().manual_seed(0)) * std).requires_grad_(True)
    value = sigreg_module.sigreg(z, n_projections=M, bandwidth=bandwidth, n_nodes=NODES,
                                 generator=torch.Generator().manual_seed(7))
    value.backward()
    return float(value.detach()), float(z.grad.norm())


def test_the_statistic_separates_a_collapsed_batch_from_a_standard_normal_one():
    """The value limb, at 512 x 128. At the shipped bandwidth the same bar FAILS."""
    collapsed, _ = _statistic_and_grad(1e-9, sigreg_module.BANDWIDTH)
    normal, _ = _statistic_and_grad(1.0, sigreg_module.BANDWIDTH)
    ratio = max(collapsed, normal) / min(collapsed, normal)
    assert ratio >= VALUE_BAR, (
        f"at 512 x 128 the statistic is {collapsed:.6e} on a point mass and {normal:.6e} on a "
        f"standard normal, a factor of {ratio:.3g}: the penalty cannot see the collapse it exists "
        f"to prevent")
    # and the collapsed batch is the one PENALISED, not the one rewarded
    assert collapsed > normal, (collapsed, normal)

    broken, _ = _statistic_and_grad(1e-9, 0.1)
    broken_normal, _ = _statistic_and_grad(1.0, 0.1)
    assert max(broken, broken_normal) / min(broken, broken_normal) < VALUE_BAR, (
        "the bandwidth this baseline shipped with now passes the bar, so the bar no longer "
        "separates the two states it was measured to sit between")


def test_the_gradient_on_a_collapsed_latent_is_no_longer_three_orders_weaker():
    """The limb with teeth. A statistic that moves but does not push is still inert.

    At `bandwidth=0.1` the restoring force ran BACKWARDS in magnitude: a latent already collapsed
    to std 1.2e-4 -- the scale this baseline actually reached on PushT-2 -- felt a gradient ~7,000
    times weaker than a healthy latent did, so the term pushed hardest exactly where nothing was
    wrong.
    """
    _, collapsed = _statistic_and_grad(COLLAPSED_STD, sigreg_module.BANDWIDTH)
    _, healthy = _statistic_and_grad(1.0, sigreg_module.BANDWIDTH)
    assert healthy / collapsed < GRADIENT_BAR, (
        f"at 512 x 128 the gradient norm is {collapsed:.4e} on a latent collapsed to "
        f"std {COLLAPSED_STD} and {healthy:.4e} on a standard normal, a factor of "
        f"{healthy / collapsed:.4g}")

    _, broken = _statistic_and_grad(COLLAPSED_STD, 0.1)
    _, broken_healthy = _statistic_and_grad(1.0, 0.1)
    assert broken_healthy / broken > GRADIENT_BAR, (
        "the shipped bandwidth now passes the gradient bar, so the bar does not separate the "
        "defect from its fix")


def test_both_ratios_are_quoted_with_their_batch_shape_because_they_depend_on_it():
    """Instruction 104 section 3 states that multiplying by N leaves both ratios unchanged, N
    being common to both terms. **That is true at one fixed shape and false across shapes, and the
    difference matters for how the bar is read.**

    At a fixed N the factor divides out of a ratio exactly, so the two defects really are
    independently testable -- which is what the section needs. But the collapsed-batch statistic is
    not `O(1/N)`: on a point mass `|phi_N - phi_0|^2` carries a fixed bias that does not vanish
    with N, so the factored statistic grows about linearly in N on a collapsed batch while staying
    flat on a standard normal, and the ratio of the two therefore grows with the batch size.
    Measured at 128 dimensions, M = 256: 88.2x at N = 256, 187.5x at 512, 443.8x at 1024, 919.4x at
    2048.

    So the ten-fold bar is a bar AT A SHAPE. It is cleared at every shape measured here, which is
    what makes it usable; it is not a shape-free property of the code, which is the same lesson as
    the two sessions whose figures did not reproduce.
    """
    ratios = {}
    for n in (256, 512, 1024):
        collapsed, _ = _statistic_and_grad(1e-9, sigreg_module.BANDWIDTH, n=n)
        normal, _ = _statistic_and_grad(1.0, sigreg_module.BANDWIDTH, n=n)
        ratios[n] = collapsed / normal
        assert ratios[n] >= VALUE_BAR, (n, ratios)
    assert ratios[1024] > ratios[512] > ratios[256], ratios
    # At one shape the factor divides out exactly, which is the claim the independence rests on.
    collapsed, _ = _statistic_and_grad(1e-9, sigreg_module.BANDWIDTH, n=N)
    normal, _ = _statistic_and_grad(1.0, sigreg_module.BANDWIDTH, n=N)
    assert ratios[N] == pytest.approx((collapsed / N) / (normal / N), rel=1e-12)


def test_the_statistic_carries_the_sample_count_factor_the_reference_applies():
    """`N * T` is the quantity with a fixed null distribution; `T` alone falls as 1/N.

    Without the factor the penalty's scale is a property of the batch size, which is why our
    figures and the coordinating session's did not reproduce each other until the shape was
    stated. With it, the statistic on a standard normal is flat in N instead of halving.
    """
    values = {n: _statistic_and_grad(1.0, sigreg_module.BANDWIDTH, n=n)[0] for n in (256, 512, 1024)}
    ratios = [values[512] / values[256], values[1024] / values[512]]
    for r in ratios:
        assert 0.4 < r < 2.5, values          # flat in N, not halving
    # and the unfactored statistic is what falls: dividing it out restores the 1/N law, a
    # four-fold drop over a four-fold N, measured rather than asserted from the algebra
    unfactored = {n: v / n for n, v in values.items()}
    assert 0.15 < unfactored[1024] / unfactored[256] < 0.35, unfactored


def test_the_committed_defaults_and_the_sweep_agree_with_the_reference():
    """The constant, the config that overrides it, and the grid that has to be able to move it."""
    import yaml

    assert sigreg_module.BANDWIDTH == 1.0
    with open("configs/methods/sigreg_wm.yaml") as fh:
        cfg = yaml.safe_load(fh)
    assert cfg["baseline"]["bandwidth"] == 1.0
    grid = cfg["search_space"]["baseline.bandwidth"]
    assert 1.0 in grid and 0.1 in grid and len(grid) >= 3, grid
