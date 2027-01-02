"""The training curve, the epoch axis and the centred spectrum: what every run must write down.

These guard a defect that destroys evidence rather than producing a wrong number, which is why they
are worth more than their size. `scripts/run.py` wrote `wm_out["history"][-5:]` at five separate
record sites: the loop appends a row every step with sixteen fields and five survived, so all 221
records in the corpus that carry a history carry exactly five rows of a twenty-thousand-step run.
Every training-curve figure was computed and discarded on the last line, and it cannot be
back-filled, because reconstructing it needs the intermediate models and they are gone.
"""
from __future__ import annotations

import numpy as np
import pytest

from latentflow.eval.metrics import centered_singular_spectrum, effective_rank
from latentflow.models.train import subsample_history


def _h(n, **extra):
    return [{"step": i, "total": 1.0 / (i + 1), "epoch": i // 8, **extra} for i in range(n)]


def test_the_curve_keeps_the_first_and_last_step_whatever_the_stride() -> None:
    """A curve missing its start cannot show a collapse that happened immediately.

    Which is the collapse we have: our latents fail early, so a figure beginning at step 1,000 would
    omit the event. And the last entry is how F-17 says to read the EXECUTED budget, which
    `config.train.steps` gets wrong in 109 of 209 records, so dropping it would break an instrument
    this field is meant to support rather than replace.
    """
    for every in (1, 7, 25, 100, 10_000):
        curve = subsample_history(_h(500), every=every)
        assert curve[0]["step"] == 0, f"stride {every} dropped the first step"
        assert curve[-1]["step"] == 499, f"stride {every} dropped the last step"


def test_every_health_row_survives_the_thinning() -> None:
    """Taking a diagnostic every 200 steps and then keeping every 25th ROW would drop most of them.

    The gaps in the resulting rank curve would look like the measurement and would be the sampler.
    """
    hist = _h(1000)
    for i, e in enumerate(hist):
        if i % 200 == 0:
            e["h_effective_rank"] = 12.5
    curve = subsample_history(hist, every=77)          # a stride coprime with 200, deliberately
    kept = [e["step"] for e in curve if "h_effective_rank" in e]
    assert kept == [0, 200, 400, 600, 800], f"health rows were thinned: kept {kept}"


def test_the_curve_is_a_real_reduction_and_not_the_whole_history() -> None:
    """The other half of the claim: if it kept everything, the record would carry 20,000 rows."""
    curve = subsample_history(_h(20_000), every=25)
    assert 800 <= len(curve) <= 802, len(curve)


def test_a_zero_stride_is_refused_rather_than_returning_nothing() -> None:
    with pytest.raises(ValueError, match="every must be positive"):
        subsample_history(_h(10), every=0)


def test_an_empty_history_is_empty_and_not_an_error() -> None:
    assert subsample_history([], every=25) == []


def test_the_spectrum_separates_two_latents_the_rank_reads_alike() -> None:
    """The reason to record 128 floats instead of one: the statistic cannot tell these apart.

    Not asserted as "the ranks are equal" -- they are close, not equal -- but as the thing that
    matters: the rank gap is small while the spectrum gap is total.
    """
    rng = np.random.default_rng(0)
    spread = rng.normal(size=(512, 16))
    concentrated = rng.normal(size=(512, 3)) @ rng.normal(size=(3, 16))
    top3_spread = sum(centered_singular_spectrum(spread)[:3])
    top3_conc = sum(centered_singular_spectrum(concentrated)[:3])
    assert top3_conc > 0.99, top3_conc
    assert top3_spread < 0.6, top3_spread
    assert top3_conc - top3_spread > 0.4


def test_the_spectrum_is_blind_to_the_shared_component_the_rank_is_not() -> None:
    """Centring is the whole point (F-29), so a test has to show the uncentered reading moving."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=(512, 16))
    before = centered_singular_spectrum(z)
    after = centered_singular_spectrum(z + 50.0)
    assert np.allclose(before, after, atol=1e-9), "centring failed: an offset moved the spectrum"
    assert abs(effective_rank(z) - effective_rank(z + 50.0)) > 1.0, (
        "positive control: the UNCENTERED rank must move under the same offset, or this test is "
        "not demonstrating that centring does anything")


def test_the_spectrum_sums_to_one_and_is_ordered() -> None:
    s = centered_singular_spectrum(np.random.default_rng(2).normal(size=(256, 32)))
    assert len(s) == 32
    assert abs(sum(s) - 1.0) < 1e-9
    assert all(a >= b - 1e-12 for a, b in zip(s, s[1:])), "singular values are not descending"


def test_one_sample_is_refused_rather_than_read_as_total_collapse() -> None:
    with pytest.raises(ValueError, match="at least two samples"):
        centered_singular_spectrum(np.zeros((1, 8)))


def test_turning_the_diagnostics_on_does_not_move_the_model() -> None:
    """The property that makes `health_every` and `eval_every` safe as DEFAULTS rather than flags.

    Both were changed from off to on for every future run, so the thing to establish is not that
    they are cheap -- measured at about 2 % of a 1,000-step run, inside the noise -- but that a run
    with them on is the same run. If `latent_health` drew from the training generator, or left the
    model in eval mode, or consumed global RNG, every record written from here on would be
    incomparable with the corpus and nothing would say so.
    """
    import sys
    from pathlib import Path

    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_data_and_wm_training as T

    from latentflow.models.train import WMTrainConfig, train_world_model

    train, val = T.learnable(256, 0), T.learnable(128, 1, start=256)

    def fit(health_every: int, eval_every: int):
        torch.manual_seed(0)
        model = T._tiny_model()
        train_world_model(model, train,
                          WMTrainConfig(steps=60, batch_size=64, health_every=health_every,
                                        eval_every=eval_every),
                          val_data=val, generator=torch.Generator().manual_seed(0))
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    off, on = fit(0, 0), fit(10, 10)
    assert torch.equal(off, on), (
        "the diagnostics perturbed training: max difference "
        f"{(off - on).abs().max().item():.3e}. A run with them on must be the same run.")


def test_the_curve_function_is_importable_where_it_is_called() -> None:
    """THE TEST THAT WAS MISSING, and the reason every run crashed for half an hour.

    `subsample_history` was called at five sites in `scripts/run.py` and imported at none, so every
    run died with `NameError` on the last line of its own record writer -- in the same places the
    truncation it replaced used to sit. The requester's machine was restarted onto that branch and
    stopped immediately.

    **Every test in this file passed throughout**, because they import the function from
    `latentflow.models.train` directly and never invoke the command line. The unit tests exercised
    the function; nothing exercised the CALLER. Only `tests/test_run_end_to_end.py`, which runs the
    real command, caught it.

    So this asserts the import rather than the behaviour: cheap, and it fails in the one second it
    takes rather than the six minutes a real run needs.
    """
    import ast
    import builtins
    from pathlib import Path

    run_py = Path(__file__).resolve().parents[1] / "scripts" / "run.py"
    tree = ast.parse(run_py.read_text())

    called = {n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    bound = set(dir(builtins))
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            bound |= {a.asname or a.name.split(".")[0] for a in n.names}
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
            bound |= {a.arg for a in n.args.args + n.args.kwonlyargs} if hasattr(n, "args") else set()
        elif isinstance(n, ast.Assign):
            # TARGETS ONLY. Walking the whole node swept in every name on the right-hand side, so
            # `{"wm_history": subsample_history(...)}` assigned to `extra` marked `subsample_history`
            # as bound BY ITS OWN CALL -- and the guard passed with the import removed, which is the
            # fault it exists to catch. Caught by sabotaging it rather than by reading it.
            for t in n.targets:
                bound |= {x.id for x in ast.walk(t) if isinstance(x, ast.Name)}
        elif isinstance(n, (ast.For, ast.comprehension, ast.withitem, ast.AnnAssign, ast.NamedExpr)):
            tgt = getattr(n, "target", None) or getattr(n, "optional_vars", None)
            if tgt is not None:
                bound |= {t.id for t in ast.walk(tgt) if isinstance(t, ast.Name)}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)

    missing = sorted(called - bound)
    assert not missing, (
        f"scripts/run.py calls these names without importing or defining them: {missing}. "
        "Every run crashes at the first such call.")


def test_both_vector_diagnostics_reach_every_record_site() -> None:
    """The second half of the same fault, and the review's prescription was right about the fault.

    The spectrum was spelled as a one-off at ONE of five record sites -- the quantity added tonight
    BECAUSE quantities were being computed and thrown away. `val_per_dim_std` had been the same way
    for a month and nobody had noticed.

    It could NOT go where the review asked, through `_collapse_metrics`: that feeds `metrics`, and
    `test_run_end_to_end.py:95` pins every metric to a scalar, so a 128-float vector put there turns
    a full run red. Only running the real command said so. Hence `_collapse_vectors`, its sibling
    for `extra`, asserted here to be used wherever the curve is.
    """
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "scripts" / "run.py").read_text()
    code = [ln for ln in text.splitlines() if not ln.strip().startswith("#")]
    curve_sites = sum(1 for ln in code if '"wm_history": subsample_history(' in ln)
    vector_sites = sum(1 for ln in code if "**_collapse_vectors(" in ln)
    assert curve_sites >= 5, f"only {curve_sites} curve sites found; the layout changed"
    assert vector_sites == curve_sites, (
        f"{curve_sites} record sites write the curve but {vector_sites} write the vector "
        "diagnostics: the rest compute the spectrum and the per-dimension std and discard both")
    # As a dict KEY, which is the thing that can be duplicated; the name also appears in prose.
    spelled = sum(1 for ln in code if '"val_centered_singular_spectrum":' in ln)
    assert spelled == 1, (
        f'"val_centered_singular_spectrum" is written as a dict key {spelled} times; it belongs in '
        "_collapse_vectors and nowhere else, which is the whole point of that function")
