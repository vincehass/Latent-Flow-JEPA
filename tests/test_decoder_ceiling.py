"""D-66 (instruction 027 §2): the exact best linear read-out of a trained code.

What is worth pinning here is not the arithmetic of `lstsq` but the three properties that make the
number a *ceiling for `D`* rather than merely a regression score:

1. it is the **maximum** of the quantity the run reports, so no fitted `D` can beat it;
2. it is fitted **without an intercept**, because `D` is `nn.Linear(..., bias=False)` -- a ceiling
   fitted with a bias would not bound `D`;
3. it uses `latent_health`'s own R² definition, so it is comparable to the 0.5 floor at all
   (instruction 022 §5).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.decoder_ceiling import exact_linear_r2


def _problem(seed: int = 0, n: int = 400, d: int = 16, g: int = 40, noise: float = 0.4):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(n, d))
    w = rng.normal(size=(d, g))
    x = y @ w + noise * rng.normal(size=(n, g))
    return y, x


def _r2(x, pred):
    """`latent_health`'s `r2_of`, written out so the test does not depend on the thing it checks."""
    ss_tot = float(((x - x.mean(axis=0, keepdims=True)) ** 2).sum())
    return 1.0 - float(((x - pred) ** 2).sum()) / ss_tot


def test_the_closed_form_beats_every_perturbation_of_itself():
    """Property 1, the one the whole measurement rests on: it is the maximum, not just a good fit."""
    y, x = _problem()
    best, w = exact_linear_r2(y, x)
    rng = np.random.default_rng(1)
    for scale in (0.01, 0.1, 1.0):
        for _ in range(40):
            other = w + scale * rng.normal(size=w.shape)
            assert _r2(x, y @ other) <= best + 1e-12, (
                f"a perturbed W beat the closed form at scale {scale}: it is not the optimum")


def test_it_beats_a_decoder_fitted_by_gradient_descent():
    """The concrete case: SGD on the same objective cannot exceed it, which is why it bounds `D`."""
    torch = pytest.importorskip("torch")
    y, x = _problem()
    best, _ = exact_linear_r2(y, x)
    yt = torch.tensor(y, dtype=torch.float64)
    xt = torch.tensor(x, dtype=torch.float64)
    dec = torch.nn.Linear(y.shape[1], x.shape[1], bias=False).double()
    opt = torch.optim.Adam(dec.parameters(), lr=0.05)
    for _ in range(2000):
        opt.zero_grad()
        loss = ((xt - dec(yt)) ** 2).sum()
        loss.backward()
        opt.step()
    fitted = _r2(x, dec(yt).detach().numpy())
    assert fitted <= best + 1e-9, "gradient descent exceeded the closed-form optimum"
    # And it should get close, or the test is passing for the wrong reason (a broken optimiser).
    assert fitted > best - 0.05, f"SGD reached {fitted:.4f} against the optimum {best:.4f}"


def test_the_r2_matches_latent_healths_definition():
    """Property 3: the same `1 - SS_res/SS_tot` about `x`'s own per-gene mean."""
    y, x = _problem(seed=3)
    best, w = exact_linear_r2(y, x)
    assert best == pytest.approx(_r2(x, y @ w), abs=1e-12)


def test_no_intercept_is_fitted_because_D_has_no_bias():
    """Property 2. With `x` shifted off its own mean, an intercept would recover the shift.

    `D` cannot, so the ceiling must not either -- otherwise it would bound a decoder we do not have.
    """
    y, x = _problem(seed=4)
    shifted = x + 25.0                       # a large constant an intercept would absorb
    plain, _ = exact_linear_r2(y, x)
    moved, _ = exact_linear_r2(y, shifted)
    assert moved < plain - 0.05, (
        "shifting x off its mean did not hurt the fit, so an intercept is being fitted somewhere; "
        "that would make the number a ceiling for a decoder with a bias, which D is not")


def test_a_rank_deficient_code_does_not_crash_and_is_bounded_by_its_rank():
    """A collapsed code (η = 0.1's territory) must still return a number, not raise."""
    rng = np.random.default_rng(5)
    base = rng.normal(size=(300, 3))
    y = np.hstack([base, base @ rng.normal(size=(3, 13))])   # 16 columns, rank 3
    x = base @ rng.normal(size=(3, 20)) + 0.1 * rng.normal(size=(300, 20))
    r2, w = exact_linear_r2(y, x)
    assert np.isfinite(r2) and w.shape == (16, 20)
    assert r2 <= 1.0 + 1e-12


def test_a_zero_variance_target_is_reported_rather_than_dividing_by_zero():
    y, _ = _problem(seed=6)
    x = np.ones((y.shape[0], 5))
    r2, w = exact_linear_r2(y, x)
    assert np.isnan(r2), "a target with no variance has no R²; it must not divide by zero"
    assert w.shape == (y.shape[1], 5)


def test_the_script_skips_a_missing_checkpoint_rather_than_retraining(tmp_path, capsys):
    """Instruction 027 §2: a re-score, not a retrain. A missing checkpoint must not train one."""
    import json

    from scripts.decoder_ceiling import main
    rec = tmp_path / "seed_107.json"
    rec.write_text(json.dumps({
        "seed": 107, "method": "world_model", "metrics": {"val_decoder_r2": 0.28},
        "config": {"task": {"n_genes": 500, "horizon": 5}, "world_model": {}},
        "extra": {"world_model_cache": {"key": "0" * 32, "root": str(tmp_path / "nowhere")}},
    }))
    code = main(["--data-root", str(tmp_path), "--record", str(rec), "--no-write"])
    assert code == 3, "a missing checkpoint should exit 3, not train a world model"
    assert "re-score" in capsys.readouterr().out


def test_a_record_with_no_cache_key_is_reported_rather_than_guessed(tmp_path, capsys):
    import json

    from scripts.decoder_ceiling import main
    rec = tmp_path / "seed_107.json"
    rec.write_text(json.dumps({
        "seed": 107, "method": "world_model", "metrics": {"val_decoder_r2": 0.28},
        "config": {"task": {"n_genes": 500, "horizon": 5}, "world_model": {}},
        "extra": {},
    }))
    assert main(["--data-root", str(tmp_path), "--record", str(rec), "--no-write"]) == 2
    assert "no world_model_cache key" in capsys.readouterr().out
