"""`tab:robust`'s grid: which (sigma, demonstrations) each printed column is (item M4.1).

`app:tasks` gives pixel Push-T a noise sweep and a demonstration sweep, and `tab:robust`'s caption
gives the two halves -- "Left: success under action noise sigma. Right: success against the number
of end-point-only demonstrations." **Neither half says what the other axis is while it varies its
own**, which is ESC-017 item 2, ruled as **D-59**: the left half runs at 500 demonstrations and the
right half at sigma = 0.

That ruling has a consequence this module exists to make unavoidable. The left half's sigma = 0
column and the right half's 500 column are then **the same configuration**, so the table prints one
number twice and the two printings must agree. That is the table's only internal consistency check
and the reason D-59 was preferred to the "hardest corner" alternative, under which the halves share
no cell at all. `shared_cell` is that configuration, `cells` returns the sweep with it counted
**once**, and `tests/test_pusht_pixel_run.py` fails if the two printed keys ever resolve to
different settings.

D-60: a cell's demonstrations are drawn at that cell's own sigma, which is `RobustCell.sigma` for
both axes -- the right half is at sigma = 0 throughout, so there it is the same thing either way.

D-61: selection uses `N_VAL_DEMONSTRATIONS` held-out demonstrations, the same set in every cell and
never part of `n_demos`. `n_demos` is therefore a count of **training** demonstrations alone, which
is what makes the right half's axis mean what its caption says.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..data.pusht_pixel import N_VAL_DEMONSTRATIONS
from ..envs.pusht_pixel import ACTION_NOISE_LEVELS, DEMO_COUNTS

__all__ = ["LEFT_HALF_DEMOS", "RIGHT_HALF_SIGMA", "RobustCell", "axes_of", "cells", "left_half",
           "metric_key", "metric_suffixes", "right_half", "shared_cell"]

# D-59, in one place each. A ruling that moved either of them changes one line here and every cell
# of the table follows, rather than a value being repeated across the run path and the generator.
LEFT_HALF_DEMOS = 500            # the noise sweep runs at the largest demonstration count
RIGHT_HALF_SIGMA = 0.0           # the demonstration sweep runs noise-free

AXES = ("sigma", "demos")

# The metric every suffixed column is a variant of. `metric_suffixes` subtracts it.
_BARE = "success_rate"


@dataclass(frozen=True)
class RobustCell:
    """One configuration of `tab:robust`: a noise level and a training-demonstration count.

    Frozen and hashable, because `cells` de-duplicates on it: the shared configuration must be
    trained and evaluated **once** and printed twice, not run twice and hoped to agree.
    """

    sigma: float
    n_demos: int

    def __post_init__(self) -> None:
        if self.sigma < 0.0:
            raise ValueError(f"action noise cannot be negative, got {self.sigma}")
        if self.n_demos < 1:
            raise ValueError(f"a cell needs at least one demonstration, got {self.n_demos}")

    @property
    def n_val_demos(self) -> int:
        """D-61: the same held-out set in every cell, never counted in `n_demos`."""
        return N_VAL_DEMONSTRATIONS

    def metric_key(self, axis: str) -> str:
        """The metric name `scripts/make_tables.py` reads this cell under, on one axis."""
        return metric_key(self, axis)

    def overrides(self) -> dict:
        """What `scripts/run.py` needs to put this cell on the command line."""
        return {"task.action_sigma": self.sigma, "task.n_demonstrations": self.n_demos}


def metric_key(cell: RobustCell, axis: str) -> str:
    """`success_rate_sigma0.1` or `success_rate_demos500` -- the printed column's own name.

    The shared cell has a key on **both** axes, which is exactly the redundancy D-59 buys.
    """
    if axis not in AXES:
        raise ValueError(f"axis {axis!r} is not one of {AXES}")
    # NOT `:g`. `scripts/make_tables.py` declares the printed columns as `success_rate_sigma0.0`,
    # and `:g` renders 0.0 as "0", so a `:g` key would miss the column it is meant to fill and the
    # cell would print \TBD with every seed present. `tests/test_pusht_pixel_run.py` asserts these
    # against the table's own declaration rather than against this line.
    if axis == "sigma":
        return f"success_rate_sigma{float(cell.sigma)}"
    return f"success_rate_demos{int(cell.n_demos)}"


def left_half(sigmas=ACTION_NOISE_LEVELS) -> tuple[RobustCell, ...]:
    """The noise sweep, at D-59's 500 demonstrations."""
    return tuple(RobustCell(float(s), LEFT_HALF_DEMOS) for s in sigmas)


def right_half(demos=DEMO_COUNTS) -> tuple[RobustCell, ...]:
    """The demonstration sweep, at D-59's sigma = 0."""
    return tuple(RobustCell(RIGHT_HALF_SIGMA, int(n)) for n in demos)


def shared_cell() -> RobustCell:
    """The one configuration both halves print: sigma = 0 at 500 demonstrations.

    Derived from the two halves rather than written out, so it cannot drift from them.
    """
    both = set(left_half()) & set(right_half())
    if len(both) != 1:
        raise AssertionError(
            f"D-59 exists so that the two halves share exactly one cell; they share {both}. "
            "Either LEFT_HALF_DEMOS left DEMO_COUNTS or RIGHT_HALF_SIGMA left "
            "ACTION_NOISE_LEVELS, and the table's internal consistency check is gone.")
    return both.pop()


def cells() -> tuple[RobustCell, ...]:
    """Every configuration `tab:robust` needs, the shared one counted **once**.

    Left half first, then the right half's remainder, so the order is the table's reading order.
    """
    seen, out = set(), []
    for cell in left_half() + right_half():
        if cell not in seen:
            seen.add(cell)
            out.append(cell)
    return tuple(out)


def axes_of(cell: RobustCell) -> tuple[str, ...]:
    """The axes whose half this cell belongs to, in `AXES` order.

    **This is the whole of why a run cannot simply emit both keys.** A left-half cell at
    sigma = 0.1 sits at 500 demonstrations, so naming it `success_rate_demos500` would file a
    noisy run under the demonstration sweep's noise-free column -- the run would succeed and only
    the caption would be wrong, which is the failure `_pixel_splits` already refuses to allow by
    defaulting an axis. Membership is read off `left_half()` and `right_half()` rather than from
    the cell's own values, so a change to D-59 moves it without touching this function.

    The shared cell is in both halves and so carries two keys, which is the redundancy D-59 buys.
    A cell outside the pre-registered grid belongs to neither half and gets no key at all.
    """
    halves = {"sigma": left_half(), "demos": right_half()}
    return tuple(axis for axis in AXES if cell in halves[axis])


def metric_suffixes(cell: RobustCell) -> tuple[str, ...]:
    """What `pusht_pixel_metrics(outcome, suffix=...)` must be called with for this cell.

    Derived from `metric_key` by removing the prefix the bare metric already carries, so the
    suffix and the column name cannot drift apart: if `metric_key` ever stops agreeing with
    `success_rate` + suffix, this raises instead of silently producing a key no column reads.
    """
    out = []
    for axis in axes_of(cell):
        key = metric_key(cell, axis)
        if not key.startswith(_BARE):
            raise AssertionError(
                f"metric_key gave {key!r}, which does not extend {_BARE!r}; a suffix cannot be "
                "derived from it and scripts/run.py would write a key no column of tab:robust "
                "reads. Change this module and tests/test_pusht_pixel_run.py together.")
        out.append(key[len(_BARE):])
    return tuple(out)
