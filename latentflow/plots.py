"""Figure style for the paper's figures (item M4.4a).

One module so that E5, E6 and E8 cannot drift into three different-looking figures, and so the
palette is declared once with its validation recorded beside it.

**The palette is validated, not chosen by eye.** These four are Okabe--Ito's blue, bluish green,
vermillion and reddish purple, checked against the six-check procedure (OKLab Delta E x 100,
Machado--Oliveira--Fernandes severity-1.0 CVD simulation, WCAG contrast against a white surface).
Measured, on 2026-12-15:

| colour | OKLCH L | C | contrast vs white |
|---|---|---|---|
| `#0072B2` blue | 0.532 | 0.131 | 5.19:1 |
| `#009E73` green | 0.620 | 0.130 | 3.42:1 |
| `#D55E00` vermillion | 0.621 | 0.170 | 3.87:1 |
| `#CC79A7` purple | 0.679 | 0.118 | 3.06:1 |

All four sit inside the lightness band [0.43, 0.78], clear the 0.10 chroma floor, and clear 3:1
contrast against white. Every **adjacent** pair in this order clears the CVD target of 8:
blue/green 18.0, green/vermillion 11.2, vermillion/purple 16.0. One non-adjacent pair, green versus
purple, is 7.6 -- inside the 6--8 band that is admissible only with a secondary encoding, which is
why **the order matters and why every series also gets its own marker and dash pattern.** Identity
is never carried by colour alone here: a reader seeing the figure in greyscale, in print, or with a
colour vision deficiency still has the marker and the dash.

Two rules worth stating because they are easy to break in matplotlib and both are wrong when broken:

* **Hues are assigned in this fixed order and never cycled.** A fifth series is not a fifth hue; it
  is a second panel. `series_style` raises rather than wrap around.
* **No twin axes, ever.** Two measures on two scales in one frame is the most common chart mistake
  and it makes the crossing point an artefact of the axis limits. E6 reports cost and success rate,
  and E8 the Lipschitz estimate and gradient norms; each gets **two panels**, not two y-axes.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Sequence

__all__ = [
    "BOUND_STYLE",
    "DASHES",
    "GREY",
    "MARKERS",
    "PALETTE",
    "SERIES_LIMIT",
    "apply_style",
    "new_figure",
    "save_figure",
    "series_style",
]

# The fixed order. Do not reorder without re-running the adjacent-pair CVD check in the docstring.
PALETTE = ("#0072B2", "#009E73", "#D55E00", "#CC79A7")
MARKERS = ("o", "s", "^", "D")
DASHES = ((), (4, 1.5), (1.5, 1.5), (5, 1.5, 1, 1.5))
SERIES_LIMIT = len(PALETTE)

# Text and reference ink. A bound or a reference level is not a series: it is neutral and dashed, so
# it never competes with the data for a hue.
GREY = "#4D4D4D"
BOUND_STYLE = {"color": GREY, "linestyle": (0, (6, 2)), "linewidth": 1.4, "zorder": 1}


def apply_style() -> None:
    """rcParams for a figure that goes into a two-column paper.

    Recessive grid and spines, text in ink rather than in a series colour, and a font size that is
    legible at the width a paper column actually gives a figure.
    """
    import matplotlib

    matplotlib.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": GREY,
        "axes.labelcolor": "#1A1A1A",
        "text.color": "#1A1A1A",
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,
    })


def series_style(index: int) -> dict:
    """Colour, marker and dash for series `index`, in the fixed order.

    Raises past the fourth series rather than cycling: a cycled hue means two series share a colour,
    which is the one failure a reader cannot detect from the figure.
    """
    i = int(index)
    if not 0 <= i < SERIES_LIMIT:
        raise ValueError(
            f"series {i}: this palette carries {SERIES_LIMIT} series in a fixed order and does not "
            f"cycle. A fifth series is a second panel, small multiples, or a merged 'other' row -- "
            f"never a generated hue.")
    style = {"color": PALETTE[i], "marker": MARKERS[i]}
    if DASHES[i]:
        style["dashes"] = DASHES[i]
    return style


def new_figure(ncols: int = 1, nrows: int = 1, width: float = 3.4, height: float = 2.6):
    """A figure sized for a paper column. `width` is per column, in inches."""
    import matplotlib.pyplot as plt

    apply_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * ncols, height * nrows),
                             squeeze=False)
    return fig, axes


def save_figure(fig, path, formats: Sequence[str] = ("pdf", "png")) -> list:
    """Write the figure once per format, next to each other, and return the paths written."""
    from pathlib import Path

    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        p = base.with_suffix(f".{fmt}")
        fig.savefig(p, format=fmt)
        out.append(p)
    return out
