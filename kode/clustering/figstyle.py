"""Shared look of the Task 3 report figures (decisions of member 1, 21 Nov).

- No title inside a figure: the LaTeX caption carries the message.
- Indonesian text and number format: decimal comma, thousands dot (0,106; 118.200).
- Saved straight to kode/laporan/figures/ with the prefix clustering_, so run_all.py always refreshes the report.
- Colours: the validated default palette of the dataviz guide (categorical slots 1-2, blue sequential ramp,
  blue <-> red diverging pair with a grey midpoint).
- Width 6.5 in = the text width of the report (A4, 2.2 cm margins), so 9 pt here prints as 9 pt.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import LAPORAN_FIG  # noqa: E402

WIDTH = 6.5  # inches
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
LIGHT_GREY = "#b9b8b1"  # context points (not a series colour)
DASH = (0, (4, 3))
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#184f95", "#6da7ec", "#f0efec", "#ee8a89", "#b42f2e"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "legend.frameon": False, "lines.linewidth": 2,
})


def num(x, dec=0):
    """Indonesian number: 1234.5 -> '1.234,5'."""
    return f"{x:,.{dec}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x, dec=1):
    """Share as percent: 0.228 -> '22,8%'."""
    return num(100 * x, dec) + "%"


def axis_format(ax, which="y", dec=0, percent=False):
    """Tick labels in Indonesian format."""
    f = FuncFormatter(lambda v, _: pct(v, dec) if percent else num(v, dec))
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(f)


def save(fig, name):
    LAPORAN_FIG.mkdir(parents=True, exist_ok=True)
    path = LAPORAN_FIG / f"clustering_{name}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("saved", path.relative_to(LAPORAN_FIG.parents[2]).as_posix())  # path from the repo root
