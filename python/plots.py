"""IPython figure formatting for AXON. Output stays ordinary notebook PNG."""

import math

import matplotlib as mpl
from cycler import cycler
from IPython.core.pylabtools import retina_figure
from matplotlib.figure import Figure
from matplotlib_inline.backend_inline import InlineBackend

EMBER = {
    "canvas": "#101015",
    "text": "#e8e7ef",
    "grid": "#494650",
    "series": ["#ff812f", "#c69bfc", "#5bd6ba", "#69b8ff", "#ff708b", "#e8d064"],
}
BASE = mpl.rcParams.copy()


def style(palette):
    if not palette:
        return
    bg, fg, grid = (palette[k] for k in ("canvas", "text", "grid"))
    mpl.rcParams.update(
        {
            "figure.figsize": (9.6, 4.1),
            "figure.dpi": 100,
            "figure.facecolor": bg,
            "figure.edgecolor": bg,
            "axes.facecolor": bg,
            "axes.edgecolor": grid,
            "axes.labelcolor": fg,
            "axes.titleweight": "semibold",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": cycler(color=palette["series"]),
            "text.color": fg,
            "xtick.color": fg,
            "ytick.color": fg,
            "grid.color": grid,
            "grid.linestyle": ":",
            "grid.linewidth": 0.8,
            "legend.facecolor": bg,
            "legend.edgecolor": grid,
            "legend.framealpha": 0.9,
            "lines.linewidth": 1.9,
            "image.cmap": "magma",
            "savefig.facecolor": "auto",
            "font.size": 11,
        }
    )


def render(fig):
    # Read the final draw, after Matplotlib has applied tight cropping and DPI.
    axes = []

    def capture(event):
        axes.clear()
        for ax in fig.axes[:32]:
            if not ax.get_visible() or ax.name != "rectilinear":
                continue
            scales = [ax.get_xscale(), ax.get_yscale()]
            if any(scale not in ("linear", "log") for scale in scales):
                continue
            bounds = [
                float(n) for n in (*ax.bbox.extents, *ax.get_xlim(), *ax.get_ylim())
            ]
            if all(map(math.isfinite, bounds)):
                axes.append(
                    {
                        "bounds": bounds,
                        "log": [s == "log" for s in scales],
                        "labels": [
                            ax.get_xlabel()[:48] or "x",
                            ax.get_ylabel()[:48] or "y",
                        ],
                    }
                )

    canvas = fig.canvas
    cid = canvas.mpl_connect("draw_event", capture)
    try:
        result = retina_figure(fig, **InlineBackend.instance().print_figure_kwargs)
    finally:
        canvas.mpl_disconnect(cid)
    if result is None:
        return None
    png, metadata = result
    metadata["axon_axes"] = axes
    return png, metadata


def configure(shell, palette):
    # Do not restyle every run. A user's rcParams and sns.set_theme() persist.
    mpl.rcParams.update(BASE)
    style(EMBER if palette == "ember" else palette)
    shell.display_formatter.formatters["image/png"].for_type(Figure, render)
