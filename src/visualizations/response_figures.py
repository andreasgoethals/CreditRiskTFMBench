"""New figures for the response to the reviewers, in the colors and type of the paper.

Every plot is drawn at its printed width, so font sizes are the sizes on the page.
Titles stay out of the figures, as the journal asks. The captions are in
``src.utils.paper_figures.RESPONSES``.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator

from src.data.dataset_names import display_name as dataset_name
from src.methods.method_names import display_name
from src.utils.exposure_curves import DATASET, METHODS
from src.visualizations.experiment_plots import FOUNDATION_LABEL_COLOR, METHOD_SHADES, apply_style

WIDTH = 6.5  # Text width of the letter in inches.
METRIC = {"pd": "AUC", "lgd": "R2"}
LABEL = {"AUC": "AUC", "R2": "$R^2$"}
INK, MUTED, GRID = "#222222", "#6B7280", "#E6E6E6"
UNDER, OVER = "#D55E00", "#0072B2"
CHECKPOINTS = {"tabpfn_v2": "#5B7FD6", "tabpfn_real": "#8C1D5B"}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 8,
    "axes.edgecolor": "#9CA3AF",
    "axes.linewidth": 0.7,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 1,
    "axes.axisbelow": True,
    "mathtext.fontset": "custom",
    "mathtext.it": "Arial:italic",
    "mathtext.rm": "Arial",
}


def use_response_style():
    apply_style(STYLE)
    plt.rcParams.update(STYLE)


def short_name(dataset):
    return dataset_name(dataset).removesuffix(" (PD)").removesuffix(" (LGD)")


def _panel_title(ax, text):
    ax.set_title(text, loc="left", fontweight="bold", pad=5, color=INK)


def _clean(ax, grid="both"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    ax.grid(True, axis=grid, which="major")
    ax.tick_params(length=0, pad=3)


# ---------------------------------------------------------------------------
#  Portfolio bias
# ---------------------------------------------------------------------------

def plot_portfolio_bias(bias, original):
    """One dot per portfolio, with the mean signed bias as a vertical bar."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), layout="constrained")
    fig.get_layout_engine().set(wspace=0.05)
    for ax, (task, panel) in zip(axes, bias.items(), strict=True):
        count = len(next(iter(panel.values())))
        ax.axvline(0, color="#6B7280", lw=0.9, zorder=1)
        ticks = []
        for y, (method, values) in enumerate(panel.items()):
            values = np.sort(np.asarray(values, dtype=float))
            offsets = np.where(np.arange(len(values)) % 2, 0.13, -0.13)
            colors = [UNDER if v > 0 else OVER for v in values]
            ax.scatter(values, y + offsets, s=17, c=colors, edgecolor="white", lw=0.4, alpha=0.85, zorder=3)
            ax.plot([values.mean()] * 2, [y - 0.33, y + 0.33], color=INK, lw=2, zorder=4, solid_capstyle="butt")
            ticks.append(display_name(method) + ("*" if method in original else ""))
        ax.set_yticks(range(len(ticks)), ticks)
        for tick in ax.get_yticklabels():
            tick.set(color=FOUNDATION_LABEL_COLOR, fontweight="bold")
        ax.set_ylim(len(ticks) - 0.45, -0.55)
        extent = 1.12 * max(np.abs(v).max() for v in panel.values())
        ax.set_xlim(-extent, extent)
        _clean(ax, "x")
        ax.axhline(1.5, color="#9CA3AF", lw=0.6, ls=(0, (3, 3)))
        ax.xaxis.set_major_locator(MaxNLocator(5, symmetric=True, integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}".replace("-", "−") if v else "0"))
        _panel_title(ax, f"{task.upper()} · {count} portfolios")
        ax.set_xlabel("Observed − predicted (percentage points)")
    handles = [
        Line2D([], [], marker="o", ls="none", color=OVER, mec="white", ms=5.5, label="Overprediction"),
        Line2D([], [], marker="o", ls="none", color=UNDER, mec="white", ms=5.5, label="Underprediction"),
        Line2D([], [], color=INK, lw=2, label="Mean across portfolios"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    return fig


# ---------------------------------------------------------------------------
#  Real-TabPFN and exposure
# ---------------------------------------------------------------------------

def plot_checkpoint_gain(gain, highlighted):
    """AUC gain from continued pretraining on real data, one row per PD dataset."""
    gain = gain.sort_values()
    others = gain.drop(highlighted).mean()
    fig, ax = plt.subplots(figsize=(WIDTH * 0.80, 2.75), layout="constrained")
    for y, (dataset, value) in enumerate(gain.items()):
        chosen = dataset == highlighted
        color = CHECKPOINTS["tabpfn_real"] if chosen else "#9DB2BF"
        ax.barh(y, value, height=0.62, color=color, zorder=3)
        ax.text(value + (0.0002 if value >= 0 else -0.0002), y, f"{value:+.4f}".replace("-", "−"), va="center",
                ha="left" if value >= 0 else "right", fontsize=7, fontweight="bold" if chosen else "normal",
                color=color if chosen else INK, zorder=5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6})
    ax.axvline(0, color="#6B7280", lw=0.8, zorder=4)
    ax.axvline(others, color=INK, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(others + 0.0003, -0.05, f"Mean of the other {len(gain) - 1}: {others:+.4f}", fontsize=7.5, va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=6)
    ax.set_yticks(range(len(gain)), [short_name(d) for d in gain.index])
    tick = ax.get_yticklabels()[gain.index.get_loc(highlighted)]
    tick.set(color=CHECKPOINTS["tabpfn_real"], fontweight="bold")
    ax.set_xlim(min(0, gain.min() * 1.3), gain.max() * 1.14)
    ax.set_ylim(-0.7, len(gain) - 0.4)
    _clean(ax, "x")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.3f}".replace("-", "−") if abs(v) > 1e-9 else "0"))
    ax.set_xlabel("AUC of Real-TabPFN − AUC of TabPFNv2")
    return fig


def exposure_scores(files, planned):
    """Read one AUC per fit and require the complete paired design."""
    expected = set(planned)
    if not expected or set(files) != set(METHODS):
        raise ValueError("Both checkpoints and a nonempty plan are required.")
    rows = []
    manifests = set()
    for method, path in files.items():
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            for (metadata,) in db.execute("SELECT metadata FROM fits"):
                fit = json.loads(metadata)
                if fit["method"] != method or fit["dataset"] != DATASET or fit["task"] != "pd":
                    raise ValueError(f"Unexpected checkpoint or dataset in {path}.")
                if fit["test_rows"] != 6000 or not 0 <= fit["metrics"]["AUC"] <= 1:
                    raise ValueError(f"Invalid test size or AUC for {method}.")
                manifests.add(fit["manifest_sha256"])
                rows.append((method, fit["outer_fold"], fit["draw"], fit["context_rows"], fit["test_rows"],
                             fit["metrics"]["AUC"]))
    frame = pd.DataFrame(rows, columns=["method", "fold", "draw", "rows", "test_rows", "auc"])
    keys = ["fold", "draw", "rows"]
    if frame.duplicated(["method", *keys]).any():
        raise ValueError("Duplicate fits in the learning curves.")
    for method in METHODS:
        part = frame.loc[frame["method"] == method, keys]
        if set(part.itertuples(index=False, name=None)) != expected:
            raise ValueError(f"{method} does not cover the planned fits.")
    if len(manifests) != 1:
        raise ValueError("The paired fits use different row plans.")
    return frame


def exposure_curves(frame):
    """Average the draws within a fold. Return fold curves with training size as index."""
    return frame.groupby(["rows", "fold", "method"]).auc.mean().unstack(["method", "fold"])


def head_start_gain(curve, extra):
    """AUC gain of a model from ``extra`` more labels, read from its own mean curve.

    Sizes between two measured ones use linear interpolation on the logarithm of the size.
    """
    sizes = curve.index.to_numpy(dtype=float)
    reach = sizes[sizes + extra <= sizes[-1]]
    later = np.interp(np.log(reach + extra), np.log(sizes), curve.to_numpy())
    return pd.Series(later - curve.loc[reach.astype(int)].to_numpy(), index=reach.astype(int))


def plot_exposure(curves, extra):
    """Learning curves (left) and the paired gain against a known head start (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.85), layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)
    for method, color in CHECKPOINTS.items():
        folds = curves[method]
        left.fill_between(folds.index, folds.min(axis=1), folds.max(axis=1), color=color, alpha=0.13, lw=0)
        left.plot(folds.index, folds.mean(axis=1), color=color, lw=1.8, label=display_name(method))
    left.set_ylabel("Mean AUC")
    _panel_title(left, "A   Learning curves on Vehicle Loan")

    gap = curves["tabpfn_real"] - curves["tabpfn_v2"]
    color = CHECKPOINTS["tabpfn_real"]
    right.axhline(0, color="#6B7280", lw=0.9, zorder=1)
    right.fill_between(gap.index, gap.min(axis=1), gap.max(axis=1), color=color, alpha=0.13, lw=0)
    right.plot(gap.index, gap.mean(axis=1), color=color, lw=1.8, label="Real-TabPFN")
    reference = head_start_gain(curves["tabpfn_v2"].mean(axis=1), extra)
    right.plot(reference.index, reference, color=INK, lw=1.4, ls=(0, (4, 2)), label=f"{extra} extra labels")
    right.set_ylabel("AUC gain over TabPFNv2")
    _panel_title(right, "B   Gain at the same training size")
    right.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.3f}".replace("-", "−") if abs(v) > 1e-9 else "0"))
    ticks = [50, 100, 200, 400, 800, 1600, 3200, int(curves.index[-1])]
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlim(47, curves.index[-1] * 1.05)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.set_xlabel("Labeled training observations (log scale)")
        _clean(ax)
    left.legend(loc="lower right", frameon=False, handlelength=1.6)
    right.legend(loc="upper right", frameon=False, handlelength=1.9)
    return fig, gap, reference


# ---------------------------------------------------------------------------
#  Paired gains
# ---------------------------------------------------------------------------

def plot_paired_gains(gains):
    """Difference with tuned CatBoost on each dataset, for the old and new leader."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15), layout="constrained")
    fig.get_layout_engine().set(wspace=0.05)
    look = {"tabpfn_v3": ("#8FA3B8", "D", 4.6), "causilo": (METHOD_SHADES["causilo"], "o", 6)}
    for ax, (task, table) in zip(axes, gains.items(), strict=True):
        table = table.sort_values("causilo")
        digits = 3 if task == "pd" else 2
        ax.axvline(0, color="#6B7280", lw=0.9, zorder=1)
        for y, (_, row) in enumerate(table.iterrows()):
            ax.plot([row.tabpfn_v3, row.causilo], [y, y], color="#CBD5E1", lw=1.6, zorder=2)
        for method, (color, marker, size) in look.items():
            ax.plot(table[method], range(len(table)), ls="none", marker=marker, color=color, ms=size,
                    mec="white", mew=0.5, zorder=4)
            ax.axvline(table[method].mean(), color=color, lw=1.1, ls=(0, (4, 3)), zorder=1)
        ax.set_yticks(range(len(table)), [short_name(d) for d in table.index])
        ax.set_ylim(-0.6, len(table) - 0.4)
        _clean(ax, "x")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _, d=digits: f"{v:+.{d}f}".replace("-", "−") if abs(v) > 1e-9 else "0"))
        _panel_title(ax, f"{task.upper()} · {len(table)} datasets")
        ax.set_xlabel(f"{LABEL[METRIC[task]]} gain over tuned CatBoost")
    handles = [Line2D([], [], marker=m, ls="none", color=c, ms=s, mec="white", label=display_name(k))
               for k, (c, m, s) in reversed(look.items())]
    handles.append(Line2D([], [], color=MUTED, lw=1.1, ls=(0, (4, 3)), label="Mean across datasets"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    return fig
