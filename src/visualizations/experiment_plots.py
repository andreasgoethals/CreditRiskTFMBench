"""Shared plotting helpers for the Experiment notebooks.

Each ``notebooks/Experiment*.ipynb`` reduces to ``df = load_summary(...)``
followed by ``plot_xxx(df, ...)`` calls -- all the figure logic lives here.
:func:`load_summary` reads the per-fold / per-method CSVs produced by
:func:`src.utils.result_summary.summarize_to_csv`; the plot helpers cover
metric heatmaps, rankings, box plots, rank matrices, learning / imbalance
curves, the HPO-effect bars and the cost/quality scatter (see ``__all__``).

A plot helper saves a PDF only when the caller passes ``out_dir`` (the
notebooks pass an experiment-specific figure path), returning the saved path or
``None``. Any extension is normalised to ``.pdf``. The figure is also
rendered inline -- a PNG pushed through ``IPython.display.Image`` via
``rendering.display_inline`` -- then closed
to keep memory in check across long notebook loops. Dependencies are kept
light (numpy / pandas / seaborn / matplotlib) so the notebooks run offline
once the CSV summaries exist.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import textwrap
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import matplotlib
import yaml

from src.utils.paths import analysis_results_root, experiment_results_dir
from src.utils.paths import summary_dir as notebook_summary_dir
from src.utils.releases import published, result_paths

# Pin the non-interactive Agg backend so the module imports cleanly
# under SLURM (no ``$DISPLAY``), CI (no Tk), and Jupyter alike. Figures
# are rendered inline by encoding a PNG into memory and pushing it
# through ``IPython.display.Image`` -- see ``_save`` below.
matplotlib.use("Agg", force=False)
import contextlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# Dataset naming + ordering: the single source of truth (see the module docstring
# of src/data/dataset_registry.py). Proprietary datasets are anonymised here,
# and EVERY dataset axis / legend / header is ordered by ``_ds_sort_key``
# (public first, alphabetical; proprietary last) -- never by slug, which would
# reproduce the OLD paper numbering.
from src.data.dataset_names import (
    display_name as _ds_name,
)
from src.data.dataset_names import (
    is_proprietary as _ds_proprietary,
)
from src.data.dataset_names import (
    sort_datasets as _ds_sorted,
)
from src.data.dataset_names import (
    sort_key as _ds_sort_key,
)
from src.methods.method_names import (
    BOOSTING,
    DEEP,
    FOUNDATION,
    FOUNDATION_LABEL_COLOR,
    METHOD_CLASS_COLORS,
    METHOD_CLASS_ORDER,
    METHOD_DISPLAY_NAMES,
    N_SELECTED_TFMS,
)

# Standard, consistent figure labels (TALENT-free import: safe everywhere).
from src.methods.method_names import (
    display_name as _display_name,
)
from src.methods.method_names import (
    method_class as _method_class,
)
from src.methods.method_names import (
    method_class_color as _method_class_color,
)
from src.utils.result_summary import benchmark_medians, dataset_averages
from src.visualizations.frontier_labels import label_frontier
from src.visualizations.rendering import PUBLICATION_DPI, display_inline

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Style
# ---------------------------------------------------------------------------

# ============================================================================
#  Canonical paper-wide style -- ONE size per element, shared by EVERY figure
#  here AND in ``statistical_testing.py`` (which imports these names). The goal:
#  every generated PDF uses the same title / axis-label / tick / legend /
#  value-label / call-out sizes and the same marker, line and bar styling, so the
#  figures read as one coherent set when dropped into the paper. Change a size in
#  exactly one place -- here.
# ============================================================================
TITLE_FS  = 16   # panel title (every figure)
LABEL_FS  = 14   # x / y axis titles
TICK_FS   = 12   # tick labels: method names, dataset names, numeric ticks
LEGEND_FS = 12   # legend / colour-index entries
VALUE_FS  = 11   # numbers printed on/above bars and inside heatmap cells
NOTE_FS   = 11   # call-out boxes + per-point (dataset) labels
ANNOT_FS  = VALUE_FS  # backwards-compatible alias (heatmap cell numbers)

# Element geometry -- identical across figures.
PT_NORMAL = 70.0    # scatter marker area (pt^2) for an ordinary method
PT_FND    = 130.0   # scatter marker area for a foundation-model marker
EDGE_LW   = 0.8     # black contour width on bars and scatter markers
CURVE_LW  = 2.0     # line width for the pooled sweep curves
RUN_MS    = 1.5     # marker size for the individual-run dots on every sweep curve
                    # (Experiment 2 & 3, PD & LGD) -- one size everywhere

# Canonical figure geometry. Two charts of the same shape class get the SAME
# width, so when included at one width in LaTeX their fonts scale identically.
FIG_SQUARE = (7.5, 7.5)   # head-to-head scatter (equal x/y aspect)
FIG_WIDE   = (9.5, 6.0)   # single-panel landscape: curves, cost/quality, trend


def _vbar_figsize(n: int) -> tuple[float, float]:
    """Size for every VERTICAL methods-on-x chart (bar / box / rank box /
    compute bar / compute box). Width grows with the method count so the slanted
    labels never collide; height is fixed, so all such charts of the same method
    set are byte-for-byte identical and scale the same way in the paper."""
    return (round(min(0.27 * n + 2.4, 13.0), 2), 4.9)


def _hbar_figsize(n: int) -> tuple[float, float]:
    """Size for every HORIZONTAL methods-on-y chart (HPO effect / PAMA /
    %-of-max). Fixed width; height grows with the method count up to the A4 cap.

    The height is capped at :data:`A4_ASPECT_CEILING` x width. Uncapped, 34 PD
    methods produced 15.6 in on a 10 in width -- aspect 1.56, i.e. 245 mm printed
    against 229 mm of usable page -- so LaTeX would scale the whole figure down
    and every tick label with it. Capping the HEIGHT keeps the width, and
    therefore the printed font size, intact and merely thins the rows (0.42 in
    per row at 34 methods, against ~0.2 in needed for a horizontal label).
    """
    width = 10.0
    grown = max(4.5, 0.40 * n + 2.0)
    ceiling = A4_ASPECT_CEILING * _A4_ASPECT_SAFETY * width
    return (width, round(min(grown, ceiling), 2))


DEFAULT_RC = {
    "figure.figsize": FIG_WIDE,
    "savefig.dpi": PUBLICATION_DPI,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": TICK_FS,
    "axes.titlesize": TITLE_FS,
    "axes.titleweight": "bold",
    "axes.labelsize": LABEL_FS,
    "axes.labelweight": "bold",
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,
    "legend.fontsize": LEGEND_FS,
    "legend.framealpha": 0.92,
    "lines.linewidth": CURVE_LW,
    "axes.grid": True,
    "grid.alpha": 0.3,
}

# Well-known baselines worth labelling in an otherwise-crowded scatter (the
# foundation models are always added on top of this at call time). Listed in a
# few likely spellings so the match is robust to registry naming.
NOTABLE_METHODS = {
    "LogReg", "logreg", "LinearRegression", "xgboost", "XGBoost",
    "catboost", "CatBoost", "lightgbm", "LightGBM", "randomforest",
    "RandomForest", "mlp", "MLP", "knn", "KNN", "svm", "SVM", "svr",
    "NaiveBayes", "ftt", "FTTransformer", "resnet", "tabnet", "node",
}

# One colour code for every figure that names a handful of methods (learning
# and prevalence curves, calibration, prediction densities, Bayesian and cost
# panels). The hue always gives the model CLASS, exactly as in the many-method
# bar charts: foundation models blue, gradient boosting orange, deep networks
# green, the regression baseline grey. The methods that recur across figures
# have a fixed shade, so each keeps its colour whichever peers it appears with.
# Other methods take the first shade of their class that is still free.
CLASS_SHADES = {
    FOUNDATION: ("#0B3C78", "#8E44AD", "#29A3C9", "#5B7FD6", "#B39DDB"),
    BOOSTING: ("#E69F00", "#B5651D", "#F4C266"),
    DEEP: ("#009E73", "#4DC4A0", "#00664A"),
    "Classical ML": ("#4D4D4D", "#8C8C8C", "#B3B3B3"),
}
METHOD_SHADES = {
    "tabpfn_v3_5": "#0B3C78", "causilo": "#8E44AD", "seldon": "#29A3C9", "kumo_tabular": "#3B5BDB",
    "catboost": "#E69F00", "xgboost": "#B5651D", "lightgbm": "#F4C266",
    "LogReg": "#4D4D4D", "LinearRegression": "#4D4D4D",
}
#: Task colours: PD light blue, LGD dark orange (data exploration, overviews).
TASK_COLORS = {"pd": "#2B7BBA", "lgd": "#D55E00"}


def _sweep_colors(methods) -> dict:
    """Class-coded colour per method; shades separate members of one class.

    Methods in :data:`METHOD_SHADES` always have the same colour. The others
    take the unused shades of their class in alphabetical order, so the result
    never depends on call order.
    """
    methods = list(dict.fromkeys(methods))
    out = {m: METHOD_SHADES[m] for m in methods if m in METHOD_SHADES}
    for i, m in enumerate(sorted(set(methods) - set(out), key=str)):
        shades = CLASS_SHADES.get(_method_class(m), CLASS_SHADES["Classical ML"])
        free = [shade for shade in shades if shade not in out.values()]
        out[m] = free[0] if free else shades[i % len(shades)]
    return {m: out[m] for m in methods}


def apply_style(rc: dict | None = None, sns_style: str = "whitegrid") -> None:
    """Apply project-default rcParams + seaborn style. Idempotent."""
    plt.rcParams.update(DEFAULT_RC)
    if rc:
        plt.rcParams.update(rc)
    sns.set_style(sns_style)


# ---------------------------------------------------------------------------
#  Shared styling helpers -- one colour code + one bar style everywhere
# ---------------------------------------------------------------------------

def _best_to_worst_colors(n: int):
    """Green (best) -> red (worst) gradient. The caller passes data ALREADY
    sorted best-first, so position 0 is greenest and the last bar is reddest.

    NOTE: for many-method bar charts prefer :func:`method_class_colors` -- the
    value is already printed on every bar there, so a value gradient is
    redundant ink, while the model class is information the figure otherwise
    does not carry. This helper stays for non-method gradients.
    """
    return plt.get_cmap("RdYlGn")(np.linspace(0.92, 0.08, max(n, 1)))


def method_class_colors(methods) -> list:
    """Per-bar colours keyed on MODEL CLASS (foundation / boosting / deep /
    classical) -- the standard colour code for every many-method bar chart."""
    return [_method_class_color(m) for m in methods]


#: Title pad (points) that clears the class-legend strip sitting above the axes.
CLASS_LEGEND_TITLE_PAD = 26


def method_class_legend(ax, methods, *, loc: str | None = None,
                        ncol: int | None = None, above: bool = True,
                        **legend_kw):
    """Add a model-class legend covering exactly the classes present in
    ``methods``, in the canonical class order. Returns the legend (or None).

    By default the legend is one horizontal row **centred above the axes**: it
    is a colour key for the whole chart, not a data series, so it belongs
    outside the plotting area, and centring keeps it from crowding the tall
    left-hand bars (every chart here is sorted best-first). Callers that set the
    title afterwards should pass ``pad=CLASS_LEGEND_TITLE_PAD``; this helper
    re-pads an already-set title itself.

    Pass ``above=False`` for the old in-axes placement.
    """
    from matplotlib.patches import Patch

    present = {_method_class(m) for m in methods}
    handles = [
        Patch(facecolor=METHOD_CLASS_COLORS[c], edgecolor="black",
              linewidth=EDGE_LW, label=c)
        for c in METHOD_CLASS_ORDER if c in present
    ]
    if not handles:
        return None
    if above:
        loc = loc or "lower center"
        ncol = ncol or len(handles)          # a single horizontal strip
        legend_kw.setdefault("bbox_to_anchor", (0.5, 1.01))
        legend_kw.setdefault("borderaxespad", 0.0)
        legend_kw.setdefault("frameon", False)
    else:
        loc = loc or "best"
        ncol = ncol or 1
    legend_kw.setdefault("fontsize", LEGEND_FS)
    legend = ax.legend(handles=handles, loc=loc, ncol=ncol, framealpha=0.92, **legend_kw)
    if above and ax.get_title():
        # Lift a title that was set BEFORE the legend clear of the strip.
        title = ax.title
        ax.set_title(title.get_text(), fontsize=title.get_fontsize(),
                     fontweight=title.get_fontweight(),
                     pad=CLASS_LEGEND_TITLE_PAD)
    return legend


def _strip_size(n_per_method: int) -> float:
    """Marker size for the strip-plot dots overlaid on box plots, tied to how
    many points each method contributes: bigger when there are FEWER (so the
    sparser LGD plots read clearly), smaller when dense (so PD doesn't blob).
    Clamped to a sane range so every box plot's dots stay within one size band."""
    return float(np.clip(18.0 / max(n_per_method, 1) ** 0.5, 4.0, 8.0))


# A metric's natural lower bound for a TRUNCATED y axis: AUC at the random-
# classifier 0.5, R2 at 0 (predicting the mean). Other metrics get no floor.
_METRIC_BASELINE = {"AUC": 0.5, "R2": 0.0}


def _metric_floor(metric: str, values) -> float | None:
    """Lower y-limit for a bar/box of ``metric``, or ``None`` if the metric has
    no meaningful floor. AUC starts at ``min(0.5, lowest value shown)`` -- 0.5
    (random) unless something dips below it, in which case the lowest value is
    shown. R2 is floored hard at 0 ("only show from 0")."""
    m = str(metric).upper()
    base = _METRIC_BASELINE.get(m)
    if base is None:
        return None
    if m == "R2":
        return 0.0
    arr = np.asarray(values, dtype=float)
    lo = float(np.nanmin(arr)) if arr.size else base
    return min(base, lo)


def _relative_metric_gain(
    fnd,
    base,
    metric: str,
    *,
    higher_is_better: bool = True,
):
    """Relative head-to-head gain used by the size-trend plots.

    This intentionally mirrors the PD AUC plot: percentage improvement over
    the baseline metric value, i.e. 100 * (model - baseline) / |baseline| for
    higher-is-better metrics.
    """
    fnd = np.asarray(fnd, dtype=float)
    base = np.asarray(base, dtype=float)
    diff = (fnd - base) if higher_is_better else (base - fnd)
    denom = np.abs(base)
    denom = np.where(np.abs(denom) < 1e-9, np.nan, denom)
    return 100.0 * diff / denom


# ---------------------------------------------------------------------------
#  A4 geometry
# ---------------------------------------------------------------------------
#
# Every figure here ends up in the paper as
# ``\includegraphics[width=\textwidth]``, so LaTeX rescales it to the text-block
# width and the size a reader actually sees is
#
#     printed_pt = nominal_pt * (A4_TEXT_WIDTH_MM / figure_width_mm)
#
# A 19-inch-wide figure at a 160 mm text block is shrunk to 33%: a nominal 13 pt
# label prints at 4 pt. That is why the wide matrices were unreadable -- not
# because their fonts were small in absolute terms, but because the FIGURE was
# three times too wide for the page. The helpers below work in printed
# millimetres/points so the two can't drift apart again.

#: A4 (210 x 297 mm) with 25 mm margins -> a 160 x 247 mm text block.
A4_TEXT_WIDTH_MM = 160.0
A4_TEXT_HEIGHT_MM = 247.0

#: Usable figure height once a 3-line caption is allowed for, and the resulting
#: ceiling on a figure's aspect (height / width). A figure included at
#: \textwidth prints at ``A4_TEXT_WIDTH_MM x aspect``; above this ceiling LaTeX
#: shrinks it to fit the page and drags every label down with it, so a figure
#: whose height grows with the method count must be capped here rather than
#: allowed to overflow.
A4_USABLE_HEIGHT_MM = 229.0
A4_ASPECT_CEILING = A4_USABLE_HEIGHT_MM / A4_TEXT_WIDTH_MM          # 1.43

#: Figures are saved with ``bbox_inches="tight"``, which trims the width and the
#: height by DIFFERENT amounts (labels sit on the left, a title on top), so the
#: saved aspect is not the figsize aspect. Capping a horizontal bar chart exactly
#: at the ceiling still printed at 100.5% of the page, i.e. the trim added ~0.5%.
#: Size to this fraction of the ceiling so the trim cannot push it over.
_A4_ASPECT_SAFETY = 0.97
_MM_PER_IN = 25.4


#: Mean advance width of a digit as a fraction of the font size, for the
#: DejaVu Sans family matplotlib ships with. Measured, not guessed:
#: ``TextPath`` on "0123456789" gives 0.636 em per glyph.
_DIGIT_EM = 0.636


def _cell_annot_fontsize(cell_width_in: float, n_chars: int, *,
                         fill: float = 0.86, cap: float = 30.0) -> float:
    # ``fill`` is always passed explicitly by _matrix_geometry (reference fill
    # for the layout decision, display fill for the rendered size).
    """Font size at which ``n_chars`` digits fill ``fill`` of a cell's width.

    This is "the numbers should occupy as much of the cell as possible" stated
    geometrically: a run of digits is ``n_chars * _DIGIT_EM * size`` points
    wide, so the largest size leaving a ``1 - fill`` margin is
    ``fill * cell_pt / (n_chars * _DIGIT_EM)``.

    Note this is deliberately NOT corrected for the A4 downscale: the cell
    shrinks by the same factor as the glyphs, so the fill fraction is
    scale-invariant. Legibility on paper is decided by the FIGURE WIDTH, which
    is what :func:`_matrix_geometry` picks.
    """
    cell_pt = cell_width_in * 72.0
    size = fill * cell_pt / max(n_chars * _DIGIT_EM, 1e-9)
    return float(min(size, cap))


#: Fill fraction the WIDTH BUDGET is chosen at. Pinned so a cosmetic change to
#: :data:`_DISPLAY_FILL` cannot re-flow a figure between the 160 mm and 247 mm
#: budgets -- raising the fill from 0.78 to 0.86 did exactly that to the LGD
#: win/loss matrix before these were split apart.
_LAYOUT_REFERENCE_FILL = 0.78

#: Fill fraction the cell text is actually RENDERED at: how much of a cell's
#: width the digits occupy. Raise for chunkier numbers, lower for more air.
_DISPLAY_FILL = 0.86

#: Smallest printed font we accept for per-cell text in the paper.
_MIN_PRINTED_PT = 6.5

#: Fraction of the figure width the heatmap axes actually occupy. MEASURED on
#: rendered 33x33 figures after ``tight_layout``: 0.974 without a colorbar,
#: ~0.86 with one (the bar, its padding and its label take the rest).
_MATRIX_AXES_FRACTION = 0.95
_MATRIX_AXES_FRACTION_CBAR = 0.86

#: Minimum row pitch as a multiple of the tick font size, so horizontal row
#: labels can never collide. 1.0 would have them touching; 1.65 leaves the
#: normal single-spaced gap. Matters whenever rows outnumber what square cells
#: would give room for.
_MIN_ROW_PITCH = 1.65

#: Column pitch a 45-degree rotated tick label needs, per point of font size.
#: Two neighbouring labels are parallel baselines separated by
#: ``pitch * sin(45) = 0.707 * pitch``, and that has to clear one line height
#: (~1.2 * fs), so the theoretical floor is ``1.2 / 0.707 = 1.70``. Ignoring it
#: is what made 33 method names overlap into an unreadable smear at 160 mm.
#: 1.9 rather than 1.70 because at the exact floor the rendered clearance
#: measured -2 px (scratch check over all five matrix shapes); 1.9 leaves a
#: real gap.
_LABEL_PITCH_PER_PT = 1.9

#: Smallest font we accept for a rotated method label. Below this the column
#: pitch is too tight and the figure escalates to the wider page budget.
_MIN_LABEL_PT = 7.5


def _matrix_geometry(k: int, *, n_chars: int = 4, n_rows: int | None = None,
                     cbar: bool = False, label_chars: int = 14) -> dict:
    """Size a PAIRWISE ``k`` x ``k`` method matrix for A4, in TRUE PRINTED units.

    Used by the all-learner win/loss and adjusted-p-value matrices only. The
    dataset x method heatmaps deliberately keep :func:`_heatmap_figsize` /
    :func:`_annot_fontsize` -- they read fine at that size and were never the
    problem.

    The figure is built at the width it will be printed at, so a nominal point
    size *is* the size a reader sees. That is the whole fix: these matrices
    were 520 mm wide, so ``\\includegraphics[width=\\textwidth]`` shrank them to
    31% and a nominal 16 pt title printed at 4.9 pt.

    Width is the A4 text block (160 mm) when the per-cell text still clears
    :data:`_MIN_PRINTED_PT` there, and the landscape/full-page budget (the text
    block's 247 mm HEIGHT, for a ``sidewaysfigure`` or a rotated page)
    otherwise. Note the honest limit: a 33-method pairwise matrix with four
    characters per cell has 4.7 mm cells at 160 mm and cannot carry legible
    text at any font size -- the density, not the layout, is binding. It gets
    the wide budget so a landscape placement reads at ~7 pt.

    Returns ``figsize``, ``annot_fs``, ``tick_fs``, ``title_fs``,
    ``target_width_mm`` and ``axes_fraction``.
    """
    n_rows = k if n_rows is None else n_rows
    frac = _MATRIX_AXES_FRACTION_CBAR if cbar else _MATRIX_AXES_FRACTION
    budgets = (A4_TEXT_WIDTH_MM, A4_TEXT_HEIGHT_MM)

    def _fonts(cell_in: float, fill: float):
        """(cell font, tick font) for a given cell width and fill fraction.

        Ticks carry method names, read left-to-right rather than scanned, so
        they can run a little larger than the in-cell digits -- but never larger
        than the COLUMN PITCH allows, or the 45-degree labels collide.
        """
        annot = _cell_annot_fontsize(cell_in, n_chars, fill=fill)
        tick = min(max(annot * 1.05, _MIN_PRINTED_PT), 11.0,
                   cell_in * 72.0 / _LABEL_PITCH_PER_PT)
        return annot, tick

    # WIDTH BUDGET: decided at a FIXED reference fill, deliberately not at the
    # display fill. Otherwise nudging the cell font by a few percent silently
    # re-flows a figure between the two budgets -- which happened once and moved
    # the LGD win/loss matrix from 247 mm to 160 mm as a side effect of making
    # its digits bigger. Layout and type size are separate decisions.
    for target_mm in budgets:
        width_in = target_mm / _MM_PER_IN
        cell_in = width_in * frac / max(k, 1)
        probe_annot, probe_tick = _fonts(cell_in, _LAYOUT_REFERENCE_FILL)
        if (probe_annot >= _MIN_PRINTED_PT and probe_tick >= _MIN_LABEL_PT) \
                or target_mm == budgets[-1]:
            break
    axes_w_in = width_in * frac
    # TYPE SIZE: at the display fill, still bounded by the column pitch so the
    # bigger font cannot reintroduce label collisions.
    annot_fs, tick_fs = _fonts(cell_in, _DISPLAY_FILL)
    tick_fs = round(tick_fs, 1)
    # Title larger again, and floored so a dense matrix still has a readable
    # title -- the specific complaint being fixed here.
    title_fs = round(min(max(annot_fs * 1.8, 10.0), 15.0), 1)
    # Row height: square cells, but never tighter than the ROW LABELS need.
    # For a wide, few-row matrix square cells collapse the rows and the labels
    # sit on top of each other, so the pitch floor wins. Non-square cells are
    # fine on a labelled matrix; illegible labels are not.
    row_h_in = max(axes_w_in / max(k, 1), _MIN_ROW_PITCH * tick_fs / 72.0)
    # Room for the 45-degree column labels, the axis titles and the title. Being
    # GENEROUS is free: ``_save``/``_finish`` write with ``bbox_inches="tight"``,
    # so surplus margin is cropped -- whereas underestimating makes
    # ``tight_layout`` squeeze the axes and collapse the cells.
    labels_in = label_chars * 0.55 * tick_fs / 72.0 / 1.414 + 0.28
    title_in = 2.6 * title_fs / 72.0
    height_in = row_h_in * n_rows + labels_in + title_in
    return {
        "figsize": (round(width_in, 2), round(height_in, 2)),
        "annot_fs": round(annot_fs, 1),
        "tick_fs": tick_fs,
        "title_fs": title_fs,
        "target_width_mm": target_mm,
        "axes_fraction": frac,
        "row_height_in": round(row_h_in, 4),
    }


#: Colorbar geometry for every matrix figure. seaborn/matplotlib default to
#: ``pad=0.05`` (5% of the axes width), which on a wide matrix is a centimetre
#: of dead space between the cells and the gradient bar. 0.012 tucks the bar
#: against the matrix; ``fraction`` keeps the bar itself slim.
MATRIX_CBAR_KW = {"pad": 0.012, "fraction": 0.028, "aspect": 34}


def _heatmap_figsize(n_rows: int, n_cols: int) -> tuple[float, float]:
    """Paper-friendly matrix size: scales with the shape but caps the width so
    a wide matrix doesn't become a giant image that the notebook then
    shrinks to an unreadable thumbnail."""
    return (min(0.55 * n_cols + 3, 19.0), min(0.5 * n_rows + 2.5, 12.0))


def _annot_fontsize(n_cols: int) -> int:
    """Largest annotation font that still fits a cell at the capped width.
    Sized up for print legibility."""
    return 14 if n_cols <= 14 else 12 if n_cols <= 20 else 11 if n_cols <= 30 else 9




def _foundation_methods() -> set:
    """Identify foundation models even when only the plotting dependencies are installed."""
    return {name for name in METHOD_DISPLAY_NAMES if _method_class(name) == FOUNDATION}


def _color_foundation_ticks(ax, axis: str = "x") -> None:
    """Relabel a per-method tick ``axis`` ("x"/"y") with the standard display
    names AND render foundation-model names in crimson + bold, so naming is
    identical in every chart (this module AND the stats module, which reuses it).

    Matching is done on the RAW registry key *before* relabelling, so it is
    correct whether the tick text is still a raw key or already a display name.
    Non-method ticks (e.g. dataset names) pass through ``display_name``
    unchanged, so calling this on a non-method axis is a harmless no-op.
    Existing rotation / alignment is preserved across the relabel."""
    from matplotlib.ticker import FixedLocator
    get = ax.get_xticklabels if axis == "x" else ax.get_yticklabels
    setlab = ax.set_xticklabels if axis == "x" else ax.set_yticklabels
    cur = get()
    raws = [t.get_text() for t in cur]
    if not any(raws):                      # ticks not drawn yet -> nothing to do
        return
    rot = cur[0].get_rotation()
    ha = cur[0].get_horizontalalignment()
    # Pin a FixedLocator at the current positions so relabelling is legitimate
    # (no "FixedFormatter without FixedLocator" warning) and survives a redraw.
    locs = ax.get_xticks() if axis == "x" else ax.get_yticks()
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_locator(FixedLocator(list(locs)))
    fnd = _foundation_methods()
    fnd_disp = {_display_name(m) for m in fnd}
    new = setlab([_display_name(r) for r in raws], rotation=rot, ha=ha)
    for lbl, raw in zip(new, raws, strict=False):
        if raw in fnd or raw in fnd_disp:
            lbl.set_color(FOUNDATION_LABEL_COLOR)
            lbl.set_fontweight("bold")


def _style_dataset_axis(ax, axis: str = "y") -> None:
    """Relabel a per-DATASET tick ``axis`` with registry display names.

    The method-axis counterpart (:func:`_color_foundation_ticks`) deliberately
    only touches the method axis, so dataset ticks (heatmap rows, per-dataset
    bar groups) would otherwise render the raw on-disk slug -- which both leaks
    proprietary dataset names and shows the old numbering. Call this on any axis
    whose ticks are dataset slugs. Rotation / alignment are preserved.
    """
    from matplotlib.ticker import FixedLocator

    get = ax.get_xticklabels if axis == "x" else ax.get_yticklabels
    setlab = ax.set_xticklabels if axis == "x" else ax.set_yticklabels
    cur = get()
    raws = [t.get_text() for t in cur]
    if not any(raws):                      # ticks not drawn yet -> nothing to do
        return
    rot = cur[0].get_rotation()
    ha = cur[0].get_horizontalalignment()
    locs = ax.get_xticks() if axis == "x" else ax.get_yticks()
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_locator(FixedLocator(list(locs)))
    setlab([_ds_name(r) for r in raws], rotation=rot, ha=ha)


def _order_datasets_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Reindex ``frame`` so its dataset index follows the paper order."""
    if frame.empty:
        return frame
    return frame.reindex(sorted(frame.index, key=_ds_sort_key))


def _style_method_axis(ax, *, connect: bool = False) -> None:
    """Uniform per-method x axis: standard display labels, 45-deg right-aligned
    at TICK_FS, with foundation-model names highlighted in red. ``connect=True``
    draws a thin dotted vertical line at each tick (from the x-axis up to the
    box/point) so it is unambiguous which method a box belongs to."""
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.tick_params(axis="y", labelsize=TICK_FS)
    _color_foundation_ticks(ax)            # relabel -> display names + foundation red
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(45)
        lbl.set_horizontalalignment("right")
    if connect:
        for x in ax.get_xticks():
            ax.axvline(x, color="0.6", lw=0.6, ls=":", alpha=0.7, zorder=0)


def _method_bar(
    series: pd.Series,
    *,
    title: str,
    ylabel: str,
    stem: str,
    out_dir: Path | None,
    value_fmt: str | None = None,
    figsize: tuple[float, float] | None = None,
    y_floor: float | None = None,
) -> Path | None:
    """Draw method estimates with the same colours and labels as the score matrices."""
    names = list(series.index)
    n = len(names)
    values = series.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=figsize or _vbar_figsize(n))
    ax.bar(range(n), values, width=.74, color=method_class_colors(names), edgecolor="black",
           linewidth=.5)
    if value_fmt is None:
        value_fmt = "{:.3f}" if np.max(np.abs(values)) < 10 else "{:.1f}"
    # Diagonal value labels, anchored at the bar top: easy to read, and parallel
    # neighbours never touch even with 40 bars.
    diagonal = n > 12
    for i, value in enumerate(values):
        text = value_fmt.format(value)
        if text.startswith("0."):
            text = text[1:]
        ax.annotate(text, (i, value), xytext=(-1.5, 3) if diagonal else (0, 3), textcoords="offset points",
                    ha="left" if diagonal else "center", va="bottom", fontsize=8.5 if diagonal else 10,
                    color="#262626", rotation=45 if diagonal else 0, rotation_mode="anchor")
    headroom = .2 if diagonal else .16
    if y_floor is None:
        ax.margins(y=headroom)
    else:
        lower = min(y_floor, values.min())
        upper = max(0, values.max())
        ax.set_ylim(lower, upper + headroom * max(upper - lower, 1e-6))
    ax.set_xticks(range(n))
    ax.set_xticklabels(names)
    # Trim the dead space before the first bar and after the last one.
    # matplotlib's default 5% x-margin is 5% of the CATEGORY range, i.e. ~1.7
    # bar widths at each end for a 33-method chart -- which read as a broken
    # axis. Half a bar plus a hair is all that's needed for the bar edges.
    ax.set_xlim(-0.6, n - 0.4)
    _style_method_axis(ax)
    ax.tick_params(axis="x", labelsize=10 if n > 20 else TICK_FS, length=0)
    ax.tick_params(axis="y", labelsize=10)
    for label in ax.get_xticklabels():
        label.set_rotation(60)
        label.set_rotation_mode("anchor")
    ax.grid(axis="x", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel(ylabel, fontsize=12, fontweight="bold")
    # Model-class legend: a horizontal strip CENTRED above the axes, with the
    # title padded to clear it. Inside the axes it covered the tallest bars and
    # their value labels (both on the left after the best-first sort).
    method_class_legend(ax, names, fontsize=10, handlelength=1.4, columnspacing=1.4)
    ax.set_title(title, fontsize=14, fontweight="bold",
                 pad=22 if ax.get_legend() is not None else 6)
    plt.tight_layout()
    return _save(fig, out_dir, stem)


def reset_figure_dir(figures_dir: Path) -> Path:
    """Delete all image files under ``figures_dir`` and (re)create it.

    Called at the top of every Experiment notebook so a rerun produces a
    clean figure set instead of mixing old and new outputs.

    Deletion is BEST-EFFORT: a file or directory that is momentarily locked
    (e.g. a PDF still open in a viewer, or a Windows handle not yet released
    after the files inside were removed) is skipped rather than raising. A
    stale figure left behind is harmless; a crashed setup cell is not.
    """
    from src.utils.paths import PROJECT_ROOT, figure_root, writable_results

    figures_dir = Path(figures_dir)
    paper_root = PROJECT_ROOT / "figures"
    if figures_dir.is_relative_to(paper_root):
        experiment, *section = figures_dir.relative_to(paper_root).parts
        figures_dir = figure_root() / experiment / "figures" / Path(*section or [experiment])
    writable_results(figures_dir)
    if figures_dir.exists():
        for path in figures_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".png", ".pdf", ".svg", ".jpg", ".jpeg"}:
                try:
                    path.unlink()
                except OSError as exc:
                    logger.warning("Could not delete stale figure %s (%s); leaving it.", path, exc)
        # Remove now-empty subdirectories (best-effort -- Windows may hold a
        # transient lock on a directory right after its files are deleted).
        for sub in sorted(figures_dir.rglob("*"), reverse=True):
            if sub.is_dir() and not any(sub.iterdir()):
                with contextlib.suppress(OSError):
                    sub.rmdir()
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


# ---------------------------------------------------------------------------
#  Summary loaders
# ---------------------------------------------------------------------------

# Experiments whose summary CSVs were already rebuilt in this kernel session, so
# opening a notebook refreshes them ONCE (not on every load_summary call).
_SUMMARIZED_THIS_SESSION: set = set()


# ---------------------------------------------------------------------------
#  Notebook-level method filters -- notebooks/CONFIG_NOTEBOOKS.yaml
# ---------------------------------------------------------------------------
# A task-specific exclusion list applies to all analysis notebooks.
# Family comparisons retain their fixed classical
# reference and select the other representatives from the observed scores.

def _notebook_config_path() -> Path:
    from src.utils.paths import PROJECT_ROOT
    return PROJECT_ROOT / "notebooks" / "CONFIG_NOTEBOOKS.yaml"


@lru_cache(maxsize=1)
def _notebook_method_filters() -> dict:
    """Parsed ``notebooks/CONFIG_NOTEBOOKS.yaml`` (``{}`` when absent)."""
    try:
        with open(_notebook_config_path(), encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}


def excluded_methods(task: str) -> list[str]:
    """Methods the analysis notebooks hide for ``task`` (``exclude.<task>``)."""
    block = _notebook_method_filters().get("exclude") or {}
    return [str(m) for m in (block.get(task.lower()) or [])]


def _methods_by_dataset_rank(
    task: str, scores: pd.DataFrame | None = None, *, results_root: Path | None = None,
) -> list[str]:
    """Order complete methods by mean dataset rank, then median rank and registry ID."""
    task = task.lower()
    if task not in ("pd", "lgd"):
        return []
    baseline = "LogReg" if task == "pd" else "LinearRegression"
    if scores is None:
        from src.utils.result_summary import collect_fold_results, dataset_fold_means

        metric = "metric.AUC" if task == "pd" else "metric.R2"
        if results_root is None:
            try:
                folds = load_summary(notebook_summary_dir("experiment1"), experiment="experiment1",
                                     task=task, aggregated=False, keep_methods=(baseline,))
            except FileNotFoundError:
                return []
        else:
            collected = collect_fold_results(Path(results_root), "experiment1")
            if metric not in collected.columns:
                return []
            folds = collected if isinstance(collected, pd.DataFrame) else pd.DataFrame(collected.to_dicts())
            folds = folds.loc[folds.task.eq(task) & folds.hpo_mode.eq("HPO")]
        scores = dataset_fold_means(folds, [metric])[metric].unstack("method")
    hidden = set(excluded_methods(task)) - {baseline}
    complete = scores.drop(columns=list(hidden), errors="ignore").replace([np.inf, -np.inf], np.nan)
    complete = complete.dropna(axis="columns")
    if complete.empty:
        return []
    ranks = complete.rank(axis="columns", ascending=False, method="average")
    ranking = pd.DataFrame({"median": ranks.median(), "mean": ranks.mean(), "key": ranks.columns})
    ranking = ranking.sort_values(["mean", "median", "key"])
    return ranking.index.tolist()


def champion_methods(task: str, scores: pd.DataFrame | None = None) -> list[str]:
    """Select one representative per family on AUC (PD) or R² (LGD)."""
    task = task.lower()
    if task not in ("pd", "lgd"):
        return []
    baseline = "LogReg" if task == "pd" else "LinearRegression"
    winners = {}
    for method in _methods_by_dataset_rank(task, scores):
        winners.setdefault(_method_class(method), method)
    return [winners[family] for family in (FOUNDATION, BOOSTING, DEEP) if family in winners] + [baseline]


def load_summary(
    summary_dir: Path,
    *,
    experiment: str,
    task: str,
    aggregated: bool = True,
    hpo_mode: str | None = "default",
    auto_summarize: bool = True,
    keep_methods: Sequence[str] = (),
) -> pd.DataFrame:
    """Load ONE experiment's summary CSV produced by ``summarize_to_csv``.

    ``experiment`` is e.g. ``"experiment1"`` -- the CSVs are named
    ``<experiment>_per_method.csv`` / ``<experiment>_per_fold.csv``, and
    the experiment name determines which file is read. ``task`` is "pd" or "lgd".
    The default selects the benchmark fit for each experiment. Explicit modes
    remain available for reading historical summaries. A notebook can retain a
    fixed comparator from its task's global exclusions with ``keep_methods``.

    If the summary CSV is absent and ``auto_summarize`` is set (the default),
    the per-fold + per-method CSVs are built on the fly from the result files
    under ``summary_dir.parent`` (the results root) -- so a freshly downloaded
    results folder works in the notebooks with no separate
    ``creditrisktfmbench summarize`` step.
    """
    summary_dir = Path(summary_dir)
    exp = experiment.lower()
    suffix = "per_method.csv" if aggregated else "per_fold.csv"
    path = summary_dir / f"{exp}_{suffix}"
    if auto_summarize:
        results_root = analysis_results_root() if summary_dir == notebook_summary_dir(exp) else summary_dir.parent
        exp_dir = experiment_results_dir(results_root, exp)
        cache_key = (exp, results_root.resolve(), summary_dir.resolve())
        results_present = published(results_root, exp) or next(exp_dir.rglob("*.json"), None) is not None
        # Refresh the CSVs ONCE per experiment per session whenever the result
        # files are present -- so simply RUNNING a notebook rebuilds the summaries
        # from the latest results.
        # A CSV-only download (no result files locally) just reads the CSV as-is.
        # run_notebooks sets CREDITRISKTFMBENCH_SKIP_AUTO_SUMMARIZE after building the
        # CSVs itself ONCE up front: notebooks then skip this refresh, which both
        # removes redundant re-summarizing (six experiment1 notebooks = six
        # rebuilds) and makes parallel notebook execution race-free. The
        # missing-CSV fallback below stays active as a safety net.
        skip_refresh = os.environ.get(
            "CREDITRISKTFMBENCH_SKIP_AUTO_SUMMARIZE", os.environ.get("TABPFNCREDIT_SKIP_AUTO_SUMMARIZE", "")
        ).lower() in {"1", "true", "yes"}
        if results_present and cache_key not in _SUMMARIZED_THIS_SESSION and not skip_refresh:
            from src.utils.result_summary import summarize_to_csv
            logger.info("Refreshing %s summaries from %s ...", exp, results_root)
            summarize_to_csv(base=results_root, experiment=exp, out_dir=summary_dir)
            _SUMMARIZED_THIS_SESSION.add(cache_key)
        elif not path.exists():
            from src.utils.result_summary import summarize_to_csv
            logger.info("Summary %s missing -- building it from %s ...", path.name, results_root)
            summarize_to_csv(base=results_root, experiment=exp, out_dir=summary_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found and could not be built -- are there result files "
            f"under {summary_dir.parent / experiment.lower()}/ ?"
        )
    df = pd.read_csv(path)
    df = df.rename(columns={c: c.replace("train_time", "fit_time", 1)
                           for c in df if (c == "train_time" or c.startswith("train_time_"))
                           and c.replace("train_time", "fit_time", 1) not in df})
    # CSV-only downloads can predate native measurement, even if their older
    # summaries include columns with the same names.
    for column in ("fit_time", "predict_time", "hpo_time",
                   "fit_time_mean", "predict_time_mean", "hpo_time_mean",
                   "parameter_training_time", "parameter_training_time_mean"):
        if column in df:
            if "timing_source" in df:
                df[column] = df[column].where(df["timing_source"] == "talent_phases")
                if column in ("hpo_time", "hpo_time_mean"):
                    values = pd.to_numeric(df[column], errors="coerce")
                    df[column] = values.where(values > 0)
            else:
                df[column] = np.nan
    if "task" in df.columns:
        df = df[df["task"] == task]
    if hpo_mode == "default":
        if exp in ("experiment2", "experiment3"):
            # Select the headline fit when a historical pair contains both variants.
            if "hpo_mode" in df:
                group = [k for k in ("task", "dataset", "method", "sweep_axis", "sweep_value") if k in df]
                has_headline = df["hpo_mode"].eq("HPO").groupby([df[k] for k in group], dropna=False).transform("any")
                df = df[df["hpo_mode"].eq("HPO") | ~has_headline]
            hpo_mode = None
        else:
            hpo_mode = "HPO" if exp in ("experiment0", "experiment1") else "NO_HPO"
    if hpo_mode is not None and "hpo_mode" in df.columns:
        df = df[df["hpo_mode"] == hpo_mode]
    # Keep notebook-level exclusions visible in the report.
    if "method" in df.columns:
        dropped = sorted((set(df["method"].astype(str)) & set(excluded_methods(task))) - set(keep_methods))
        if dropped:
            df = df[~df["method"].astype(str).isin(dropped)]
            print(f"[CONFIG_NOTEBOOKS.yaml] excluded from this analysis: {', '.join(dropped)}")
    if df.empty:
        raise FileNotFoundError(f"No {task}/{hpo_mode} rows in {path}")
    if task == "lgd" and "method" in df:
        # The support vector machine is a regressor (SVR) on this task.
        df = df.assign(method=df["method"].replace("svm", "svr"))
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
#  Out-of-fold prediction diagnostics (Experiment 1)
# ---------------------------------------------------------------------------

def _result_npz_path(
    results_root: Path,
    *,
    experiment: str,
    task: str,
    dataset: str,
    method: str,
    hpo_mode: str,
) -> Path:
    suffix = "__HPO" if str(hpo_mode).upper() == "HPO" else ""
    method = "svm" if method == "svr" else method      # results keep the TALENT name
    return result_paths(Path(results_root), experiment, task, dataset, method + suffix)[1]


def _prediction_folds(path: Path, task: str):
    """Keep fold boundaries for calibration statistics."""
    task = task.lower()
    pred_key = "y_prob" if task == "pd" else "y_pred"
    y_parts: list[np.ndarray] = []
    pred_parts: list[np.ndarray] = []
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
        fold_ids = sorted(
            int(match.group(1))
            for key in archive.files
            if (match := re.fullmatch(r"fold_(\d+)_y_true", key))
        )
        for fold_id in fold_ids:
            y_key = f"fold_{fold_id}_y_true"
            p_key = f"fold_{fold_id}_{pred_key}"
            if p_key not in archive.files:
                continue
            y_true = np.asarray(archive[y_key], dtype=float).ravel()
            prediction = np.asarray(archive[p_key], dtype=float)
            if task == "pd" and prediction.ndim == 2:
                if prediction.shape[1] == 2:
                    prediction = prediction[:, 1]
                elif prediction.shape[1] == 1:
                    prediction = prediction[:, 0]
                else:
                    raise ValueError(f"Unsupported PD probability shape {prediction.shape} in {path}")
            prediction = prediction.ravel()
            if len(y_true) != len(prediction):
                raise ValueError(
                    f"Target/prediction length mismatch in {path}, fold {fold_id}: "
                    f"{len(y_true)} != {len(prediction)}"
                )
            finite = np.isfinite(y_true) & np.isfinite(prediction)
            if finite.any():
                y_parts.append(y_true[finite])
                pred_parts.append(prediction[finite])
    if not y_parts:
        raise ValueError(f"No usable out-of-fold predictions in {path}")
    return list(zip(y_parts, pred_parts, strict=True))


def _load_oof_prediction_pair(path: Path, task: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Pool observations only for the within-dataset prediction distributions."""
    folds = _prediction_folds(path, task)
    y_parts, pred_parts = zip(*folds, strict=True)
    return np.concatenate(y_parts), np.concatenate(pred_parts), len(folds)


def _calibration_summary(path: Path, task: str) -> tuple[float, float, float, int, int]:
    """Weight folds equally. Older results may only have prediction arrays."""
    scalar_path = path.with_suffix(".json") if isinstance(path, Path) else None
    if scalar_path is not None and scalar_path.is_file():
        payload = json.loads(scalar_path.read_bytes())
        folds = list(payload["folds"].values())
        if any("CalibrationBias" in fold["metrics"] for fold in folds):
            if len(folds) != payload["n_folds"]:
                raise ValueError(f"Incomplete fold summaries in {scalar_path}")
            names = ("ObservedMean", "PredictedMean", "CalibrationBias")
            values = np.array([[fold["metrics"][key] for key in names] for fold in folds],
                              dtype=float)
            if not np.isfinite(values).all() or not np.allclose(
                values[:, 0] - values[:, 1], values[:, 2], rtol=0, atol=1e-12
            ):
                raise ValueError(f"Inconsistent calibration metrics in {scalar_path}")
            observed, predicted, bias = values.mean(axis=0)
            n = sum(int(fold["n_test"]) for fold in folds)
            return float(observed), float(predicted), float(bias), n, len(folds)

    pairs = _prediction_folds(path, task)
    observed = float(np.mean([y.mean() for y, _ in pairs]))
    predicted = float(np.mean([p.mean() for _, p in pairs]))
    return observed, predicted, observed - predicted, sum(len(y) for y, _ in pairs), len(pairs)


def calibration_bias_table(
    df: pd.DataFrame,
    *,
    results_root: Path,
    task: str,
    experiment: str = "experiment1",
    hpo_mode: str = "HPO",
    methods: Sequence[str] | None = None,
    shared_datasets: bool = False,
) -> pd.DataFrame:
    """Dataset-level OOF observed means, predicted means, and signed differences."""
    available_methods = list(dict.fromkeys(df["method"].astype(str)))
    if methods is not None:
        requested = set(methods)
        available_methods = [method for method in available_methods if method in requested]
    datasets = _ds_sorted(df["dataset"].astype(str).unique())   # paper order
    rows: list[dict[str, object]] = []
    for method in available_methods:
        for dataset in datasets:
            path = _result_npz_path(
                results_root,
                experiment=experiment,
                task=task,
                dataset=dataset,
                method=method,
                hpo_mode=hpo_mode,
            )
            try:
                observed_mean, predicted_mean, bias, n, count = _calibration_summary(path, task)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.warning("Calibration summary: skipping %s (%s)", path, exc)
                continue
            rows.append(
                {
                    "task": task.lower(),
                    "dataset": dataset,
                    "method": method,
                    "observed_mean": observed_mean,
                    "predicted_mean": predicted_mean,
                    "calibration_bias": bias,
                    "n_observations": n,
                    "n_folds": count,
                }
            )
    table = pd.DataFrame(rows)
    if shared_datasets and not table.empty:
        coverage = table.groupby("dataset")["method"].transform("nunique")
        table = table.loc[coverage.eq(table["method"].nunique())]
    return table


def _obs_pred_legend(ax, *, headroom: float = 0.18):
    """Neutral observed-vs-predicted key for the ONE panel it describes.

    Colour encodes the METHOD everywhere in the project, so observed vs
    predicted is carried by the fill (solid vs hatched) and explained in grey.
    The key is attached to the axes it applies to -- NOT to the figure -- because
    only the observed/predicted panel shows both series; a figure-level legend
    wrongly implied it also described the signed-difference panel. Extra top
    headroom is added first so the legend sits above the data, never on it.
    """
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor="0.72", edgecolor="black", linewidth=EDGE_LW,
              label="Observed"),
        Patch(facecolor="white", edgecolor="0.30", linewidth=EDGE_LW,
              hatch="///", label="Predicted"),
    ]
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + headroom * (high - low))
    return ax.legend(handles=handles, loc="upper center", ncol=2,
                     fontsize=LEGEND_FS, framealpha=0.92)


def ranked_foundation_methods(
    task: str, scores: pd.DataFrame | None = None, *, results_root: Path | None = None,
) -> list[str]:
    """The three Experiment 1 TFMs for the learning curves and bias comparison."""
    ranked = _methods_by_dataset_rank(task, scores, results_root=results_root)
    return [method for method in ranked if _method_class(method) == FOUNDATION][:N_SELECTED_TFMS]


def bias_comparison_methods(task: str, scores: pd.DataFrame | None = None) -> tuple[str, ...]:
    """Compare the three highest-ranked TFMs with CatBoost and the regression baseline."""
    task = task.lower()
    baseline = {"pd": "LogReg", "lgd": "LinearRegression"}[task]
    return (*ranked_foundation_methods(task, scores), "catboost", baseline)


def selected_method_calibration_summary(
    calibration_df: pd.DataFrame,
    *,
    task: str,
    methods: Sequence[str] | None = None,
    task_name: str | None = None,
    figsize: tuple[float, float] | None = None,
    paper: bool = False,
    out_dir: Path | None = None,
) -> Path | None:
    """Two-panel calibration DISTRIBUTION summary for the compared methods.

    Left: the dataset-level observed and predicted means, one point per
    dataset. Right: the distribution of the signed differences
    (observed - predicted), where a positive value means UNDERprediction.

    Only the distributions are shown: their macro means (the former top row of
    bars) carry no information the boxes do not already convey, and the exact
    numbers are printed by :func:`calibration_summary_text` into
    ``output/All_Results.md``.

    Styling follows the project conventions: one colour per METHOD (same map as
    the decile curve and the sweep figures), observed vs predicted by
    solid/hatched fill with a single neutral key at the figure bottom,
    45-degree display names with foundation models in crimson, y grid at 0.25.
    """
    task = task.lower()
    if calibration_df.empty:
        logger.warning("selected_method_calibration_summary: no calibration rows")
        return None
    if methods is None:
        methods = bias_comparison_methods(task)
    present = [method for method in methods if method in set(calibration_df["method"])]
    work = calibration_df[calibration_df["method"].isin(present)].copy()
    if work.empty:
        logger.warning("selected_method_calibration_summary: no selected methods")
        return None
    task_name = task_name or task.upper()
    method_colors = _sweep_colors(present)

    if paper:
        from matplotlib.colors import to_rgba
        from matplotlib.transforms import blended_transform_factory

        # Compact A4 paper layout: shared horizontal y-axis so model names
        # appear ONCE (unrotated) and the single Observed distribution is shown
        # once as a top reference row rather than repeated beside every model.
        obs_series = (
            work.groupby("dataset")["observed_mean"].first().to_numpy(dtype=float) * 100.0
        )
        n_rows = 1 + len(present)
        y_pos = np.arange(n_rows, dtype=float)
        row_labels = ["Observed", *present]

        fig, (ax_l, ax_r) = plt.subplots(
            1, 2, sharey=True,
            figsize=figsize or (6.8, 2.55),
            gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.08},
        )
        dot_s = 13.0 if len(obs_series) >= 10 else 18.0
        jitter_lim = 0.14

        # ---- left: Observed (row 0) + predicted dataset-level means -------
        obs_median = float(np.median(obs_series))
        ax_l.axvline(obs_median, color="#7a828e", lw=0.85, ls=":", zorder=1)
        left_dists = [obs_series] + [
            100.0 * work.loc[work["method"].eq(m), "predicted_mean"].to_numpy(dtype=float)
            for m in present
        ]
        bp_l = ax_l.boxplot(
            left_dists, positions=y_pos, vert=False, widths=0.52,
            patch_artist=True, showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.15},
            whiskerprops={"color": "#444444", "linewidth": 0.85},
            capprops={"color": "#444444", "linewidth": 0.85},
        )
        for idx, patch in enumerate(bp_l["boxes"]):
            if idx == 0:
                patch.set_facecolor("#d4d8de")
                patch.set_edgecolor("#333333")
                patch.set_linewidth(0.95)
            else:
                col = method_colors[present[idx - 1]]
                patch.set_facecolor(to_rgba(col, 0.28))
                patch.set_edgecolor(col)
                patch.set_linewidth(0.95)
        for idx, vals in enumerate(left_dists):
            order = np.argsort(vals)
            offsets = np.linspace(-jitter_lim, jitter_lim, len(vals)) if len(vals) > 1 else np.zeros(1)
            col = "#4a5058" if idx == 0 else method_colors[present[idx - 1]]
            ax_l.scatter(
                vals[order], idx + offsets, s=dot_s,
                color=col, edgecolor="white", linewidth=0.35, alpha=0.88, zorder=3,
            )
        ax_l.set_title("Dataset-level means", fontsize=9.0, fontweight="bold", pad=5)
        ax_l.set_xlabel(
            "Default rate (%)" if task == "pd" else "Mean LGD (%)",
            fontsize=8.2, fontweight="bold",
        )

        # ---- right: signed bias (observed - predicted) for each model -----
        ax_r.plot([0.0, 0.0], [0.5, n_rows - 0.45], color="#444444", lw=0.95, ls="--", zorder=1)
        bias_dists = [
            100.0 * work.loc[work["method"].eq(m), "calibration_bias"].to_numpy(dtype=float)
            for m in present
        ]
        bp_r = ax_r.boxplot(
            bias_dists, positions=y_pos[1:], vert=False, widths=0.52,
            patch_artist=True, showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.15},
            whiskerprops={"color": "#444444", "linewidth": 0.85},
            capprops={"color": "#444444", "linewidth": 0.85},
        )
        for idx, patch in enumerate(bp_r["boxes"]):
            col = method_colors[present[idx]]
            patch.set_facecolor(to_rgba(col, 0.28))
            patch.set_edgecolor(col)
            patch.set_linewidth(0.95)
        for idx, vals in enumerate(bias_dists):
            order = np.argsort(vals)
            offsets = np.linspace(-jitter_lim, jitter_lim, len(vals)) if len(vals) > 1 else np.zeros(1)
            col = method_colors[present[idx]]
            ax_r.scatter(
                vals[order], (idx + 1) + offsets, s=dot_s,
                color=col, edgecolor="white", linewidth=0.35, alpha=0.88, zorder=3,
            )
        # Put directional cue cleanly inside the empty top (Observed) row.
        cue_tf = blended_transform_factory(ax_r.transAxes, ax_r.transData)
        ax_r.text(
            0.5, 0.0, "← overprediction   |   underprediction →",
            transform=cue_tf, ha="center", va="center",
            fontsize=7.4, color="#4f5660", style="italic",
        )
        ax_r.set_title("Signed bias", fontsize=9.0, fontweight="bold", pad=5)
        ax_r.set_xlabel("Observed − predicted (percentage points)", fontsize=8.2, fontweight="bold")

        # ---- shared styling across both merged panels ---------------------
        for ax in (ax_l, ax_r):
            ax.axhline(0.5, color="#c8cdd4", lw=0.8, zorder=1)
            ax.axhspan(-0.5, 0.5, color="#f5f6f8", zorder=0)
            ax.set_axisbelow(True)
            ax.grid(True, axis="x", color="#e6e6e6", lw=0.6)
            ax.grid(False, axis="y")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="x", labelsize=7.8)
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels(row_labels)
        ax_l.tick_params(axis="y", labelsize=8.2, length=0)
        ax_l.set_ylim(n_rows - 0.45, -0.55)
        _color_foundation_ticks(ax_l, axis="y")
        ax_l.get_yticklabels()[0].set_fontweight("bold")
        ax_l.get_yticklabels()[0].set_color("#222222")
        ax_r.tick_params(axis="y", left=False, labelleft=False)
        ax_r.spines["left"].set_color("#c8cdd4")

        fig.suptitle(
            f"{task_name} · Observed and predicted {'default rates' if task == 'pd' else 'LGD'} across datasets",
            fontsize=9.8, fontweight="bold", y=0.97, va="top",
        )
        fig.subplots_adjust(left=0.145, right=0.99, bottom=0.17, top=0.79, wspace=0.07)
        return _save(fig, out_dir, f"{task}_selected_calibration_summary")

    x = np.arange(len(present), dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=figsize or FIG_WIDE)

    # ---- left: dataset-level observed vs predicted distributions ----------
    ax = axes[0]
    dot_size = _strip_size(int(work.groupby("method")["dataset"].nunique().max() or 1))
    positions, distributions, specs = [], [], []
    for index, method in enumerate(present):
        method_data = work[work["method"].eq(method)]
        positions.extend([index - 0.18, index + 0.18])
        distributions.extend([
            100.0 * method_data["observed_mean"].to_numpy(dtype=float),
            100.0 * method_data["predicted_mean"].to_numpy(dtype=float),
        ])
        specs.extend([(method_colors[method], False),
                      (method_colors[method], True)])
    box = ax.boxplot(
        distributions, positions=positions, widths=0.28, patch_artist=True,
        showfliers=False, medianprops={"color": "black", "linewidth": 1.4},
    )
    for patch, (color, is_pred) in zip(box["boxes"], specs, strict=False):
        if is_pred:
            # Hatch takes the EDGE colour in matplotlib, so an edge in the
            # method colour keeps "one colour = one method" true here too.
            patch.set_facecolor("white")
            patch.set_edgecolor(color)
            patch.set_linewidth(1.4)
            patch.set_hatch("///")
        else:
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
            patch.set_edgecolor("black")
    for position, values, (color, is_pred) in zip(positions, distributions, specs, strict=False):
        offsets = (np.linspace(-0.045, 0.045, len(values))
                   if len(values) > 1 else np.zeros(len(values)))
        ax.scatter(
            position + offsets, values, s=dot_size ** 2,
            color="white" if is_pred else color,
            edgecolor=color if is_pred else "black",
            linewidth=1.0 if is_pred else 0.35, alpha=0.85, zorder=3,
        )
    ax.set_title("Distribution of dataset-level means",
                 fontsize=LABEL_FS, fontweight="bold")
    ax.set_ylabel("Dataset-level mean (%)", fontsize=LABEL_FS, fontweight="bold")
    # Key on THIS panel only -- the signed-difference panel has no
    # observed/predicted split, so a shared figure legend would mislabel it.
    _obs_pred_legend(ax)

    # ---- right: distribution of signed differences ------------------------
    ax = axes[1]
    bias_distributions = [
        100.0 * work.loc[work["method"].eq(method),
                         "calibration_bias"].to_numpy(dtype=float)
        for method in present
    ]
    box = ax.boxplot(
        bias_distributions, positions=x, widths=0.5, patch_artist=True,
        showfliers=False, medianprops={"color": "black", "linewidth": 1.4},
    )
    for patch, method in zip(box["boxes"], present, strict=False):
        patch.set_facecolor(method_colors[method])
        patch.set_alpha(0.45)
        patch.set_edgecolor("black")
    for position, values, method in zip(x, bias_distributions, present, strict=False):
        offsets = (np.linspace(-0.09, 0.09, len(values))
                   if len(values) > 1 else np.zeros(len(values)))
        ax.scatter(
            position + offsets, values, s=dot_size ** 2,
            color=method_colors[method], edgecolor="black", linewidth=0.35,
            alpha=0.8, zorder=3,
        )
    ax.axhline(0.0, color="0.35", lw=1.2, ls="--")
    ax.set_title("Signed bias", fontsize=LABEL_FS, fontweight="bold")
    ax.set_ylabel("Observed − predicted\n(percentage points)", fontsize=LABEL_FS, fontweight="bold")
    ax.set_xlabel("Negative = overprediction     Positive = underprediction",
                  fontsize=NOTE_FS, labelpad=12)

    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.set_xticks(x)
        # Project method-axis convention: 45-degree right-aligned display
        # names, foundation models in crimson.
        ax.set_xticklabels(present, rotation=45, ha="right")
        ax.tick_params(labelsize=TICK_FS)
        _color_foundation_ticks(ax, axis="x")
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle(
        f"{task_name} · Observed and predicted {'default rates' if task.lower() == 'pd' else 'LGD'} across datasets",
        fontsize=TITLE_FS, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out_dir, f"{task}_selected_calibration_summary")

def _decile_curve_points(y_true: np.ndarray, prediction: np.ndarray,
                         n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank the predictions into ``n_bins`` equal-count bins; return the
    per-bin (mean predicted, mean observed) pair. Rank-based splitting always
    yields exactly ``n_bins`` bins, tie-safe."""
    order = np.argsort(prediction, kind="stable")
    pred_means, obs_means = [], []
    for chunk in np.array_split(order, n_bins):
        pred_means.append(float(prediction[chunk].mean()))
        obs_means.append(float(y_true[chunk].mean()))
    return np.asarray(pred_means), np.asarray(obs_means)


def _fold_mean_deciles(path, task, n_bins):
    """Average corresponding risk bins across test folds within a dataset."""
    folds = _prediction_folds(path, task)
    if any(len(y) < n_bins for y, _ in folds):
        raise ValueError(f"Too few observations for {n_bins} bins in {path}")
    return np.mean([_decile_curve_points(y, p, n_bins) for y, p in folds], axis=0)


def calibration_decile_curve(
    df: pd.DataFrame,
    *,
    results_root: Path,
    task: str,
    experiment: str = "experiment1",
    hpo_mode: str = "HPO",
    methods: Sequence[str] | None = None,
    n_bins: int = 10,
    task_name: str | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Decile calibration curve, the credit-risk standard reliability view.

    Rank observations within each fold and average each bin's predicted
    and observed means over folds. Plot the mean of each coordinate
    across datasets. One line per method in the shared sweep colours,
    so ten bins per method stay readable; the dashed diagonal marks perfect
    calibration.
    """
    task = task.lower()
    if methods is None:
        methods = bias_comparison_methods(task)
    datasets = _ds_sorted(df["dataset"].astype(str).unique())   # paper order
    present = [m for m in methods if m in set(df["method"].astype(str))]

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for method in present:
        preds, obs = [], []
        for dataset in datasets:
            path = _result_npz_path(results_root, experiment=experiment,
                                    task=task, dataset=dataset, method=method,
                                    hpo_mode=hpo_mode)
            if not path.exists():
                logger.warning("Calibration deciles: missing %s", path)
                continue
            try:
                p, o = _fold_mean_deciles(path, task, n_bins)
            except (OSError, ValueError) as exc:
                logger.warning("Calibration deciles: skipping %s (%s)", path, exc)
                continue
            preds.append(p)
            obs.append(o)
        if preds:
            curves[method] = (np.mean(np.stack(preds), axis=0),
                              np.mean(np.stack(obs), axis=0))
    if not curves:
        logger.warning("calibration_decile_curve: no out-of-fold predictions found")
        return None

    task_name = task_name or task.upper()
    quantity = "default rate" if task == "pd" else "LGD"
    colors = _sweep_colors(sorted(curves))
    fig, ax = plt.subplots(figsize=FIG_SQUARE)
    # Shared limits + the y = x diagonal, exactly like the head-to-head scatter.
    all_vals = np.concatenate([np.concatenate(v) for v in curves.values()]) * 100.0
    lo, hi = float(all_vals.min()), float(all_vals.max())
    # Room for the dataset labels around the cloud: with an equal-aspect
    # square panel a tight limit leaves them nowhere to go but on the points.
    pad = 0.09 * ((hi - lo) or 1.0)
    # Regression estimates can be negative. Probabilities start at zero.
    lim = (lo - pad if lo < 0 else max(lo - pad, 0.0), hi + pad)
    ax.plot(lim, lim, color="0.4", lw=1.3, ls="--", zorder=1,
            label="perfect calibration (y = x)")
    for method in present:
        if method not in curves:
            continue
        p, o = curves[method]
        # Thin, marker-free lines: with four methods over ten deciles the
        # markers collided and hid where the curves actually separate.
        ax.plot(100.0 * p, 100.0 * o, lw=1.6, solid_capstyle="round",
                color=colors[method], zorder=3, label=_display_name(method))
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Mean predicted {quantity} per decile (%)",
                  fontsize=LABEL_FS, fontweight="bold")
    ax.set_ylabel(f"Mean observed {quantity} per decile (%)",
                  fontsize=LABEL_FS, fontweight="bold")
    ax.tick_params(labelsize=TICK_FS)
    ax.set_title(f"{task_name}: decile calibration curve (mean over datasets)",
                 fontsize=TITLE_FS, fontweight="bold")
    ax.legend(loc="upper left", fontsize=LEGEND_FS, framealpha=0.92)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save(fig, out_dir, f"{task}_calibration_deciles")


#: Datasets (rows) per per-dataset figure -- chosen to FILL one A4 page.
#:
#: These figures are 4 method columns wide and are included at 	extwidth, so
#: the page height they occupy is fixed by their aspect ratio:
#:     height_on_page = text_width x (fig_height / fig_width)
#: For A4 (210x297 mm) with 25 mm margins the text block is 160 x 247 mm; a
#: 3-line caption leaves ~229 mm of usable figure height, i.e. a target aspect
#: of at most 229/160 = 1.43.
#:
#: Measured aspects of the real figures (4 columns, tight bbox):
#:     rows   binned grid        density
#:        4   0.97 -> 156 mm     0.93 -> 148 mm
#:        5   1.21 -> 193 mm     1.16 -> 186 mm
#:        6   1.42 -> 227 mm     1.38 -> 221 mm   <-- ~97% of the page
#:        7   1.68 -> 268 mm     1.63 -> 261 mm   <-- OVERFLOWS the page
#: So 6 rows fills an A4 page almost exactly while 7 overflows it by ~17%
#: (7 rows had to be scaled down to fit, shrinking the tick labels with it).
#:
#: FOUR is used anyway, matching :data:`_DENSITY_ROWS_PER_PAGE`: six rows of
#: 4 panels each is legible in principle but dense to read on paper, and the two
#: per-dataset figures showing the same datasets x methods layout should page
#: identically. 14 PD datasets give 4 + 4 + 4 + 2 and 7 LGD datasets 4 + 3.
#:
#: The height cannot be reclaimed the way the density figure reclaims it. These
#: panels are ``set_aspect("equal", adjustable="box")`` because they carry a y = x
#: diagonal, so a taller slot becomes vertical gap rather than larger axes. Four
#: rows therefore use ~70% of the sheet, which is the cost of the wider layout.
_PER_DATASET_ROWS_PER_PAGE = 4

#: Per-panel size in inches. The height is the lever that sets the aspect above;
#: keep the two in step if you change either.
_PER_DATASET_PANEL_SIZE = (3.1, 2.8)

#: Ridge geometry for the binary (PD) prediction-density panels, in units of the
#: y distance between the two class rows. The ridge height USED to be a fraction
#: of the x range -- a length in prediction units applied to a distance in
#: outcome units -- which left ~half of every panel empty once predictions
#: spanned the full 0-100%. Expressing it against the separation makes the two
#: densities nearly meet: 0.92 leaves a visible 8%-of-separation gap so the grey
#: class baselines still read as separators.
_RIDGE_SEPARATION = 100.0
_RIDGE_HEIGHT_FRAC = 0.82
#: Breathing room below the lower baseline and above the upper ridge.
_RIDGE_MARGIN_FRAC = 0.06


#: A final page with fewer than this many rows is spread away instead of being
#: emitted. Set to 2, i.e. ONLY a single-row last page is rebalanced: that keeps
#: every earlier page at the A4-filling maximum (the point of the exercise),
#: while avoiding the one genuinely degenerate case -- a lone 4-panel strip on
#: its own sheet. A 2-row last page is just a normal half-page figure.
#: Raise this to 3 to trade page fill for uniform page heights
#: (14 datasets would then split 5 + 5 + 4 at ~81% fill instead of 6 + 6 + 2).
_MIN_ROWS_LAST_PAGE = 2


#: The prediction-density figures use FOUR datasets per page, not six: a density
#: panel needs more room per row than the binned grid to be readable at
#: \textwidth, and four rows keeps the two ridges (PD) and the KDE cloud (LGD)
#: legible. 14 PD datasets therefore split 4 + 4 + 4 + 2 and 7 LGD ones 4 + 3.
_DENSITY_ROWS_PER_PAGE = 4

#: Four rows of 2.8 in would leave a third of the A4 sheet empty, so the PD
#: density panels are made TALLER to take that space back -- extra height goes
#: straight into the ridges, which is exactly where it is useful.
#:
#: Height is free here. These figures are included at \textwidth, so the scale
#: factor -- and therefore every printed font size -- is set by the figure's
#: WIDTH alone (312 mm -> 160 mm, x0.513, which puts the panel ticks at 6.7 pt).
#: Growing the height changes the page fill and nothing else:
#:     h = 2.8 in -> aspect 0.93 -> 149 mm -> 65% of the 229 mm usable height
#:     h = 3.4 in -> aspect 1.09 -> 174 mm -> 76%
#:     h = 4.25 in -> aspect 1.37 -> 219 mm -> 96%   <-- chosen
#: The panels are portrait, which suits a ridge plot: the extra
#: room goes to the two class densities, whose separation is the thing being read.
#:
#: Only PD. The LGD panels are square (``set_aspect("equal", adjustable="box")``
#: below), so a slot taller than it is wide cannot be filled: the surplus would
#: reappear as vertical gaps between rows instead of larger axes. Four square
#: panels per row inherently use ~66% of the sheet, and that is the cost of
#: asking for four datasets per page rather than six.
_DENSITY_PD_PANEL_SIZE = (1.42, 1.94)


def _page_sizes(n_items: int, per_page: int) -> list[int]:
    """Rows per page: fill to ``per_page``, but never leave an orphan last page.

    ``per_page`` is the A4-filling maximum (see
    :data:`_PER_DATASET_ROWS_PER_PAGE`), so a page never EXCEEDS it. Greedy
    chunking can leave a straggler: with six rows per page, 7 datasets would be
    6 + 1, where a lone strip gets a sheet of its own. When the remainder is below
    :data:`_MIN_ROWS_LAST_PAGE` the same number of pages is used but the rows are
    spread as evenly as possible instead (7 -> 4 + 3). Otherwise pages are
    filled to ``per_page`` so each one uses as much of the A4 sheet as it can
    (14 -> 6 + 6 + 2: two pages at ~97% fill plus a half-page).
    """
    if n_items <= 0:
        return []
    n_pages = max(1, math.ceil(n_items / per_page))
    remainder = n_items % per_page
    if n_pages > 1 and remainder and remainder < min(_MIN_ROWS_LAST_PAGE, per_page):
        base, extra = divmod(n_items, n_pages)
        return [base + (1 if i < extra else 0) for i in range(n_pages)]
    return [min(per_page, n_items - i * per_page) for i in range(n_pages)]


def _paged(items: Sequence[str], per_page: int | None = None):
    """Yield ``(page_index, n_pages, chunk)`` for a per-dataset figure.

    ``per_page`` defaults to :data:`_PER_DATASET_ROWS_PER_PAGE` at CALL time (a
    default argument would bind the constant at import time, so overriding the
    module constant would silently have no effect).
    """
    per_page = int(per_page or _PER_DATASET_ROWS_PER_PAGE)
    sizes = _page_sizes(len(items), per_page)
    start = 0
    for index, size in enumerate(sizes, start=1):
        yield index, len(sizes), list(items[start:start + size])
        start += size


def _oof_pairs_by_dataset(
    df: pd.DataFrame,
    *,
    results_root: Path,
    task: str,
    experiment: str,
    hpo_mode: str,
    present: Sequence[str],
    datasets: Sequence[str],
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """``{(dataset, method): (prediction, actual)}`` from the stored npz files."""
    out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for dataset in datasets:
        for method in present:
            path = _result_npz_path(results_root, experiment=experiment, task=task,
                                    dataset=dataset, method=method, hpo_mode=hpo_mode)
            if not path.exists():
                continue
            try:
                y_true, prediction, _ = _load_oof_prediction_pair(path, task)
            except (OSError, ValueError) as exc:
                logger.warning("per-dataset calibration: skipping %s (%s)", path, exc)
                continue
            out[(dataset, method)] = (np.asarray(prediction, dtype=float),
                                      np.asarray(y_true, dtype=float))
    return out


def per_dataset_calibration_grid(
    df: pd.DataFrame,
    *,
    results_root: Path,
    task: str,
    experiment: str = "experiment1",
    hpo_mode: str = "HPO",
    methods: Sequence[str] | None = None,
    task_name: str | None = None,
    n_bins: int = 20,
    panel_size: tuple[float, float] | None = None,
    rows_per_page: int | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    """Binned predicted (x) versus actual (y) per DATASET and per METHOD.

    WHAT EACH PANEL SHOWS. One row = one dataset, one column = one method.
    Every dot is a *bin of loans*, not a loan: the dataset's pooled
    out-of-fold predictions are sorted and cut into ``n_bins`` (default 20)
    equal-count bins, and for each bin we plot

    * **x** = the mean PREDICTED value inside that bin, and
    * **y** = the mean ACTUAL outcome of the same loans (for PD, the observed
      default *rate* in the bin; for LGD, the mean realised LGD),

    with the dot AREA proportional to the bin's share of the dataset. Binning
    is what makes a binary PD outcome plottable on a y axis: individual actuals
    are only 0 or 1, whereas a bin of them has a frequency. So the 20 dots walk
    from the method's lowest-risk to its highest-risk predictions, and their
    vertical distance from the dashed ``y = x`` line is the calibration error
    in that risk band -- above the line the method UNDERpredicts, below it
    overpredicts.

    Axis limits are shared within a row so the diagonal is comparable across
    the methods being compared. Returns one path PER PAGE.
    For the raw, unbinned distribution see
    :func:`per_dataset_prediction_density`.
    """
    task = task.lower()
    panel_size = panel_size or _PER_DATASET_PANEL_SIZE
    if methods is None:
        methods = bias_comparison_methods(task)
    available = set(df["method"].astype(str))
    present = [m for m in methods if m in available]
    if not present:
        logger.warning("per_dataset_calibration_grid: none of %s present", methods)
        return []
    datasets = _ds_sorted(df["dataset"].astype(str).unique())
    pairs = _oof_pairs_by_dataset(df, results_root=results_root, task=task,
                                  experiment=experiment, hpo_mode=hpo_mode,
                                  present=present, datasets=datasets)
    present = [m for m in present if any((d, m) in pairs for d in datasets)]
    rows_all = [d for d in datasets if any((d, m) in pairs for m in present)]
    if not rows_all:
        logger.warning("per_dataset_calibration_grid: no out-of-fold predictions found")
        return []

    task_name = task_name or task.upper()
    quantity = "default rate" if task == "pd" else "LGD"
    method_colors = _sweep_colors(present)
    # Bigger axis numbers: these panels are read at page scale, where the
    # shared TICK_FS was too small to make out.
    tick_fs = TICK_FS + 1
    paths: list[Path] = []

    for page, n_pages, rows in _paged(rows_all, rows_per_page):
        n_rows, n_cols = len(rows), len(present)
        fig, axes = plt.subplots(
            n_rows, n_cols, squeeze=False,
            figsize=(panel_size[0] * n_cols, panel_size[1] * n_rows),
        )
        for r, dataset in enumerate(rows):
            row_vals = [v for m in present if (dataset, m) in pairs
                        for v in pairs[(dataset, m)]]
            flat = np.concatenate([np.asarray(v).ravel() for v in row_vals])
            lo, hi = float(np.nanmin(flat)), float(np.nanmax(flat))
            pad = 0.06 * ((hi - lo) or 1.0)
            lim = (100.0 * (lo - pad), 100.0 * (hi + pad))
            for c, method in enumerate(present):
                ax = axes[r][c]
                ax.set_axisbelow(True)
                ax.plot(lim, lim, color="0.4", lw=1.2, ls="--", zorder=1)
                if (dataset, method) in pairs:
                    prediction, actual = pairs[(dataset, method)]
                    order = np.argsort(prediction, kind="stable")
                    bins = [b for b in np.array_split(order, min(n_bins, max(len(order), 1)))
                            if len(b)]
                    px = np.array([prediction[b].mean() for b in bins])
                    py = np.array([actual[b].mean() for b in bins])
                    share = np.array([len(b) for b in bins], dtype=float)
                    share = share / share.sum() if share.sum() else share
                    # Smaller dots than before: at 20 bins the previous sizes
                    # overlapped and hid the shape of the curve.
                    ax.scatter(100.0 * px, 100.0 * py,
                               s=14.0 + 260.0 * share, color=method_colors[method],
                               edgecolor="black", linewidth=0.4, alpha=0.85, zorder=3)
                else:
                    ax.text(0.5, 0.5, "no result", transform=ax.transAxes,
                            ha="center", va="center", fontsize=NOTE_FS, color="0.5")
                ax.set_xlim(lim)
                ax.set_ylim(lim)
                ax.set_aspect("equal", adjustable="box")
                ax.tick_params(labelsize=tick_fs)
                ax.grid(True, alpha=0.25)
                if r == 0:
                    ax.set_title(_display_name(method), fontsize=LABEL_FS,
                                 fontweight="bold",
                                 color=FOUNDATION_LABEL_COLOR if method in _foundation_methods() else "black")
                if c == 0:
                    ax.set_ylabel(textwrap.fill(_ds_name(dataset), 18), fontsize=tick_fs,
                                  rotation=0, ha="right", va="center", fontweight="bold")
        fig.supylabel(f"Observed {quantity} (%)", fontsize=tick_fs, fontweight="bold", x=0.01)
        fig.supxlabel(f"Predicted {quantity} (%)", fontsize=tick_fs, fontweight="bold", y=0.02)
        page_note = f" -- page {page} of {n_pages}" if n_pages > 1 else ""
        fig.suptitle(
            f"{task_name}: predicted versus actual per dataset{page_note}\n"
            f"each dot = one of {n_bins} equal-count prediction bins "
            f"(area = share of loans); dashed = perfect calibration",
            fontsize=TITLE_FS, fontweight="bold",
        )
        # Reserve a FIXED 0.62 in for the two-line suptitle. A fraction of the
        # figure height (the old 0.45/n_rows) asked tight_layout for margins it
        # could not satisfy on short pages, which it warned about and ignored.
        fig.tight_layout(rect=(0.025, 0.28 / fig.get_figheight(), 1, 1 - 0.62 / fig.get_figheight()))
        stem = f"{task}_per_dataset_calibration"
        if n_pages > 1:
            stem = f"{stem}_p{page}"
        saved = _save(fig, out_dir, stem)
        if saved:
            paths.append(saved)
    return paths


def per_dataset_prediction_density(
    df: pd.DataFrame,
    *,
    results_root: Path,
    task: str,
    experiment: str = "experiment1",
    hpo_mode: str = "HPO",
    methods: Sequence[str] | None = None,
    task_name: str | None = None,
    panel_size: tuple[float, float] | None = None,
    rows_per_page: int | None = None,
    out_dir: Path | None = None,
) -> list[Path]:
    """Actual versus predicted as a smooth DENSITY, per dataset and method.

    The companion to :func:`per_dataset_calibration_grid`: instead of 20
    aggregated bins it shows where the individual loans actually sit, so the
    spread of the predictions is visible and not just the bin means.

    * **LGD (continuous actual)** -- a filled 2D kernel-density estimate of the
      held-out pairs. The diagonal marks exact prediction for an individual
      loan. Calibration concerns the conditional mean at a given prediction.
    * **PD (binary actual)** -- a 2D density is degenerate when the actual is
      only 0 or 1, so each panel shows the two class-conditional densities of
      the predicted probability: the filled curve rising from the y = 0 row is
      the distribution of predictions for loans that did NOT default, the one
      from the y = 1 row is for loans that DID. The axes keep the same meaning
      (x = predicted, y = actual); separation between the two curves is
      discrimination, and their positions relative to the class base rates are
      calibration.

    Returns one path PER PAGE, :data:`_DENSITY_ROWS_PER_PAGE` datasets each.
    """
    task = task.lower()
    if panel_size is None:
        # PD gets the taller density panel (see _DENSITY_PD_PANEL_SIZE) so four
        # rows fill the A4 sheet. LGD panels are square (set_aspect("equal")) at
        # the same paper-scale column width so fonts print identically in both.
        panel_size = (_DENSITY_PD_PANEL_SIZE if task == "pd"
                      else (_DENSITY_PD_PANEL_SIZE[0], _DENSITY_PD_PANEL_SIZE[0]))
    if methods is None:
        methods = bias_comparison_methods(task)
    available = set(df["method"].astype(str))
    present = [m for m in methods if m in available]
    if not present:
        logger.warning("per_dataset_prediction_density: none of %s present", methods)
        return []
    datasets = _ds_sorted(df["dataset"].astype(str).unique())
    pairs = _oof_pairs_by_dataset(df, results_root=results_root, task=task,
                                  experiment=experiment, hpo_mode=hpo_mode,
                                  present=present, datasets=datasets)
    present = [m for m in present if any((d, m) in pairs for d in datasets)]
    rows_all = [d for d in datasets if any((d, m) in pairs for m in present)]
    if not rows_all:
        logger.warning("per_dataset_prediction_density: no out-of-fold predictions found")
        return []

    task_name = task_name or task.upper()
    is_binary = task == "pd"
    method_colors = _sweep_colors(present)
    paths: list[Path] = []
    rng = np.random.default_rng(0)          # deterministic subsample for the KDE

    def _kde_1d(values: np.ndarray, grid: np.ndarray, *, bounded: bool = False):
        """Gaussian KDE on ``grid``; None when scipy or the data can't support it.

        When ``bounded`` is True (probabilities in ``[0, 100]``), reflect values
        across 0 and 100 so density mass does not leak into impossible negative
        or >100% probabilities.
        """
        values = values[np.isfinite(values)]
        if len(values) < 5 or np.allclose(values, values[0]):
            return None
        if len(values) > 20000:
            values = values[rng.choice(len(values), 20000, replace=False)]
        if bounded:
            values = np.clip(values, 0.0, 100.0)
        try:
            from scipy.stats import gaussian_kde
            if bounded:
                reflected = np.concatenate([-values, values, 200.0 - values])
                return gaussian_kde(reflected)(grid) * 3.0
            return gaussian_kde(values)(grid)
        except Exception:  # noqa: BLE001 -- fall back to a histogram outline
            hist, edges = np.histogram(values, bins=40, range=(grid[0], grid[-1]),
                                       density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            return np.interp(grid, centers, hist)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    for page, n_pages, rows in _paged(
            rows_all, rows_per_page or _DENSITY_ROWS_PER_PAGE):
        n_rows, n_cols = len(rows), len(present)
        fig_w = panel_size[0] * n_cols + (1.35 if is_binary else 1.55)
        fig_h = panel_size[1] * n_rows + (1.05 if is_binary else 1.15)
        fig, axes = plt.subplots(
            n_rows, n_cols, squeeze=False,
            figsize=(fig_w, fig_h),
        )
        for r, dataset in enumerate(rows):
            obs_mean = None
            for m in present:
                if (dataset, m) in pairs:
                    obs_mean = 100.0 * float(np.nanmean(pairs[(dataset, m)][1]))
                    break
            if is_binary:
                lim = (-2.0, 102.0)
                obs_dr = obs_mean
            else:
                row_vals = [v for m in present if (dataset, m) in pairs
                            for v in pairs[(dataset, m)]]
                flat = np.concatenate([np.asarray(v).ravel() for v in row_vals])
                lo, hi = float(np.nanmin(flat)), float(np.nanmax(flat))
                pad = 0.04 * ((hi - lo) or 1.0)
                lim = (100.0 * (lo - pad), 100.0 * (hi + pad))
                obs_dr = None
            for c, method in enumerate(present):
                ax = axes[r][c]
                ax.set_axisbelow(True)
                color = method_colors[method]
                if (dataset, method) not in pairs:
                    ax.text(0.5, 0.5, "no result", transform=ax.transAxes,
                            ha="center", va="center", fontsize=8.5, color="0.5")
                elif is_binary:
                    prediction, actual = pairs[(dataset, method)]
                    grid = np.linspace(0.0, 100.0, 256)
                    # Two class-conditional densities, drawn as ridges rising
                    # from y = 0 (No default) and y = _RIDGE_SEPARATION (Default).
                    for cls in (0.0, 1.0):
                        vals = 100.0 * prediction[actual == cls]
                        dens = _kde_1d(vals, grid, bounded=True)
                        base = _RIDGE_SEPARATION * cls
                        ax.axhline(base, color="#8c8c8c", lw=0.7, zorder=1)
                        if dens is None or not np.isfinite(dens).any() or dens.max() <= 0:
                            continue
                        dens = dens / dens.max()
                        top = base + _RIDGE_HEIGHT_FRAC * _RIDGE_SEPARATION * dens
                        ax.fill_between(
                            grid, base, top,
                            color=color,
                            alpha=0.22 if cls == 0 else 0.65,
                            lw=0.0, zorder=2 + int(cls),
                        )
                        ax.plot(
                            grid, top,
                            color=color,
                            lw=0.95 if cls == 0 else 1.2,
                            alpha=0.75 if cls == 0 else 0.98,
                            zorder=3 + int(cls),
                        )
                    if obs_dr is not None and np.isfinite(obs_dr):
                        ax.axvline(obs_dr, color="#333333", ls="--", lw=0.85,
                                   alpha=0.75, zorder=5)
                    margin = _RIDGE_MARGIN_FRAC * _RIDGE_SEPARATION
                    ax.set_ylim(
                        -margin,
                        _RIDGE_SEPARATION * (1.0 + _RIDGE_HEIGHT_FRAC) + margin,
                    )
                    ax.set_xlim(lim)
                    ax.set_xticks([0, 50, 100])
                    ax.set_yticks([
                        0.32 * _RIDGE_SEPARATION,
                        (1.0 + 0.32) * _RIDGE_SEPARATION,
                    ])
                    ax.set_yticklabels(
                        ["No default", "Default"] if c == 0 else ["", ""],
                        fontsize=7.5, color="#555555",
                    )
                    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
                    ax.tick_params(axis="y", length=0, pad=3)
                    is_bottom = (r == n_rows - 1)
                    ax.tick_params(
                        axis="x",
                        labelsize=8.0,
                        bottom=is_bottom,
                        labelbottom=is_bottom,
                        length=3 if is_bottom else 0,
                        color="#8c8c8c",
                        labelcolor="#333333",
                    )
                    ax.grid(False)
                else:
                    prediction, actual = pairs[(dataset, method)]
                    # Diagonal drawn ON TOP of the filled density (which would
                    # otherwise bury it) but semi-transparent so it does not
                    # mask the contours it crosses.
                    ax.plot(lim, lim, color="#333333", lw=1.0, ls="--", zorder=6,
                            alpha=0.85)
                    px, py = 100.0 * prediction, 100.0 * actual
                    if len(px) > 20000:                    # keep the KDE tractable
                        pick = rng.choice(len(px), 20000, replace=False)
                        px, py = px[pick], py[pick]
                    drawn = False
                    try:
                        from scipy.stats import gaussian_kde
                        if len(px) >= 10 and px.std() > 0 and py.std() > 0:
                            gx, gy = np.mgrid[lim[0]:lim[1]:80j, lim[0]:lim[1]:80j]
                            dens = gaussian_kde(np.vstack([px, py]))(
                                np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
                            cmap = LinearSegmentedColormap.from_list(
                                f"_{method}_dens", ["#ffffff", color])
                            ax.contourf(gx, gy, dens, levels=12, cmap=cmap, zorder=2)
                            drawn = True
                    except Exception:  # noqa: BLE001
                        drawn = False
                    if not drawn:                          # hexbin fallback
                        cmap = LinearSegmentedColormap.from_list(
                            f"_{method}_dens", ["#ffffff", color])
                        ax.hexbin(px, py, gridsize=30, mincnt=1, cmap=cmap,
                                  linewidths=0.0, zorder=2)
                    ax.set_xlim(lim)
                    ax.set_ylim(lim)
                    ax.set_aspect("equal", adjustable="box")
                    ticks_lgd = [t for t in (0, 50, 100) if lim[0] - 5 <= t <= lim[1] + 5]
                    if ticks_lgd:
                        ax.set_xticks(ticks_lgd)
                        ax.set_yticks(ticks_lgd)
                    ax.spines[["top", "right"]].set_visible(False)
                    for sp in ("left", "bottom"):
                        ax.spines[sp].set_color("#8c8c8c")
                        ax.spines[sp].set_linewidth(0.7)
                    is_bottom = (r == n_rows - 1)
                    is_left = (c == 0)
                    ax.tick_params(
                        axis="x",
                        labelsize=8.0,
                        bottom=is_bottom,
                        labelbottom=is_bottom,
                        length=3 if is_bottom else 0,
                        color="#8c8c8c",
                        labelcolor="#333333",
                    )
                    ax.tick_params(
                        axis="y",
                        labelsize=8.0,
                        left=is_left,
                        labelleft=is_left,
                        length=3 if is_left else 0,
                        color="#8c8c8c",
                        labelcolor="#333333",
                    )
                    ax.grid(True, color="#e6e6e6", lw=0.5, alpha=0.65)
                if r == 0:
                    ax.set_title(
                        _display_name(method),
                        fontsize=10.0,
                        fontweight="bold",
                        color=FOUNDATION_LABEL_COLOR if method in _foundation_methods() else "#1a1a1a",
                        pad=6,
                    )
                if c == 0:
                    ds_label = textwrap.fill(_ds_name(dataset), 16, break_long_words=False)
                    if obs_mean is not None and np.isfinite(obs_mean):
                        tag = "DR" if is_binary else "Mean"
                        ds_label = f"{ds_label}\n({tag}: {obs_mean:.1f}%)"
                    ax.set_ylabel(
                        ds_label, fontsize=8.5, rotation=0, ha="right",
                        va="center", fontweight="bold", color="#1a1a1a",
                        labelpad=8, linespacing=1.15,
                    )
        page_note = f" (page {page} of {n_pages})" if n_pages > 1 else ""
        detail = ("Predicted default probability by realized outcome" if is_binary
                  else "Predicted and realized losses")
        fig.suptitle(f"{task_name} · {detail}{page_note}",
                     fontsize=12.0, fontweight="bold", y=1.0 - 0.16 / fig_h)
        if is_binary:
            legend_handles = [
                Patch(facecolor="#4d4d4d", edgecolor="#333333", alpha=0.65, lw=1.0,
                      label="Default (upper ridge)"),
                Patch(facecolor="#4d4d4d", edgecolor="#555555", alpha=0.22, lw=0.9,
                      label="No default (lower ridge)"),
                Line2D([], [], color="#333333", ls="--", lw=0.9,
                       label="Observed default rate"),
            ]
            fig.legend(
                handles=legend_handles, loc="upper center", ncol=3, frameon=False,
                fontsize=8.2, bbox_to_anchor=(0.56, 1.0 - 0.40 / fig_h),
                handletextpad=0.5, columnspacing=1.4,
            )
            fig.supxlabel("Predicted default probability (%)",
                          fontsize=9.5, fontweight="bold", x=0.58, y=0.14 / fig_h)
            fig.subplots_adjust(
                left=0.24, right=0.985,
                bottom=0.52 / fig_h,
                top=1.0 - 0.88 / fig_h,
                wspace=0.14, hspace=0.22,
            )
        else:
            legend_handles = [
                Line2D([], [], color="#333333", ls="--", lw=1.0,
                       label="Predicted LGD = realized LGD"),
                Patch(facecolor="#4d4d4d", edgecolor="none", alpha=0.55,
                      label="Darker shading indicates higher density"),
            ]
            fig.legend(
                handles=legend_handles, loc="upper center", ncol=2, frameon=False,
                fontsize=8.2, bbox_to_anchor=(0.58, 1.0 - 0.40 / fig_h),
                handletextpad=0.5, columnspacing=1.5,
            )
            fig.supylabel("Realized LGD (%)", fontsize=9.5, fontweight="bold", x=0.015)
            fig.supxlabel("Predicted LGD (%)", fontsize=9.5, fontweight="bold",
                          x=0.60, y=0.14 / fig_h)
            fig.subplots_adjust(
                left=0.26, right=0.985,
                bottom=0.54 / fig_h,
                top=1.0 - 0.88 / fig_h,
                wspace=0.14, hspace=0.18,
            )
        stem = f"{task}_per_dataset_prediction_density"
        if n_pages > 1:
            stem = f"{stem}_p{page}"
        saved = _save(fig, out_dir, stem)
        if saved:
            paths.append(saved)
    return paths
def _short_decimal(value: float, decimals: int) -> str:
    """'.775' rather than '0.775': the leading zero is the same on every cell."""
    if pd.isna(value):
        return ""
    text = f"{value:.{decimals}f}"
    if text.startswith("0."):
        return text[1:]
    if text.startswith("-0."):
        return "−" + text[2:]
    return text.replace("-", "−")


def _method_matrix(
    pivot: pd.DataFrame,
    *,
    labels: pd.DataFrame,
    title: str,
    cbar_label: str,
    stem: str,
    out_dir: Path | None,
    cmap,
    norm=None,
    vmin=None,
    vmax=None,
    cbar_ticks=None,
    figsize: tuple[float, float] | None = None,
) -> Path | None:
    """Methods x datasets matrix, one row per method, sized for an A4 page.

    ``pivot`` arrives as datasets x methods with the methods already in their
    display order (best first). Methods become rows so a 40-method roster runs
    down the page rather than across it: every cell is wide enough for a
    three-digit value and every method name is horizontal.
    """
    data = pivot.T
    text = labels.T
    n_methods, n_datasets = data.shape
    cell_w, cell_h = 0.44, 0.235
    width = 2.9 + cell_w * n_datasets + 0.9
    height = 2.15 + cell_h * n_methods
    fig, ax = plt.subplots(figsize=figsize or (width, height))
    ax.set_facecolor("#e6e6e6")   # a missing run reads as grey, not as a pale score
    annot_fs = 8.2 if n_datasets > 10 else 9
    sns.heatmap(data, annot=text, fmt="", cmap=cmap, norm=norm, vmin=vmin, vmax=vmax,
                linewidths=.4, linecolor="white", ax=ax, xticklabels=True, yticklabels=True,
                annot_kws={"size": annot_fs},
                cbar_kws={"label": cbar_label, "pad": .015, "fraction": .05, "aspect": 40,
                          **({"ticks": cbar_ticks} if cbar_ticks is not None else {})})
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.tick_params(axis="both", length=0, labelsize=9.5)
    _color_foundation_ticks(ax, "y")
    ax.set_xticks(np.arange(n_datasets) + .5,
                  [textwrap.fill(_ds_name(d), 26, break_long_words=False) for d in data.columns],
                  rotation=90, ha="center", va="top", fontsize=9, linespacing=.95)
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(labelsize=9)
        cbar.set_label(cbar_label, fontsize=10)
    fig.tight_layout()
    return _save(fig, out_dir, stem)


def performance_heatmap(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    higher_is_better: bool = True,
    cmap: str | None = None,
    fmt: str | None = None,
    figsize: tuple[float, float] | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Methods x datasets matrix of ``metric`` (mean across folds).

    Rows are sorted best -> worst by the method's mean over its datasets; the
    colour map runs red (poor) to green (good) whichever way the metric points.
    Normalized scores use a fixed 0-1 scale and R2 a scale centred on zero.
    """
    mean_col = _resolve_mean_column(df, metric)
    pivot = _order_datasets_index(
        dataset_averages(df, df[[mean_col]])[mean_col].unstack())
    method_order = pivot.mean(axis=0).sort_values(ascending=not higher_is_better, kind="stable").index
    pivot = pivot[method_order]
    if pivot.empty:
        return None
    cmap = cmap or ("RdYlGn" if higher_is_better else "RdYlGn_r")
    pm = _pretty_metric(metric)
    normalized = metric.upper() in {"NORMALIZED_AUC", "NORMALIZED_R2"}
    decimals = 2 if normalized else 3
    if fmt is not None:
        labels = pivot.map(lambda v: "" if pd.isna(v) else format(v, fmt))
    else:
        labels = pivot.map(lambda v: _short_decimal(v, decimals))
    scale = {}
    if normalized:
        scale = dict(vmin=0, vmax=1, cbar_ticks=[0, .25, .5, .75, 1])
    elif metric.upper() == "R2":
        abs_max = float(np.nanmax(np.abs(pivot.values)))
        scale = dict(vmin=-abs_max, vmax=abs_max)
    else:
        scale = dict(vmin=float(np.nanmin(pivot.values)), vmax=float(np.nanmax(pivot.values)))
    title = f"{task_name} · {pm} by dataset"
    return _method_matrix(
        pivot, labels=labels, title=title,
        cbar_label=(f"{pm} (0 = worst, 1 = best on the dataset)" if normalized
                    else f"Held-out {pm}"),
        stem=f"{task_name.lower()}_heatmap_{metric.lower()}", out_dir=out_dir, cmap=cmap,
        figsize=figsize, **scale)


# ---------------------------------------------------------------------------
#  Method ranking bar chart
# ---------------------------------------------------------------------------

def method_ranking_bars(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    higher_is_better: bool = True,
    figsize: tuple[int, int] | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Mean of the per-dataset ranks, ordered from the best observed rank."""
    by_dataset = _rank_pivot(df, metric, higher_is_better)
    ranks = by_dataset.mean().dropna().sort_values(kind="stable")
    if ranks.empty:
        return None
    return _method_bar(
        ranks, title=f"{task_name} · Method ranking by {_pretty_metric(metric)}",
        ylabel="Mean within-dataset rank (1 = best)", value_fmt="{:.2f}", y_floor=0,
        stem=f"{task_name.lower()}_ranking_{metric.lower()}", out_dir=out_dir, figsize=figsize,
    )


def normalized_dataset_scores(df, metric, *, expected_folds=5):
    """Min–max scale complete dataset scores. A dataset with no spread contributes no score."""
    if metric not in {"AUC", "R2"}:
        raise ValueError("Normalized scores are defined here for AUC and R2.")
    col = _resolve_mean_column(df, metric)
    if "fold_id" in df:
        from src.utils.result_summary import dataset_fold_means

        scores = dataset_fold_means(df, [col], expected_folds=expected_folds)[col]
    else:
        valid = df.loc[np.isfinite(df[col])]
        if expected_folds is not None and "n_folds" in valid:
            valid = valid[valid.n_folds.eq(expected_folds)]
        scores = valid.groupby(["dataset", "method"])[col].mean()
    scores = scores.unstack()
    worst = scores.min(axis=1)
    span = scores.max(axis=1) - worst
    return scores.sub(worst, axis="index").div(span.where(span.gt(0)), axis="index")


def normalized_score_plot(scores, metric, *, task_name, out_dir):
    """Show the dataset matrix and method bars using the same renderers as the raw metric."""
    long = scores.stack().rename("metric.normalized_" + metric).reset_index()
    if long.empty:
        return None
    name = "normalized_" + metric
    performance_heatmap(long, name, task_name=task_name, out_dir=out_dir)
    return metric_bars(long, name, task_name=task_name, out_dir=out_dir)


def normalized_dataset_dots(scores, metric, *, task_name, out_dir):
    """Every normalized dataset score per method, in the order of the mean bars.

    One row per method (best mean on top). Dots are datasets, coloured by model
    class; the grey band spans the middle half of the datasets and the black
    diamond marks the mean that the bar chart reports. A method that lacks
    some datasets states how many it has.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    scores = scores.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    order = scores.mean().sort_index().sort_values(ascending=False, kind="stable").index.tolist()
    if not order:
        return None
    n = len(order)
    total = int(scores.notna().any(axis=1).sum())
    fig, ax = plt.subplots(figsize=(7.4, 1.75 + .25 * n))
    for y, method in enumerate(order):
        values = scores[method].dropna().sort_values()
        if values.empty:
            continue
        q1, q3 = values.quantile([.25, .75])
        ax.plot([q1, q3], [y, y], color="#c9c9c9", lw=6.5, solid_capstyle="round", zorder=1)
        # Spread equal-looking scores vertically so overlapping datasets stay visible.
        offsets = np.zeros(len(values))
        for i in range(1, len(values)):
            if values.iloc[i] - values.iloc[i - 1] < .012:
                offsets[i] = -offsets[i - 1] if offsets[i - 1] else .17
        ax.scatter(values, y + offsets, s=15, color=_method_class_color(method), alpha=.85,
                   edgecolors="white", linewidths=.35, zorder=2)
        ax.scatter(values.mean(), y, marker="D", s=30, color="black", zorder=3)
        if len(values) < total:
            ax.text(1.02, y, f"{len(values)} of {total}", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=8, color="#666666")
    ax.set_yticks(range(n), order)
    ax.set_ylim(n - .4, -.6)
    ax.set_xlim(-.03, 1.03)
    ax.set_xticks([0, .25, .5, .75, 1], ["0\nworst", ".25", ".5", ".75", "1\nbest"])
    metric_label = _pretty_metric(metric)
    ax.set_xlabel(f"Normalized {metric_label} (0 = worst, 1 = best)", fontsize=11)
    ax.tick_params(axis="y", length=0, labelsize=9.5)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e1e1e1", lw=.6)
    ax.spines[["top", "right"]].set_visible(False)
    _color_foundation_ticks(ax, "y")
    present = [c for c in METHOD_CLASS_ORDER if any(_method_class(m) == c for m in order)]
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=METHOD_CLASS_COLORS[c], label=c)
               for c in present]
    handles += [Line2D([], [], ls="", marker="D", ms=5, color="black", label="Mean"),
                Patch(color="#c9c9c9", label="Middle 50%")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=len(handles),
              frameon=False, fontsize=8.5, handletextpad=.3, columnspacing=1.0, borderaxespad=.3)
    ax.set_title(f"{task_name} · Variation in relative performance across datasets",
                 fontsize=13, fontweight="bold", pad=24)
    fig.tight_layout()
    return _save(fig, out_dir, f"{task_name.lower()}_dataset_dots_normalized_{metric.lower()}")


# ---------------------------------------------------------------------------
#  Per-dataset bars
# ---------------------------------------------------------------------------

def per_dataset_bars(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    figsize: tuple[int, int] = (24, 10),
    methods: Sequence[str] | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Grouped bar chart with one bar per (dataset, method)."""
    mean_col = _resolve_mean_column(df, metric)
    sub = df[["dataset", "method", mean_col]].copy()
    if methods:
        sub = sub[sub["method"].isin(methods)]
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(data=sub, x="dataset", y=mean_col, hue="method", ax=ax, errorbar=None,
                order=_ds_sorted(sub["dataset"].astype(str).unique()))
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    _style_dataset_axis(ax, "x")           # x ticks are datasets -> registry labels
    ax.tick_params(labelsize=TICK_FS)
    ax.set_ylabel(_pretty_metric(metric), fontsize=LABEL_FS, fontweight="bold")
    ax.set_title(f"{task_name} per-dataset {_pretty_metric(metric)}",
                 fontsize=TITLE_FS, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.18, 1.0), fontsize=LEGEND_FS)
    leg = ax.get_legend()                                  # standardise method names
    if leg is not None:
        for t in leg.get_texts():
            t.set_text(_display_name(t.get_text()))
    plt.tight_layout()
    return _save(fig, out_dir, f"{task_name.lower()}_per_dataset_{metric.lower()}")


# ---------------------------------------------------------------------------
#  Experiment 2 (learning curve) + Experiment 3 (imbalance curve)
# ---------------------------------------------------------------------------

_SMOOTH_WINDOW_VARIANTS = {
    "less": 0.60,
    "standard": 1.00,
    "more": 1.50,
}


def _normalise_smooth_window(window: str) -> str:
    window = str(window).lower()
    if window not in _SMOOTH_WINDOW_VARIANTS:
        raise ValueError(
            f"Unknown smooth_window={window!r}; expected one of "
            f"{sorted(_SMOOTH_WINDOW_VARIANTS)}"
        )
    return window


def _sweep_window_size(n: int, smooth_window: str = "standard") -> int:
    """Rolling-window size for a sweep curve.

    ``standard`` is the historical ``len // 12`` rule. ``less`` averages fewer
    neighbouring points; ``more`` uses a wider window.
    """
    smooth_window = _normalise_smooth_window(smooth_window)
    base = max(3, int(n) // 12)
    return max(3, int(round(base * _SMOOTH_WINDOW_VARIANTS[smooth_window])))


def _smooth_suffix(prefix: str, smooth_window: str) -> str:
    smooth_window = _normalise_smooth_window(smooth_window)
    return prefix if smooth_window == "standard" else f"{prefix}_{smooth_window}"


def _sweep_moving_average(y, *, smooth_window: str = "standard") -> np.ndarray:
    """Centered rolling mean used by every pooled sweep moving-average view."""
    ser = pd.Series(np.asarray(y, dtype=float))
    if ser.empty:
        return np.asarray([], dtype=float)
    win = _sweep_window_size(len(ser), smooth_window)
    return ser.rolling(win, min_periods=1, center=True).mean().to_numpy()


def pooled_sweep_scores(df, metric, *, sweep_axis):
    """Return the mean fold-averaged score across datasets at each setting."""
    col = _resolve_mean_column(df, metric)
    keys = ["method", "sweep_value"]
    rows = df.loc[df.sweep_axis.eq(sweep_axis)].dropna(subset=[col, "sweep_value"])
    rows = rows.loc[np.isfinite(rows[col])]
    if "dataset" in rows:
        if "fold_id" in rows:
            rows = rows.groupby([*keys, "dataset", "fold_id"], as_index=False)[col].mean()
        rows = rows.groupby([*keys, "dataset"], as_index=False)[col].mean()
    return rows.groupby(keys, as_index=False)[col].mean()


def _format_sweep_axis(ax, sweep_axis):
    from matplotlib.ticker import FuncFormatter, StrMethodFormatter

    if sweep_axis == "minority_proportion":
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
    else:
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def _add_raw_sweep_zoom(
    ax,
    series: Sequence[dict],
    *,
    zoom_limit: float,
    title: str,
) -> None:
    """Place a magnified panel beside the full sweep so it cannot hide any observations."""
    from matplotlib.ticker import MaxNLocator

    subset = []
    for item in series:
        keep = (item["x"] <= zoom_limit) & np.isfinite(item["y"])
        if keep.any():
            subset.append((item["x"][keep], item["y"][keep], item["color"]))
    if not subset:
        return
    xmin = min(x.min() for x, _, _ in subset)
    xmax = max(x.max() for x, _, _ in subset)
    ax.axvspan(xmin, xmax, color="#638796", alpha=.13, zorder=0, lw=0)
    detail = ax.inset_axes([1.17, 0, .63, 1])
    for x, y, color in subset:
        detail.plot(x, y, marker="o", ms=2, markeredgewidth=0, lw=.72, color=color)
    detail.set_title(title, fontsize=11, fontweight="bold")
    detail.xaxis.set_major_locator(MaxNLocator(5))
    detail.yaxis.set_major_locator(MaxNLocator(6))
    detail.tick_params(labelsize=9)
    detail.set_facecolor("#f5f8f9")
    detail.grid(True, alpha=.22)


def _sweep_curve(
    df: pd.DataFrame,
    *,
    sweep_axis: str,
    metric: str,
    title: str,
    xlabel: str,
    figsize: tuple[int, int],
    out_dir: Path | None,
    plot_name: str,
    relative: bool = False,
    smooth: bool = False,
    zoom: bool = False,
    zoom_limit: float | None = None,
    zoom_title: str | None = None,
    logx: bool = False,
    smooth_window: str = "standard",
) -> Path | None:
    """ONE line per METHOD: the mean metric over all datasets at each
    sweep value. With ``relative=True`` each method's curve is divided by its
    OWN positive maximum, showing performance as a percentage (100 =
    the method's best point). ``logx=True`` puts the sweep axis on a log scale
    (so the small-data / extreme-imbalance end is readable)."""
    from matplotlib.ticker import MaxNLocator

    mean_col = _resolve_mean_column(df, metric)
    grp = pooled_sweep_scores(df, metric, sweep_axis=sweep_axis)
    if grp.empty:
        logger.warning("No rows with sweep_axis=%s -- is this the right experiment?",
                       sweep_axis)
        return None
    if logx:
        grp = grp[grp["sweep_value"] > 0]               # a log axis can't show <= 0

    zoom_active = bool(zoom and not smooth and not relative and not logx and zoom_limit is not None)
    fig, ax = plt.subplots(figsize=figsize)
    colors = _sweep_colors(sorted(grp["method"].unique()))
    zoom_series = []
    for method, g in grp.groupby("method"):
        g = g.sort_values("sweep_value")
        y = g[mean_col]
        if relative:
            top = y.max()
            if not np.isfinite(top) or top <= 0:
                continue
            y = 100.0 * y / top
        x = g["sweep_value"].to_numpy(dtype=float)
        if smooth:
            # Moving average across sweep points (trend, not the raw wiggle).
            y_ma = _sweep_moving_average(y, smooth_window=smooth_window)
            ax.plot(x, y_ma, lw=CURVE_LW,
                    label=_display_name(method), color=colors[method])
        else:
            y_arr = y.to_numpy(dtype=float)
            ax.plot(x, y_arr, marker="o", ms=1.7, markeredgewidth=0, lw=.58,
                    label=_display_name(method), color=colors[method],
                    ls="-")
            zoom_series.append({"method": method, "color": colors[method], "x": x, "y": y_arr})
    if logx:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5 if zoom_active else 8, steps=[1, 2, 2.5, 5, 10]))
    if relative:
        ax.axhline(100.0, color="0.6", lw=0.8, ls="--")
        if sweep_axis != "minority_proportion":
            ax.axhline(95.0, color=".6", lw=.8, ls=":")
    if zoom_active and zoom_series:
        _add_raw_sweep_zoom(
            ax,
            zoom_series,
            zoom_limit=float(zoom_limit),
            title=zoom_title or f"x <= {zoom_limit:g}",
        )
    if not logx:
        _format_sweep_axis(ax, sweep_axis)
        for inset in ax.child_axes:
            _format_sweep_axis(inset, sweep_axis)
    pm = _pretty_metric(metric)
    ax.set_xlabel(xlabel, fontsize=LABEL_FS, fontweight="bold")
    ax.set_ylabel(f"{pm} (% of own best)" if relative else f"Mean held-out {pm}",
                  fontsize=LABEL_FS, fontweight="bold")
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold",
                 pad=10)
    # Legend in the same vertical order as the curves end: a reader matching a
    # line to its name should not have to hunt across an alphabetical list.
    handles, labels = ax.get_legend_handles_labels()
    finals = [line.get_ydata()[-1] if len(line.get_ydata()) else -np.inf
              for line in ax.get_lines() if line.get_label() in labels]
    if len(finals) == len(handles):
        order = np.argsort(finals)[::-1]
        handles = [handles[i] for i in order]
        labels = [labels[i] for i in order]
    if relative and not handles:
        ax.text(.5, .5, "No method has a positive maximum at the observed settings",
                ha="center", transform=ax.transAxes)
    if zoom_active and ax.child_axes:
        detail = ax.child_axes[0]
        detail.set_xlabel(xlabel, fontsize=10)
        fig.subplots_adjust(left=.085, right=.565, top=.86, bottom=.22)
        fig.legend(handles, labels, loc="lower center", ncol=min(4, max(1, len(labels))),
                   frameon=False, fontsize=LEGEND_FS)
    else:
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.14),
                  ncol=min(4, max(1, len(labels))), fontsize=LEGEND_FS, frameon=False)
        fig.tight_layout()
    smooth_suffix = _smooth_suffix("_smooth", smooth_window) if smooth else ""
    suffix = (("_relative" if relative else "") + smooth_suffix
              + ("_zoom" if zoom_active else "") + ("_logx" if logx else ""))
    return _save(fig, out_dir, plot_name + suffix)


def _sweep_curve_combined(
    df: pd.DataFrame,
    *,
    sweep_axis: str,
    metric: str,
    title: str,
    xlabel: str,
    figsize: tuple[int, int],
    out_dir: Path | None,
    plot_name: str,
    smooth_window: str = "standard",
) -> Path | None:
    """Pooled sweep curve overlaying EVERY raw point with its moving average.

    One colour per method: small transparent dots are the raw pooled sweep
    points (their transparency scales with the sweep density, so a 1 200-point
    sweep reads as a soft ribbon while a 300-point sweep keeps visible dots)
    and a solid, slightly thinner line is the centred moving average. This view
    intentionally has no zoom inset; the detail panel belongs to the raw curve.
    """
    from matplotlib.ticker import MaxNLocator

    mean_col = _resolve_mean_column(df, metric)
    grp = pooled_sweep_scores(df, metric, sweep_axis=sweep_axis)
    if grp.empty:
        logger.warning("No grouped rows for sweep_axis=%s and metric=%s", sweep_axis, metric)
        return None

    xvals = np.sort(grp["sweep_value"].dropna().astype(float).unique())
    if xvals.size == 0:
        return None

    # ---- pass 1: compute every method's series ------------------------------
    # The fixed map keeps a method's colour identical in every sweep view
    # (base / smooth / relative / per-dataset / combined).
    colors = _sweep_colors(sorted(grp["method"].unique()))
    series = []
    for method, g in grp.groupby("method"):
        g = g.sort_values("sweep_value")
        x = g["sweep_value"].to_numpy(dtype=float)
        y = g[mean_col].astype(float)
        y_raw = y.to_numpy(dtype=float)
        y_ma = _sweep_moving_average(y_raw, smooth_window=smooth_window)
        series.append({"method": method, "color": colors[method], "x": x,
                       "y_raw": y_raw, "y_ma": y_ma,
                       "final": float(y_ma[-1]) if y_ma.size else -np.inf})
    # Draw worst-first so the strongest trend line ends up on top; the legend
    # is reordered best-first below (the project-wide convention).
    series.sort(key=lambda s: s["final"])

    fig, ax = plt.subplots(figsize=figsize)

    handles = {}
    ma_lw = max(1.2, CURVE_LW - 0.35)
    for s in series:
        # Ink-balanced transparency: denser sweeps get fainter dots so every
        # figure carries roughly the same visual weight of raw data.
        s["alpha"] = float(np.clip(10.0 / np.sqrt(max(s["x"].size, 1)), 0.18, 0.40))
        ax.scatter(s["x"], s["y_raw"], s=2.6, alpha=s["alpha"], color=s["color"],
                   edgecolors="none", zorder=2)
        (ln,) = ax.plot(s["x"], s["y_ma"], lw=ma_lw, color=s["color"],
                        zorder=5, label=_display_name(s["method"]),
                        solid_capstyle="round")
        handles[s["method"]] = ln

    _format_sweep_axis(ax, sweep_axis)
    pm = _pretty_metric(metric)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel(xlabel, fontsize=LABEL_FS, fontweight="bold")
    ax.set_ylabel(f"Mean held-out {pm}", fontsize=LABEL_FS, fontweight="bold")
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=10)
    best_first = sorted(series, key=lambda s: -s["final"])
    ax.legend(handles=[handles[s["method"]] for s in best_first],
              loc="upper center", bbox_to_anchor=(.5, -.14), ncol=min(4, len(series)),
              fontsize=LEGEND_FS, frameon=False, handlelength=1.6, columnspacing=1.2)
    plt.tight_layout()
    return _save(fig, out_dir, plot_name + _smooth_suffix("_combined", smooth_window))


def learning_curve(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    figsize: tuple[int, int] = FIG_WIDE,
    relative: bool = False,
    smooth: bool = False,
    zoom: bool = False,
    zoom_limit: float = 1000.0,
    logx: bool = False,
    smooth_window: str = "standard",
    out_dir: Path | None = None,
) -> Path | None:
    """Experiment 2: ``metric`` vs DATASET SIZE -- one line per method,
    averaged over every included dataset. The swept ``row_limit`` caps the
    dataset BEFORE the cross-validation split (train and test shrink
    together), so the x-axis is the total rows retained, not the training-set
    size. ``relative=True`` divides each method's curve by its own best value;
    ``smooth=True`` plots the moving average instead of the raw points;
    ``zoom=True`` adds a separate detail panel for rows ``<= zoom_limit``;
    ``logx=True`` puts the dataset-size axis on a log scale."""
    return _sweep_curve(
        df, sweep_axis="row_limit", metric=metric,
        title=f"{task_name} learning curve",
        xlabel="Dataset size before splitting (rows)", figsize=figsize, out_dir=out_dir,
        relative=relative, smooth=smooth, zoom=zoom, zoom_limit=zoom_limit,
        zoom_title="Low-data range", logx=logx, smooth_window=smooth_window,
        plot_name=f"{task_name.lower()}_learning_curve_{metric.lower()}",
    )


def learning_curve_moving_average_with_dots(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    figsize: tuple[int, int] = FIG_WIDE,
    smooth_window: str = "standard",
    out_dir: Path | None = None,
) -> Path | None:
    """Experiment 2 combined view: transparent raw pooled points plus a
    centred moving-average line. The zoomed inset belongs to
    :func:`learning_curve` with ``zoom=True``."""
    return _sweep_curve_combined(
        df, sweep_axis="row_limit", metric=metric,
        title=f"{task_name} learning curve",
        xlabel="Dataset size before splitting (rows)", figsize=figsize, out_dir=out_dir,
        smooth_window=smooth_window,
        plot_name=f"{task_name.lower()}_learning_curve_{metric.lower()}",
    )


def imbalance_curve(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    figsize: tuple[int, int] = FIG_WIDE,
    relative: bool = False,
    smooth: bool = False,
    zoom: bool = False,
    zoom_limit: float = 0.025,
    logx: bool = False,
    smooth_window: str = "standard",
    out_dir: Path | None = None,
) -> Path | None:
    """Experiment 3: ``metric`` vs minority proportion -- one line per method,
    averaged over every included dataset. ``relative=True`` divides each
    method's curve by its own best value; ``smooth=True`` plots the moving
    average instead of the raw points; ``zoom=True`` adds a separate detail panel
    for minority proportions ``<= zoom_limit``; ``logx=True`` puts the
    minority-proportion axis on a log scale."""
    return _sweep_curve(
        df, sweep_axis="minority_proportion", metric=metric,
        title=f"{task_name} imbalance-robustness curve",
        xlabel="Target default rate in the sampled dataset", figsize=figsize, out_dir=out_dir,
        relative=relative, smooth=smooth, zoom=zoom, zoom_limit=zoom_limit,
        zoom_title="Severe-imbalance range", logx=logx, smooth_window=smooth_window,
        plot_name=f"{task_name.lower()}_imbalance_curve_{metric.lower()}",
    )


def imbalance_curve_moving_average_with_dots(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    figsize: tuple[int, int] = FIG_WIDE,
    smooth_window: str = "standard",
    out_dir: Path | None = None,
) -> Path | None:
    """Experiment 3 combined view: transparent raw pooled points plus a
    centred moving-average line. The zoomed inset belongs to
    :func:`imbalance_curve` with ``zoom=True``."""
    return _sweep_curve_combined(
        df, sweep_axis="minority_proportion", metric=metric,
        title=f"{task_name} imbalance-robustness curve",
        xlabel="Target default rate in the sampled dataset", figsize=figsize, out_dir=out_dir,
        smooth_window=smooth_window,
        plot_name=f"{task_name.lower()}_imbalance_curve_{metric.lower()}",
    )


def _dataset_curve_points(scores, max_intervals=24):
    """Keep both observed endpoints; average dense interiors over equal-width x intervals."""
    scores = scores.dropna().sort_index()
    if len(scores) <= max_intervals + 2:
        return scores
    interior = scores.iloc[1:-1]
    x = interior.index.to_numpy(dtype=float)
    edges = np.linspace(scores.index[0], scores.index[-1], max_intervals + 1)
    bins = np.searchsorted(edges[1:-1], x, side="right")
    points = pd.DataFrame({"x": x, "y": interior.to_numpy()}).groupby(bins).mean()
    return pd.concat([scores.iloc[:1], points.set_index("x").y, scores.iloc[-1:]])


def learning_curve_milestones(df, metric, *, task_name, out_dir):
    """Plot and return the first and sustained crossings of 95% of each method's observed peak."""
    from matplotlib.lines import Line2D

    col = _resolve_mean_column(df, metric)
    scores = pooled_sweep_scores(df, metric, sweep_axis="row_limit")
    rows = []
    for method, group in scores.groupby("method"):
        curve = group.set_index("sweep_value")[col].sort_index()
        if curve.max() <= 0:
            continue
        reached = curve.ge(.95 * curve.max())
        sustained = reached.iloc[::-1].cummin().iloc[::-1]
        rows.append((method, curve.index[reached][0], curve.index[sustained].min()))
    table = pd.DataFrame(rows, columns=["method", "First crossing", "Sustained crossing"])
    if table.empty:
        return table
    table = table.set_index("method").sort_values(["Sustained crossing", "First crossing"])
    colours = _sweep_colors(sorted(table.index))
    fig, ax = plt.subplots(figsize=(8, 1.9 + .55 * len(table)), layout="constrained")
    for y, (method, (first, sustained)) in enumerate(table.iterrows()):
        color = colours[method]
        ax.plot(first, y, marker="o", ms=8, markeredgecolor=color, markerfacecolor="white", zorder=3)
        ax.annotate(f"{first:,.0f}", (first, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=".2")
        if pd.notna(sustained):
            ax.hlines(y, first, sustained, color=color, lw=1.6)
            ax.plot(sustained, y, marker="o", ms=5, color=color, zorder=4)
            if sustained != first:
                ax.annotate(f"{sustained:,.0f}", (sustained, y), xytext=(0, -6), textcoords="offset points",
                            ha="center", va="top", fontsize=9, color=".2")
    ax.set_yticks(range(len(table)), [_display_name(m) for m in table.index])
    ax.set_ylim(len(table) - .4, -.6)
    ax.grid(axis="y", visible=False)
    ax.margins(x=.07)
    _format_sweep_axis(ax, "row_limit")
    ax.set_xlabel("Dataset size before splitting (rows)")
    ax.set_title(f"{task_name} · When does each method reach 95% of its best {_pretty_metric(metric)}?",
                 fontweight="bold")
    handles = [
        Line2D([], [], ls="", marker="o", markerfacecolor="white", color=".25", label="First crossing"),
        Line2D([], [], ls="", marker="o", color=".25", label="All later scores also meet 95%"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=11)
    _save(fig, out_dir, f"{task_name.lower()}_sweep_milestones_{metric.lower()}")
    return table.rename(index=_display_name).astype("Int64")


def prevalence_precision(df, *, out_dir):
    """Show absolute average precision against the observed test default rate."""
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    axis = "minority_proportion"
    if not {"metric.AP", "metric.AP_baseline"}.issubset(df):
        return None
    data = df.loc[df.sweep_axis.eq(axis)].dropna(subset=["metric.AP", "metric.AP_baseline"])
    if data.empty:
        return None
    scores = pooled_sweep_scores(data, "AP", sweep_axis=axis)
    # Each test split has the same prevalence for every method that evaluated it.
    baseline = data.groupby(["sweep_value", "dataset", "fold_id"])["metric.AP_baseline"].first()
    baseline = baseline.groupby(["sweep_value", "dataset"]).mean().groupby("sweep_value").mean()
    colours = _sweep_colors(sorted(scores.method.unique()))
    fig, ax = plt.subplots(figsize=FIG_WIDE, layout="constrained")
    for method, group in scores.groupby("method"):
        ax.plot(group.sweep_value, group["metric.AP"], color=colours[method],
                ls="-", lw=.85, marker="o", ms=1.6, markeredgewidth=0, label=_display_name(method))
    ax.plot(baseline.index, baseline.values, color=".25", ls="--", lw=1.4)
    label_at = len(baseline) // 2
    ax.annotate("Random-ranking reference\n(observed test default rate)",
                (baseline.index[label_at], baseline.iloc[label_at]), xytext=(3, -9), textcoords="offset points",
                ha="left", va="top", color=".25", fontsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    _format_sweep_axis(ax, axis)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Target default rate in the sampled dataset")
    ax.set_ylabel("Mean held-out average precision")
    ax.set_title("PD · Average precision as defaults become rarer", fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=min(4, len(colours)),
               frameon=False, fontsize=11)
    return _save(fig, out_dir, "pd_prevalence_precision")


def sweep_dataset_grid(df, metric, *, sweep_axis, task_name, out_dir):
    """Use one panel per dataset with a shared horizontal scale to compare the observed sweeps."""
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    col = _resolve_mean_column(df, metric)
    sub = df.loc[df.sweep_axis.eq(sweep_axis)].dropna(subset=[col, "sweep_value"])
    if sub.empty:
        return
    datasets = _ds_sorted(sub.dataset.unique())
    methods = sorted(sub.method.unique(), key=_display_name)
    colours = _sweep_colors(methods)
    ncols = 2 if len(datasets) == 4 else min(3, len(datasets))
    nrows = math.ceil(len(datasets) / ncols)
    fig, grid = plt.subplots(nrows, ncols, figsize=(4.2*ncols + .8, 2.45*nrows + 1.5),
                             sharex=True, sharey=False, squeeze=False, layout="constrained")
    handles = {}
    for ax, dataset in zip(grid.flat, datasets, strict=False):
        scores = sub.loc[sub.dataset.eq(dataset)].groupby(["method", "sweep_value"])[col].mean()
        for method in methods:
            if method in scores.index.get_level_values("method"):
                curve = _dataset_curve_points(scores[method])
                line, = ax.plot(curve.index, curve.values, color=colours[method], ls="-",
                                marker="o", markevery=[0, len(curve)-1], ms=2.7,
                                markeredgewidth=0, lw=1.25, label=_display_name(method))
                handles[method] = line
        ax.set_title(textwrap.fill(_ds_name(dataset), 30), fontsize=TICK_FS, pad=5)
        if sweep_axis == "row_limit":
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True, steps=[1, 2, 2.5, 5, 10]))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
            _format_sweep_axis(ax, sweep_axis)
        ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
        ax.margins(y=.10)
        ax.tick_params(labelsize=10)
    for ax in list(grid.flat)[len(datasets):]:
        ax.set_visible(False)
    xlabel = "Dataset size before splitting (rows)" if sweep_axis == "row_limit" else "Target default rate"
    for j in range(ncols):
        last = j + ((len(datasets) - 1 - j) // ncols) * ncols
        grid.flat[last].tick_params(labelbottom=True)
        if j == (ncols - 1) // 2:
            grid.flat[last].set_xlabel(xlabel, x=.5 if ncols % 2 else 1.07, fontsize=12)
    fig.supylabel(f"Mean held-out {_pretty_metric(metric)}")
    fig.suptitle(f"{task_name} · {_pretty_metric(metric)} across datasets", fontweight="bold")
    fig.legend(handles=[handles[m] for m in methods], loc="outside lower center",
               ncol=min(4, len(methods)), frameon=False)
    return _save(fig, out_dir, f"{task_name.lower()}_sweep_grid_{sweep_axis}_{metric.lower()}")


def prevalence_endpoint_changes(df, metric, *, task_name, out_dir):
    """Compare the two observed endpoint prevalences within the same dataset and model."""
    col = _resolve_mean_column(df, metric)
    data = df.loc[df.sweep_axis.eq("minority_proportion")].dropna(subset=[col, "sweep_value"])
    if data.empty or data.sweep_value.nunique() < 2:
        return None
    low, high = data.sweep_value.min(), data.sweep_value.max()
    table = data.pivot_table(index=["dataset", "method"], columns="sweep_value", values=col)
    gain = (table[high] - table[low]).unstack("method").dropna(how="all")
    if gain.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, max(3.2, .5 * len(gain) + 1.8)), layout="constrained")
    ordered = _ds_sorted(gain.index)
    methods = sorted(gain.columns, key=_display_name)
    colours = _sweep_colors(methods)
    for offset, method in zip(np.linspace(-.19, .19, len(methods)), methods, strict=False):
        ax.scatter(gain.loc[ordered, method], np.arange(len(ordered)) + offset, s=28,
                   marker="o", color=colours[method], label=_display_name(method), zorder=3)
    ax.axvline(0, color=".45", lw=.9, ls="--")
    ax.set_yticks(range(len(ordered)), [textwrap.fill(_ds_name(d), 28) for d in ordered], fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    score = _pretty_metric(metric)
    ax.set_xlabel(f"{score} at {100 * high:g}% defaults minus {score} at {100 * low:g}% defaults")
    ax.set_title(f"{task_name} · Change in {score} between the two default rates",
                 fontsize=13, fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=len(methods),
               frameon=False, fontsize=9)
    return _save(fig, out_dir, f"{task_name.lower()}_prevalence_endpoints_{metric.lower()}")


def per_dataset_sweep_curves(
    df: pd.DataFrame,
    metric: str,
    *,
    sweep_axis: str,
    xlabel: str,
    task_name: str = "PD",
    figsize: tuple[int, int] = FIG_WIDE,
    ms: float = 1.7,
    out_dir: Path | None = None,
) -> list[Path]:
    """One plot PER dataset: the metric vs the sweep value, one line per
    method (no cross-dataset averaging). Lets you
    see how each individual dataset behaves, not only the dataset mean. Returns
    the list of saved paths (one figure per dataset)."""
    from matplotlib.ticker import MaxNLocator

    mean_col = _resolve_mean_column(df, metric)
    sub = df[df["sweep_axis"] == sweep_axis].dropna(subset=["sweep_value"])
    if sub.empty:
        logger.warning("per_dataset_sweep_curves: no rows with sweep_axis=%s", sweep_axis)
        return []
    pm = _pretty_metric(metric)
    colors = _sweep_colors(sorted(sub["method"].unique()))
    paths: list[Path] = []
    curve_kind = {
        "row_limit": "learning curve",
        "minority_proportion": "imbalance-robustness curve",
    }.get(sweep_axis, "sweep curve")
    for dataset in _ds_sorted(sub["dataset"].unique()):
        dataset_label = _ds_name(dataset)   # registry label (anonymised if proprietary)
        dsub = sub[sub["dataset"] == dataset]
        grp = dsub.groupby(["method", "sweep_value"])[mean_col].mean().reset_index()
        fig, ax = plt.subplots(figsize=figsize)
        for method, g in grp.groupby("method"):
            g = g.sort_values("sweep_value")
            curve = _dataset_curve_points(g.set_index("sweep_value")[mean_col])
            ax.plot(curve.index, curve.values, marker="o", markevery=[0, len(curve)-1],
                    ms=3, markeredgewidth=0, lw=1.55,
                    label=_display_name(method), color=colors[method])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
        if sweep_axis == "minority_proportion":
            from matplotlib.ticker import PercentFormatter
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel(xlabel, fontsize=LABEL_FS, fontweight="bold")
        ax.set_ylabel(pm, fontsize=LABEL_FS, fontweight="bold")
        ax.set_title(f"{task_name} {curve_kind} - {dataset_label}",
                     fontsize=TITLE_FS, fontweight="bold")
        ax.legend(loc="lower right", fontsize=LEGEND_FS, framealpha=0.92)
        plt.tight_layout()
        # A PROPRIETARY dataset is named ONLY by its anonymised display name.
        # The slug-named file used to be written too, so old \includegraphics
        # paths kept resolving -- but the notebooks print the list of saved
        # paths, so the real slug landed in committed notebook output and was
        # published. A figure filename is not worth that.
        proprietary = _ds_proprietary(dataset)
        safe_key = (_ds_name(dataset).lower() if proprietary
                    else str(dataset).replace(".", "_"))
        stem = f"{task_name.lower()}_{sweep_axis}_{safe_key}_{metric.lower()}"
        p = _save(fig, out_dir, stem)
        if p:
            paths.append(p)
    return paths


def sweep_evolution_summary(
    df: pd.DataFrame,
    metric: str,
    *,
    sweep_axis: str,
    task_name: str = "PD",
    n_points: int = 16,
    higher_is_better: bool = True,
    log_spacing: bool = False,
) -> str:
    """Print the EVOLUTION of ``metric`` per method across the whole swept range
    (not just the endpoint), in TWO tables, both rows = methods (best average
    first), columns = a spread of ~``n_points`` sweep values:

    1. **absolute** ``metric`` (mean over all included datasets) at each point;
    2. **relative to each method's own best** (% of that method's best point) --
       so you can read each method's trajectory shape independently of its level
       (100% = the method's own peak over the sweep).
    """
    mean_col = _resolve_mean_column(df, metric)
    sub = df[df["sweep_axis"] == sweep_axis].dropna(subset=["sweep_value"])
    if sub.empty:
        print(f"(no {sweep_axis} sweep rows for {metric})")
        return ""
    grp = pooled_sweep_scores(sub, metric, sweep_axis=sweep_axis)
    if grp.empty:
        print(f"(no observed {metric} scores for {sweep_axis})")
        return ""
    n_all = grp["sweep_value"].nunique()
    piv = grp.pivot(index="method", columns="sweep_value", values=mean_col)
    cols_all = sorted(piv.columns)
    if len(cols_all) > n_points:
        if log_spacing:
            # Denser at the LOW end (e.g. Experiment 2: small training-set sizes
            # matter most). Pick the column nearest each log-spaced target value.
            lo = max(float(cols_all[0]), 1e-9)
            targets = np.logspace(np.log10(lo), np.log10(float(cols_all[-1])), n_points)
            cols = sorted({min(cols_all, key=lambda c: abs(float(c) - t)) for t in targets})
        else:
            idx = np.linspace(0, len(cols_all) - 1, n_points).round().astype(int)
            cols = [cols_all[i] for i in sorted(set(idx))]
    else:
        cols = cols_all
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=not higher_is_better).index]
    own_best = piv.max(axis=1) if higher_is_better else piv.min(axis=1)
    piv = piv[cols]
    rel = 100.0 * piv.div(own_best.where(own_best > 0), axis=0)
    pm = _pretty_metric(metric)
    rule = "=" * 118

    h1 = (f"{task_name} — {pm} evolution over {sweep_axis}  "
          f"(mean across {sub['dataset'].nunique()} datasets; "
          f"{len(cols)} of {n_all} sweep points; best average first)")
    h2 = (f"{task_name} — {pm} as % of each method's OWN best over the sweep "
          f"(100% = that method's peak)")
    text = (h1 + "\n" + rule + "\n" + piv.round(4).to_string()
            + "\n\n" + h2 + "\n" + rule + "\n" + rel.round(1).to_string())
    print(text)
    return text


# ---------------------------------------------------------------------------
#  Distribution, HPO-effect and cost plots
# ---------------------------------------------------------------------------

def metric_boxplots(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    higher_is_better: bool = True,
    figsize: tuple[int, int] | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Per-method box of the metric, one dot per dataset. The **box** spans the
    full set of per-fold scores -- so a method whose individual folds drop below
    the AUC = 0.5 baseline is visible in the whiskers -- while the **dots** are
    the per-dataset fold-means (one point per dataset). AUC starts the y axis at
    ``min(0.5, lowest fold shown)`` and R² at 0; the dot size scales with the
    dataset count so sparser (LGD) plots read clearly."""
    col = _resolve_mean_column(df, metric)
    # Box over EVERY per-fold observation (so sub-baseline folds show in the
    # whiskers); dots are the per-dataset fold-means (one clean point per dataset).
    obs = df[["dataset", "method", col]].dropna(subset=[col])
    per_ds = dataset_averages(df, df[[col]]).reset_index()
    order = (per_ds.groupby("method")[col].mean()
             .sort_values(ascending=not higher_is_better).index)
    n_per_method = int(per_ds["method"].value_counts().max() or 1)
    fig, ax = plt.subplots(figsize=figsize or _vbar_figsize(len(order)))
    sns.boxplot(data=obs, x="method", y=col, order=order, color="#cfe8ff", ax=ax)
    sns.stripplot(data=per_ds, x="method", y=col, order=order,
                  color="#1f4e79", size=_strip_size(n_per_method), alpha=0.6, ax=ax)
    _style_method_axis(ax, connect=True)
    pm = _pretty_metric(metric)
    ax.set_ylabel(pm, fontsize=LABEL_FS, fontweight="bold")
    ax.set_xlabel("")
    ax.set_title(f"{task_name} · Variation in {pm} across datasets",
                 fontsize=TITLE_FS, fontweight="bold")
    # Truncate the y axis at the metric's natural floor (AUC 0.5 / R² 0), but
    # drop below it to min(0.5, lowest fold) when an individual fold falls under
    # the baseline -- so a box whose folds dip below 0.5 is never clipped.
    floor = _metric_floor(metric, obs[col].to_numpy(float))
    if floor is not None:
        base = _METRIC_BASELINE[str(metric).upper()]
        if floor < base:
            top = float(np.nanmax(obs[col].to_numpy(float)))
            ax.set_ylim(bottom=floor - 0.03 * max(top - floor, 1e-9))
        else:
            ax.set_ylim(bottom=floor)
    plt.tight_layout()
    return _save(fig, out_dir, f"{task_name.lower()}_box_{metric.lower()}")


def metric_bars(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    higher_is_better: bool = True,
    agg: str = "mean",
    figsize: tuple[int, int] | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Plot each method’s mean score across datasets by default."""
    col = _resolve_mean_column(df, metric)
    grp = dataset_averages(df, df[[col]])[col].groupby(level="method")
    vals = grp.agg(agg).dropna().sort_values(ascending=not higher_is_better, kind="stable")
    if vals.empty:
        return None
    pm = _pretty_metric(metric)
    pm = {"BRIER": "Brier score", "F1": "F1 score"}.get(metric.upper(), pm)
    metric_name = pm.replace("Normalized", "normalized")
    ylabel = pm
    return _method_bar(
        vals,
        title=f"{task_name} · {agg.capitalize()} {metric_name} across datasets",
        ylabel=ylabel,
        # The stable bar_mean stem refers to the fold means entering the summary.
        stem=f"{task_name.lower()}_bar_mean_{metric.lower()}",
        out_dir=out_dir, figsize=figsize,
        y_floor=_metric_floor(metric, vals.to_numpy(float)),
    )


def compute_time_bars(
    df: pd.DataFrame,
    *,
    task_name: str = "PD",
    figsize: tuple[float, float] | None = None,
    out_dir: Path | None = None,
    hpo_methods: Sequence[str] | None = None,
    n_trials: int = 1,
) -> Path | None:
    """Compare median recorded fit, prediction and search time per fold."""
    phases = _timing_phases(df, [key for key in ("fit_time", "predict_time", "hpo_time") if key in df])
    phases = phases.reindex(columns=["fit_time", "predict_time", "hpo_time"])
    medians = benchmark_medians(df, phases).dropna(how="all")
    stem = f"{task_name.lower()}_bar_compute_time"
    if medians.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    medians = medians.sort_values("predict_time")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=figsize or (9, max(3, .32 * len(medians) + 1.5)),
                             layout="constrained")
    positions = np.arange(len(medians))
    for ax, key, title, color in zip(
        axes, medians.columns, ("Fit / setup", "Test inference", "HPO search"),
        ("#416c83", "#a85b20", "#577946"), strict=True,
    ):
        values = medians[key]
        present = values.notna()
        ax.set_title(title)
        ax.set_xlabel("Seconds per fold")
        if present.any():
            ax.barh(positions[present], values[present], color=color)
            if (values == 0).any():
                ax.scatter(np.zeros((values == 0).sum()), positions[values == 0], color=color, marker="|")
            ax.set_xlim(left=0)
        else:
            measured = phases.notna().any(axis=1)
            no_search = (key == "hpo_time" and "used_hpo" in df
                         and df.loc[measured, "used_hpo"].eq(False).fillna(False).all())
            ax.text(.5, .5, "No search run" if no_search else "No measurement",
                    transform=ax.transAxes, ha="center", va="center")
            ax.set_xticks([])
    axes[0].set_yticks(positions, [_display_name(method) for method in medians.index])
    fig.suptitle(f"{task_name} · Median fold time by stage")
    return _save(fig, out_dir, stem)


def compute_time_boxplot(
    df: pd.DataFrame,
    *,
    task_name: str = "PD",
    figsize: tuple[int, int] | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Distribution of measured fit/setup plus held-out prediction time per fold."""
    total = _timing_phases(df)[["fit_time", "predict_time"]].sum(axis=1, min_count=2)
    work = df[["method", "dataset"]].assign(t=total).dropna()
    if work.empty:
        return _unmeasured_time_figure(task_name, f"{task_name.lower()}_box_compute_time", out_dir)
    order = benchmark_medians(work, work[["t"]])["t"].sort_values().index
    n_per_method = int(len(work) / max(work["method"].nunique(), 1))
    fig, ax = plt.subplots(figsize=figsize or _vbar_figsize(len(order)))
    sns.boxplot(data=work, x="method", y="t", order=order, color="#cfe8ff", ax=ax)
    sns.stripplot(data=work, x="method", y="t", order=order,
                  color="#1f4e79", size=_strip_size(n_per_method), alpha=0.6, ax=ax)
    log_scale = (work["t"] > 0).all()
    if log_scale:
        ax.set_yscale("log")
    _style_method_axis(ax, connect=True)
    unit = "s, log scale" if log_scale else "s"
    ax.set_ylabel(f"Fit/setup + test inference ({unit})", fontsize=LABEL_FS, fontweight="bold")
    ax.set_xlabel("")
    ax.set_title(f"{task_name} compute-time distribution (fit + predict, fastest left)",
                 fontsize=TITLE_FS, fontweight="bold")
    plt.tight_layout()
    return _save(fig, out_dir, f"{task_name.lower()}_box_compute_time")


def _rank_pivot(df: pd.DataFrame, metric: str, higher_is_better: bool) -> pd.DataFrame:
    mean_col = _resolve_mean_column(df, metric)
    # Dataset rows in PAPER order (see _order_datasets_index). This is the
    # chokepoint for rank_heatmap / method_ranking_bars / rank_boxplots.
    pivot = _order_datasets_index(
        df.pivot_table(index="dataset", columns="method",
                       values=mean_col, aggfunc="mean")
    )
    ranks = pivot.rank(axis=1, ascending=not higher_is_better)
    return ranks[ranks.mean(axis=0).sort_values().index]  # best (lowest rank) left


def rank_heatmap(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    higher_is_better: bool = True,
    figsize: tuple[float, float] | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Methods x datasets matrix of within-dataset ranks (1 = best; ties share
    the average rank). Rows follow the mean rank, best first."""
    ranks = _rank_pivot(df, metric, higher_is_better)
    if ranks.empty:
        return None
    pm = _pretty_metric(metric)
    labels = ranks.map(lambda v: f"{v:g}" if pd.notna(v) else "")
    n = ranks.shape[1]
    return _method_matrix(
        ranks, labels=labels, title=f"{task_name} · Within-dataset rankings",
        cbar_label=f"Rank by {pm} (1 = best)", stem=f"{task_name.lower()}_rank_matrix_{metric.lower()}",
        out_dir=out_dir, cmap="RdYlGn_r", vmin=1, vmax=n, figsize=figsize,
        cbar_ticks=sorted({1, *range(5, n + 1, 5), n}))


def rank_boxplots(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    higher_is_better: bool = True,
    figsize: tuple[int, int] | None = None,
    out_dir: Path | None = None,
) -> Path | None:
    """Box + strip of each method's per-dataset ranks by ``metric``."""
    ranks = _rank_pivot(df, metric, higher_is_better)
    long = ranks.melt(var_name="method", value_name="rank")
    order = list(ranks.columns)
    fig, ax = plt.subplots(figsize=figsize or _vbar_figsize(len(order)))
    # Same blue palette as metric_boxplots for one consistent layout.
    sns.boxplot(data=long, x="method", y="rank", order=order, color="#cfe8ff", ax=ax)
    sns.stripplot(data=long, x="method", y="rank", order=order,
                  color="#1f4e79", size=_strip_size(len(ranks)), alpha=0.6, ax=ax)
    ax.invert_yaxis()  # rank 1 (best) on top
    _style_method_axis(ax, connect=True)
    pm = _pretty_metric(metric)
    ax.set_ylabel(f"rank by {pm} (1 = best)", fontsize=LABEL_FS, fontweight="bold")
    ax.set_xlabel("")
    ax.set_title(f"{task_name} rank distribution across datasets ({pm})",
                 fontsize=TITLE_FS, fontweight="bold")
    plt.tight_layout()
    return _save(fig, out_dir, f"{task_name.lower()}_rank_box_{metric.lower()}")




def format_duration(seconds: float, *, space: bool = False) -> str:
    """Milliseconds, seconds or minutes, never scientific notation: '1.5ms', '2.1s', '19s', '2.3min'."""
    if seconds is None or not np.isfinite(seconds):
        return ""
    sep = " " if space else ""
    if seconds >= 60:
        minutes = seconds / 60
        return f"{minutes:.0f}{sep}min" if minutes >= 10 else f"{minutes:.1f}{sep}min"
    if seconds >= 10:
        return f"{seconds:.0f}{sep}s"
    if seconds == 0:
        return f"0{sep}s"
    if seconds >= .1:
        return f"{seconds:.2g}{sep}s"
    if seconds < .0001:
        return f"<0.1{sep}ms"
    milliseconds = seconds * 1000
    return f"{milliseconds:.0f}{sep}ms" if milliseconds >= 10 else f"{milliseconds:.2g}{sep}ms"


def _duration_axis(ax, axis="x", *, dense: bool = False):
    """Log time axis labelled in milliseconds, seconds and minutes."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    target = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    if dense:
        candidates = [
            1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3,
            .01, .02, .05, .1, .2, .5,
            1, 2, 5, 10, 20, 60, 120, 300, 600, 1800, 3600,
        ]
    else:
        candidates = [1e-4, 1e-3, .01, .1, 1, 10, 60, 600, 3600, 36000]
    ticks = [t for t in candidates if lo <= t <= hi]
    if dense and len(ticks) > 6:
        # Thin to at most 6 evenly-spaced ticks in log space so labels never crowd.
        idx = np.unique(np.round(np.linspace(0, len(ticks) - 1, 6)).astype(int))
        ticks = [ticks[i] for i in idx]
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v / 60:g} min" if v >= 60 else format_duration(v, space=True)))
    target.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    target.set_minor_formatter(NullFormatter())


def _frontier_zoom_box(
    frame: pd.DataFrame,
    logarithmic: bool,
    *,
    maximize: bool = True,
) -> tuple[float, float, float, float, pd.Series] | None:
    """Detect a crowded near-optimal cluster near the Pareto frontier for a zoomed panel.

    Returns ``(zx0, zx1, zy0, zy1, in_zoom_mask)`` when a genuine dense cluster
    of at least 6 methods exists alongside at least 3 methods outside it;
    otherwise ``None``.
    """
    if not logarithmic or len(frame) < 10:
        return None
    y_min = float(frame.y.min())
    y_max = float(frame.y.max())
    y_span = y_max - y_min
    if y_span <= 1e-9:
        return None
    near_opt = (
        frame[frame.y >= y_max - 0.36 * y_span] if maximize
        else frame[frame.y <= y_min + 0.36 * y_span]
    )
    if len(near_opt) < 6:
        return None

    lx_all = np.log10(frame.time.to_numpy(dtype=float))
    total_log_span = float(lx_all.max() - lx_all.min())
    max_win = min(1.75, max(0.85, 0.48 * total_log_span))

    best_idx = frame.y.idxmax() if maximize else frame.y.idxmin()
    best_lx = float(np.log10(frame.loc[best_idx, "time"]))

    near_sorted = near_opt.sort_values("time")
    lxs = np.log10(near_sorted.time.to_numpy(dtype=float))
    best_pair = None
    best_key = (-1, float("inf"))
    for i in range(len(lxs)):
        for j in range(i + 5, len(lxs)):
            w = float(lxs[j] - lxs[i])
            if w > max_win:
                break
            if not (lxs[i] - 1e-9 <= best_lx <= lxs[j] + 1e-9):
                continue
            count = j - i + 1
            key = (count, -w)
            if key > best_key:
                best_key = key
                best_pair = (i, j)
    if best_pair is None:
        return None

    sub = near_sorted.iloc[best_pair[0] : best_pair[1] + 1]
    tx0, tx1 = float(sub.time.min()), float(sub.time.max())
    ty0, ty1 = float(sub.y.min()), float(sub.y.max())
    lx_span = max(float(np.log10(tx1 / tx0)) if tx1 > tx0 else 0.35, 0.35)
    ly_span = max(ty1 - ty0, 0.04)

    zx0 = tx0 / 10 ** (0.16 * lx_span)
    zx1 = tx1 * 10 ** (0.16 * lx_span)
    zy0 = ty0 - 0.16 * ly_span
    zy1 = ty1 + 0.16 * ly_span

    in_zoom = (
        (frame.time >= zx0) & (frame.time <= zx1)
        & (frame.y >= zy0) & (frame.y <= zy1)
    )
    if in_zoom.sum() < 6 or (~in_zoom).sum() < 3:
        return None
    # Re-pad around every included point so no marker ever sits on a zoomed spine.
    zsub = frame.loc[in_zoom]
    fx0, fx1 = float(zsub.time.min()), float(zsub.time.max())
    fy0, fy1 = float(zsub.y.min()), float(zsub.y.max())
    flx = max(float(np.log10(fx1 / fx0)) if fx1 > fx0 else 0.35, 0.35)
    fly = max(fy1 - fy0, 0.04)
    zx0 = min(zx0, fx0 / 10 ** (0.10 * flx))
    zx1 = max(zx1, fx1 * 10 ** (0.10 * flx))
    zy0 = min(zy0, fy0 - 0.12 * fly)
    zy1 = max(zy1, fy1 + 0.12 * fly)
    return zx0, zx1, zy0, zy1, in_zoom


def runtime_performance_scatter(
    df: pd.DataFrame,
    metric: str,
    *,
    task_name: str = "PD",
    higher_is_better: bool = True,
    figsize: tuple[float, float] | None = None,
    out_dir: Path | None = None,
    hpo_methods: Sequence[str] | None = None,
    n_trials: int = 1,
    normalized_scores: pd.DataFrame | None = None,
    include_total: bool = True,
    include_inference: bool = True,
) -> Path | None:
    """Predictive quality against compute on matched datasets, with the Pareto frontier.

    The panels show total time per fold and prediction time per 1,000 test rows
    when available. Times and scores are averaged over folds within a dataset,
    then summarized across datasets by median time and mean score.
    When ``normalized_scores`` is supplied, the vertical axis
    shows one minus the mean normalized score. For AUC and R² the default
    is one minus the mean raw score. The staircase joins the methods on the Pareto
    frontier. When a dense near-optimal cluster exists near the frontier, a
    paired zoomed panel on the right magnifies that region so every model name
    remains legible without crossing leader lines.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    normalized = normalized_scores is not None
    pm = _pretty_metric(metric)
    suffix = "_inference" if (not include_total and include_inference) else ""
    stem = f"{task_name.lower()}_cost_quality_{'normalized_' if normalized else ''}{metric.lower()}{suffix}"
    phases = _timing_phases(df, (*PHASE_ORDER, VALIDATION_PHASE))
    if "used_hpo" in df:
        phases["used_hpo"] = df["used_hpo"]
    phase_order = _comparison_phases(phases)
    timed = df.assign(total_seconds=_fold_costs(phases, phase_order)["total"],
                      score=df[_resolve_mean_column(df, metric)]).copy()
    cost_axes = []
    if include_total:
        cost_axes.append(("total_seconds", "Median time per fold", "Total measured time"))
    if include_inference and "seconds_per_1000" in timed:
        timed["seconds_per_1000"] = timed.seconds_per_1000.where(phases.predict_time.notna())
        cost_axes.append(("seconds_per_1000", "Median prediction time per 1,000 test rows",
                          "Test inference only"))
    if not cost_axes:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    cols = [key for key, _, _ in cost_axes]
    eligible = timed.replace([np.inf, -np.inf], np.nan)
    timed_methods = eligible.dropna(subset=["score", *cols])["method"].unique()
    eligible = eligible[eligible.method.isin(timed_methods)]
    if eligible.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    if "dataset" not in eligible:
        eligible = eligible.assign(dataset=eligible.groupby("method").cumcount())
    cells = dataset_averages(eligible, eligible[["score", *cols]])
    scores = cells.score.where(cells[cols].notna().all(axis=1)).unstack()
    if normalized:
        scores = normalized_scores.reindex_like(scores).where(scores.notna())
    scores = scores.dropna()
    if scores.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    costs = cells[cols].loc[pd.IndexSlice[scores.index, :], :].groupby("method").median()
    y_values = scores.mean()
    maximize = False
    ylabel = f"Mean {pm}"
    if normalized:
        y_values = 1.0 - y_values
        ylabel = f"1 − mean normalized {pm}"
    elif higher_is_better:
        y_values = 1.0 - y_values
        ylabel = f"1 − mean {pm}"
    markers = {FOUNDATION: "o", BOOSTING: "s", DEEP: "D", "Classical ML": "^"}
    frontier_colour = "#3a3a3a"

    # Pre-compute frames and detect whether any row benefits from a zoomed frontier panel.
    row_specs = []
    for column, xlabel, title in cost_axes:
        frame = pd.concat([costs[column].rename("time"), y_values.rename("y")], axis=1).dropna()
        ordered = frame.sort_values(["time", "y"], ascending=[True, not maximize])
        best_at_price = ordered.drop_duplicates("time")
        if maximize:
            front = best_at_price[best_at_price.y.gt(best_at_price.y.cummax().shift(fill_value=-np.inf))]
        else:
            front = best_at_price[best_at_price.y.lt(best_at_price.y.cummin().shift(fill_value=np.inf))]
        logarithmic = bool(frame.time.gt(0).all())
        zoom = _frontier_zoom_box(frame, logarithmic, maximize=maximize)
        row_specs.append((xlabel, title, frame, front, logarithmic, zoom))

    has_zoom = any(spec[-1] is not None for spec in row_specs)
    n_cols = 2 if has_zoom else 1
    default_size = (
        (10.8, 4.15 * len(cost_axes) + 0.95) if has_zoom
        else (7.8, 4.1 * len(cost_axes) + 0.9)
    )
    fig, grid = plt.subplots(
        len(cost_axes), n_cols, squeeze=False,
        figsize=figsize or default_size,
        gridspec_kw={"width_ratios": [1.18, 1.0]} if has_zoom else None,
    )

    jobs = []
    for r, (xlabel, title, frame, front, logarithmic, zoom) in enumerate(row_specs):
        ax = grid[r, 0]
        efficient = set(front.index)
        if logarithmic:
            ax.set_xscale("log")
        x_lo, x_hi = float(frame.time.min()), float(frame.time.max())
        span = np.log10(x_hi / x_lo) if logarithmic and x_hi > x_lo else 1.0
        if logarithmic:
            ax.set_xlim(x_lo / 10 ** (.12 * span + .15), x_hi * 10 ** (.10 * span + .15))
        y_lo, y_hi = float(frame.y.min()), float(frame.y.max())
        y_span = y_hi - y_lo + 1e-9
        if maximize:
            ax.set_ylim(y_lo - .10 * y_span, y_hi + .14 * y_span)
        else:
            ax.set_ylim(y_lo - .14 * y_span, y_hi + .10 * y_span)

        stair_x = np.r_[front.time.to_numpy(dtype=float), ax.get_xlim()[1]]
        stair_y = np.r_[front.y.to_numpy(dtype=float), float(front.y.iloc[-1])]
        stair, = ax.step(stair_x, stair_y, where="post", lw=1.35, color=frontier_colour,
                         zorder=2, alpha=.85)

        for method, row in frame.iterrows():
            cls = _method_class(method)
            is_eff = method in efficient
            in_z = bool(zoom is not None and zoom[4].loc[method])
            ax.scatter(
                row.time, row.y,
                s=(56 if is_eff else 30) if in_z else (72 if is_eff else 42),
                marker=markers.get(cls, "o"), color=METHOD_CLASS_COLORS[cls],
                edgecolor="black" if is_eff else "white",
                linewidth=0.95 if is_eff else .55,
                alpha=0.88 if in_z else 1.0,
                zorder=4,
            )
        if logarithmic:
            _duration_axis(ax)
        ax.grid(True, axis="x", which="major", color="#d6d6d6", lw=.65)
        ax.grid(True, axis="x", which="minor", color="#f0f0f0", lw=.4)
        ax.grid(True, axis="y", color="#e6e6e6", lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_xlabel(xlabel + (" (log scale)" if logarithmic else ""), fontsize=10.0)
        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left")
        ax.tick_params(labelsize=9.0)

        # TabArena-style chunky forest-green arrow pointing lower-left with bold white "Optimal" inside.
        cue = ax.text(
            0.030, 0.045, "Optimal",
            transform=ax.transAxes,
            ha="left", va="bottom",
            rotation=45, rotation_mode="anchor",
            fontsize=7.6, fontweight="bold", color="white",
            bbox=dict(boxstyle="larrow,pad=0.30", facecolor="#228b22", edgecolor="none"),
            zorder=7,
        )
        avoid_main = [cue, stair]

        if zoom is not None:
            zx0, zx1, zy0, zy1, in_zoom = zoom
            rect_fill = Rectangle(
                (zx0, zy0), zx1 - zx0, zy1 - zy0,
                facecolor="#e8f0f6", edgecolor="none", alpha=0.45, zorder=1.2,
            )
            rect_edge = Rectangle(
                (zx0, zy0), zx1 - zx0, zy1 - zy0,
                facecolor="none", edgecolor="#5a6b7c", lw=1.0, ls="--", zorder=5,
            )
            ax.add_patch(rect_fill)
            ax.add_patch(rect_edge)
            badge = ax.annotate(
                "Zoomed →",
                xy=(zx1, zy0) if maximize else (zx1, zy1),
                xytext=(-2, -4) if maximize else (-2, 4),
                xycoords="data", textcoords="offset points",
                ha="right", va="top" if maximize else "bottom",
                fontsize=7.6, fontweight="bold",
                color="#425466", zorder=6,
            )
            avoid_main.extend([rect_edge, badge])
            outer = frame.loc[~in_zoom]
            jobs.append((ax, outer, efficient, avoid_main, 8.2))

            # Right column: dedicated zoomed frontier panel.
            ax_z = grid[r, 1]
            ax_z.set_xscale("log")
            ax_z.set_xlim(zx0, zx1)
            ax_z.set_ylim(zy0, zy1)
            stair_z, = ax_z.step(stair_x, stair_y, where="post", lw=1.4,
                                 color=frontier_colour, zorder=2, alpha=.88)
            sub_frame = frame.loc[in_zoom]
            for method, row in sub_frame.iterrows():
                cls = _method_class(method)
                is_eff = method in efficient
                ax_z.scatter(
                    row.time, row.y,
                    s=80 if is_eff else 46,
                    marker=markers.get(cls, "o"), color=METHOD_CLASS_COLORS[cls],
                    edgecolor="black" if is_eff else "white",
                    linewidth=1.05 if is_eff else .6, zorder=4,
                )
            _duration_axis(ax_z, dense=True)
            ax_z.grid(True, axis="x", which="major", color="#d6d6d6", lw=.65)
            ax_z.grid(True, axis="x", which="minor", color="#f0f0f0", lw=.4)
            ax_z.grid(True, axis="y", color="#e6e6e6", lw=.6)
            ax_z.set_axisbelow(True)
            for spine_name in ("top", "right", "left", "bottom"):
                ax_z.spines[spine_name].set_color("#5a6b7c")
                ax_z.spines[spine_name].set_linewidth(0.85)
                if spine_name in ("top", "right"):
                    ax_z.spines[spine_name].set_linestyle("--")
            ax_z.set_xlabel(
                xlabel + (" (log scale)" if logarithmic else ""),
                fontsize=9.5,
            )
            ax_z.set_title("Frontier detail", fontsize=10.5, fontweight="bold",
                           color="#38495a", loc="left")
            ax_z.tick_params(labelsize=8.8)
            jobs.append((ax_z, sub_frame, efficient, [stair_z], 8.2))
        else:
            if has_zoom:
                grid[r, 1].set_axis_off()
            jobs.append((ax, frame, efficient, avoid_main, 8.3))

    fig.suptitle(
        f"{task_name} · Normalized {pm} gap and compute time" if normalized
        else f"{task_name} · Predictive performance and runtime",
        fontsize=13.5, fontweight="bold",
    )
    present = [c for c in METHOD_CLASS_ORDER if any(_method_class(m) == c for m in y_values.index)]
    handles = [Line2D([], [], ls="", marker=markers.get(c, "o"), ms=7, color=METHOD_CLASS_COLORS[c],
                      markeredgecolor="white", label=c) for c in present]
    handles.append(Line2D([], [], color=frontier_colour, lw=1.35, marker="o", ms=7, mfc="white",
                          mec="black", label="Pareto frontier (bold names)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=9, bbox_to_anchor=(.5, 0), handletextpad=.35, columnspacing=1.2)
    fig.tight_layout(rect=(0, .038, 1, .975), h_pad=1.7, w_pad=1.2)
    fig.canvas.draw()
    leader_colors = {FOUNDATION: "#376885", BOOSTING: "#986616"}
    for ax_j, frame_j, efficient_j, avoid_j, fs_j in jobs:
        names = list(frame_j.index)
        label_frontier(
            ax_j, frame_j[["time", "y"]].to_numpy(), [_display_name(m) for m in names],
            [m in efficient_j for m in names],
            [leader_colors.get(_method_class(m), "#626262") for m in names],
            avoid_j, fs_j,
        )
    return _save(fig, out_dir, stem)


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    """True when open segments ``ab`` and ``cd`` properly cross each other."""
    def _orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _segment_hits_box(a: np.ndarray, b: np.ndarray, box) -> bool:
    """True when segment ``ab`` crosses any edge of ``box``."""
    c00 = np.array([box.x0, box.y0])
    c10 = np.array([box.x1, box.y0])
    c11 = np.array([box.x1, box.y1])
    c01 = np.array([box.x0, box.y1])
    return (
        _segments_intersect(a, b, c00, c10)
        or _segments_intersect(a, b, c10, c11)
        or _segments_intersect(a, b, c11, c01)
        or _segments_intersect(a, b, c01, c00)
    )


def _place_point_labels(ax, xy, texts, *, fontsize=9, colors=None, weights=None,
                        priority=None, avoid=(), marker_px=7.0, wrap=22):
    """Greedy, collision-free placement of one label per point.

    Each label tries positions around its own point, nearest first, in twelve
    directions and growing distances. Priority points (e.g. Pareto-frontier
    methods) are placed first so they keep adjacent spots. Candidate positions
    are rejected if their box overlaps any marker, any placed label, or a
    protected artist in ``avoid``, or leaves the axes; candidates whose leader
    line would cross an existing leader line or label box are penalised so
    crossing-free layouts win. Call after axis limits and scales are final.
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.transforms import Bbox

    if not len(texts):
        return
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = renderer.points_to_pixels(1.0)
    texts = [textwrap.fill(t, wrap, break_long_words=False) if len(t) > wrap else t for t in texts]
    colors = colors or ["#333333"] * len(texts)
    weights = weights or ["normal"] * len(texts)
    pts = ax.transData.transform(np.asarray(xy, dtype=float))
    bounds = ax.get_window_extent(renderer)
    r = marker_px * px
    occupied = [Bbox.from_extents(x - r, y - r, x + r, y + r) for x, y in pts]
    label_boxes = []
    placed_segments: list[tuple[np.ndarray, np.ndarray]] = []
    from matplotlib.lines import Line2D as _Line
    for artist in avoid:
        if artist is None:
            continue
        if isinstance(artist, _Line):
            # Sample the drawn path densely; each sample blocks a small square.
            path = artist.get_transform().transform_path(artist.get_path())
            verts = path.interpolated(40).vertices if len(path.vertices) < 400 else path.vertices
            occupied.extend(Bbox.from_extents(x - 2.5 * px, y - 2.5 * px, x + 2.5 * px, y + 2.5 * px)
                            for x, y in verts)
        else:
            occupied.append(artist.get_window_extent(renderer).expanded(1.02, 1.05))
    sizes = []
    for t, w in zip(texts, weights, strict=False):
        prop = FontProperties(size=fontsize, weight=w)
        lines = t.split("\n")
        width = max(renderer.get_text_width_height_descent(line, prop, ismath=False)[0] for line in lines)
        sizes.append(np.array([width / 2 + 2.2 * px, (len(lines) * 1.24 * fontsize * px) / 2 + 1.8 * px]))
    angles = (0, 180, 30, 150, -30, -150, 60, 120, -60, -120, 90, -90)
    # Priority points first (crowded first within each group), then remaining points.
    dist = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    nearest_d = dist.min(axis=1)
    if priority is not None:
        order = sorted(range(len(texts)), key=lambda i: (0 if priority[i] else 1, float(nearest_d[i])))
    else:
        order = list(np.argsort(nearest_d, kind="stable"))
    inv = ax.transData.inverted()

    def _box_anchor(point: np.ndarray, box: Bbox) -> np.ndarray:
        return np.array([
            np.clip(point[0], box.x0, box.x1),
            np.clip(point[1], box.y0, box.y1),
        ])

    for i in order:
        half, point = sizes[i], pts[i]
        best = None
        fallback = None
        for gap in (2, 6, 11, 17, 25, 35, 48, 64, 85, 110):
            for angle in angles:
                d = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                reach = np.min(half / np.maximum(np.abs(d), 1e-6))
                centre = point + d * (r + gap * px + reach)
                box = Bbox.from_extents(*(centre - half), *(centre + half))
                if (box.x0 < bounds.x0 or box.x1 > bounds.x1
                        or box.y0 < bounds.y0 or box.y1 > bounds.y1):
                    continue
                if any(box.overlaps(o) for j, o in enumerate(occupied) if j != i or j >= len(pts)):
                    continue
                if gap > 11:
                    anchor = _box_anchor(point, box)
                    crosses = (
                        any(_segments_intersect(point, anchor, s0, s1) for s0, s1 in placed_segments)
                        or any(_segment_hits_box(point, anchor, lb) for lb in label_boxes)
                    )
                    if crosses:
                        if fallback is None:
                            fallback = (centre, box, gap)
                        continue
                best = (centre, box, gap)
                break
            if best:
                break
        if best is None and fallback is not None:
            best = fallback
        if best is None:
            # Nothing free nearby: take the least-crowded spot in the axes.
            grid = [np.array([x, y]) for x in np.linspace(bounds.x0 + half[0], bounds.x1 - half[0], 30)
                    for y in np.linspace(bounds.y0 + half[1], bounds.y1 - half[1], 24)]
            def cost(c, half=half, point=point):
                b = Bbox.from_extents(*(c - half), *(c + half))
                return (sum(b.overlaps(o) for o in occupied), np.linalg.norm(c - point))
            centre = min(grid, key=cost)
            best = (centre, Bbox.from_extents(*(centre - half), *(centre + half)), 999)
        centre, box, gap = best
        occupied.append(box)
        label_boxes.append(box)
        if gap > 11:
            placed_segments.append((point, _box_anchor(point, box)))
        arrow = (dict(arrowstyle="-", lw=.55, color="#a6a6a6", shrinkA=1, shrinkB=4)
                 if gap > 11 else None)
        ax.annotate(texts[i], xy=inv.transform(point), xytext=inv.transform(centre),
                    textcoords="data", ha="center", va="center", fontsize=fontsize,
                    color=colors[i], fontweight=weights[i], linespacing=1.0, zorder=6,
                    arrowprops=arrow, annotation_clip=False)


def _declutter_labels(ax, xy, texts, *, fontsize: int = 9, color: str = "0.30", avoid=()) -> None:
    """Label dataset points without overlaps (see :func:`_place_point_labels`)."""
    _place_point_labels(ax, xy, list(texts), fontsize=fontsize, colors=[color] * len(texts),
                        avoid=[ax.get_legend(), *avoid])


#: Win/loss colours for head-to-head figures (colour-blind safe green / vermillion).
WIN_COLOR, LOSS_COLOR = "#2e9e44", "#D55E00"


def _gain_points(ax, x, y, win, fnd_disp, base_disp):
    """Draw the dataset gains and return the zero line, which labels should avoid."""
    zero = ax.axhline(0.0, color="#5a5a5a", lw=1.0, zorder=1)
    ax.scatter(x[win], y[win], s=48, c=WIN_COLOR, edgecolor="white", linewidth=.7,
               zorder=3, label=f"Favors {fnd_disp}")
    if (~win).any():
        ax.scatter(x[~win], y[~win], s=48, c=LOSS_COLOR, edgecolor="white", linewidth=.7,
                   zorder=3, label=f"Favors {base_disp}")
    return zero


def _gain_axes(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.tick_params(labelsize=9.5)
    ax.grid(True, which="major", color="#e6e6e6", lw=.6)
    ax.grid(False, which="minor")
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=.06, y=.14)
    # Reserve a fixed strip in inches before positioning the dataset labels.
    fig = ax.figure
    fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .34 / fig.get_figheight(), 1, 1))


def _available_pair_scores(scores, metric, task_name, figsize, out_dir, stem,
                           *, coordinate=None, xlabel="Dataset", log_scale=False):
    """Show observed scores until a head-to-head comparison has matched datasets."""
    scores = scores.dropna(how="all").reindex(_ds_sorted(scores.dropna(how="all").index))
    fig, ax = plt.subplots(figsize=figsize)
    observed = scores.dropna(axis=1, how="all")
    if observed.empty:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Awaiting scores for " + " and ".join(map(_display_name, scores)),
                ha="center", va="center", transform=ax.transAxes)
    else:
        if coordinate is None:
            x = pd.Series(np.arange(len(scores)), index=scores.index)
            ax.set_xticks(x, [_ds_name(d) for d in x.index], rotation=45, ha="right")
        else:
            x = pd.Series(coordinate, dtype=float).reindex(scores.index)
        for method, series in observed.items():
            valid = series.notna() & x.notna()
            ax.scatter(x[valid], series[valid], label=_display_name(method),
                       color=_method_class_color(method), s=PT_NORMAL,
                       edgecolor="black", linewidth=EDGE_LW)
        if log_scale:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(_pretty_metric(metric))
        ax.legend()
    ax.set_title(f"{task_name} — available scores (no matched comparison)")
    fig.tight_layout()
    return _save(fig, out_dir, stem)


TOP_TFM_KEY = "top3_tfm"


def _foundation_side(df: pd.DataFrame, fnd_method, metric: str):
    """Resolve the foundation side of a head-to-head trend.

    A single method is used as is. A sequence of methods is replaced by their
    mean dataset score (datasets where all of them have results), so the trend
    describes the foundation-model paradigm rather than one checkpoint.
    """
    if isinstance(fnd_method, str):
        return df, fnd_method, _display_name(fnd_method)
    methods = list(fnd_method)
    mean_col = _resolve_mean_column(df, metric)
    per = (df[df["method"].isin(methods)].groupby(["dataset", "method"])[mean_col].mean()
           .unstack("method").reindex(columns=methods).dropna())
    average = per.mean(axis=1).rename(mean_col).reset_index().assign(method=TOP_TFM_KEY)
    label = f"Top {len(methods)} TFMs (mean)"
    return pd.concat([df, average], ignore_index=True), TOP_TFM_KEY, label


def foundation_vs_baseline_size_trend(
    df: pd.DataFrame,
    *,
    metric: str,
    task: str,
    fnd_method: str = "tabpfn_v3_5",
    base_method: str = "catboost",
    relative: bool = True,
    higher_is_better: bool = True,
    task_name: str = "PD",
    figsize: tuple[float, float] = (7.4, 4.7),
    out_dir: Path | None = None,
) -> Path | None:
    """Per-dataset gain of ``fnd_method`` over ``base_method`` vs **dataset size**,
    with an OLS trend line — does the foundation model's edge grow on SMALL data?

    y = relative gain (%) when ``relative`` else the raw difference. Relative
    gain is the metric improvement divided by the baseline metric value, matching
    the PD AUC plot. x = dataset rows (log). Dots are **green** where the
    foundation model wins and red otherwise; the zero (equal-performance) line is
    solid and the regression slope (per decade of size) is annotated."""
    from src.data.dataset_inventory import row_counts

    df, fnd_method, fnd_disp = _foundation_side(df, fnd_method, metric)
    base_disp = _display_name(base_method)
    mean_col = _resolve_mean_column(df, metric)
    piv = (df[df["method"].isin([fnd_method, base_method])]
           .groupby(["dataset", "method"])[mean_col].mean().unstack("method"))
    sizes = row_counts(task)
    scores = piv.reindex(columns=[fnd_method, base_method])
    scores = scores.loc[scores.index.isin(sizes)]
    piv = scores.dropna()
    if piv.empty:
        return _available_pair_scores(
            scores, metric, task_name, figsize, out_dir,
            f"{task_name.lower()}_available_size_{fnd_method}_vs_{base_method}_{metric.lower()}",
            coordinate=sizes, xlabel="Dataset size (rows, log scale)", log_scale=True,
        )

    x = np.array([sizes[d] for d in piv.index], dtype=float)
    fnd, base = piv[fnd_method].to_numpy(), piv[base_method].to_numpy()
    if relative:
        y = _relative_metric_gain(fnd, base, metric, higher_is_better=higher_is_better)
        ylabel = f"Relative {_pretty_metric(metric)} gain (%)"
    else:
        y = fnd - base
        ylabel = f"{_pretty_metric(metric)} difference ({fnd_disp} − {base_disp})"
    win = (fnd >= base) if higher_is_better else (fnd <= base)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xscale("log")
    trend = None
    zero = _gain_points(ax, x, y, win, fnd_disp, base_disp)
    mask = np.isfinite(y)
    if mask.sum() >= 2:
        lx = np.log10(x[mask])
        coef = np.polyfit(lx, y[mask], 1)
        xs = np.linspace(lx.min(), lx.max(), 100)
        trend, = ax.plot(10 ** xs, np.polyval(coef, xs), color="#4d4d4d", lw=1.4, zorder=2,
                         label=f"Fitted slope: {coef[0]:+.2f} {'pp' if relative else 'units'} per tenfold increase")
    _gain_axes(ax, "Dataset size (rows, log scale)", ylabel,
               f"{task_name} · {fnd_disp} versus {base_disp} by dataset size")
    _declutter_labels(ax, [(xi, yi) for xi, yi in zip(x, y, strict=False) if np.isfinite(yi)],
                      [_ds_name(d) for d, yi in zip(piv.index, y, strict=False) if np.isfinite(yi)],
                      fontsize=8.5, avoid=[zero, trend])
    return _save(fig, out_dir,
                 f"{task_name.lower()}_{fnd_method}_vs_{base_method}_sizetrend_{metric.lower()}")


def foundation_vs_baseline_imbalance_trend(
    df: pd.DataFrame,
    *,
    metric: str,
    fnd_method: str = "tabpfn_v3_5",
    base_method: str = "catboost",
    relative: bool = True,
    higher_is_better: bool = True,
    task_name: str = "PD",
    figsize: tuple[float, float] = (7.4, 4.7),
    out_dir: Path | None = None,
) -> Path | None:
    """Per-dataset method gain versus the processed PD minority proportion.

    A smaller minority proportion means stronger class imbalance. The y-axis
    follows the same relative-improvement definition and color convention as
    :func:`foundation_vs_baseline_size_trend`.
    """
    from src.data.dataset_inventory import minority_proportion

    df, fnd_method, fnd_disp = _foundation_side(df, fnd_method, metric)
    base_disp = _display_name(base_method)
    mean_col = _resolve_mean_column(df, metric)
    pivot = (
        df[df["method"].isin([fnd_method, base_method])]
        .groupby(["dataset", "method"])[mean_col]
        .mean()
        .unstack("method")
    )
    proportions = {dataset: minority_proportion("pd", dataset) for dataset in pivot.index}
    percentages = {d: 100.0 * p for d, p in proportions.items() if p is not None}
    scores = pivot.reindex(columns=[fnd_method, base_method])
    scores = scores.loc[scores.index.isin(percentages)]
    pivot = scores.dropna()
    if pivot.empty:
        return _available_pair_scores(
            scores, metric, task_name, figsize, out_dir,
            f"{task_name.lower()}_available_imbalance_{fnd_method}_vs_{base_method}_{metric.lower()}",
            coordinate=percentages, xlabel="Minority-class proportion (%)",
        )

    x = 100.0 * np.array([proportions[dataset] for dataset in pivot.index], dtype=float)
    fnd = pivot[fnd_method].to_numpy(dtype=float)
    base = pivot[base_method].to_numpy(dtype=float)
    if relative:
        y = _relative_metric_gain(fnd, base, metric, higher_is_better=higher_is_better)
        ylabel = f"Relative {_pretty_metric(metric)} gain (%)"
    else:
        y = (fnd - base) if higher_is_better else (base - fnd)
        ylabel = f"{_pretty_metric(metric)} improvement ({fnd_disp} over {base_disp})"
    win = (fnd >= base) if higher_is_better else (fnd <= base)

    fig, ax = plt.subplots(figsize=figsize)
    trend = None
    zero = _gain_points(ax, x, y, win, fnd_disp, base_disp)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() >= 2:
        coefficient = np.polyfit(x[finite], y[finite], 1)
        x_line = np.linspace(float(np.min(x[finite])), float(np.max(x[finite])), 100)
        trend, = ax.plot(x_line, np.polyval(coefficient, x_line), color="#4d4d4d", lw=1.4, zorder=2,
                         label=f"Fitted slope: {coefficient[0]:+.2f} {'pp' if relative else 'units'} per percentage point")
    _gain_axes(ax, "Observed default rate (%)", ylabel,
               f"{task_name} · {fnd_disp} versus {base_disp} by default prevalence")
    _declutter_labels(
        ax,
        [(x_value, y_value) for x_value, y_value in zip(x, y, strict=False) if np.isfinite(y_value)],
        [_ds_name(dataset) for dataset, y_value in zip(pivot.index, y, strict=False) if np.isfinite(y_value)],
        fontsize=8.5, avoid=[zero, trend],
    )
    return _save(
        fig,
        out_dir,
        f"{task_name.lower()}_{fnd_method}_vs_{base_method}_imbalancetrend_{metric.lower()}",
    )


def paired_foundation_gains(df: pd.DataFrame, metric: str, *, expected_folds: int) -> pd.DataFrame:
    """Return one mean within-fold difference from CatBoost per dataset and model."""
    scores = df.pivot(index=["dataset", "fold_id"], columns="method",
                      values=f"metric.{metric}").replace([np.inf, -np.inf], np.nan)
    methods = sorted(set(scores.columns) & _foundation_methods(), key=_display_name)
    comparator = scores.reindex(columns=["catboost"])["catboost"]
    differences = scores[methods].sub(comparator, axis="index")
    grouped = differences.groupby(level="dataset")
    valid = grouped.count().eq(expected_folds)
    # Exclude mismatched folds even if two longer series share exactly N valid pairs.
    valid &= scores[methods].groupby(level="dataset").count().eq(expected_folds)
    valid = valid.mul(comparator.groupby(level="dataset").count().eq(expected_folds), axis=0)
    gains = grouped.mean().where(valid)
    return gains.reindex(_ds_sorted(gains.index)).rename(index=_ds_name, columns=_display_name)


def best_foundation_method(task: str, scores: pd.DataFrame | None = None) -> str:
    """The highest-ranked foundation model (mean dataset rank, median rank breaking ties)."""
    ranked = ranked_foundation_methods(task, scores)
    if not ranked:
        raise ValueError(f"No foundation model has complete {task.upper()} scores.")
    return ranked[0]


def plot_paired_foundation_gains(gains: pd.DataFrame, metric: str, *, task: str,
                                 figsize: tuple[float, float] | None = None,
                                 out_dir: Path | None = None) -> Path | None:
    """One compact row per foundation model: its dataset-level gains over CatBoost.

    Dots are datasets (mean difference over five matched folds) placed on a single
    horizontal track per model, the diamond is the mean, and the right-hand
    column counts datasets won. Rows run from largest mean gain at the top down
    to smallest.
    """
    from matplotlib.lines import Line2D

    ordered = gains.dropna(axis=1, how="all")
    ordered = ordered.loc[:, ordered.mean().sort_values(ascending=False).index]
    n = max(len(ordered.columns), 1)
    fig, ax = plt.subplots(figsize=figsize or (7.6, 1.45 + .28 * n))
    ax.axvspan(0, 1, color="#f0f7f1", zorder=0, lw=0)
    ax.axvline(0, color="#4a4a4a", lw=1.0, ls="--", zorder=1)
    colour = METHOD_CLASS_COLORS[FOUNDATION]
    for y, (_, scores) in enumerate(ordered.items()):
        values = scores.dropna().sort_values()
        if values.empty:
            continue
        # Subtle horizontal track + min-max range line on one single horizontal line
        ax.axhline(y, color="#efefef", lw=0.7, zorder=0)
        ax.plot([values.min(), values.max()], [y, y], color=colour, alpha=0.30, lw=1.6, zorder=2)
        ax.scatter(values, np.full(len(values), y, dtype=float),
                   color=colour, alpha=0.78, s=26, edgecolors="white", linewidths=0.45, zorder=3)
        ax.scatter(values.mean(), y, marker="D", s=46, color="#111111",
                   edgecolors="white", linewidths=0.6, zorder=4)
        ax.text(1.02, y, f"{int(values.gt(0).sum())}/{len(values)}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=9.8, color="#222222")
    ax.text(1.02, -0.82, "Wins", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=9.8, fontweight="bold", color="#111111")
    ax.set_yticks(range(n), list(ordered.columns))
    ax.set_ylim(n - .45, -.6)
    finite = ordered.stack()
    if len(finite):
        span = max(float(finite.max() - finite.min()), 1e-3)
        ax.set_xlim(min(float(finite.min()), 0.0) - .04 * span,
                    max(float(finite.max()), 0.0) + .04 * span)
    ax.text(0.0, 1.008, "← CatBoost better  ", transform=ax.get_xaxis_transform(), ha="right",
            va="bottom", fontsize=9.2, color="#666666")
    ax.text(0.0, 1.008, "  TFM better →", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=9.2, fontweight="bold", color="#246e34")
    ax.tick_params(axis="y", length=0, labelsize=10.2)
    ax.tick_params(axis="x", labelsize=10.0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e3e3e3", lw=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    pm = _pretty_metric(metric)
    ax.set_xlabel(f"{pm} difference (TFM − tuned CatBoost)", fontsize=11.0)
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=colour, alpha=.8,
                      markeredgecolor="white", markeredgewidth=0.5, label="One dataset"),
               Line2D([], [], ls="", marker="D", ms=6.5, color="#111111",
                      markeredgecolor="white", markeredgewidth=0.6, label="Mean over datasets")]
    ax.set_title(f"{task.upper()} · Paired gains by foundation model",
                 fontsize=12.5, fontweight="bold", pad=20)
    fig.tight_layout(rect=(0, .048, 0.94, 1))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.8)
    if not len(ordered.columns):
        ax.text(.5, .5, "Awaiting complete pairs", ha="center", transform=ax.transAxes)
    return _save(fig, out_dir, f"{task}_paired_foundation_gains_{metric.lower()}")


def foundation_vs_baseline_scatter(
    df: pd.DataFrame,
    *,
    metric: str,
    fnd_method: str = "tabpfn_v3_5",
    base_method: str = "catboost",
    higher_is_better: bool = True,
    task_name: str = "PD",
    figsize: tuple[float, float] = (6.0, 6.0),
    show_title: bool = True,
    out_dir: Path | None = None,
) -> Path | None:
    """Per-dataset head-to-head: y = ``fnd_method``'s metric, x = ``base_method``'s,
    with the **y = x diagonal** (equal performance). One point per dataset, green
    above the line (foundation model wins) and red below; labelled. Shows at a
    glance on which datasets the two methods diverge most."""
    fnd_disp, base_disp = _display_name(fnd_method), _display_name(base_method)
    mean_col = _resolve_mean_column(df, metric)
    piv = (df[df["method"].isin([fnd_method, base_method])]
           .groupby(["dataset", "method"])[mean_col].mean().unstack("method"))
    scores = piv.reindex(columns=[fnd_method, base_method])
    piv = scores.dropna()
    if piv.empty:
        return _available_pair_scores(
            scores, metric, task_name, figsize, out_dir,
            f"{task_name.lower()}_available_dataset_{fnd_method}_vs_{base_method}_{metric.lower()}",
        )
    xb, yf = piv[base_method].to_numpy(), piv[fnd_method].to_numpy()
    win = (yf >= xb) if higher_is_better else (yf <= xb)
    pm = _pretty_metric(metric)

    fig, ax = plt.subplots(figsize=figsize)
    lo, hi = float(min(xb.min(), yf.min())), float(max(xb.max(), yf.max()))
    # Room for the dataset labels around the cloud: with an equal-aspect
    # square panel a tight limit leaves them nowhere to go but on the points.
    pad = 0.09 * ((hi - lo) or 1.0)
    lim = (lo - pad, hi + pad)
    diagonal, = ax.plot(lim, lim, color="#5a5a5a", lw=1.1, ls="--", zorder=1, label="Equal performance")
    ax.fill_between(lim, lim, [lim[1], lim[1]], color="#f0f7f1", zorder=0, lw=0)
    for won, colour, favored in ((win, WIN_COLOR, fnd_disp), (~win, LOSS_COLOR, base_disp)):
        if won.any():
            ax.scatter(xb[won], yf[won], s=48, c=colour, edgecolor="white", linewidth=.7,
                       zorder=3, label=f"Favors {favored}")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{base_disp} {pm}", fontsize=11)
    ax.set_ylabel(f"{fnd_disp} {pm}", fontsize=11)
    if show_title:
        ax.set_title(f"{task_name} · {fnd_disp} versus {base_disp} on each dataset",
                     fontsize=12.5, fontweight="bold")
    ax.tick_params(labelsize=9.5)
    ax.grid(True, color="#e6e6e6", lw=.6)
    ax.spines[["top", "right"]].set_visible(False)
    legend = ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.canvas.draw()
    points = ax.transData.transform(np.column_stack([xb, yf]))
    if legend.get_window_extent().padded(8).count_contains(points):
        ax.legend(loc="lower right", fontsize=9, frameon=False)
    _declutter_labels(ax, list(zip(xb, yf, strict=False)), [_ds_name(d) for d in piv.index], fontsize=8.5,
                      avoid=[diagonal])
    return _save(fig, out_dir,
                 f"{task_name.lower()}_{fnd_method}_vs_{base_method}_scatter_{metric.lower()}")


# ---------------------------------------------------------------------------
#  Copy-pasteable text summary (printed at the end of a results notebook)
# ---------------------------------------------------------------------------

# Preferred column order per task (only those actually present are shown).
_PD_METRIC_ORDER = ["AUC", "Gini", "KS", "AP_adjusted", "F1", "Accuracy",
                    "Balanced_Accuracy", "MCC", "Brier", "ECE", "LogLoss"]
_LGD_METRIC_ORDER = ["R2", "RMSE", "MAE", "Spearman_Corr", "Pearson_Corr"]


def _summary_text(df: pd.DataFrame, *, task_name: str, metric_order, sort_by, higher_is_better) -> str:
    """Average dataset scores and take the median of dataset times."""
    present: dict[str, str] = {}
    for c in df.columns:
        if not c.startswith("metric.") or c.endswith("_std"):
            continue
        name = c[len("metric."):]
        name = name[:-5] if name.endswith("_mean") else name
        present.setdefault(name, c)

    # Order: the task's preferred metrics first, then any extras.
    names = [m for m in metric_order if m in present] + \
            [m for m in present if m not in metric_order]
    labels_by_column = {present[n]: _pretty_metric(n) for n in names}
    scores = dataset_averages(df, df[list(labels_by_column)])
    table = scores.groupby(level="method").mean().rename(columns=labels_by_column)
    table = table.dropna(axis=1, how="all")   # drop metrics this task never emits
    labels = {"fit_time": "Fit/setup (s)", "parameter_training_time": "Parameter training (s)",
              "predict_time": "Test inference (s)", "hpo_time": "HPO search (s)"}
    phases = _timing_phases(df, [key for key in labels if key in df])
    phase_medians = benchmark_medians(df, phases) if len(phases.columns) else {}
    for key in phase_medians:
        if phase_medians[key].notna().any():
            table[f"Median {labels[key]}"] = phase_medians[key]

    if sort_by and _pretty_metric(sort_by) in table.columns:
        table = table.sort_values(_pretty_metric(sort_by), ascending=not higher_is_better)
    else:
        table = table.sort_index()            # alphabetical -- neutral, not a ranking

    header = (f"{task_name} — mean scores and median times across datasets, after averaging folds   "
              f"(datasets: {df['dataset'].nunique()}, methods: {df['method'].nunique()})")
    text = header + "\n" + "=" * max(len(header), 64) + "\n" + table.round(4).to_string(na_rep="—")
    print(text)
    return text


def pd_summary_text(df: pd.DataFrame, *, task_name: str = "PD",
                    sort_by: str | None = "AUC", higher_is_better: bool = True) -> str:
    """Copy-pasteable table of the dataset mean of every **PD (classification)** metric
    per method, plus median times across datasets. Not a leaderboard (full list); pass
    ``sort_by=None`` for alphabetical order."""
    return _summary_text(df, task_name=task_name, metric_order=_PD_METRIC_ORDER,
                         sort_by=sort_by, higher_is_better=higher_is_better)


def lgd_summary_text(df: pd.DataFrame, *, task_name: str = "LGD",
                     sort_by: str | None = "R2", higher_is_better: bool = True) -> str:
    """Copy-pasteable table of the dataset mean of every **LGD (regression)** metric
    per method, plus median times across datasets. Not a leaderboard (full list); pass
    ``sort_by=None`` for alphabetical order."""
    return _summary_text(df, task_name=task_name, metric_order=_LGD_METRIC_ORDER,
                         sort_by=sort_by, higher_is_better=higher_is_better)


def rank_summary_text(df: pd.DataFrame, metric: str, *,
                      higher_is_better: bool = True, task_name: str = "PD") -> str:
    """Average per-dataset RANK of every method (1 = best) -- the numbers behind
    the rank heatmap / ranking bars / rank box plots."""
    pivot = _order_datasets_index(
        df.pivot_table(index="dataset", columns="method",
                       values=_resolve_mean_column(df, metric), aggfunc="mean")
    )
    ranks = pivot.rank(axis=1, ascending=not higher_is_better)
    table = pd.DataFrame({
        "mean_rank": ranks.mean(axis=0),
        "std_rank": ranks.std(axis=0, ddof=0),
        "best_rank": ranks.min(axis=0),
        "worst_rank": ranks.max(axis=0),
        "times_rank_1": (ranks == 1).sum(axis=0),
        "datasets": ranks.notna().sum(axis=0),
    }).sort_values("mean_rank")
    table.index = [_display_name(m) for m in table.index]
    header = (f"{task_name} - average rank per method on {_pretty_metric(metric)} "
              f"(1 = best on a dataset; ranked over {ranks.shape[0]} datasets)")
    text = header + "\n" + "-" * len(header) + "\n" + table.round(3).to_string()
    print(text)
    return text




def head_to_head_text(
    df: pd.DataFrame,
    metric: str,
    *,
    fnd_method: str = "tabpfn_v3_5",
    base_methods: Sequence[str] = ("catboost",),
    higher_is_better: bool = True,
    task_name: str = "PD",
) -> str:
    """Per-dataset head-to-head of ``fnd_method`` against each baseline -- the
    numbers behind the ``y = x`` scatters and the size/imbalance trend lines.

    Reports, per baseline: the win/loss/tie count over datasets, the
    mean and median differences, and the full per-dataset difference column (positive =
    the foundation model is better on that dataset, for a higher-is-better
    metric).
    """
    col = _resolve_mean_column(df, metric)
    pivot = _order_datasets_index(
        df.pivot_table(index="dataset", columns="method", values=col, aggfunc="mean")
    )
    parts: list[str] = []
    pm = _pretty_metric(metric)
    if fnd_method not in pivot.columns:
        text = f"{task_name} - head-to-head: {fnd_method} absent from the summary."
        print(text)
        return text
    fnd = pivot[fnd_method]
    for base in base_methods:
        if base not in pivot.columns:
            parts.append(f"{_display_name(base)}: absent from the summary.")
            continue
        diff = (fnd - pivot[base]) if higher_is_better else (pivot[base] - fnd)
        valid = diff.dropna()
        wins = int((valid > 0).sum())
        losses = int((valid < 0).sum())
        ties = int((valid == 0).sum())
        block = pd.DataFrame({
            f"{_display_name(fnd_method)}": fnd.reindex(valid.index),
            f"{_display_name(base)}": pivot[base].reindex(valid.index),
            "difference": valid,
        })
        block.index = [_ds_name(d) for d in block.index]
        head = (f"{_display_name(fnd_method)} vs {_display_name(base)} on {pm}: "
                f"{wins} wins / {losses} losses / {ties} ties over {len(valid)} datasets; "
                f"mean paired difference {valid.mean():+.4f}, median {valid.median():+.4f}")
        parts.append(head + "\n" + block.round(4).to_string())
    header = (f"{task_name} - head-to-head per dataset (positive difference = "
              f"{_display_name(fnd_method)} better)")
    text = header + "\n" + "-" * min(len(header), 100) + "\n" + "\n\n".join(parts)
    print(text)
    return text


def calibration_summary_text(
    bias_table: pd.DataFrame,
    *,
    task_name: str = "PD",
    df: pd.DataFrame | None = None,
    results_root: Path | None = None,
    task: str | None = None,
    experiment: str = "experiment1",
    hpo_mode: str = "HPO",
    methods: Sequence[str] | None = None,
    n_bins: int = 10,
) -> str:
    """Printed counterpart of the WHOLE calibration analysis.

    ``run_notebooks`` harvests stdout into ``output/All_Results.md``, so this
    is what makes the calibration figures' numbers available as text. It covers
    every calibration figure:

    1. **Per-method summary** -- mean observed and predicted outcomes, signed bias
       (observed - predicted; positive = UNDERprediction), its spread and mean
       absolute value, best-calibrated first. Backs the two-panel summary.
    2. **Per-dataset tables** -- observed mean, predicted mean and signed bias
       per (dataset, method). Backs the dataset-level distribution panel and
       the per-dataset predicted-vs-actual grids.
    3. **Decile calibration table** (only when ``df``/``results_root``/``task``
       are given) -- the mean predicted and mean observed value per decile,
       summarized by the mean across datasets as in
       :func:`calibration_decile_curve`.

    ``bias_table`` is :func:`calibration_bias_table`'s output.
    """
    if bias_table is None or bias_table.empty:
        text = f"{task_name} calibration: no out-of-fold predictions found."
        print(text)
        return text

    grouped = bias_table.groupby("method")
    summary = pd.DataFrame({
        "observed_mean": grouped["observed_mean"].mean(),
        "predicted_mean": grouped["predicted_mean"].mean(),
        "bias_mean (obs-pred)": grouped["calibration_bias"].mean(),
        "bias_std": grouped["calibration_bias"].std(ddof=0),
        "abs_bias_mean": grouped["calibration_bias"].apply(lambda s: float(s.abs().mean())),
        "datasets": grouped["dataset"].nunique(),
    }).sort_values("abs_bias_mean")

    def _pivot(values: str) -> pd.DataFrame:
        """Per-dataset pivot in paper order, labelled with display names."""
        out = _order_datasets_index(
            bias_table.pivot_table(index="dataset", columns="method",
                                   values=values, aggfunc="mean")
        )
        out.index = [_ds_name(d) for d in out.index]
        return out

    header = (f"{task_name} — calibration: observed vs predicted target means per method "
              f"(equal weight per dataset, positive bias = underprediction)")
    parts = [
        header,
        "=" * max(len(header), 64),
        summary.round(4).to_string(),
        "",
        "Per-dataset OBSERVED mean:",
        _pivot("observed_mean").round(4).to_string(),
        "",
        "Per-dataset PREDICTED mean:",
        _pivot("predicted_mean").round(4).to_string(),
        "",
        "Per-dataset signed bias (observed - predicted):",
        _pivot("calibration_bias").round(4).to_string(),
    ]

    # ---- decile table: the numbers behind the decile calibration curve -----
    if df is not None and results_root is not None and task is not None:
        task_l = task.lower()
        if methods is None:
            methods = bias_comparison_methods(task_l)
        available = set(df["method"].astype(str))
        present = [m for m in methods if m in available]
        datasets = _ds_sorted(df["dataset"].astype(str).unique())
        rows = {}
        for method in present:
            preds, obs = [], []
            for dataset in datasets:
                path = _result_npz_path(Path(results_root), experiment=experiment,
                                        task=task_l, dataset=dataset, method=method,
                                        hpo_mode=hpo_mode)
                if not path.exists():
                    continue
                try:
                    p, o = _fold_mean_deciles(path, task_l, n_bins)
                except (OSError, ValueError):
                    continue
                preds.append(p)
                obs.append(o)
            if preds:
                rows[(method, "predicted")] = np.mean(np.stack(preds), axis=0)
                rows[(method, "observed")] = np.mean(np.stack(obs), axis=0)
        if rows:
            decile = pd.DataFrame(rows, index=[f"D{i}" for i in range(1, n_bins + 1)]).T
            decile.index = pd.MultiIndex.from_tuples(decile.index,
                                                     names=["method", "series"])
            parts += [
                "",
                f"Decile calibration ({n_bins} equal-count bins, mean over datasets; "
                f"D1 = lowest predicted risk):",
                decile.round(4).to_string(),
            ]

    text = "\n".join(parts)
    print(text)
    return text

# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _resolve_mean_column(df: pd.DataFrame, metric: str) -> str:
    """Best metric column. Prefer the RAW per-fold ``metric.<X>`` so bars can
    compute fold-level variation and dataset means. Fall
    back to the pre-aggregated ``metric.<X>_mean`` of the per-method summary."""
    for cand in (f"metric.{metric}", f"metric.{metric}_mean", f"{metric}_mean", metric):
        if cand in df.columns:
            return cand
    raise KeyError(
        f"Could not find a column for {metric!r} in df with columns "
        f"{list(df.columns)[:20]}"
    )


_METRIC_PRETTY = {"R2": "R²", "AP_ADJUSTED": "Adjusted AP",
                  "NORMALIZED_AUC": "Normalized AUC", "NORMALIZED_R2": "Normalized R²",
                  "PEARSON_CORR": "Pearson correlation", "SPEARMAN_CORR": "Spearman correlation"}


def _pretty_metric(metric: str) -> str:
    """Display name for a metric (e.g. ``R2`` -> ``R²``, ``AP_adjusted`` ->
    ``Adjusted AP``). Column lookups and file names keep the raw key; only
    what the reader sees is prettified."""
    return _METRIC_PRETTY.get(str(metric).upper(), str(metric))


PHASE_ORDER = ("hpo_time", "fit_time", "predict_time")
VALIDATION_PHASE = "validation_predict_time"


def _comparison_phases(panel):
    """Include validation only when every timed fold supplies it."""
    if VALIDATION_PHASE in panel:
        eligible = panel[["fit_time", "predict_time"]].notna().all(axis=1)
        validation = panel.loc[eligible, VALIDATION_PHASE]
        if validation.notna().all() and validation.gt(0).any():
            return (*PHASE_ORDER, VALIDATION_PHASE)
    return PHASE_ORDER


def _fold_costs(panel, phase_order=PHASE_ORDER):
    """Sum the chosen phases, treating only an explicitly skipped search as zero."""
    work = panel.reindex(columns=phase_order)
    if "used_hpo" in panel:
        no_search = panel["used_hpo"].eq(False) & work["hpo_time"].isna()
        work.loc[no_search, "hpo_time"] = 0.0
    work["total"] = work.sum(axis=1, min_count=len(phase_order))
    return work


def _timing_phases(df: pd.DataFrame, keys=("fit_time", "predict_time", "hpo_time")) -> pd.DataFrame:
    """Use only methods with native measurements for the entire comparison."""
    phases = pd.DataFrame(index=df.index)
    measured = df.get("timing_source", pd.Series("", index=df.index)).eq("talent_phases")
    tasks = ["task"] if "task" in df else []
    groups = [df[key] for key in (*tasks, "method")]
    for key in dict.fromkeys((*keys, *PHASE_ORDER)):
        column = key if key in df else key + "_mean"
        values = pd.to_numeric(df.get(column, pd.Series(np.nan, index=df.index)), errors="coerce")
        valid = values.gt(0) if key == "hpo_time" else values.ge(0)
        phases[key] = values.where(measured & np.isfinite(values) & valid)
    valid = phases[["fit_time", "predict_time"]].notna().all(axis=1)
    if "used_hpo" in df:
        valid &= df.used_hpo.eq(False) | (df.used_hpo.eq(True) & phases.hpo_time.notna())
    if "dataset" in df:
        expected = (df.groupby(tasks).dataset.transform("nunique") if tasks
                    else df.dataset.nunique())
        valid &= df.dataset.groupby(groups).transform("nunique").eq(expected)
        if "fold_id" in df:
            # Compare fold identities even when a missing observation left no row.
            by_dataset = [*tasks, "dataset"]
            n_folds = df.groupby(by_dataset).fold_id.transform("nunique")
            observed = df.groupby([*by_dataset, "method"]).fold_id.transform("nunique")
            valid &= df.fold_id.notna() & observed.eq(n_folds)
    complete = valid.fillna(False).groupby(groups).transform("all")
    return phases[list(keys)].where(complete, axis=0)


def _unmeasured_time_figure(task_name, stem, out_dir):
    fig, ax = plt.subplots(figsize=(6.8, 1.7), layout="constrained")
    ax.set_axis_off()
    ax.text(.5, .5, f"{task_name}: no native TALENT timing available for this selection.",
            transform=ax.transAxes, ha="center", va="center", fontsize=11)
    return _save(fig, out_dir, stem)


def style_method_labels(fig: plt.Figure) -> None:
    """Apply foundation-model emphasis to axis labels and both kinds of legend."""
    foundation = {"".join(_display_name(key).split()) for key in _foundation_methods()}
    legends = list(fig.legends)
    labels = []
    for ax in fig.axes:
        for axis, ticks in (("x", ax.get_xticklabels()), ("y", ax.get_yticklabels())):
            if any(tick.get_text() in METHOD_DISPLAY_NAMES for tick in ticks):
                _color_foundation_ticks(ax, axis)
        labels.extend([*ax.get_xticklabels(), *ax.get_yticklabels()])
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
    for legend in legends:
        for label in legend.get_texts():
            label.set_text(_display_name(label.get_text()))
            labels.append(label)
    for label in labels:
        name = re.sub(r"^\d+\s+", "", label.get_text().strip())
        name = re.sub(r"\s+\(\d+/\d+\)$", "", name)
        name = re.split(r": | \+ | refit:| \(archived\)", name, maxsplit=1)[0]
        if "".join(name.split()) in foundation:
            label.set_color(FOUNDATION_LABEL_COLOR)
            label.set_fontweight("bold")


def _save(fig: plt.Figure, out_dir: Path | None, stem: str) -> Path | None:
    """Save ``fig`` to ``{out_dir}/{stem}.pdf`` AND display inline in Jupyter.

    Behaviour
    ---------
    * Saves a single PDF (no PNG).
    * Encodes a PNG into memory and ``IPython.display.Image``-s it so
      the figure renders inline at the call site inside a notebook. The
      Agg backend is sufficient for this (no GUI required), which keeps
      the helper safe to call from SLURM jobs and CI runs too.
    * Closes the figure to free memory (important when notebooks loop
      over many datasets calling these helpers in sequence).

    Returns the saved path, or ``None`` if ``out_dir`` is ``None``.
    """
    style_method_labels(fig)
    saved: Path | None = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = out_dir / f"{stem}.pdf"
        fig.savefig(saved, bbox_inches="tight", dpi=PUBLICATION_DPI)
        from src.utils.generate_captions import refresh_captions_for_saved_figure
        refresh_captions_for_saved_figure(saved)
    display_inline(fig, path=saved)
    plt.close(fig)
    return saved


__all__ = [
    "apply_style",
    "reset_figure_dir",
    "load_summary",
    "excluded_methods",
    "champion_methods",
    "best_foundation_method",
    "paired_foundation_gains",
    "plot_paired_foundation_gains",
    "calibration_bias_table",
    "selected_method_calibration_summary",
    "calibration_decile_curve",
    "per_dataset_calibration_grid",
    "per_dataset_prediction_density",
    "performance_heatmap",
    "method_ranking_bars",
    "per_dataset_bars",
    "learning_curve",
    "learning_curve_moving_average_with_dots",
    "imbalance_curve",
    "imbalance_curve_moving_average_with_dots",
    "metric_boxplots",
    "metric_bars",
    "compute_time_bars",
    "compute_time_boxplot",
    "rank_heatmap",
    "rank_boxplots",
    "runtime_performance_scatter",
    "foundation_vs_baseline_size_trend",
    "foundation_vs_baseline_imbalance_trend",
    "foundation_vs_baseline_scatter",
    "pd_summary_text",
    "lgd_summary_text",
]
