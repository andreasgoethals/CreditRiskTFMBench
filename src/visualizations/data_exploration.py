"""Heavy-lifting helpers for ``notebooks/Data_Exploration.ipynb``.

Why this lives in src/
----------------------
The Data_Exploration notebook itself is intentionally thin: it imports
the helpers below and calls them. All loading, profiling, plotting, and
table building is in this module so it can be (a) unit-tested,
(b) imported from scripts, and (c) version-controlled without notebook
output churn.

Public surface
--------------
* :func:`list_raw_datasets`        -- enumerate raw CSVs per task
* :func:`load_raw_csv`             -- robust CSV reader (handles BOMs, delimiters)
* :func:`raw_dataset_summary_table` -- per-dataset overview (rows, cols, dtypes, file size)
* :func:`processed_dataset_summary_table` -- inverse for ``data/processed/``
* :func:`pd_target_balance_table`  -- class balance per PD dataset
* :func:`lgd_target_distribution_table` -- mean/median/skew/zero-rate per LGD dataset
* :func:`numeric_feature_stats`    -- per-feature stats (mean/std/min/max) per dataset
* :func:`plot_dataset_size_bar`    -- bar chart of dataset row counts
* :func:`plot_target_balance`      -- PD class balance plot
* :func:`plot_processed_dataset_overview_slide` -- slide-wide rows/features/imbalance overview
* :func:`plot_lgd_target_hists`    -- LGD target histograms (one per dataset)
* :func:`plot_correlation_heatmap` -- per-dataset feature correlation heatmap
* :func:`plot_pca_2d`              -- 2D PCA scatter coloured by target
* :func:`save_or_show`             -- consistent figure saving
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

# Pin the non-interactive Agg backend so the module is safe to import
# under SLURM (no ``$DISPLAY``), CI (no Tk), and Jupyter alike. We then
# render figures inline by manually encoding a PNG with ``fig.savefig``
# and pushing it through ``IPython.display.Image`` -- that works under
# every backend, including Agg, so the figure shows up in the notebook
# without depending on a GUI backend being available.
matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Dataset naming + ordering: single source of truth (proprietary datasets are
# anonymised; order is public-alphabetical then proprietary). Never build a
# dataset label or sort datasets by slug here -- use these helpers.
from src.data.dataset_names import (  # noqa: E402
    canonical_slug,
    registry,
)
from src.data.dataset_names import (
    display_name as _ds_name,
)
from src.data.dataset_names import (
    sort_key as _ds_sort_key,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_RAW_DIR = _PROJECT_ROOT / "data" / "raw"
_PROC_DIR = _PROJECT_ROOT / "data" / "processed"


# ============================================================================
#  Discovery
# ============================================================================

def list_raw_datasets(task: str) -> list[Path]:
    """Return sorted list of raw CSV paths under ``data/raw/<task>/``."""
    out_dir = _RAW_DIR / task.lower()
    if not out_dir.exists():
        return []
    return sorted(out_dir.glob("*.csv"))


def list_processed_datasets(task: str) -> list[Path]:
    """Return sorted list of processed dataset directories under ``data/processed/<task>/``.

    Only directories that actually contain a ``y.npy`` (i.e. a successful
    preprocessing run) are returned. Empty stray directories created by an
    aborted preprocessing call are silently skipped so the notebook can't
    blow up on them.
    """
    out_dir = _PROC_DIR / task.lower()
    if not out_dir.exists():
        return []
    return sorted(
        p for p in out_dir.iterdir()
        if p.is_dir() and (p / "y.npy").exists()
    )


def load_raw_csv(path: Path, *, nrows: int | None = None) -> pd.DataFrame:
    """Robust CSV loader that handles BOMs, mixed delimiters, and stray quoting.

    Tries the C engine first (fast; supports ``low_memory``); falls back
    to the python engine for files the C parser chokes on. ``low_memory``
    is only passed on the C engine -- pandas raises ``ValueError`` if you
    combine it with the python engine.
    """
    last_exc: Exception | None = None
    for sep in (",", ";", "\t"):
        for engine, extra in (("c", {"low_memory": False}), ("python", {})):
            try:
                return pd.read_csv(
                    path,
                    sep=sep,
                    nrows=nrows,
                    encoding="utf-8-sig",
                    engine=engine,
                    on_bad_lines="skip",
                    **extra,
                )
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                last_exc = exc
                continue
    raise RuntimeError(f"Could not read {path}: {last_exc}")


def load_processed_dataset(task: str, dataset: str) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, dict]:
    """Load (N, C, y, info) from the cached TALENT-format dataset."""
    from src.data.preprocessing import preprocess_dataset
    return preprocess_dataset(task, dataset)


# ============================================================================
#  Summary tables
# ============================================================================

def _with_display_columns(df: pd.DataFrame, *, sort: bool = True) -> pd.DataFrame:
    """Add registry display columns to a table that has a ``dataset`` column.

    The raw ``dataset`` slug is KEPT (it is the join key used by the plotting
    helpers and by ``load_processed_dataset``); ``dataset_display`` and
    ``paper_id`` are what a reader should ever see. With ``sort=True`` the rows
    are put in paper order (public alphabetical, then proprietary).
    """
    if df.empty or "dataset" not in df.columns:
        return df
    from src.data.dataset_names import paper_id as _ds_paper_id

    out = df.copy()
    out.insert(1, "dataset_display", [_ds_name(d) for d in out["dataset"]])
    out.insert(2, "paper_id", [_ds_paper_id(d) for d in out["dataset"]])
    if sort:
        out = (out.assign(_k=[_ds_sort_key(d) for d in out["dataset"]])
                  .sort_values("_k").drop(columns="_k").reset_index(drop=True))
    return out


def paper_table(df: pd.DataFrame) -> pd.DataFrame:
    """A PAPER-FACING view of a dataset table: no raw slugs.

    The tables returned by the ``*_table`` helpers deliberately keep the on-disk
    ``dataset`` slug, because plotting code and ``load_processed_dataset`` join
    on it. That slug must never be SHOWN, though -- it carries the real name of
    a proprietary dataset. This view drops it and promotes the registry display
    name, so notebooks can ``display(paper_table(...))`` safely.
    """
    if df.empty:
        return df
    out = df.copy()
    if "dataset_display" in out.columns:
        out = out.drop(columns=[c for c in ("dataset",) if c in out.columns])
        out = out.rename(columns={"dataset_display": "dataset"})
        cols = ["dataset"] + [c for c in out.columns if c != "dataset"]
        out = out[cols]
    return out


def raw_dataset_summary_table(task: str) -> pd.DataFrame:
    """One row per raw CSV: shape, file size, dtype counts, target column."""
    rows = []
    for path in list_raw_datasets(task):
        try:
            head = load_raw_csv(path, nrows=5)
            full_size = path.stat().st_size
            # Read row count without loading everything in memory
            with path.open("r", encoding="utf-8-sig", errors="replace") as f:
                n_rows = sum(1 for _ in f) - 1  # subtract header
            rows.append({
                "dataset": path.stem,
                "task": task.lower(),
                "rows": int(n_rows),
                "cols": int(head.shape[1]),
                "size_MB": round(full_size / 1024 / 1024, 2),
                "n_numeric_cols": int(head.select_dtypes(include="number").shape[1]),
                "n_object_cols": int(head.select_dtypes(include="object").shape[1]),
                "columns_preview": ", ".join(head.columns[:6].tolist()) + ("..." if head.shape[1] > 6 else ""),
            })
        except Exception as exc:
            logger.warning("Failed to summarise %s: %s", path.name, exc)
    return pd.DataFrame(rows)


def processed_dataset_summary_table(task: str) -> pd.DataFrame:
    """One row per processed dataset: shape, n_num/cat features, target stats."""
    rows = []
    for path in list_processed_datasets(task):
        # ``path.name`` (NOT ``path.stem``) -- dataset directories are
        # named like "0001.gmsc"; ``stem`` would strip ".gmsc" thinking
        # it's an extension and return "0001", which then fails to
        # round-trip back into load_processed_dataset.
        dataset = path.name
        try:
            N, C, y, info = load_processed_dataset(task, dataset)
            rows.append({
                "dataset": dataset,
                "task": task.lower(),
                "rows": int(len(y)),
                "n_num_features": int(info.get("n_num_features", 0)),
                "n_cat_features": int(info.get("n_cat_features", 0)),
                "n_total_features": int(info.get("n_num_features", 0) + info.get("n_cat_features", 0)),
                "target_mean": float(np.mean(y)),
                "target_min": float(np.min(y)),
                "target_max": float(np.max(y)),
            })
        except Exception as exc:
            logger.warning("Failed to summarise %s: %s", dataset, exc)
    return _with_display_columns(pd.DataFrame(rows))


def pd_target_balance_table() -> pd.DataFrame:
    """Class balance for every PD dataset (positive rate + #pos + #neg + imbalance ratio)."""
    rows = []
    for path in list_processed_datasets("pd"):
        dataset = path.name  # see note in processed_dataset_summary_table
        try:
            _, _, y, _ = load_processed_dataset("pd", dataset)
            y = np.asarray(y).astype(int).ravel()
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            n_total = n_pos + n_neg
            pos_rate = n_pos / n_total if n_total else float("nan")
            rows.append({
                "dataset": dataset,
                "n_total": n_total,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "positive_rate": round(pos_rate, 5),
                "imbalance_ratio": round(n_neg / n_pos, 2) if n_pos else float("inf"),
            })
        except Exception as exc:
            logger.warning("Failed to balance %s: %s", dataset, exc)
    df = pd.DataFrame(rows)
    # Row order stays by positive_rate (the balance plot depends on it);
    # only the display columns are added.
    return _with_display_columns(
        df.sort_values("positive_rate") if not df.empty else df, sort=False)


def lgd_target_distribution_table() -> pd.DataFrame:
    """Mean / std / skew / % zeros / quantiles for every LGD dataset's target."""
    from scipy import stats
    rows = []
    for path in list_processed_datasets("lgd"):
        dataset = path.name  # see note in processed_dataset_summary_table
        try:
            _, _, y, _ = load_processed_dataset("lgd", dataset)
            y = np.asarray(y).astype(float).ravel()
            zero_rate = float((y == 0).mean())
            one_rate = float((y == 1).mean())
            rows.append({
                "dataset": dataset,
                "n": int(len(y)),
                "mean": round(float(np.mean(y)), 4),
                "std": round(float(np.std(y)), 4),
                "median": round(float(np.median(y)), 4),
                "skew": round(float(stats.skew(y)), 4),
                "q05": round(float(np.quantile(y, 0.05)), 4),
                "q95": round(float(np.quantile(y, 0.95)), 4),
                "pct_zeros": round(100 * zero_rate, 2),
                "pct_ones": round(100 * one_rate, 2),
            })
        except Exception as exc:
            logger.warning("Failed to summarise LGD %s: %s", path.name, exc)
    return _with_display_columns(pd.DataFrame(rows))


def numeric_feature_stats(task: str, dataset: str) -> pd.DataFrame:
    """Per-feature descriptive stats for a processed dataset's numeric block.

    Returns an empty DataFrame on any error -- the calling cell in the
    notebook stays usable even if one dataset is misconfigured.
    """
    try:
        N, _, _, info = load_processed_dataset(task, dataset)
    except Exception as exc:
        logger.warning("numeric_feature_stats(%s, %s) failed: %s", task, dataset, exc)
        return pd.DataFrame()
    if N is None:
        return pd.DataFrame()
    cols = info.get("numerical_cols") or [f"num_{i}" for i in range(N.shape[1])]
    df = pd.DataFrame(N, columns=cols)
    desc = df.describe().T.reset_index().rename(columns={"index": "feature"})
    desc["dataset"] = dataset
    return desc


# ============================================================================
#  Plot helpers
# ============================================================================

def save_or_show(
    fig: plt.Figure,
    out_path: Path | None,
    *,
    bbox_inches: str | None = "tight",
) -> Path | None:
    """Save ``fig`` to ``<out_path>.pdf`` (PDF only) AND display it inline.

    Behaviour
    ---------
    * **Save**: only PDF (no PNG). The extension on ``out_path`` is
      forced to ``.pdf`` so callers can pass a path with or without one.
      ``bbox_inches`` defaults to ``"tight"`` for compact paper figures; pass
      ``None`` when the PDF page itself must preserve ``figsize`` exactly.
    * **Display**: encodes a PNG via ``fig.savefig`` into an in-memory
      buffer and pushes it through ``IPython.display.Image`` so the
      figure renders right at the call site in a notebook. This works
      with the Agg backend (which we pin at import time so SLURM and
      tests do not need a GUI backend), unlike ``display(fig)`` which
      can fall back to printing the figure's text repr when Agg is in
      use. Outside Jupyter every branch is a harmless no-op.
    * **Cleanup**: closes the figure so a notebook calling this in a
      ``for`` loop over N datasets doesn't accumulate N open figures in
      memory.
    """
    pdf_path: Path | None = None
    if out_path is not None:
        pdf_path = Path(out_path).with_suffix(".pdf")
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_path, bbox_inches=bbox_inches, dpi=200)   # crisp on disk
        from src.utils.generate_captions import refresh_captions_for_saved_figure
        refresh_captions_for_saved_figure(pdf_path)
    _display_inline(fig, dpi=96, path=pdf_path)                              # small inline PNG
    plt.close(fig)
    return pdf_path


def _display_inline(fig: plt.Figure, *, dpi: int = 96, path: Path | None = None) -> None:
    """Encode ``fig`` as PNG bytes and push through IPython.display.Image.

    Works with the Agg backend (no GUI required) and is a harmless no-op
    when IPython is not installed. Kept separate so other modules (e.g.
    ``experiment_plots``) can re-use the same
    code path. ``dpi`` is kept modest so the PNG embedded in the committed
    notebook stays small (the on-disk PDF is saved crisp separately).
    """
    try:
        from IPython.display import Image, display
    except ImportError:
        return
    import io
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
    except Exception:
        return
    buf.seek(0)
    display(Image(data=buf.getvalue(), format="png"))
    if path and path.parent.parent.name == "paper":
        from IPython.display import Markdown

        from src.utils.paper_figures import BY_PANEL, panel_caption

        if path.stem in BY_PANEL and (caption := panel_caption(path.stem)):
            display(Markdown(caption))


# PD light blue, LGD dark orange: the task colours used in every notebook.
_TASK_COLORS = {"pd": "#2B7BBA", "lgd": "#D55E00"}
_TASK_LABELS = {"pd": "Probability of default (PD)", "lgd": "Loss given default (LGD)"}
_INK = "#333333"


def _compact_count(value: float) -> str:
    """Short count label: exact below 10,000, then k / M / B with three digits."""
    value = float(value)
    if value < 10_000:
        return f"{value:,.0f}"
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if value >= scale:
            shown = value / scale
            text = f"{shown:.0f}" if shown >= 100 else f"{shown:.1f}"
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            return text + suffix
    return f"{value:,.0f}"


def _plot_count_bars(ax, y, counts, colors, *, label_size=9, compact=True):
    """Draw counts from one to their observed value on a base-ten axis."""
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator

    counts = np.asarray(counts, dtype=np.int64)
    maximum = max(10, int(counts.max(initial=0)))
    decades = int(np.ceil(np.log10(maximum)))
    bars = ax.barh(y, np.maximum(counts - 1, 0), left=1, height=.7, color=colors,
                   edgecolor="none")
    ax.set_xscale("log")
    ax.set_xlim(1, maximum * 10 ** max(.45, .22 * decades))
    tick_step = max(1, int(np.ceil(decades / 4)))
    ax.xaxis.set_major_locator(FixedLocator(10 ** np.arange(0, decades + 1, tick_step)))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_locator(NullLocator())
    labels = [_compact_count(v) if compact else f"{v:,}" for v in counts]
    ax.bar_label(bars, labels=labels, padding=2.5, fontsize=label_size, color=_INK)


def _clean_axis(ax, grid_axis="x"):
    ax.grid(axis="y" if grid_axis == "x" else "x", visible=False)
    ax.grid(axis=grid_axis, color="#e3e3e3", lw=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_dataset_size_bar(
    task: str,
    *,
    out_path: Path | None = None,
    figsize: tuple[float, float] = (7.4, 4.6),
) -> Path | None:
    """Compare labelled observation counts on a logarithmic horizontal axis."""
    df = processed_dataset_summary_table(task)
    if df.empty or "rows" not in df.columns:
        logger.warning("plot_dataset_size_bar(%s): no datasets to plot", task)
        return None
    df = df.sort_values("rows", ascending=True)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    y = np.arange(len(df))
    _plot_count_bars(ax, y, df["rows"], _TASK_COLORS[task], label_size=10, compact=False)
    ax.set_yticks(y, [_ds_name(d) for d in df["dataset"]], fontsize=10.5)
    _clean_axis(ax)
    ax.set_ylim(-.6, len(df) - .4)
    ax.set_xlabel("Labeled rows (log scale)", fontsize=12)
    ax.set_title(f"{task.upper()} · Sample sizes by dataset", fontsize=14)
    return save_or_show(fig, out_path)


def plot_target_balance(
    *,
    out_path: Path | None = None,
    figsize: tuple[float, float] = (7.4, 4.6),
) -> Path | None:
    """PD class-balance bar chart (positive rate per dataset)."""
    df = pd_target_balance_table()
    if df.empty:
        logger.warning("plot_target_balance: no PD datasets to plot")
        return None
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    # Use the counts: the rounded table rate can round a second time (19.9497% to 20.0%).
    rates = (df["n_positive"] / df["n_total"]).to_numpy() * 100
    bars = ax.barh([_ds_name(d) for d in df["dataset"]], rates, height=.7,
                   color=_TASK_COLORS["pd"], edgecolor="none")
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in rates], padding=2.5, fontsize=10, color=_INK)
    ax.set_xlim(0, 5 * np.ceil(rates.max() * 1.12 / 5))
    ax.tick_params(axis="y", labelsize=10.5)
    _clean_axis(ax)
    ax.set_ylim(-.6, len(df) - .4)
    ax.set_xlabel("Default rate (%)", fontsize=12)
    ax.set_title("PD · Class balance across portfolios", fontsize=14)
    return save_or_show(fig, out_path)


def _lgd_means() -> dict:
    """Mean realised LGD of each processed LGD dataset (skipping any that fail to load)."""
    means = {}
    for path in list_processed_datasets("lgd"):
        try:
            _, _, y, _ = load_processed_dataset("lgd", path.name)
            means[path.name] = float(np.nanmean(np.asarray(y, dtype=float).ravel()))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Overview: no mean LGD for %s (%s)", path.name, exc)
    return means


def plot_processed_dataset_overview_slide(
    *,
    out_path: Path | None = None,
    figsize: tuple[float, float] = (10.0, 7.0),
) -> Path | None:
    """Compare dimensions and default prevalence on one shared dataset axis."""
    from matplotlib.patches import Patch

    overview = pd.concat([processed_dataset_summary_table(task) for task in ("pd", "lgd")],
                         ignore_index=True)
    if overview.empty:
        return None
    overview = overview.sort_values(["task", "rows"], ascending=[False, False]).copy()
    overview["cells"] = overview["rows"] * overview["n_total_features"]
    balance = pd_target_balance_table()
    rates = balance.set_index("dataset")["positive_rate"] if not balance.empty else pd.Series(dtype=float)
    # A small gap separates the PD block from the LGD block.
    n_pd = int(overview["task"].eq("pd").sum())
    index = np.arange(len(overview))
    y = index + (index >= n_pd) * .8
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=figsize, layout="constrained",
                             width_ratios=(1, 1, 1, .8))
    for ax, col, title, xlabel in zip(
        axes, ("rows", "n_total_features", "cells", "positive_rate"),
        ("Observations", "Predictors", "Predictor cells", "Default rate\nor mean LGD"),
        ("Rows (log scale)", "Columns (log scale)", "Rows × columns\n(log scale)", "Percent"), strict=False,
    ):
        if col == "positive_rate":
            # PD rows: share of defaults. LGD rows: mean realised loss.
            lgd_means = _lgd_means()
            vals = pd.Series(np.where(overview["task"].eq("pd"), overview["dataset"].map(rates),
                                      overview["dataset"].map(lgd_means)),
                             index=overview.index, dtype=float) * 100
            keep = vals.notna().to_numpy()
            colours = overview["task"].map(_TASK_COLORS).to_numpy()[keep]
            bars = ax.barh(y[keep], vals[keep], height=.7, color=colours, edgecolor="none")
            ax.bar_label(bars, labels=[f"{v:.0f}%" for v in vals[keep]], padding=2.5,
                         fontsize=8.5, color=_INK)
            top = vals[keep].max() if keep.any() else 1
            ax.set_xlim(0, 10 * np.ceil(top * 1.22 / 10))
            ax.set_xticks(np.arange(0, ax.get_xlim()[1] + 1, 20))
        else:
            _plot_count_bars(ax, y, overview[col], overview["task"].map(_TASK_COLORS), label_size=8.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10, fontweight="normal")
        ax.tick_params(axis="x", labelsize=9)
        _clean_axis(ax)
        if len(overview) > n_pd > 0:
            ax.axhline(n_pd - .1, color="#bdbdbd", lw=.7, ls=(0, (4, 3)))
    axes[0].set_yticks(y, [_ds_name(d) for d in overview.dataset], fontsize=9.5)
    axes[0].set_ylim(y.max() + .6, -.6)
    fig.suptitle("Credit datasets in the benchmark", fontweight="bold", fontsize=14)
    handles = [Patch(color=_TASK_COLORS[t], label=_TASK_LABELS[t]) for t in ("pd", "lgd")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    return save_or_show(fig, out_path)


def plot_lgd_target_hists(
    *,
    out_path: Path | None = None,
    ncols: int = 2,
    figsize_per_panel: tuple[float, float] = (3.75, 2.05),
    bins: int = 40,
) -> Path | None:
    """Grid of realised-LGD histograms, one panel per dataset.

    Bars give the share of loans in each of ``bins`` equal intervals, so panels
    with very different sizes read on the same scale. Each panel states the
    number of loans, the mean and the median. A solid line marks the mean and a dashed line the
    median. When the grid has a free cell it holds the key; otherwise the key
    sits above the panels. Datasets that fail to load are skipped.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    C_BAR, C_MEAN, C_MEDIAN, C_KDE = _TASK_COLORS["lgd"], "#0B3C78", "#1a1a1a", "#7A2E00"
    candidates = sorted((p.name for p in list_processed_datasets("lgd")), key=_ds_sort_key)
    if not candidates:
        return None
    pairs: list[tuple[str, np.ndarray]] = []
    for dataset in candidates:
        try:
            _, _, y, _ = load_processed_dataset("lgd", dataset)
            pairs.append((dataset, np.asarray(y, dtype=float).ravel()))
        except Exception as exc:
            logger.warning("LGD histogram: skipping %s (%s)", dataset, exc)
    if not pairs:
        return None
    nrows = (len(pairs) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, sharex=True, squeeze=False, layout="constrained",
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows + .5),
    )
    edges = np.linspace(0, 1, bins + 1)
    for idx, (ax, (dataset, y)) in enumerate(zip(axes.ravel(), pairs, strict=False)):
        y = y[np.isfinite(y)]
        mean, median = float(np.mean(y)), float(np.median(y))
        ax.hist(np.clip(y, 0, 1), bins=edges, weights=np.full(len(y), 100 / len(y)),
                color=C_BAR, edgecolor="white", linewidth=.3, alpha=.9)
        # Kernel density on the same scale as the bars (share of loans per bin).
        try:
            from scipy.stats import gaussian_kde
            sample = np.clip(y, 0, 1)
            if len(sample) > 50_000:
                sample = np.random.default_rng(0).choice(sample, 50_000, replace=False)
            if sample.std() > 0:
                grid = np.linspace(0, 1, 400)
                ax.plot(grid, gaussian_kde(sample)(grid) * (edges[1] - edges[0]) * 100,
                        color=C_KDE, lw=1.4, zorder=3)
        except Exception:  # noqa: BLE001 -- the histogram alone still reads
            pass
        ax.axvline(mean, color=C_MEAN, lw=1.6)
        ax.axvline(median, color=C_MEDIAN, lw=1.4, ls=(0, (3, 2)))
        ax.set_title(_ds_name(dataset), fontsize=10, fontweight="bold", loc="left", pad=13)
        ax.text(0, 1.015, f"n = {len(y):,}  ·  mean {mean:.2f}  ·  median {median:.2f}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=8.3, color="#555555")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.tick_params(labelsize=8.5, length=0)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color="#e6e6e6", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
        if idx % ncols == 0:
            ax.set_ylabel("Loans (%)", fontsize=9.5, fontweight="normal")
    for idx, ax in enumerate(axes.ravel()):
        # The bottom panel of each column carries the x label and ticks.
        below = idx + ncols
        if below >= len(pairs) and idx < len(pairs):
            ax.set_xlabel("Realized LGD", fontsize=9.5, fontweight="normal")
            ax.xaxis.set_tick_params(labelbottom=True)
    handles = [
        Patch(color=C_BAR, alpha=.9, label=f"Loans per {1 / bins:g} interval"),
        Line2D([0], [0], color=C_KDE, lw=1.4, label="Kernel density"),
        Line2D([0], [0], color=C_MEAN, lw=1.6, label="Mean"),
        Line2D([0], [0], color=C_MEDIAN, lw=1.4, ls=(0, (3, 2)), label="Median"),
    ]
    spare = axes.ravel()[len(pairs):]
    for ax in spare:
        ax.set_axis_off()
    if len(spare):
        spare[0].legend(handles=handles, loc="center", frameon=False, fontsize=9.5)
    else:
        fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle("LGD · Loan-level loss distributions", fontweight="bold", fontsize=13)
    return save_or_show(fig, out_path)


def plot_correlation_heatmap(
    task: str,
    dataset: str,
    *,
    out_path: Path | None = None,
    figsize: tuple[int, int] = (10, 9),
) -> Path | None:
    """Feature-correlation heatmap for one processed dataset's numerical block.

    Silently returns ``None`` if the dataset can't be loaded.
    """
    try:
        N, _, _, info = load_processed_dataset(task, dataset)
    except Exception as exc:
        logger.warning("plot_correlation_heatmap(%s, %s) failed: %s", task, dataset, exc)
        return None
    if N is None or N.shape[1] < 2:
        return None
    entry = registry().get(canonical_slug(dataset))
    cols = info.get("numerical_cols") if entry and not entry.proprietary else None
    cols = cols or [f"Feature {i + 1}" for i in range(N.shape[1])]
    df = pd.DataFrame(N, columns=cols)
    corr = df.corr()
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr, vmin=-1, vmax=1, cmap="vlag", center=0, square=True,
                mask=np.triu(np.ones(corr.shape, dtype=bool), k=1),
                cbar_kws={"label": "Pearson correlation"}, ax=ax)
    ax.set_title(f"{_ds_name(dataset)} · Numerical feature correlations")
    plt.tight_layout()
    return save_or_show(fig, out_path)


def plot_pca_2d(
    task: str,
    dataset: str,
    *,
    out_path: Path | None = None,
    figsize: tuple[int, int] = (7, 6),
    sample: int | None = 5000,
) -> Path | None:
    """2D PCA scatter, coloured by target. Silently skips on load error."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    try:
        N, _, y, _ = load_processed_dataset(task, dataset)
    except Exception as exc:
        logger.warning("plot_pca_2d(%s, %s) failed: %s", task, dataset, exc)
        return None
    if N is None or N.shape[1] < 2:
        return None
    y = np.asarray(y).ravel()
    # PCA (sklearn >= 1.4) refuses to operate on NaN. Drop any row that
    # carries a NaN in the numerical block before transforming. This is a
    # quick descriptive view -- not feeding a model -- so dropping is fine.
    N = np.asarray(N, dtype=float)
    finite_rows = np.isfinite(N).all(axis=1)
    if not finite_rows.any():
        logger.warning("plot_pca_2d(%s, %s): all rows contain NaN; skipping", task, dataset)
        return None
    N = N[finite_rows]
    y = y[finite_rows]
    if sample is not None and len(y) > sample:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(y), size=sample, replace=False)
        N = N[idx]
        y = y[idx]
    Xs = StandardScaler().fit_transform(N)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=figsize)
    if task == "pd":
        for label, marker, alpha in [(0, "o", 0.5), (1, "^", 0.7)]:
            mask = y == label
            ax.scatter(pcs[mask, 0], pcs[mask, 1], s=8, marker=marker, alpha=alpha, color=("#0072B2", "#D55E00")[label],
                       label=f"{('Non-default', 'Default')[label]} (n={mask.sum():,})")
        ax.legend(loc="best")
    else:
        sc = ax.scatter(pcs[:, 0], pcs[:, 1], s=8, c=y, cmap="viridis", alpha=0.7)
        plt.colorbar(sc, ax=ax, label="LGD target")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)")
    ax.set_title(f"{_ds_name(dataset)} · Principal components (n = {len(y):,})")
    plt.tight_layout()
    return save_or_show(fig, out_path)


__all__ = [
    "list_raw_datasets", "list_processed_datasets",
    "load_raw_csv", "load_processed_dataset",
    "raw_dataset_summary_table", "processed_dataset_summary_table",
    "pd_target_balance_table", "lgd_target_distribution_table",
    "numeric_feature_stats",
    "plot_dataset_size_bar", "plot_target_balance", "plot_lgd_target_hists",
    "plot_processed_dataset_overview_slide",
    "plot_correlation_heatmap", "plot_pca_2d",
    "paper_table",
    "save_or_show",
]
