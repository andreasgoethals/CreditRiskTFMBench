"""Measured computational costs of Experiment 1 foundation and reference models."""

import json
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LogNorm

from src.data.dataset_names import display_name as dataset_name
from src.data.dataset_names import sort_key
from src.methods.method_names import display_name
from src.utils.releases import release
from src.utils.result_summary import _native_timing, benchmark_medians, dataset_averages
from src.visualizations.experiment_plots import (
    VALIDATION_PHASE,
    _comparison_phases,
    _duration_axis,
    _fold_costs,
    _save,
    _unmeasured_time_figure,
    format_duration,
)


def load_cost_panel(task, datasets, root, *, expected_folds=5):
    """Require complete native timing across the task before selecting datasets."""
    index = release(root)
    full_task = {d for t, d, _ in index if t == task}
    methods = sorted({m for (t, _, m), pair in index.items() if t == task and pair.timed},
                     key=display_name)
    datasets = sorted(set(datasets), key=sort_key)
    if not set(datasets) <= full_task:
        raise ValueError(f"Unknown dataset in the {task} timing selection")
    columns = ["dataset", "method", "fold_id", "hardware", "used_hpo", "timing_source",
               "fit_time", "predict_time", "hpo_time", VALIDATION_PHASE, "seconds_per_1000",
               "metric.AUC", "metric.R2"]
    data = []
    for dataset in sorted(full_task, key=sort_key):
        for method in methods:
            pair = index.get((task, dataset, method))
            if pair is None or not pair.timed:
                continue
            path = pair.metrics
            folds = json.loads(path.read_text(encoding="utf-8")).get("folds", {})
            if set(folds) != {str(i) for i in range(1, expected_folds + 1)}:
                continue
            rows = []
            for fold_id, fold in folds.items():
                phases = _native_timing(fold)
                if phases["fit_time"] is None or phases["predict_time"] is None:
                    break
                if type(fold.get("used_hpo")) is not bool or (
                    fold["used_hpo"] and phases["hpo_time"] is None
                ):
                    break
                seeds = fold["measurements"]["seeds"]
                devices = {s.get("cuda_device_name") or s.get("configured_device") or "unknown" for s in seeds}
                sizes = {s.get("query_rows") for s in seeds}
                query_rows = sizes.pop() if len(sizes) == 1 else None
                rows.append({
                    **phases, "dataset": dataset, "method": method, "fold_id": int(fold_id),
                    "hardware": " / ".join(sorted(devices)), "used_hpo": fold.get("used_hpo"),
                    "seconds_per_1000": phases["predict_time"] * 1000 / query_rows if query_rows else None,
                    **{"metric." + k: v for k, v in fold["metrics"].items() if k in ("AUC", "R2")},
                })
            if len(rows) == expected_folds:
                data.extend(rows)
    panel = pd.DataFrame(data, columns=columns)
    complete = panel.groupby("method").dataset.nunique().eq(len(full_task))
    methods = [method for method in methods if complete.get(method, False)]
    panel = panel[panel.method.isin(methods) & panel.dataset.isin(datasets)].reset_index(drop=True)
    grouped = panel.groupby("method")
    coverage = pd.DataFrame(index=pd.Index(methods, name="method"))
    coverage["Timed datasets"] = grouped.dataset.nunique().reindex(methods, fill_value=0)
    coverage["Eligible datasets"] = len(datasets)
    coverage["Folds with measured HPO"] = grouped.hpo_time.count().reindex(methods, fill_value=0)
    coverage["Hardware"] = grouped.hardware.agg(lambda x: ", ".join(sorted(set(x)))).reindex(methods).fillna("—")
    return panel, coverage.rename(index=display_name)


def common_cost_panel(panel, metric):
    """Keep the same datasets for every available method in the cost–quality comparison."""
    if panel.empty:
        return panel
    valid = (panel["used_hpo"].eq(False) | panel["hpo_time"].notna()) & panel["metric." + metric].notna()
    complete = valid.groupby([panel["method"], panel["dataset"]]).all().unstack(fill_value=False)
    return panel[panel["dataset"].isin(complete.columns[complete.all(axis=0)])]


def inference_cost_heatmap(panel, task_name, out_dir):
    """Fold-mean batch prediction time per 1,000 test rows, one cell per method and dataset."""
    from matplotlib.ticker import FixedLocator, FuncFormatter

    from src.visualizations.experiment_plots import _color_foundation_ticks

    stem = task_name.lower() + "_inference_per_1000"
    table = dataset_averages(panel, panel[["seconds_per_1000"]])["seconds_per_1000"].unstack("dataset")
    if table.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    table = table.loc[table.median(axis=1).sort_values().index, sorted(table.columns, key=sort_key)]
    columns = [fill(dataset_name(d), 26, break_long_words=False) for d in table.columns]
    values = table.to_numpy(dtype=float)
    positive = values[values > 0]
    norm = (LogNorm(positive.min(), positive.max())
            if positive.size and positive.max() > positive.min() and np.nanmin(values) > 0 else None)
    labels = table.map(format_duration)
    fig, ax = plt.subplots(figsize=(2.6 + .5 * len(table.columns) + 1.0, 2.3 + .27 * len(table)))
    ax.set_facecolor("#e6e6e6")
    sns.heatmap(table, cmap="YlGnBu", norm=norm, annot=labels, fmt="", linewidths=.4,
                linecolor="white", annot_kws={"fontsize": 7.6}, xticklabels=columns, yticklabels=True,
                cbar_kws={"label": "Prediction time per 1,000 rows", "pad": .015, "aspect": 40}, ax=ax)
    cbar = ax.collections[0].colorbar
    if norm is not None:
        ticks = [t for t in (1e-4, 1e-3, .01, .1, 1, 10, 60, 600) if norm.vmin <= t <= norm.vmax]
        cbar.ax.yaxis.set_major_locator(FixedLocator(ticks))
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_duration(v)))
        cbar.ax.minorticks_off()
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label("Five-fold mean time" + (" (log scale)" if norm is not None else ""), fontsize=10, fontweight="normal")
    ax.set_title(f"{task_name} · Prediction time per 1,000 test rows", fontsize=13, fontweight="bold", pad=8)
    ax.set(xlabel="", ylabel="")
    ax.tick_params(axis="both", length=0, labelsize=9.5)
    ax.tick_params(axis="y", rotation=0)
    plt.setp(ax.get_xticklabels(), rotation=90, ha="center", va="top", fontsize=9)
    _color_foundation_ticks(ax, "y")
    fig.tight_layout()
    return _save(fig, out_dir, stem)


# ---------------------------------------------------------------------------
#  Where does a deployment's compute budget actually go?
# ---------------------------------------------------------------------------
# Show elapsed seconds and stage shares separately so that large differences
# in total cost do not obscure which stage dominates each method.

#: One colour per cost stage, reused by every cost figure in the project.
# An ordinal teal ramp for the steps of one pipeline, with purple for the extra
# validation pass. Both stay clear of the model-class palette.
PHASE_COLORS = {
    "hpo_time": "#17465A",
    "fit_time": "#4A8BA6",
    "predict_time": "#B9D9E5",
    VALIDATION_PHASE: "#9886B8",
    "total": "#262626",
}
#: Text colour that stays readable on each stage colour.
PHASE_INK = {"hpo_time": "white", "fit_time": "white", "predict_time": "#1d1d1d",
             VALIDATION_PHASE: "#1d1d1d", "total": "white"}
PHASE_LABELS = {
    "hpo_time": "Hyperparameter search",
    "fit_time": "Final fit / context setup",
    "predict_time": "Held-out inference",
    VALIDATION_PHASE: "Validation inference",
}


def phase_summary(panel, statistic="median"):
    """Summarize measured folds per method, including the total only when every phase is known."""
    costs = _fold_costs(panel, _comparison_phases(panel))
    if statistic == "median":
        values = benchmark_medians(panel, costs)
    else:
        values = dataset_averages(panel, costs).groupby(level="method").agg(statistic)
    complete = costs.notna().groupby(panel["method"]).all()
    return values.where(complete)


def timing_summary(panel):
    """Report the same total and per-1,000-row times used for the frontiers."""
    summary = phase_summary(panel)
    prediction = benchmark_medians(panel, panel[["seconds_per_1000"]])
    return summary.join(prediction)


def pooled_phase_budget(panel):
    """Show shares of actual seconds spent alongside the usual median runtime and fold count."""
    phases = _comparison_phases(panel)
    costs = _fold_costs(panel, phases)
    complete = costs.loc[costs["total"].notna()].groupby(panel["method"])
    seconds = complete[list(phases)].sum()
    totals = seconds.sum(axis=1)
    shares = seconds.div(totals.where(totals.gt(0)), axis="index") * 100
    counts = complete.size()
    typical = phase_summary(panel).loc[shares.index, "total"]
    return shares, typical, counts


def _cpu_methods(panel):
    """Methods whose measurements come only from CPU runs.

    The comparison mixes hardware by design -- the reference baselines are CPU
    models and the foundation models need a GPU -- so every cost figure marks
    which rows were measured on CPU rather than silently putting them on one
    scale.
    """
    hardware = panel.groupby("method")["hardware"].agg(lambda x: " ".join(sorted(set(x))).lower())
    return set(hardware[hardware.str.contains("cpu") & ~hardware.str.contains("nvidia")].index)


def _fmt_seconds(value):
    """Duration label in plain seconds or minutes (see ``format_duration``)."""
    return format_duration(value, space=True)


def cost_phase_bars(panel, task_name, out_dir, *, legend_columns=3):
    """Dataset medians of fold-averaged stage durations and total times."""
    from matplotlib.patches import Patch

    from src.visualizations.experiment_plots import _color_foundation_ticks

    stem = f"{task_name.lower()}_cost_by_phase"
    if panel.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    medians = phase_summary(panel).sort_values("total")
    phases = (*_comparison_phases(panel), "total")
    methods = medians.index.tolist()
    cpu = _cpu_methods(panel)
    search_flags = panel.get("used_hpo", pd.Series(None, index=panel.index, dtype=object))
    skipped = search_flags.eq(False).fillna(False).groupby(panel["method"]).all()
    positions = np.arange(len(methods))[::-1]
    fig, ax = plt.subplots(layout="constrained", figsize=(7.6, max(4.0, .43 * len(methods) + 1.6)))
    values = medians.to_numpy(dtype=float)
    positive = values[np.isfinite(values) & (values > 0)]
    floor = positive.min() / 2.5 if positive.size else .001
    ceiling = positive.max() * 5 if positive.size else 1
    ax.set_xscale("log")
    ax.set_xlim(floor, ceiling)
    _duration_axis(ax)
    ax.set_axisbelow(True)
    ax.grid(axis="x", which="major", color="#aebbc4", lw=.65)
    ax.grid(axis="x", which="minor", color="#dce2e6", lw=.4)
    for phase, offset in zip(phases, np.linspace(.3, -.3, len(phases)), strict=True):
        raw = medians[phase].to_numpy(dtype=float)
        end = np.where(np.isfinite(raw) & (raw > 0), raw, floor)
        bars = ax.barh(positions + offset, end - floor, left=floor, height=.57 / (len(phases) - 1),
                       color=PHASE_COLORS[phase], edgecolor="white", linewidth=.3, zorder=2)
        for y, item, x, method, bar in zip(positions + offset, raw, end, methods, bars, strict=False):
            if method in cpu:
                bar.set_hatch("///")
            label = _fmt_seconds(item) if np.isfinite(item) else "unavailable"
            if phase == "hpo_time" and item == 0 and skipped[method]:
                label = "none"
            ax.annotate(label, (x, y), xytext=(2, 0), textcoords="offset points",
                        va="center", fontsize=6.8, color="#7a7a7a" if label == "none" else "#262626")
    ax.set_yticks(positions, methods)
    _color_foundation_ticks(ax, axis="y")
    ax.tick_params(labelsize=9.5, length=0)
    ax.set_ylim(-.6, len(methods) - .4)
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{task_name} · Runtime by evaluation stage", fontsize=13, fontweight="bold")
    ax.set_xlabel("Median time per fold (log scale)", fontsize=10.5)
    handles = [Patch(color=PHASE_COLORS[p], label=PHASE_LABELS.get(p, "Total time"))
               for p in phases]
    if cpu:
        handles.append(Patch(facecolor="white", edgecolor="#404850", hatch="///",
                             label="Hatched = CPU, solid = one GPU"))
    fig.legend(handles=handles, loc="outside lower center", ncol=legend_columns, frameon=False, fontsize=9)
    return _save(fig, out_dir, stem)


def cost_composition_bars(panel, task_name, out_dir):
    """Stage shares of pooled wall time, alongside the median dataset time and fold count."""
    from matplotlib.patches import Patch

    from src.visualizations.experiment_plots import _color_foundation_ticks

    stem = f"{task_name.lower()}_cost_composition"
    if panel.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    shares, median_total, counts = pooled_phase_budget(panel)
    if shares.empty:
        return _unmeasured_time_figure(task_name, stem, out_dir)
    shares = shares.loc[median_total.sort_values().index]
    methods = list(shares.index)
    cpu = _cpu_methods(panel)
    positions = np.arange(len(methods))[::-1]

    fig, (ax, detail) = plt.subplots(1, 2, sharey=True, width_ratios=(5, 1.35),
                                    figsize=(7.6, max(3.5, .3 * len(methods) + 1.6)),
                                    layout="constrained")
    left = np.zeros(len(methods))
    for phase in shares.columns:
        values = shares[phase].to_numpy(dtype=float)
        bars = ax.barh(positions, np.nan_to_num(values), left=left, height=0.7,
                       color=PHASE_COLORS[phase], edgecolor="white", linewidth=0.5,
                       label=PHASE_LABELS.get(phase, "Total"), zorder=3)
        for bar, method in zip(bars, methods, strict=True):
            bar.set_hatch("//" if method in cpu else "")
        for y, value, start, method in zip(positions, values, left, methods, strict=True):
            if value >= 9:
                ax.text(start + value / 2, y, f"{value:.0f}%", va="center",
                        ha="center", fontsize=8, color=PHASE_INK[phase],
                        bbox=dict(facecolor=PHASE_COLORS[phase], edgecolor="none", pad=1)
                        if method in cpu else None)
        left += np.nan_to_num(values)
    detail.set_axis_off()
    detail.set_xlim(0, 1)
    detail.text(.32, len(methods) - .3, "Median per\nfold", ha="center", va="bottom", fontsize=8.5,
                color="#444444")
    detail.text(.88, len(methods) - .3, "Folds", ha="center", va="bottom", fontsize=8.5, color="#444444")
    for y, method in zip(positions, methods, strict=True):
        if median_total[method] == 0:
            ax.text(50, y, "Zero measured time", va="center", ha="center", fontsize=9)
        detail.text(.32, y, _fmt_seconds(median_total[method]), va="center", ha="center", fontsize=8.5)
        detail.text(.88, y, str(counts[method]), va="center", ha="center", fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_yticks(positions, methods)
    _color_foundation_ticks(ax, axis="y")
    ax.set_ylim(-.6, len(methods) - .4)
    ax.tick_params(labelsize=9.5, length=0)
    ax.set_xlabel("Share of pooled runtime (%)", fontsize=10.5)
    fig.suptitle(f"{task_name} · Where evaluation time is spent", fontsize=13, fontweight="bold")
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(facecolor=PHASE_COLORS[phase]) for phase in shares.columns]
    labels = [PHASE_LABELS[phase] for phase in shares.columns]
    if cpu:
        handles.append(Patch(facecolor="white", edgecolor="#404850", hatch="//"))
        labels.append("CPU baseline")
    fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), frameon=False,
               fontsize=9, handletextpad=.4, columnspacing=1.0)
    return _save(fig, out_dir, stem)
