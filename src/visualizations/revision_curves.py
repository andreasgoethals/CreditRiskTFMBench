"""Learning-curve designs and measured performance across comparable datasets."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator, StrMethodFormatter

from src.data.dataset_names import display_name as dataset_name, sort_datasets
from src.methods.method_names import FOUNDATION, display_name, method_class
from src.utils.config_reader import load_config
from src.utils.paths import analysis_results_root, archive_summary_dir
from src.utils.curve_results import curve_plans, load_revision_scores
from src.visualizations.experiment_plots import _save, _sweep_colors, ranked_foundation_methods

__all__ = ["curve_plans", "load_revision_scores", "selected_curve_scores", "plot_sampling_design", "plot_performance", "plot_performance_gaps", "performance_report"]


def selected_curve_scores(protocol, task, *, plans, root=None):
    """Show the Experiment 1 leaders when the selected revision includes their scores."""
    roster = load_config("Experiment2")
    tfms = roster["foundation_models"][task]
    source = Path(root) if root is not None else analysis_results_root()
    if archive_summary_dir(source) is None:
        tfms = ranked_foundation_methods(task, results_root=root) or tfms
    baselines = [name for name in roster["methods"][task] if method_class(name) != FOUNDATION]
    return load_revision_scores(protocol, task, root=root, plans=plans, methods=[*tfms, *baselines])


def plot_sampling_design(protocol, task, plans, *, out_dir):
    """Draw the sampling schedule from saved rows, independently of model completion."""
    if not plans:
        return "The row plans are not available in the selected results."
    plan = next(iter(plans.values()))
    settings = plan["settings"]
    teal, blue = "#00796B", "#386A90"
    fig, ax = plt.subplots(figsize=(8.0, 3.8), layout="constrained")
    if protocol == "fixed_context":
        repeats = plan["repeats"]
        ax.step(settings, repeats, where="mid", color=blue, lw=2)
        ax.scatter(settings, repeats, color=teal, s=12, zorder=3)
        ax.set_xscale("log")
        # Label the first and last size at each change in replication.
        ticks = [settings[0], *settings[:-1][np.diff(repeats) != 0], settings[-1]]
        if ticks[-1] / ticks[-2] < 1.3:
            ticks.pop(-2)
        ax.set_xticks(ticks, [f"{n:,}" for n in ticks])
        ax.tick_params(which="minor", bottom=False)
        ax.set_yticks(sorted(set(repeats)))
        ax.set_ylim(0, max(repeats) + 1)
        ax.set_xlabel("Labelled training rows (log scale)")
        ax.set_ylabel("Training draws per fold")
        ax.set_title(f"{task.upper()} · More training draws at small sample sizes", loc="left")
        test = plan["panels"][0]
        report = (f"{len(plans)} datasets, {len(settings)} training sizes from {settings[0]:,} to "
                  f"{settings[-1]:,} rows. Each of {plan['folds']} folds has a fixed test panel of {test:,} rows.")
    else:
        order = sorted(plans, key=lambda d: plans[d]["defaults"][0].mean())
        counts = [plans[d]["defaults"][0] for d in order]
        lows, highs = np.array([(c.min(), c.max()) for c in counts]).T
        y = np.arange(len(order))
        ax.barh(y, [c.mean() for c in counts], height=.54, color=blue)
        for i, (low, high) in enumerate(zip(lows, highs)):
            ax.annotate(str(low) if low == high else f"{low}–{high}", (high, i),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)
        ax.set_yticks(y, [dataset_name(d) for d in order])
        ax.set_xlim(0, max(highs) * 1.15)
        ax.set_xlabel("Defaults in one held-out fold")
        ax.set_title(f"Test defaults at {settings[0]:.2%} target prevalence", loc="left")
        ax.grid(axis="y", visible=False)
        report = (f"{len(plans)} datasets, {len(settings)} prevalence settings from {settings[0]:.2%} to "
                  f"{settings[-1]:.0%}. At the lowest rate the individual test folds contain "
                  f"{min(lows)} to {max(highs)} defaults.")
    _save(fig, out_dir, f"{task}_{protocol}_design")
    return report


_CONTEXT_TICKS = (50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600)
_PREVALENCE_TICKS = (.0025, .005, .01, .02, .05, .10, .15)


def _compact_rows(value):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def _axis(ax, protocol, settings, *, compact=False):
    """Logarithmic x axis for the labelled-row sizes, which span three orders of
    magnitude, and a linear axis for the default rates, which do not."""
    low, high = float(settings[0]), float(settings[-1])
    if protocol == "fixed_context":
        ax.set_xscale("log")
        ax.tick_params(axis="x", which="minor", bottom=False)
        ax.set_xlim(low / 1.12, high * 1.06)
        step = 2 if compact else 1
        ticks = [t for t in _CONTEXT_TICKS if low <= t][::step]
        ticks = [t for t in ticks if t < high / (2.2 if compact else 1.25)] + [high]
        ax.set_xticks(ticks, [(_compact_rows(t) if compact else f"{t:,.0f}") for t in ticks])
    else:
        pad = .03 * (high - low)
        ax.set_xlim(low - pad, high + pad)
        ax.xaxis.set_major_locator(MaxNLocator(4 if compact else 6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:g}%"))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def _normalized_by_dataset(scores):
    """Scale each dataset once to [0, 1] between its worst and best mean score over
    all methods and settings, so curves keep their shape and become comparable."""
    bounds = scores.groupby("dataset").score.agg(["min", "max"])
    span = (bounds["max"] - bounds["min"]).replace(0, np.nan)
    scaled = scores.copy()
    scaled["score"] = (scores.score - scores.dataset.map(bounds["min"])) / scores.dataset.map(span)
    return scaled


def plot_performance(protocol, task, plans, scores, *, out_dir, view, figsize=None):
    """Draw only completed settings. Missing measurements interrupt a curve."""
    if view not in ("average", "relative", "datasets", "normalized"):
        raise ValueError(f"Unknown curve view: {view}")
    if scores.empty or not plans:
        return
    metric = "AUC" if task == "pd" else "R²"
    context = protocol == "fixed_context"
    settings = next(iter(plans.values()))["settings"]
    datasets = sort_datasets(plans)
    methods = sorted(scores.method.unique())
    colours = _sweep_colors(methods)
    panels = view == "datasets"
    if panels:
        ncol = 2 if len(datasets) == 4 else min(3, len(datasets))
        nrow = math.ceil(len(datasets) / ncol)
        frames = [scores.loc[scores.dataset.eq(d)].pivot(index="setting", columns="method", values="score")
                  for d in datasets]
        titles = [dataset_name(d) for d in datasets]
    else:
        # Compare equally weighted datasets on the same roster at every setting.
        from src.utils.config_reader import get_config_dir
        import yaml

        config = get_config_dir("Experiment2" if context else "Experiment3")
        filename = "context.yaml" if context else "training.yaml"
        design = yaml.safe_load((config / filename).read_text())
        expected = design[task]["expected_datasets"] if context else design["expected_datasets"]
        if len(plans) != expected:
            return
        source = _normalized_by_dataset(scores) if view == "normalized" else scores
        grouped = source.groupby(["setting", "method"]).score
        frame = grouped.mean().where(grouped.count().eq(len(datasets))).unstack().reindex(settings)
        if view == "relative":
            # A method's own observed maximum is meaningful only on a finished curve.
            frame = frame.dropna(axis=1)
            peaks = frame.max()
            frame = frame.loc[:, peaks.gt(0)].div(peaks[peaks.gt(0)]) * 100
        if frame.dropna(how="all").empty:
            return
        nrow = ncol = 1
        frames, titles = [frame], [""]
    fig, axes = plt.subplots(nrow, ncol, squeeze=False, sharex=panels, sharey=False,
                             figsize=figsize or ((2.45*ncol+.55, 2.0*nrow+1.0) if panels else (7.4, 4.3)),
                             layout="constrained")
    if panels:
        fig.get_layout_engine().set(w_pad=.06, h_pad=.05, wspace=.05)
    legend = {}
    for ax, frame, title in zip(axes.flat, frames, titles):
        frame = frame.reindex(settings)
        for method in frame.columns:
            if frame[method].notna().any():
                line, = ax.plot(settings, frame[method], color=colours[method], lw=1.3 if panels else 1.6,
                                label=display_name(method), solid_capstyle="round")
                legend[method] = line
        if panels and frame.dropna(how="all").empty:
            ax.text(.5, .5, "Awaiting fits", ha="center", transform=ax.transAxes, fontsize=9, color=".4")
        _axis(ax, protocol, settings, compact=panels)
        if panels:
            # Fit each dataset's frame to the full extent of every curve; R² is
            # floored at zero, so a curve below zero leaves the frame there.
            values = frame.to_numpy(dtype=float)
            if np.isfinite(values).any():
                low, high = float(np.nanmin(values)), float(np.nanmax(values))
                pad = .05 * max(high - low, 1e-3)
                bottom = low - pad
                if metric == "R²" and bottom < 0:
                    bottom = 0 if low < 0 else -min(pad, .01)
                ax.set_ylim(bottom, high + pad)
            import textwrap
            ax.set_title(textwrap.fill(title, 30), fontsize=9.5, fontweight="bold")
            ax.tick_params(labelsize=8.5)
            ax.yaxis.set_major_locator(MaxNLocator(4))
        else:
            ax.tick_params(labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, which="major", color="#e6e6e6", lw=.6)
    for ax in list(axes.flat)[len(frames):]:
        ax.set_visible(False)
    comparison = {"datasets": f"{metric} on each dataset",
                  "relative": f"{metric} relative to each method’s peak",
                  "average": f"Mean {metric} across datasets",
                  "normalized": f"Normalized {metric} across datasets"}[view]
    fig.suptitle(f"{task.upper()} · {comparison}", fontweight="bold", fontsize=12.5)
    xlabel = "Labelled training rows (log scale)" if context else "Target default rate in training and testing"
    # Label the x axis on the axes (the middle bottom panel), not the figure, so
    # the legend below the plot never collides with it.
    used = list(axes.flat)[:len(frames)]
    bottom = [ax for ax in used if ax.get_subplotspec().is_last_row() or
              ax is used[-1]]
    bottom[len(bottom) // 2].set_xlabel(xlabel, fontsize=10.5)
    fig.supylabel({"relative": f"Percentage of peak mean {metric}",
                   "normalized": f"Mean normalized {metric} (0 = worst, 1 = best per dataset)"}
                  .get(view, f"Mean held-out {metric}" if not panels else f"Held-out {metric}"), fontsize=10.5)
    fig.legend(handles=[legend[m] for m in methods if m in legend], loc="outside lower center",
               ncol=min(5, len(legend)), frameon=False, fontsize=10)
    _save(fig, out_dir, f"{task}_{protocol}_{view}")


def plot_performance_gaps(protocol, task, plans, scores, *, out_dir):
    """Plot the performance gap of the leading TFM over CatBoost and the linear baseline.

    Draws two side-by-side panels so the boosting gap and the linear-baseline gap
    each keep a readable vertical scale even when linear regression degrades
    severely at very small sample sizes (e.g. LGD at 50 rows).
    """
    if scores.empty or not plans:
        return
    context = protocol == "fixed_context"
    metric = "AUC" if task == "pd" else "R²"
    settings = next(iter(plans.values()))["settings"]
    datasets = sort_datasets(plans)

    from src.utils.config_reader import get_config_dir
    import yaml

    config = get_config_dir("Experiment2" if context else "Experiment3")
    filename = "context.yaml" if context else "training.yaml"
    design = yaml.safe_load((config / filename).read_text())
    expected = design[task]["expected_datasets"] if context else design["expected_datasets"]
    if len(plans) != expected:
        return

    grouped = scores.groupby(["setting", "method"]).score
    frame = grouped.mean().where(grouped.count().eq(len(datasets))).unstack().reindex(settings)
    if frame.dropna(how="all").empty:
        return

    # Pick the Experiment 1 leading TFM present in the curves (fallback: highest mean score).
    ranked = [m for m in (ranked_foundation_methods(task) or []) if m in frame.columns]
    tfms = ranked or [m for m in frame.columns if method_class(m) == FOUNDATION]
    if not tfms:
        return
    leader = tfms[0]
    linear = "LogReg" if task == "pd" else "LinearRegression"
    comparators = [m for m in ("catboost", linear) if m in frame.columns]
    if not comparators:
        return

    colours = _sweep_colors([leader, *comparators])
    fig, axes = plt.subplots(
        1, len(comparators), squeeze=False,
        figsize=(4.9 * len(comparators) + 0.5, 4.0),
        layout="constrained",
    )
    xlabel = "Labelled training rows (log scale)" if context else "Target default rate in training and testing"
    for ax, comp in zip(axes.flat, comparators):
        gap = (frame[leader] - frame[comp]).reindex(settings)
        ax.axhline(0.0, color="#666666", lw=0.95, ls="--", zorder=1)
        ax.plot(settings, gap, color=colours[comp], lw=2.0, marker="o", ms=3.5,
                solid_capstyle="round", zorder=3)
        ax.fill_between(settings, 0.0, gap, where=gap.ge(0), color=colours[comp], alpha=0.10, zorder=2)
        ax.fill_between(settings, 0.0, gap, where=gap.lt(0), color="#b2182b", alpha=0.10, zorder=2)
        _axis(ax, protocol, settings, compact=False)
        ax.set_xlabel(xlabel, fontsize=10.0)
        ax.set_ylabel(f"Δ {metric} ({display_name(leader)} − {display_name(comp)})", fontsize=10.0)
        ax.set_title(f"{display_name(leader)} minus {display_name(comp)}", fontsize=10.8, fontweight="bold", loc="left")
        ax.tick_params(labelsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, which="major", color="#e6e6e6", lw=.6)
        # Annotate start, peak, and end values so trends are immediately verifiable.
        valid = gap.dropna()
        if not valid.empty:
            key_pts = [valid.index[0], valid.idxmax(), valid.index[-1]]
            seen = set()
            for x_val in key_pts:
                if x_val in seen:
                    continue
                seen.add(x_val)
                y_val = float(valid.loc[x_val])
                ax.annotate(
                    f"{y_val:+.3f}", (x_val, y_val),
                    xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.3, fontweight="bold",
                    color="#222222",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8),
                    zorder=4,
                )
    fig.suptitle(f"{task.upper()} · Performance gap of {display_name(leader)} over baselines",
                 fontweight="bold", fontsize=12.2)
    return _save(fig, out_dir, f"{task}_{protocol}_gaps")


def performance_report(scores, plans):
    if scores.empty:
        return "No method has completed all five folds and scheduled draws at a setting."
    total = sum(len(plan["settings"]) for plan in plans.values())
    counts = scores.groupby("method").size()
    return "\n".join(f"{display_name(m)}: {n:,} of {total:,} dataset settings complete."
                      for m, n in counts.items())
