"""Learning-curve designs and measured performance across comparable datasets."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from src.data.dataset_names import display_name as dataset_name
from src.data.dataset_names import sort_datasets
from src.methods.method_names import FOUNDATION, display_name, method_class
from src.utils.config_reader import load_config
from src.utils.curve_results import curve_plans, load_revision_scores
from src.utils.paths import analysis_results_root, archive_summary_dir
from src.visualizations.experiment_plots import _save, _sweep_colors, ranked_foundation_methods

__all__ = ["curve_plans", "load_revision_scores", "selected_curve_scores", "plot_sampling_design", "plot_performance", "plot_performance_gaps", "performance_report", "curve_table"]


def selected_curve_scores(protocol, task, *, plans, root=None):
    """Show the Experiment 1 leaders when the selected revision includes their scores."""
    roster = load_config("Experiment2")
    tfms = roster["foundation_models"][task]
    source = Path(root) if root is not None else analysis_results_root()
    if archive_summary_dir(source) is None:
        tfms = ranked_foundation_methods(task, results_root=root) or tfms
    baselines = [name for name in roster["methods"][task] if method_class(name) != FOUNDATION]
    return load_revision_scores(protocol, task, root=root, plans=plans, methods=[*tfms, *baselines])


def plot_sampling_design(protocol, task, plans, *, out_dir, figsize=(8.0, 3.8)):
    """Draw the sampling schedule from saved rows, independently of model completion."""
    if not plans:
        return "The row plans are not available in the selected results."
    plan = next(iter(plans.values()))
    settings = plan["settings"]
    teal, blue = "#00796B", "#386A90"
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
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
        ax.set_xlabel("Labeled training rows (log scale)")
        ax.set_ylabel("Draws per training fold")
        ax.set_title(f"{task.upper()} · Nested sampling schedule", loc="left")
        test = plan["panels"][0]
        report = (f"{len(plans)} datasets, {len(settings)} training sizes from {settings[0]:,} to "
                  f"{settings[-1]:,} rows. Each of {plan['folds']} folds has a fixed test panel of {test:,} rows.")
    else:
        order = sorted(plans, key=lambda d: plans[d]["defaults"][0].mean())
        counts = [plans[d]["defaults"][0] for d in order]
        lows, highs = np.array([(c.min(), c.max()) for c in counts]).T
        y = np.arange(len(order))
        ax.barh(y, [c.mean() for c in counts], height=.54, color=blue)
        for i, (low, high) in enumerate(zip(lows, highs, strict=False)):
            ax.annotate(str(low) if low == high else f"{low}–{high}", (high, i),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=10)
        ax.set_yticks(y, [dataset_name(d) for d in order])
        ax.set_xlim(0, max(highs) * 1.15)
        ax.set_xlabel("Mean defaults per test fold")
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
        # Label the actual endpoints. Zero defaults is outside this experiment.
        interior = MaxNLocator(4 if compact else 6).tick_values(low, high)
        gap = (high - low) * (0.18 if compact else 0.12)
        ticks = [low, *(x for x in interior if low + gap < x < high - gap), high]
        ax.set_xticks(ticks, [f"{100 * value:g}%" for value in ticks])
    ax.yaxis.set_major_locator(MaxNLocator(5))


def _normalized_by_dataset(scores):
    """Scale each dataset once to [0, 1] between its worst and best mean score over
    all methods and settings, so curves keep their shape and become comparable."""
    bounds = scores.groupby("dataset").score.agg(["min", "max"])
    span = (bounds["max"] - bounds["min"]).replace(0, np.nan)
    scaled = scores.copy()
    scaled["score"] = (scores.score - scores.dataset.map(bounds["min"])) / scores.dataset.map(span)
    return scaled


def _mean_curve(protocol, task, plans, scores):
    """Take the mean of fold means on the complete panel at each setting."""
    if scores.empty or not plans:
        return None
    context = protocol == "fixed_context"
    settings = next(iter(plans.values()))["settings"]
    import yaml

    from src.utils.config_reader import get_config_dir

    config = get_config_dir("Experiment2" if context else "Experiment3")
    filename = "context.yaml" if context else "training.yaml"
    design = yaml.safe_load((config / filename).read_text())
    expected = design[task]["expected_datasets"] if context else design["expected_datasets"]
    if len(plans) != expected:
        return None

    panel = scores.pivot(index=["setting", "method"], columns="dataset", values="score")
    panel = panel.reindex(columns=list(plans))
    return panel.mean(axis=1, skipna=False).unstack().reindex(settings)


def _paired_gap(scores, leader, comparator):
    """Subtract within each dataset before taking the mean across datasets."""
    values = scores.pivot(index=["setting", "dataset"], columns="method", values="score")
    gaps = values[leader] - values[comparator]
    return gaps.groupby(level="setting").mean()


def curve_table(protocol, task, plans, scores):
    """Show the absolute curves, including gaps in partial runs."""
    frame = _mean_curve(protocol, task, plans, scores)
    if frame is None:
        return "The planned dataset panel is incomplete."
    frame = frame.rename(columns=display_name)
    frame.index.name = "Training rows" if protocol == "fixed_context" else "Target prevalence"
    return frame.to_string(float_format="{:.6f}".format, na_rep="—")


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
        source = _normalized_by_dataset(scores) if view == "normalized" else scores
        frame = _mean_curve(protocol, task, plans, source)
        if frame is None:
            return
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
    for ax, frame, title in zip(axes.flat, frames, titles, strict=False):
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
            # Negative R² is informative for small training samples.
            values = frame.to_numpy(dtype=float)
            if np.isfinite(values).any():
                low, high = float(np.nanmin(values)), float(np.nanmax(values))
                pad = .05 * max(high - low, 1e-3)
                ax.set_ylim(low - pad, high + pad)
                if low < 0 < high:
                    ax.axhline(0, color="0.45", lw=.8, ls="--", zorder=1)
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
    subject = "Learning curves" if context else "Sensitivity to default prevalence"
    comparison = subject + {
        "datasets": " by dataset",
        "relative": " relative to each method’s peak",
        "average": f" across {len(datasets)} datasets",
        "normalized": " on a common scale",
    }[view]
    fig.suptitle(f"{task.upper()} · {comparison}", fontweight="bold", fontsize=12.5)
    xlabel = "Labeled training rows (log scale)" if context else "Target default rate in training and test sets"
    # Label the x axis on the axes (the middle bottom panel), not the figure, so
    # the legend below the plot never collides with it.
    used = list(axes.flat)[:len(frames)]
    bottom = [ax for ax in used if ax.get_subplotspec().is_last_row() or
              ax is used[-1]]
    bottom[len(bottom) // 2].set_xlabel(xlabel, fontsize=10.5)
    fig.supylabel({"relative": f"Mean {metric} (% of own peak)",
                   "normalized": f"Mean normalized {metric}"}
                  .get(view, f"Mean held-out {metric}" if not panels else f"Held-out {metric}"), fontsize=10.5)
    fig.legend(handles=[legend[m] for m in methods if m in legend], loc="outside lower center",
               ncol=min(5, len(legend)), frameon=False, fontsize=10)
    _save(fig, out_dir, f"{task}_{protocol}_{view}")


def plot_performance_gaps(protocol, task, plans, scores, *, out_dir, figsize=None):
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
    frame = _mean_curve(protocol, task, plans, scores)
    if frame is None or frame.dropna(how="all").empty:
        return

    # Pick the Experiment 1 leading TFM present in the curves (fallback: first available TFM).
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
        figsize=figsize or (4.9 * len(comparators) + 0.5, 4.0),
        layout="constrained",
    )
    xlabel = "Labeled training rows (log scale)" if context else "Target default rate in training and test sets"
    for ax, comp in zip(axes.flat, comparators, strict=False):
        gap = _paired_gap(scores, leader, comp).reindex(settings).where(frame[[leader, comp]].notna().all(axis=1))
        ax.axhline(0.0, color="#666666", lw=0.95, ls="--", zorder=1)
        ax.plot(settings, gap, color=colours[comp], lw=2.0, marker="o", ms=3.5,
                solid_capstyle="round", zorder=3)
        ax.fill_between(settings, 0.0, gap, where=gap.ge(0), color=colours[comp], alpha=0.10, zorder=2)
        ax.fill_between(settings, 0.0, gap, where=gap.lt(0), color="#b2182b", alpha=0.10, zorder=2)
        _axis(ax, protocol, settings, compact=context and len(comparators) > 1)
        ax.set_xlabel(xlabel, fontsize=10.0)
        ax.set_ylabel(f"Mean paired {metric} difference", fontsize=10.0)
        ax.set_title(f"{display_name(leader)} minus {display_name(comp)}", fontsize=10.8, fontweight="bold", loc="left")
        ax.tick_params(labelsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, which="major", color="#e6e6e6", lw=.6)
        # Annotate start, peak, and end values with leader arrows pointing to each
        # highlighted dot, placed in clear whitespace away from curve, axes, and titles.
        valid = gap.dropna()
        if not valid.empty:
            y_lo = min(0.0, float(valid.min()))
            y_hi = float(valid.max())
            span = max(y_hi - y_lo, 1e-3)
            ax.set_ylim(y_lo - 0.10 * span, y_hi + 0.28 * span)

            x_first, x_peak, x_last = valid.index[0], valid.idxmax(), valid.index[-1]

            def _x_norm(val, x_first=x_first, x_last=x_last):
                if context:
                    lo_x, hi_x = math.log10(float(x_first)), math.log10(float(x_last))
                    return (math.log10(float(val)) - lo_x) / max(hi_x - lo_x, 1e-6)
                lo_x, hi_x = float(x_first), float(x_last)
                return (float(val) - lo_x) / max(hi_x - lo_x, 1e-6)

            def _y_norm(val, ax=ax):
                ylo_cur, yhi_cur = ax.get_ylim()
                return (float(val) - ylo_cur) / max(yhi_cur - ylo_cur, 1e-6)

            curve_xy = np.column_stack([
                [_x_norm(xv) for xv in valid.index],
                [_y_norm(yv) for yv in valid.values],
            ])

            # Pick key points: start, interior peak (if distinct), and end.
            key_pts = [("start", x_first)]
            if abs(_x_norm(x_peak) - _x_norm(x_first)) > 0.12 and abs(_x_norm(x_peak) - _x_norm(x_last)) > 0.12:
                key_pts.append(("peak", x_peak))
            if x_last != x_first:
                key_pts.append(("end", x_last))

            placed_boxes = []
            for role, x_val in key_pts:
                y_val = float(valid.loc[x_val])
                px, py = _x_norm(x_val), _y_norm(y_val)
                # Highlight the exact annotated dot so the arrow target is unmistakable.
                ax.scatter([x_val], [y_val], s=38, facecolor=colours[comp],
                           edgecolor="#111111", linewidths=1.0, zorder=5)

                # Candidate label positions in normalized axis coordinates (dx_n, dy_n, ha, va)
                if role == "start":
                    cands = [
                        (0.11, -0.14, "left", "top"),
                        (0.08, 0.16, "left", "bottom"),
                        (0.14, 0.06, "left", "center"),
                        (0.14, -0.06, "left", "center"),
                        (0.04, 0.22, "left", "bottom"),
                    ]
                elif role == "peak":
                    cands = [
                        (0.0, 0.13, "center", "bottom"),
                        (0.08, 0.13, "left", "bottom"),
                        (-0.08, 0.13, "right", "bottom"),
                    ]
                else:  # end
                    cands = [
                        (-0.08, 0.14, "right", "bottom"),
                        (-0.10, -0.14, "right", "top"),
                        (-0.04, 0.18, "right", "bottom"),
                        (-0.14, 0.06, "right", "center"),
                    ]

                best = None
                best_score = -1e9
                for dx_n, dy_n, ha, va in cands:
                    tx, ty = px + dx_n, py + dy_n
                    # Keep label box strictly inside axes interior (away from spines & title).
                    x_min_box = tx if ha == "left" else (tx - 0.15 if ha == "right" else tx - 0.075)
                    x_max_box = tx + 0.15 if ha == "left" else (tx if ha == "right" else tx + 0.075)
                    y_min_box = ty if va == "bottom" else (ty - 0.07 if va == "top" else ty - 0.035)
                    y_max_box = ty + 0.07 if va == "bottom" else (ty if va == "top" else ty + 0.035)
                    if x_min_box < 0.03 or x_max_box > 0.97 or y_min_box < 0.08 or y_max_box > 0.95:
                        continue
                    cx, cy = 0.5 * (x_min_box + x_max_box), 0.5 * (y_min_box + y_max_box)
                    # Minimum distance from label box center (and corners) to any curve point
                    sample_pts = np.array([
                        [cx, cy], [x_min_box, y_min_box], [x_max_box, y_min_box],
                        [x_min_box, y_max_box], [x_max_box, y_max_box],
                    ])
                    dists = np.sqrt(((sample_pts[:, None, :] - curve_xy[None, :, :]) ** 2).sum(axis=-1))
                    min_curve_dist = float(dists.min())
                    # Penalize overlap with previously placed labels
                    overlap_pen = 0.0
                    for ox0, ox1, oy0, oy1 in placed_boxes:
                        if not (x_max_box < ox0 - 0.02 or x_min_box > ox1 + 0.02 or
                                y_max_box < oy0 - 0.02 or y_min_box > oy1 + 0.02):
                            overlap_pen += 1.0
                    score = min_curve_dist - overlap_pen
                    if score > best_score:
                        best_score = score
                        best = (tx, ty, ha, va, (x_min_box, x_max_box, y_min_box, y_max_box))

                if best is None:
                    tx, ty, ha, va = min(max(px, 0.12), 0.88), min(py + 0.13, 0.90), "center", "bottom"
                    box = (tx - 0.075, tx + 0.075, ty, ty + 0.07)
                else:
                    tx, ty, ha, va, box = best
                placed_boxes.append(box)

                # Convert normalized (tx, ty) back to data coordinates for xytext
                ylo_cur, yhi_cur = ax.get_ylim()
                y_text = ylo_cur + ty * (yhi_cur - ylo_cur)
                if context:
                    lo_x, hi_x = math.log10(float(x_first)), math.log10(float(x_last))
                    x_text = 10.0 ** (lo_x + tx * (hi_x - lo_x))
                else:
                    lo_x, hi_x = float(x_first), float(x_last)
                    x_text = lo_x + tx * (hi_x - lo_x)

                ax.annotate(
                    f"{y_val:+.3f}",
                    xy=(x_val, y_val),
                    xytext=(x_text, y_text),
                    ha=ha, va=va, fontsize=8.4, fontweight="bold",
                    color="#1a1a1a",
                    bbox=dict(facecolor="white", edgecolor="#cccccc", lw=0.6, alpha=0.95, pad=1.8),
                    arrowprops=dict(
                        arrowstyle="-|>,head_length=0.35,head_width=0.2",
                        color="#444444", lw=0.85, shrinkA=1.0, shrinkB=4.0,
                    ),
                    zorder=6,
                )
    fig.suptitle(f"{task.upper()} · " + ("Gains by training size" if context else "Gains by default rate"),
                 fontweight="bold", fontsize=12.2)
    return _save(fig, out_dir, f"{task}_{protocol}_gaps")


def performance_report(scores, plans):
    if scores.empty:
        return "No method has completed all five folds and scheduled draws at a setting."
    total = sum(len(plan["settings"]) for plan in plans.values())
    counts = scores.groupby("method").size()
    return "\n".join(f"{display_name(m)}: {n:,} of {total:,} dataset settings complete."
                      for m, n in counts.items())
