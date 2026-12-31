"""Auto-generate LaTeX caption snippets for every saved figure.

Every figure is saved with a structured stem such as ``pd_bar_mean_auc`` or
``lgd_tabpfn_v3_vs_catboost_scatter_r2``. This tool parses those stems, writes
short paper-facing captions, and collects them into one
``output/CAPTIONS.md`` file grouped by notebook. The generated captions are
intended to identify the task, observations and comparison even when read
independently of the corresponding figure.

    python -m src.utils.generate_captions
    python -m src.utils.generate_captions --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.methods.method_names import display_name  # noqa: E402
from src.utils.config_reader import get_config_file  # noqa: E402
from src.utils.paths import PROJECT_ROOT, figure_root  # noqa: E402

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Metric + dataset display
# ---------------------------------------------------------------------------
# The KEYS are load-bearing: they build _METRIC_RE below, the alternation every
# caption rule matches a figure filename against. A metric missing from here
# matches no rule and silently falls back to a generic caption -- so a rename
# must be applied to the key, not only to the label. The values are display
# strings used in the metric-specific captions.
METRIC_DISPLAY = {
    "auc": r"\(\mathrm{AUC}\)",
    "brier": "Brier score",
    "f1": r"\(F_1\)",
    "ks": "KS statistic",
    "ap_adjusted": "adjusted average precision",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced accuracy",
    "mcc": "MCC",
    "ece": "ECE",
    "logloss": "log loss",
    "r2": r"\(R^2\)",
    "rmse": "RMSE",
    "mae": "MAE",
    "pearson_corr": r"Pearson \(r\)",
    "spearman_corr": r"Spearman \(\rho\)",
}
# Notebook ordering of metrics (PD block then LGD block).
METRIC_ORDER = [
    "auc",
    "brier",
    "f1",
    "ks",
    "ap_adjusted",
    "accuracy",
    "balanced_accuracy",
    "mcc",
    "ece",
    "logloss",
    "r2",
    "rmse",
    "mae",
    "pearson_corr",
    "spearman_corr",
]
# Longest-first alternation so a multi-token metric matches before its prefix.
_METRIC_RE = "|".join(sorted(METRIC_DISPLAY, key=len, reverse=True))
TASK_DISPLAY = {"pd": "PD", "lgd": "LGD"}
TASK_NAME = {"pd": "probability of default (PD)", "lgd": "loss given default (LGD)"}
PRIMARY_METRIC = {"pd": METRIC_DISPLAY["auc"], "lgd": METRIC_DISPLAY["r2"]}


def _metric_rank(m: str) -> int:
    return METRIC_ORDER.index(m) if m in METRIC_ORDER else 99


def _latex_escape(text: object) -> str:
    """Escape plain text for use inside ``\\caption{...}``."""
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in str(text))


def _method(raw: str) -> str:
    if raw == "top3_tfm":
        return "the mean of the three highest-ranked tabular foundation models (TFMs)"
    return _latex_escape(display_name(raw))


def _dataset(tok: str) -> str:
    """Figure-filename dataset token -> its registry display name.

    The token comes out of a figure stem (e.g. ``0003_vehicle_loan`` from
    ``pd_row_limit_0003_vehicle_loan_auc``), so it uses underscores rather than
    the on-disk dot; ``canonical_slug``'s aliases resolve both. Proprietary
    datasets therefore get their anonymised name in the caption, and captions
    are ordered by the registry rule (see ``_dataset_sort_key``).
    """
    from src.data.dataset_names import display_name as _ds_display

    return _latex_escape(_ds_display(tok))


def _dataset_sort_key(tok: str) -> tuple:
    """Registry order (public alphabetical, then proprietary) for a stem token."""
    from src.data.dataset_names import sort_key as _ds_key

    return _ds_key(tok)


def _with_foundation_note(caption: str) -> str:
    return f"{caption} Red method labels identify tabular foundation models (TFMs)."


def _size_trend_caption(g) -> str:
    fnd, base = _method(g[1]), _method(g[2])
    return (
        f"Relative gain in {METRIC_DISPLAY[g[3]]} against dataset size for {TASK_NAME[g[0]]}. "
        f"Gains use the absolute {base} score as the denominator. Across datasets, green points favor "
        f"{fnd} and vermilion points favor {base}. The line shows a least-squares fit against log dataset size."
    )


def _latex_label(stem: str) -> str:
    label = stem.lower().replace("_", "-")
    label = re.sub(r"[^a-z0-9:-]+", "-", label)
    label = re.sub(r"-+", "-", label).strip("-")
    return label or "figure"


# ---------------------------------------------------------------------------
#  Chapter-aware caption adjustments (fold wording + stats/family qualifier)
# ---------------------------------------------------------------------------
# The rules are stem-only; the chapter (and thus the experiment) is known only
# at block-assembly time via ``label_stem``. Two adjustments happen here:
#
# 1. FOLD WORDING. The matrix-view rules write "five-fold means" (the standard
#    cv_splits: 5 setup). The real fold count is read from the experiment's
#    data.yaml, so the captions can never drift from the configs: a
#    single-split experiment gets single-split wording,
#    and any other count replaces the "five".
# 2. CHAPTER QUALIFIER. The *_stats and *_family chapters share identical
#    figure stems (same rules -> same caption text); a trailing sentence tells
#    the reader which comparison a caption belongs to.

_NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five",
              6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

_SINGLE_SPLIT_REWRITES = {
    "Five-fold mean": "Single-split",
    "its five-fold mean": "its single-split score",
    "Cell values are five-fold means":
        "Cell values are single-split scores (this experiment runs one fold)",
    "Boxes summarize fold-level scores, and overlaid points show dataset means":
        "Each point is a single-split dataset score. Boxes span the middle half of these scores",
}


@cache
def _cv_splits(experiment_dir: str) -> int | None:
    """``cv_splits`` from the experiment's data configuration.

    ``experiment_dir`` is the figure directory's first component (e.g.
    ``"experiment1"``). Returns ``None`` when no matching config exists
    (foreign figure dirs like ``data_exploration``) -- caption left as-is.
    """
    try:
        path = get_config_file(experiment_dir, "data")
        with open(path, encoding="utf-8") as fh:
            return int((yaml.safe_load(fh) or {})["split"]["cv_splits"])
    except Exception:  # noqa: BLE001 -- missing/renamed config: don't touch the caption
        return None


def latex_caption_block(stem: str, label_stem: str | None = None) -> str:
    """Return a copy-ready LaTeX caption/label block for one figure stem."""
    sort_key, caption = caption_for(stem)
    parts = (label_stem or "").split("/")
    if parts[0] == "paper":
        from src.utils.paper_figures import BY_PANEL

        figure = BY_PANEL.get(stem)
        if figure and len(figure.panels) == 1:
            return _paper_caption_block(figure)
    n_folds = _cv_splits(parts[0]) if parts[0].startswith("experiment") else None
    if n_folds:
        if n_folds == 1:
            for old, new in _SINGLE_SPLIT_REWRITES.items():
                caption = caption.replace(old, new)
        elif n_folds != 5:
            caption = caption.replace(
                "five-fold means", f"{_NUM_WORDS.get(n_folds, str(n_folds))}-fold means")
    if len(parts) > 1:
        if (parts[0] == "experiment1" and parts[1] in {"pd", "lgd"}
                and sort_key[0] == S_MATRIX):
            caption += " Each method uses its available datasets; coverage can differ between methods."
        if parts[1].endswith(("_stats", "-Stat")):
            if "_pama" in stem:
                caption += " The denominator is the number of matched folds across all datasets."
            elif stem.endswith("_stat_effects"):
                caption += " Each method is compared on its available matched datasets."
            else:
                caption += " The comparison includes learners with scores on all datasets."
        elif (parts[1].endswith(("_family", "-FamilyStat"))
              or (parts[:2] == ["paper", "Experiment1"] and "_cd_" in stem)):
            baseline = "logistic" if stem.startswith("pd_") else "linear"
            caption += (f" The panel pairs {baseline} regression with the TFM, boosting and deep learning "
                        "representatives selected by lowest mean rank, with median rank breaking ties.")
    caption = re.sub(r"(?<!\\)%", r"\\%", caption)
    return f"\\caption{{{caption}}}\n\\label{{fig:{_latex_label(label_stem or stem)}}}"


# ---------------------------------------------------------------------------
#  Stem -> (sort key, caption body). Each rule: (regex, builder); builder
#  returns (sort_key_tuple, caption_body). First matching rule wins.
# ---------------------------------------------------------------------------
S_DATA, S_MATRIX, S_HPO, S_COMPUTE, S_COSTQ, S_HEAD, S_CAL, S_CURVE, S_PERDS, S_STAT, S_FALLBACK = range(11)
_VIEW = {"heatmap": 0, "bar_mean": 1, "box": 2, "rank_matrix": 3, "ranking": 4, "rank_box": 5}


def _fixed_curve_caption(task, protocol, view):
    metric = "AUC" if task == "pd" else "$R^2$"
    if protocol == "fixed_context":
        design = ("Training size varies on a logarithmic scale with test observations fixed in each fold. "
                  "Scores average training draws within folds and then the five folds.")
    else:
        design = ("Training and test sets retain all non-defaults as the default rate varies. "
                  "Each dataset contributes its five-fold mean.")
    interpretation = {
        "average": "Each dataset has equal weight.",
        "relative": "Each method's mean is expressed as a percentage of its own peak over the full grid.",
        "normalized": "Before averaging across datasets, we scale each dataset from its worst score (0) "
                      "to its best (1) across all methods and settings.",
        "datasets": "Vertical scales vary by dataset.",
        "gaps": "We subtract each baseline score from the leading TFM's score on the same dataset "
                "before averaging across datasets. Positive differences favor the TFM.",
    }[view]
    return f"{task.upper()} performance by {metric}. {design} {interpretation}"


def _frontier_caption(task, normalized, metric, inference):
    timing = ("Inference times are per 1,000 test observations." if inference else
              "The upper panels use total time and the lower panels use inference "
              "time per 1,000 test observations.")
    scale = " Scores are scaled between the worst and best methods on each dataset." if normalized else ""
    return (f"{task.upper()} efficiency by {METRIC_DISPLAY[metric]} on datasets shared by all timed methods."
            f"{scale} We average folds first, then take mean scores and median times across datasets. "
            f"{timing} Outlined methods form the frontier. The right panels enlarge the dashed regions.")


def _rules() -> list[tuple[re.Pattern, Callable]]:
    M = _METRIC_RE
    R: list[tuple[str, Callable]] = []
    R.extend([
        (r"^audit_experiment(\d+)_(pd|lgd)_coverage$", lambda g: (
            (S_DATA, int(g[0]), 0, g[1]), f"Experiment {g[0]} result coverage for {TASK_NAME[g[1]]}. "
            "For each dataset and method, the cell gives the fraction of expected "
            "result variants with the required number of folds. "
            "Blank cells denote combinations outside the selected roster.")),
        (r"^audit_experiment(\d+)_folds$", lambda g: (
            (S_DATA, int(g[0]), 1), f"Experiment {g[0]} result records by method across tasks. "
            "Each record represents one dataset and method variant. The stacks distinguish records "
            "with all required folds from incomplete and missing records.")),
        (r"^audit_experiment(\d+)_(auc|r2)_distribution$", lambda g: (
            (S_DATA, int(g[0]), 2), f"Experiment {g[0]} scores for "
            f"{TASK_NAME['pd' if g[1] == 'auc' else 'lgd']}. Each point represents a "
            + ("single-split" if g[0] == "0" else "fold-averaged")
            + f" {METRIC_DISPLAY[g[1]]} for one available dataset and method variant. "
            "Boxes show the median and interquartile range.")),
        (r"^audit_experiment(\d+)_(pd|lgd)_sweep(?:_detail)?$", lambda g: (
            (S_DATA, int(g[0]), 3, g[1]), f"Experiment {g[0]} performance for {TASK_NAME[g[1]]}. "
            f"Each line shows a method's mean {'AUC' if g[1] == 'pd' else '$R^2$'} "
            f"across available datasets at each {'dataset size' if g[0] == '2' else 'minority-class proportion'}.")),
    ])

    R.append((
        r"^(pd|lgd)_sweep_grid_(row_limit|minority_proportion)_(auc|r2|ap_adjusted)$",
        lambda g: ((S_PERDS, -1, 0), f"Mean {METRIC_DISPLAY[g[2]]} by "
                   + ("dataset size before splitting (linear row scale)" if g[1] == "row_limit"
                      else "target default rate in the sampled dataset")
                   + f" for {TASK_NAME[g[0]]}. Each panel is one dataset. Endpoints show observed fold means. Dense lines average "
                   "interior settings within up to 24 equal-width intervals. Panels share the horizontal scale. The vertical scale follows each dataset."),
    ))
    R.append((
        r"^(pd|lgd)_(heatmap|bar_mean)_normalized_(auc|r2)$",
        lambda g: ((S_MATRIX, _metric_rank(g[2]), 2 if g[1] == "heatmap" else 3),
                   f"Normalized {METRIC_DISPLAY[g[2]]} on {TASK_NAME[g[0]]} datasets. "
                   "Five-fold means are scaled between the worst (0) and best (1) on each dataset. "
                   + ("Each cell shows one method on one dataset. Blank cells lack five valid folds or a defined score range."
                      if g[1] == "heatmap" else
                      "Bars show the mean across available datasets. Fill indicates model family.")),
    ))
    R.append((
        r"^(pd|lgd)_dataset_dots_normalized_(auc|r2)$",
        lambda g: ((S_MATRIX, _metric_rank(g[1]), 4),
                   f"Normalized {METRIC_DISPLAY[g[1]]} across {TASK_NAME[g[0]]} datasets. Each dot is a "
                   "five-fold mean scaled between the worst and best methods on that dataset. "
                   "Diamonds mark means across datasets and gray bands span the middle 50%."),
    ))
    R.append((
        r"^pd_prevalence_endpoints_auc$",
        lambda g: ((S_PERDS, -1, 1), "Change in mean AUC from the rarest to the highest observed "
                   "default prevalence within each dataset. Positive differences indicate lower "
                   "discrimination at the rarest prevalence. Each color identifies one method."),
    ))
    R.append((
        r"^(pd|lgd)_sweep_milestones_(auc|r2)$",
        lambda g: ((S_CURVE, 0, _metric_rank(g[1]), 20),
                   f"Row budget needed to reach 95% of each method's highest observed mean {METRIC_DISPLAY[g[1]]}. "
                   "The open circle marks the first crossing. The filled circle marks the first budget at which the score "
                   "also stays above or at that threshold at every larger measured budget. The line connects the two budgets. "
                   "Scores are averaged over folds before taking the mean across datasets. The row budget applies before splitting."),
    ))
    R.append((
        r"^pd_prevalence_precision$",
        lambda g: ((S_CURVE, 1, _metric_rank("ap_adjusted"), -1),
                   "Average precision at each target default rate. Curves average the test fold scores within "
                   "each dataset and take the mean across datasets. The dashed line shows the mean observed default rate in the "
                   "test folds, the population reference for a ranking independent of default."),
    ))
    R.extend([
        (r"^(pd|lgd)_fixed_context_design$", lambda g: ((S_PERDS, 2, 0),
            f"Training samples per fold for {TASK_NAME[g[0]]}. Dots mark the evaluated sample sizes. "
            f"Samples are nested within each draw. Each fold keeps the same {6000 if g[0] == 'pd' else 927:,} "
            "test observations across sizes and methods.")),
        (r"^pd_fixed_prevalence_design$", lambda g: ((S_PERDS, 3, 0),
            "Test-fold default counts at the lowest target prevalence (0.25%). Bars give the five-fold mean. "
            "Labels give the count when identical across folds, or the minimum and maximum. "
            "Every non-default remains in its assigned fold.")),
        (r"^(pd|lgd)_(fixed_context|fixed_prevalence)_(average|relative|normalized|datasets|gaps)$", lambda g: (
            (S_PERDS, 2 if g[1] == "fixed_context" else 3,
             {"average": 1, "relative": 2, "normalized": 3, "datasets": 4, "gaps": 5}[g[2]]),
            _fixed_curve_caption(*g))),
    ])
    stat_descriptions = {
        "effects": "Each dot is a dataset's score difference between the row method and the reference. "
                   "Positive values favor the row method. Diamonds mark means across datasets.",
        "omnibus": r"Blue tiles indicate $p \leq 0.05$. The primary test uses the Iman--Davenport "
                   r"$F$ approximation to Friedman's statistic. The other tiles show the chi-square "
                   "approximation and two sensitivity tests.",
        "holm": "Number of paired tests reaching the 5% threshold. Holm correction is applied separately "
                "across all pairs for the signed-rank test and the paired $t$-test.",
        "control": "Holm-adjusted rank comparisons against the selected TFM. Each point represents "
                   "one competing method. The dashed line marks the 5% threshold.",
        "probability": "Bayesian signed-rank comparisons using one difference per dataset. Corners represent "
                       r"a win for either method or a practical tie (within $\pm 0.01$). Percentages give "
                       "the fraction of 50,000 posterior draws in which each outcome has the largest share. "
                       "Blue points show 4,000 draws. Thicker edge segments indicate more mass on that edge.",
    }
    stat_order = {"effects": 0, "omnibus": 2, "control": 4, "holm": 5, "probability": 7}
    R.append((
        r"^(pd|lgd)_stat_(effects|omnibus|holm|control|probability)$",
        lambda g: ((S_STAT, stat_order[g[1]], 0),
                   f"{'PD (AUC)' if g[0] == 'pd' else 'LGD ($R^2$)'}. {stat_descriptions[g[1]]}"),
    ))
    # ---- data exploration ----
    R.append((
        r"^(pd|lgd)_dataset_sizes$",
        lambda g: (
            (S_DATA, 0, g[0]),
            f"Sample sizes after preprocessing for {TASK_NAME[g[0]]}. Labels give exact counts on a logarithmic axis.",
        ),
    ))
    R.append((
        r"^(pd|lgd)_target_balance$",
        lambda g: ((S_DATA, 1, g[0]), "Percentage of labeled observations in default in each processed PD dataset."),
    ))
    R.append((
        r"^(pd|lgd)_target_hists$",
        lambda g: (
            (S_DATA, 1, g[0]),
            "Realized loss given default (LGD) by dataset. Bars give the share of observations in bins of width "
            "0.025, including LGD of one in the last bin. The kernel density estimate is on the same scale. "
            "Solid and dashed vertical lines mark the mean and median, respectively.",
        ),
    ))
    R.append((
        r"^corr_(.+)$",
        lambda g: (
            (S_DATA, 2, g[0]),
            f"Pairwise Pearson correlations among the numerical features of {_dataset(g[0])}. "
            "Each feature pair is shown once in the lower triangle. Undefined correlations are blank.",
        ),
    ))
    R.append((
        r"^pca_(.+)$",
        lambda g: (
            (S_DATA, 3, g[0]),
            f"First two principal components of the standardized numerical features of {_dataset(g[0])}. "
            "Each point is one of up to 5,000 observations, colored by its observed outcome.",
        ),
    ))
    R.append((
        r"^processed_dataset_overview_slide$",
        lambda g: (
            (S_DATA, 9, "overview"),
            "Dataset dimensions after preprocessing. Predictor cells include missing values and exclude "
            "the target. The first three panels use logarithmic scales (k = thousand, M = million). "
            "The final panel shows default rates for PD and mean realized loss for LGD.",
        ),
    ))

    # ---- matrix-metric views (heatmap / bar / box / rank views) ----
    R.append((
        rf"^(pd|lgd)_heatmap_({M})$",
        lambda g: (
            (S_MATRIX, _metric_rank(g[1]), _VIEW["heatmap"]),
            _with_foundation_note(
                f"Five-fold mean {METRIC_DISPLAY[g[1]]} of each method (rows, best mean first) on each "
                f"{TASK_NAME[g[0]]} dataset (columns). Green indicates better scores and red worse scores. Grey cells have no complete result."
            ),
        ),
    ))
    R.append((
        rf"^(pd|lgd)_bar_mean_({M})$",
        lambda g: (
            (S_MATRIX, _metric_rank(g[1]), _VIEW["bar_mean"]),
            _with_foundation_note(
                f"Mean {METRIC_DISPLAY[g[1]]} for {TASK_NAME[g[0]]}. Each dataset contributes its five-fold mean "
                "with equal weight. " + ("Lower scores are better. " if g[1] in {"brier", "rmse", "mae"} else "")
                + "Bar colors identify model families."
            ),
        ),
    ))
    R.append((
        rf"^(pd|lgd)_box_({M})$",
        lambda g: (
            (S_MATRIX, _metric_rank(g[1]), _VIEW["box"]),
            _with_foundation_note(
                f"Distribution of {METRIC_DISPLAY[g[1]]} for each method on {TASK_NAME[g[0]]} datasets. "
                "Boxes summarize fold-level scores, and overlaid points show dataset means."
            ),
        ),
    ))
    R.append((
        rf"^(pd|lgd)_rank_matrix_({M})$",
        lambda g: (
            (S_MATRIX, _metric_rank(g[1]), _VIEW["rank_matrix"]),
            _with_foundation_note(
                f"Rank of each method (rows) within each {TASK_NAME[g[0]]} dataset (columns) by five-fold mean "
                f"{METRIC_DISPLAY[g[1]]}. Rank 1 is best and ties share the average position. Rows follow mean rank."
            ),
        ),
    ))
    R.append((
        rf"^(pd|lgd)_ranking_({M})$",
        lambda g: (
            (S_MATRIX, _metric_rank(g[1]), _VIEW["ranking"]),
            _with_foundation_note(
                f"Mean rank by {METRIC_DISPLAY[g[1]]} across {TASK_NAME[g[0]]} datasets. "
                "Rank 1 is best. Tied methods share the average of their positions within a dataset."
            ),
        ),
    ))
    R.append((
        rf"^(pd|lgd)_rank_box_({M})$",
        lambda g: (
            (S_MATRIX, _metric_rank(g[1]), _VIEW["rank_box"]),
            _with_foundation_note(
                f"Variation in each method's {METRIC_DISPLAY[g[1]]} rank across {TASK_NAME[g[0]]} datasets. "
                "Lower ranks are better; boxes show the distribution of ranks across datasets."
            ),
        ),
    ))

    # ---- HPO effect ----
    R.append((
        rf"^(pd|lgd)_hpo_effect_({M})$",
        lambda g: (
            (S_HPO, _metric_rank(g[1]), 0),
            _with_foundation_note(
                f"Change in {METRIC_DISPLAY[g[1]]} after hyperparameter tuning on {TASK_NAME[g[0]]} "
                "datasets. Bars show mean paired improvements across datasets. Positive values favor tuning."
            ),
        ),
    ))

    # ---- compute time ----
    R.append((
        r"^(pd|lgd)_inference_per_1000$",
        lambda g: (
            (S_COMPUTE, 3, 0),
            f"Inference time for {TASK_NAME[g[0]]}. Each test batch is scaled to 1,000 observations before "
            "averaging over five folds. Rows follow median time across datasets. Darker cells indicate "
            "longer times (s = seconds, m = minutes).",
        ),
    ))
    R.append((
        r"^(pd|lgd)_bar_compute_time$",
        lambda g: (
            (S_COMPUTE, 0, 0),
            f"Median across datasets of the fold-averaged time for {TASK_NAME[g[0]]}. Panels show HPO, Train/Fit "
            "and Inference on independent seconds scales. "
            "Only folds with native phase measurements contribute.",
        ),
    ))
    R.append((
        r"^(pd|lgd)_box_compute_time$",
        lambda g: (
            (S_COMPUTE, 1, 0),
            _with_foundation_note(
                f"Distribution of Train/Fit plus Inference time in seconds per {TASK_NAME[g[0]]} test fold. "
                "Each point is one fold with both phases measured. HPO is excluded."
            ),
        ),
    ))

    R.append((
        r"^(pd|lgd)_cost_by_phase$",
        lambda g: (
            (S_COMPUTE, 0, 1),
            f"Compute time by phase for {TASK_NAME[g[0]]}. We sum times within each fold before averaging "
            "over folds and taking medians across datasets. The phase medians need not sum to the "
            "median total. The label \\emph{none} indicates that a method is not tuned.",
        ),
    ))
    R.append((
        r"^(pd|lgd)_cost_composition$",
        lambda g: (
            (S_COMPUTE, 0, 2),
            _with_foundation_note(
                f"Phase shares for {TASK_NAME[g[0]]}. Each segment divides the total time spent in a "
                "phase by the total time across all measured folds. The adjacent columns report the median "
                "across datasets of mean time per fold and the number of folds pooled."
            ),
        ),
    ))

    # ---- cost / quality ----
    R.append((
        rf"^(pd|lgd)_cost_quality_(normalized_)?({M})(_inference)?$",
        lambda g: (
            (S_COSTQ, _metric_rank(g[2]), int(bool(g[1]))),
            _frontier_caption(*g),
        ),
    ))

    # ---- foundation-vs-baseline head-to-head ----
    R.append((r"^pd_vehicle_context_checks$", lambda g: ((S_HEAD, 8, 0),
        "Vehicle Loan learning curves. Each fold uses the same 1,024 test observations at all four "
        "base training sizes. We compare TabPFNv2 with Real-TabPFN on the same labeled observations and "
        "with TabPFNv2 given 96 additional labels. Panel A shows five-fold mean AUC. Panel B shows "
        "paired gains over TabPFNv2, with dots for folds and lines for means. Labels mark the mean "
        "gains at 32 base observations.")))
    R.append((r"^pd_hmeq_audit$", lambda g: ((S_HEAD, 8, 1),
        "HMEQ test AUC across five folds. Panel A compares benchmark methods. Panel B scores the same "
        "TabPFN-3.5 predictions on subsets of test observations. Panel C checks how boosting depends on recorded "
        "values, missingness and training labels. Panel D shows the paired TabPFN refits when available. "
        "Circles show folds and diamonds show their mean.")))
    R.append((
        r"^(pd|lgd)_paired_foundation_gains_(auc|r2)$",
        lambda g: (
            (S_HEAD, _metric_rank(g[1]), 4),
            f"Paired {METRIC_DISPLAY[g[1]]} gains for {TASK_NAME[g[0]]}. Each dot shows the difference "
            "between a TFM and tuned CatBoost on one dataset, averaged over five matched folds. Diamonds mark means across "
            "datasets. Wins count strictly positive differences out of all matched datasets.",
        ),
    ))
    R.append((
        rf"^(pd|lgd)_available_(size|imbalance|dataset)_(.+?)_vs_(.+?)_({M})$",
        lambda g: (
            (S_HEAD, _metric_rank(g[4]), 0),
            f"Available {METRIC_DISPLAY[g[4]]} scores for {TASK_NAME[g[0]]} by "
            + {"size": "dataset size", "imbalance": "minority-class proportion",
               "dataset": "dataset"}[g[1]]
            + ". Each point is one observed method–dataset score. The comparison of "
            + f"{display_name(g[2])} and {display_name(g[3])} awaits matched results.",
        ),
    ))
    R.append((
        rf"^(pd|lgd)_(.+?)_vs_(.+?)_sizetrend_({M})$",
        lambda g: ((S_HEAD, _metric_rank(g[3]), 0), _size_trend_caption(g)),
    ))
    R.append((
        rf"^(pd|lgd)_(.+?)_vs_(.+?)_imbalancetrend_({M})$",
        lambda g: (
            (S_HEAD, _metric_rank(g[3]), 1),
            (
                f"Relative {METRIC_DISPLAY[g[3]]} gain over {_method(g[2])} by observed default rate. "
                f"Each point represents one dataset. Positive values favor {_method(g[1])}. "
                "Gains use the absolute baseline score as the denominator. The least-squares line "
                "summarizes the cross-dataset association."
            ),
        ),
    ))
    R.append((
        rf"^(pd|lgd)_(.+?)_vs_(.+?)_scatter_({M})$",
        lambda g: (
            (S_HEAD, _metric_rank(g[3]), 2),
            (
                f"Five-fold mean {METRIC_DISPLAY[g[3]]} on each {TASK_NAME[g[0]]} dataset. "
                f"Points above the diagonal favor {_method(g[1])} and those below favor {_method(g[2])}."
            ),
        ),
    ))

    # ---- selected-method calibration summary ----
    R.append((
        r"^(pd|lgd)_selected_calibration_summary$",
        lambda g: (
            (S_CAL, 0, g[0]),
            f"Portfolio-level calibration for {TASK_NAME[g[0]]}. Each point is one dataset. "
            "The left panel compares observed and predicted means averaged over folds. "
            "The right shows paired differences in percentage points. Positive values indicate "
            "underprediction. Boxes span the middle 50% and black lines mark medians.",
        ),
    ))
    R.append((
        r"^(pd|lgd)_calibration_deciles$",
        lambda g: (
            (S_CAL, 1, g[0]),
            f"Predictions within each fold are ranked into "
            f"ten equal-count bins; each curve traces one method's mean predicted "
            f"against mean observed "
            f"{'default rate' if g[0] == 'pd' else 'LGD'} per bin, averaged over folds and summarized by the mean across "
            f"datasets. The dashed diagonal marks perfect "
            f"calibration: above it the method underpredicts, below it overpredicts.",
        ),
    ))
    R.append((
        r"^(pd|lgd)_per_dataset_calibration(?:_p(\d+))?$",
        lambda g: (
            (S_CAL, 2, g[0], int(g[1] or 1)),
            "Predicted versus actual per dataset (rows) and compared method "
            "(columns)"
            + _page_suffix(f"{g[0]}_per_dataset_calibration", g[1])
            + ". Each dot is one of twenty equal-count prediction bins, plotting "
            "the bin's mean predicted value against "
            + ("the observed default rate" if g[0] == "pd"
               else "the mean realized LGD")
            + " of the same observations, with dot area proportional to the bin's share "
            "of the dataset. Vertical distance from the dashed diagonal is the "
            "calibration error in that risk band; axis limits are shared within "
            "a row.",
        ),
    ))
    R.append((
        r"^(pd|lgd)_per_dataset_prediction_density(?:_p(\d+))?$",
        lambda g: (
            (S_CAL, 3, g[0], int(g[1] or 1)),
            "Prediction density per dataset (rows) and compared method "
            "(columns)"
            + _page_suffix(f"{g[0]}_per_dataset_prediction_density", g[1])
            + ". "
            + ("Out-of-fold default probabilities are grouped by outcome. Each ridge is scaled to its "
               "own peak. Dashed lines mark observed default rates. Densities use up to 20,000 observations per outcome."
               if g[0] == "pd" else
               "Darker shading marks higher joint density among up to 20,000 test observations per panel. "
               "Above the diagonal, realized losses exceed predictions."),
        ),
    ))

    # ---- pooled learning / imbalance curves ----
    R.append((
        rf"^(pd|lgd)_(learning_curve|imbalance_curve)_({M})_combined(_less|_more)?$",
        lambda g: (
            (
                S_CURVE,
                0 if g[1] == "learning_curve" else 1,
                _metric_rank(g[2]),
                _curve_combined_variant_rank(g),
            ),
            _curve_combined_caption(g),
        ),
    ))
    R.append((
        rf"^(pd|lgd)_(learning_curve|imbalance_curve)_({M})(_relative)?(_smooth(?:_less|_more)?)?(_zoom)?(_logx)?$",
        lambda g: (
            (
                S_CURVE,
                0 if g[1] == "learning_curve" else 1,
                _metric_rank(g[2]),
                _curve_variant_rank(g),
            ),
            _curve_caption(g),
        ),
    ))

    # ---- per-dataset raw-point curves ----
    R.append((
        rf"^(pd|lgd)_row_limit_(.+)_({M})$",
        lambda g: (
            (S_PERDS, 0, _dataset_sort_key(g[1])),
            f"{METRIC_DISPLAY[g[2]]} for each method as the number of observations from {_dataset(g[1])} "
            f"changes in the {TASK_NAME[g[0]]} benchmark. Endpoint markers give the observed mean fold score. Dense lines average interior settings within up to 24 equal-width row intervals. The row budget applies before splitting.",
        ),
    ))
    R.append((
        rf"^(pd|lgd)_minority_proportion_(.+)_({M})$",
        lambda g: (
            (S_PERDS, 1, _dataset_sort_key(g[1])),
            f"{METRIC_DISPLAY[g[2]]} for each method as the minority-class fraction in {_dataset(g[1])} "
            "varies. Endpoint markers give the observed mean fold score. Dense lines average interior settings within up to 24 equal-width intervals. The fraction is set before cross-validation.",
        ),
    ))

    # ---- statistical figures ----
    R.append((
        r"^(pd|lgd)_pama$",
        lambda g: (
            (S_STAT, 8, 0),
            _with_foundation_note(
                f"Share of fold wins by {PRIMARY_METRIC[g[0]]} for {TASK_NAME[g[0]]} (fold-level PAMA). "
                "Each fold contributes one win, divided equally among tied leaders. Labels show the share and "
                "credited wins in parentheses. The box sums the credits of all TFMs in the comparison."
            ),
        ),
    ))
    R.append((
        r"^(pd|lgd)_pama_min2wins$",
        lambda g: (
            (S_STAT, 8, 1),
            _with_foundation_note(
                f"Share of first places by {PRIMARY_METRIC[g[0]]} for {TASK_NAME[g[0]]} (PAMA). "
                "Tied leaders split one fold win equally. Counts in parentheses are credited wins. "
                "Only methods with at least two are shown. The TFM total includes all TFMs."
            ),
        ),
    ))
    R.append((
        rf"^(pd|lgd)_cd_({M})$",
        lambda g: (
            (S_STAT, 3, _metric_rank(g[1])),
            _with_foundation_note(
                f"Mean method ranks by {METRIC_DISPLAY[g[1]]} across {TASK_NAME[g[0]]} datasets. "
                "Rank 1 is best; mean ranks are printed beside the names. Horizontal bars join methods whose "
                "mean ranks differ by no more than the Nemenyi critical difference (CD, ruler) at the 5% level."
            ),
        ),
    ))
    R.append((
        r"^(pd|lgd)_winloss$",
        lambda g: (
            (S_STAT, 1, 0),
            _with_foundation_note(
                f"Percentage of matched {TASK_NAME[g[0]]} datasets on which the row method achieves "
                f"a strictly higher five-fold mean {PRIMARY_METRIC[g[0]]} than the column method. "
                "Each dataset has equal weight. Ties count in the denominator and give neither method a win. "
                "Cells show whole percentages on a red (0) to green (100) scale. The diagonal is blank."
            ),
        ),
    ))
    R.append((
        r"^(pd|lgd)_significance$",
        lambda g: (
            (S_STAT, 6, 0),
            _with_foundation_note(
                f"Pairwise comparison of method ranks by {PRIMARY_METRIC[g[0]]} across {TASK_NAME[g[0]]} datasets. "
                r"Each cell gives the two-sided Shaffer-adjusted \(p\)-value for a difference in mean rank between the row and column methods. "
                r"Bold values meet the 0.05 threshold before rounding. Green denotes small values, yellow marks 0.05 and red denotes large values. "
                r"Values below 0.001 are shown as inequalities. The diagonal is blank."
            ),
        ),
    ))

    return [(re.compile(p), b) for p, b in R]


_LEARNING_XAXIS = "dataset size"
_SMOOTH_CAPTION = {
    "less": "Moving-average lines use the shorter window.",
    "standard": "Moving-average lines use the standard window.",
    "more": "Moving-average lines use the longer window.",
}
_COMBINED_SMOOTH_CAPTION = {
    "less": "solid lines are centered moving averages using the shorter window.",
    "standard": "solid lines are centered moving averages using the standard window.",
    "more": "solid lines are centered moving averages using the longer window.",
}
_SMOOTH_ORDER = {"less": 0, "standard": 1, "more": 2}


def _smooth_variant(token: str | None) -> str | None:
    if not token:
        return None
    token = token.lstrip("_")
    if token == "smooth":
        return "standard"
    if token.startswith("smooth_"):
        return token[len("smooth_"):]
    if token in {"less", "more"}:
        return token
    return "standard"


def _curve_caption(g) -> str:
    learning = g[1] == "learning_curve"
    sweep = "dataset size before splitting" if learning else "target default rate in the sampled dataset"
    notes = [f"{METRIC_DISPLAY[g[2]]} versus {sweep} for {TASK_NAME[g[0]]}. "
             "Curves average scores over test folds within datasets, then take the mean across datasets."]
    if g[3]:
        notes.append("Each mean score is a percentage of that method's largest positive mean in the sweep (100%). Negative scores retain their sign.")
    smooth_variant = _smooth_variant(g[4])
    if smooth_variant:
        notes.append(_SMOOTH_CAPTION.get(smooth_variant, _SMOOTH_CAPTION["standard"]))
    else:
        notes.append("Markers show the unsmoothed sweep values.")
    if g[5]:
        if learning:
            notes.append("The right-hand inset repeats the shaded low-data range at a larger scale.")
        else:
            notes.append("The right-hand inset repeats the shaded rare-default range at a larger scale.")
    if len(g) > 6 and g[6]:
        notes.append("The horizontal axis uses a logarithmic scale.")
    return " ".join(notes)


def _curve_combined_caption(g) -> str:
    smooth_variant = _smooth_variant(g[3]) or "standard"
    trend = _COMBINED_SMOOTH_CAPTION.get(
        smooth_variant, _COMBINED_SMOOTH_CAPTION["standard"]
    )
    sweep = "dataset size before splitting" if g[1] == "learning_curve" else "target default rate in the sampled dataset"
    return (f"{METRIC_DISPLAY[g[2]]} versus {sweep} for {TASK_NAME[g[0]]}. "
            f"Transparent points show pooled score estimates. Each point gives the mean of dataset-level fold means. {trend[0].upper() + trend[1:]}")


def _curve_combined_variant_rank(g) -> int:
    smooth_variant = _smooth_variant(g[3]) or "standard"
    return 5 + _SMOOTH_ORDER.get(smooth_variant, _SMOOTH_ORDER["standard"])


def _curve_variant_rank(g) -> int:
    """Generation order for pooled curve variants in the notebooks."""
    relative = bool(g[3])
    smooth_variant = _smooth_variant(g[4])
    smooth = smooth_variant is not None
    zoom = bool(g[5])
    logx = bool(g[6]) if len(g) > 6 else False
    if logx:
        return 20 + (4 if relative else 0) + (2 if smooth else 0)
    if relative:
        return 10 + (_SMOOTH_ORDER.get(smooth_variant, 0) + 1 if smooth else 0)
    if smooth:
        return 2 + _SMOOTH_ORDER.get(smooth_variant, _SMOOTH_ORDER["standard"])
    if zoom:
        return 1
    return 0


_RULES = _rules()


def caption_for(stem: str) -> tuple[tuple, str]:
    """Return ``(sort_key, caption_body)`` for a figure stem (no extension)."""
    for pat, builder in _RULES:
        m = pat.match(stem)
        if m:
            return builder(m.groups())
    return ((S_FALLBACK, stem), f"Caption for \\texttt{{{_latex_escape(stem)}}}.")


# ---------------------------------------------------------------------------
#  Consolidated CAPTIONS.md (one file, chapters in notebook order)
# ---------------------------------------------------------------------------
# Each chapter mirrors one analysis notebook, in the same order the notebooks
# appear in notebooks/. The second item is the figure sub-directory that
# notebook writes to under figures/.
CHAPTERS: list[tuple[str, str]] = [
    ("Data exploration", "data_exploration"),
    ("Experiment 1.1 - PD benchmark", "experiment1/pd"),
    ("Experiment 1.2 - PD statistical analysis", "experiment1/pd_stats"),
    ("Experiment 1.3 - PD champion-level statistics", "experiment1/pd_family"),
    ("Experiment 1.4 - LGD benchmark", "experiment1/lgd"),
    ("Experiment 1.5 - LGD statistical analysis", "experiment1/lgd_stats"),
    ("Experiment 1.6 - LGD champion-level statistics", "experiment1/lgd_family"),
    ("Experiment 2.1 - PD data-efficiency sweep", "experiment2/pd"),
    ("Experiment 2.2 - LGD data-efficiency sweep", "experiment2/lgd"),
    ("Experiment 3 - imbalance-robustness sweep", "experiment3"),
]


_NOTEBOOK_BY_SECTION = {
    "data_exploration": "Data_Exploration",
    "experiment1/lgd": "Experiment1.4-LGD",
    "experiment1/lgd_family": "Experiment1.6-LGD-FamilyStat",
    "experiment1/lgd_stats": "Experiment1.5-LGD-Stat",
    "experiment1/pd": "Experiment1.1-PD",
    "experiment1/pd_family": "Experiment1.3-PD-FamilyStat",
    "experiment1/pd_stats": "Experiment1.2-PD-Stat",
    "experiment2/lgd": "Experiment2.2-LGD",
    "experiment2/pd": "Experiment2.1-PD",
    "experiment3": "Experiment3",
}


def _contains_private_dataset_name(stem: str) -> bool:
    """Keep legacy filenames with restricted dataset names out of public captions."""
    from src.data.dataset_names import registry

    for slug, entry in registry().items():
        if entry.proprietary:
            bare = slug.partition(".")[2] or slug
            forms = {bare, bare.replace("_", " "), bare.replace("_", "")}
            if any(re.search(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", stem, re.I)
                   for form in forms):
                return True
    return False


#: Base stem -> highest page number present on disk, so a paged figure's caption
#: can say "page 2 of 3" rather than a bare page number. Filled by
#: :func:`_ordered_stems`, which is the only place that sees the whole directory.
_PAGE_TOTALS: dict[str, int] = {}


def _register_page_totals(stems: Iterable[str]) -> None:
    """Record how many pages each paged figure family has."""
    for stem in stems:
        m = re.match(r"^(.*)_p(\d+)$", stem)
        if m:
            base, page = m.group(1), int(m.group(2))
            _PAGE_TOTALS[base] = max(_PAGE_TOTALS.get(base, 0), page)


def _page_suffix(base: str, page: str | None) -> str:
    """``", page 2 of 3"`` for a paged figure, ``""`` for a single-page one.

    Degrades to ``", page 2"`` if the total is unknown (a caption built before
    the directory was scanned), so it can never claim a wrong page count.
    """
    if not page:
        return ""
    total = _PAGE_TOTALS.get(base)
    return f", page {page} of {total}" if total else f", page {page}"


def _ordered_stems(d: Path) -> list[str]:
    """The ``.pdf`` stems in directory ``d`` in notebook generation order."""
    pdfs = [f.stem for f in d.glob("*.pdf")]
    _register_page_totals(pdfs)          # so captions can say "page 2 of 3"
    pdfs = [s for s in pdfs if not _contains_private_dataset_name(s)]
    return [s for _key, s in sorted((caption_for(s)[0], s) for s in pdfs)]


def _paper_caption_block(figure) -> str:
    label = f"fig:paper-{figure.number.lower()}"
    return f"\\caption{{{figure.caption}}}\n\\label{{{label}}}"


def _paper_section(directory: Path, stems: list[str], dry_run: bool) -> list[str]:
    """One block per numbered figure, even if it is composed of multiple panels."""
    from src.utils.paper_figures import DIAGNOSTICS, FIGURES, RESPONSES

    figures = {"Benchmark_diagnostics": DIAGNOSTICS, "Response_letter": RESPONSES}.get(directory.name, FIGURES)
    available = set(stems)
    out = [f"### Paper · {directory.name}\n"]
    entries = []
    for figure in figures:
        if not available.issuperset(figure.panels):
            continue
        available.difference_update(figure.panels)
        out.append(f"#### Figure {figure.number}\n")
        block = _paper_caption_block(figure)
        for i, stem in enumerate(figure.panels):
            subtitle = figure.subcaptions[i] if figure.subcaptions else ""
            suffix = f" — {subtitle}" if subtitle else ""
            out.append(f"- `{stem}.pdf`{suffix}")
            entries.append({"file": stem + ".pdf", "figure": figure.number,
                            "subcaption": subtitle, "caption": block})
        out.append(f"\n```latex\n{block}\n```\n")
    # Partial notebook runs can produce individual panels before a figure is complete.
    for stem in sorted(available):
        block = latex_caption_block(stem, f"paper/{directory.name}/{stem}")
        entries.append({"file": stem + ".pdf", "caption": block})
        out.append(f"`{stem}.pdf`\n\n```latex\n{block}\n```\n")
    if not dry_run:
        (directory / "_figures.json").write_text(json.dumps(entries, indent=2), encoding="utf8")
    return out


def generate_captions(
    figures_root: Path,
    experiments: Sequence[str] | None = None,
    dry_run: bool = False,
) -> list[Path]:
    """Write a single consolidated ``CAPTIONS.md`` file.

    The notebook runner groups figures under ``figures/<group>/<notebook>/``.
    Keep its index in ``CAPTIONS.md`` even with a custom output root.
    """
    figures_root = Path(figures_root)
    exps = {e.lower() for e in experiments} if experiments else None

    from src.utils.paths import writable_results
    writable_results(figures_root)

    grouped_root = figures_root / "figures"
    if grouped_root.is_dir() and (
        figures_root.name == "output"
        or any((grouped_root / group).is_dir() for group in ("general", "paper"))
    ):
        def _grouped_section(title: str, d: Path) -> list[str]:
            stems = _ordered_stems(d)
            if not stems:
                return []
            if title.startswith("paper/"):
                return _paper_section(d, stems, dry_run)
            out = [f"## {title}\n"]
            rel_prefix = d.relative_to(grouped_root).as_posix()
            entries = []
            for stem in stems:
                label_stem = f"{rel_prefix}/{stem}"
                caption = latex_caption_block(stem, label_stem=label_stem)
                entries.append({"file": stem + ".pdf", "caption": caption})
                out.append(
                    f"**`{stem}.pdf`**\n```latex\n"
                    f"{caption}\n```\n"
                )
            if not dry_run:
                (d / "_figures.json").write_text(json.dumps(entries, indent=2), encoding="utf8")
            return out

        body: list[str] = []
        for group_dir in sorted(p for p in grouped_root.iterdir() if p.is_dir()):
            group_name = group_dir.name
            if group_name not in {"general", "paper"} and not exps:
                continue
            if exps and group_name.lower() not in exps:
                continue
            sections = []
            for nb_dir in sorted(p for p in group_dir.rglob("*") if p.is_dir() and any(p.glob("*.pdf"))):
                rel = nb_dir.relative_to(grouped_root)
                if rel.parts[:2] == ("general", "Experiment0"):
                    continue
                if rel.parts[:2] in {("paper", "Benchmark_diagnostics"), ("paper", "Response_letter")}:
                    # Keep the local caption manifest current, outside the manuscript index.
                    if not dry_run:
                        _paper_section(nb_dir, _ordered_stems(nb_dir), dry_run=False)
                    continue
                sections += _grouped_section(rel.as_posix(), nb_dir)
            if any(group_dir.glob("*.pdf")):
                sections += _grouped_section(group_name, group_dir)
            if sections and group_name == "paper":
                body.append("## Paper figures\n")
            body.extend(sections)

        if not body:
            return []
        header = (
            "<!-- Auto-generated by src/utils/generate_captions.py -- do not edit by hand. -->\n\n"
            "# Figure captions\n\n"
            "Each general plot has its own caption. In the paper, panels share one caption per "
            "numbered figure. Filenames follow panel order within each figure.\n"
        )
        general = [item.strip()[len("## general/"):] for item in body if item.startswith("## general/")]
        numbered = [item.strip().split()[-1] for item in body if item.startswith("#### Figure ")]
        for label, supplement in (("Main paper", False), ("Supplement", True)):
            numbers = [n for n in numbered if n.startswith("S") == supplement]
            if numbers:
                links = " · ".join(f"[{n}](#figure-{n.lower()})" for n in numbers)
                header += f"\n**{label}**  {links}\n"
        if general:
            links = " · ".join(f"[{name}](#general{name.lower().replace('.', '')})" for name in general)
            header += f"\n**General notebooks**  {links}\n"
        out = figures_root / "CAPTIONS.md"
        if not dry_run:
            grouped_root.mkdir(parents=True, exist_ok=True)
            out.write_text(header + "\n" + "\n".join(body).rstrip() + "\n", encoding="utf-8")
        return [out]

    template_layout = figures_root.name == "output"

    stale_paths = figures_root.glob("*/figures/**/CAPTIONS.md") if template_layout else figures_root.rglob("CAPTIONS.md")
    for stale in stale_paths:
        if stale.parent != figures_root and not dry_run:
            stale.unlink()

    def logical_dir(directory):
        parts = directory.relative_to(figures_root).parts
        if template_layout:
            return next((key for key, notebook in _NOTEBOOK_BY_SECTION.items() if notebook == directory.name), "/".join(parts))
        return "/".join(parts)

    def _section(title: str, d: Path) -> list[str]:
        stems = _ordered_stems(d)
        if not stems:
            return []
        out = [f"## {title}\n"]
        rel_prefix = logical_dir(d)
        entries = []
        for stem in stems:
            label_stem = f"{rel_prefix}/{stem}" if rel_prefix else stem
            caption = latex_caption_block(stem, label_stem=label_stem)
            entries.append({"file": stem + ".pdf", "caption": caption})
            out.append(
                f"**`{stem}.pdf`**\n```latex\n"
                f"{caption}\n```\n"
            )
        if template_layout and not dry_run:
            (d / "_figures.json").write_text(json.dumps(entries, indent=2), encoding="utf8")
        return out

    body: list[str] = []
    covered = set()
    for title, sub in CHAPTERS:
        if exps and sub.split("/")[0].lower() not in exps:
            continue
        exp = sub.split("/")[0]
        d = figures_root / exp / "figures" / _NOTEBOOK_BY_SECTION[sub] if template_layout else figures_root / sub
        covered.add(d.resolve())
        if d.is_dir():
            body += _section(title, d)

    # Catch any figure directory not listed above, so nothing is silently dropped.
    candidates = figures_root.glob("*/figures/**/*") if template_layout else figures_root.rglob("*")
    for d in sorted(p for p in candidates if p.is_dir()):
        if d.resolve() in covered or not any(d.glob("*.pdf")):
            continue
        rel = logical_dir(d)
        if exps and rel.split("/")[0].lower() not in exps:
            continue
        title = "Benchmark coverage and data integrity" if d.name == "Results_Checking" else rel
        body += _section(title, d)

    if not body:
        return []
    header = (
        "<!-- Auto-generated by src/utils/generate_captions.py -- do not edit by hand. -->\n\n"
        "# Figure captions\n\n"
        "LaTeX-ready caption snippets for generated figures, grouped by notebook. "
        "Each block belongs to the PDF named above it.\n"
    )
    out = figures_root / "CAPTIONS.md"
    if not dry_run:
        figures_root.mkdir(parents=True, exist_ok=True)
        out.write_text(header + "\n" + "\n".join(body).rstrip() + "\n", encoding="utf-8")
    return [out]


def refresh_captions_for_saved_figure(saved_path: Path | None) -> None:
    """Refresh ``output/CAPTIONS.md`` after a project figure is written.

    This is intentionally best-effort: figure saving should never fail because
    the caption sidecar could not be regenerated. ``run_notebooks`` disables
    this per-save hook and performs one consolidated refresh at the end.
    """
    if saved_path is None:
        return
    if os.environ.get("CREDITRISKTFMBENCH_AUTO_CAPTIONS", os.environ.get("TABPFNCREDIT_AUTO_CAPTIONS", "1")).lower() in {"0", "false", "no"}:
        return

    figures_root = figure_root(PROJECT_ROOT)
    try:
        Path(saved_path).resolve().relative_to(figures_root.resolve())
    except (OSError, ValueError):
        return

    try:
        generate_captions(figures_root)
    except Exception as exc:  # noqa: BLE001 -- captions are non-critical sidecars
        logger.warning("Could not refresh output/CAPTIONS.md after saving %s: %s", saved_path, exc)


def main(argv: list[str] | None = None) -> int:
    from src.utils.paths import PROJECT_ROOT, figure_root

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--figures-root", type=Path, default=figure_root(PROJECT_ROOT))
    ap.add_argument("--experiment", nargs="*", help="limit to these top-level dirs (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)
    written = generate_captions(args.figures_root, experiments=args.experiment, dry_run=args.dry_run)
    if written:
        print(f"{'would write' if args.dry_run else 'wrote'} {written[0]}")
    else:
        print("(no figures found)")
    return 0


__all__ = [
    "caption_for",
    "latex_caption_block",
    "generate_captions",
    "refresh_captions_for_saved_figure",
    "main",
    "CHAPTERS",
    "METRIC_DISPLAY",
]


if __name__ == "__main__":
    raise SystemExit(main())
