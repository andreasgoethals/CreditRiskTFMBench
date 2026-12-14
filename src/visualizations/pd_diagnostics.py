"""Plots for the paired Vehicle Loan and HMEQ checks in the PD notebook."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.vehicle_context import HEAD_START, OUTPUT, SIZES
from src.visualizations.experiment_plots import _save


def vehicle_results(folder=OUTPUT):
    records = []
    for fold in range(1, 6):
        fixed_test = None
        for size in SIZES:
            base = None
            for method, bonus, label in (
                ("tabpfn_v2", False, "TabPFNv2"),
                ("tabpfn_real", False, "Real-TabPFN"),
                ("tabpfn_v2", True, "TabPFNv2 + extra labels"),
            ):
                p = Path(folder) / f"fold{fold}-{size}-{method}{'-headstart' if bonus else ''}.npz"
                if not p.is_file():
                    return pd.DataFrame()
                with np.load(p) as run:
                    test = run["test"]
                    if fixed_test is None:
                        fixed_test = test
                    if not np.array_equal(test, fixed_test):
                        raise ValueError("Vehicle Loan test panels differ")
                    support = run["support"]
                    if len(support) != size + (HEAD_START if bonus else 0):
                        raise ValueError("Unexpected labelled context size")
                    if base is not None and not np.array_equal(support[:size], base):
                        raise ValueError("Models did not share the same base context")
                    base = support[:size]
                    records.append(
                        {"fold": fold, "context": size, "model": label, "auc": float(run["auc"])}
                    )
    return pd.DataFrame(records)


def plot_vehicle(frame, out_dir):
    """Does Real-TabPFN's pretraining exposure to Vehicle Loan act like a head start?

    Left: mean held-out AUC against the number of labelled loans for TabPFN v2,
    the same model given 96 extra labelled loans (a known head start), and
    Real-TabPFN, whose pretraining included Vehicle Loan. Right: the paired
    gain of each over TabPFN v2 at the same labelled loans, fold by fold. A
    real exposure effect would look like the head-start curve: large when few
    labels are available and shrinking as labels accumulate.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator

    wide = frame.pivot(index=["fold", "context"], columns="model", values="auc")
    means = wide.groupby("context").mean()
    gains = wide.sub(wide["TabPFNv2"], axis=0).drop(columns="TabPFNv2")
    mean_gains = gains.groupby("context").mean()
    sizes = means.index.to_numpy()
    styles = {
        "TabPFNv2": dict(color="#4D4D4D", marker="o", ls="-", label="TabPFNv2 (synthetic pretraining only)"),
        "TabPFNv2 + extra labels": dict(color="#2e9e44", marker="s", ls="--",
                                        label=f"TabPFNv2 + {HEAD_START} extra Vehicle Loan rows (known head-start control)"),
        "Real-TabPFN": dict(color="#0072B2", marker="D", ls="-",
                            label="Real-TabPFN (TabPFNv2 fine-tuned on real tables incl. Vehicle Loan)"),
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.8, 3.85))
    for model, style in styles.items():
        left.plot(sizes, means[model], lw=1.7, ms=5, color=style["color"], marker=style["marker"],
                  ls=style["ls"], zorder=3)
    for model in ("TabPFNv2 + extra labels", "Real-TabPFN"):
        style = styles[model]
        folds = gains[model].unstack("context")
        jitter = 1.07 if model == "Real-TabPFN" else 1 / 1.07
        for size in sizes:
            right.scatter(np.full(len(folds), size * jitter), folds[size], s=12, color=style["color"],
                          alpha=.42, edgecolors="none", zorder=2)
        right.plot(sizes * jitter, mean_gains[model], lw=1.7, ms=5, color=style["color"],
                   marker=style["marker"], ls=style["ls"], zorder=3)
        gain = f"{mean_gains.loc[sizes[0], model]:+.3f}".replace("-", "−")
        if model != "Real-TabPFN":
            anchor_x = sizes[1] * jitter if len(sizes) > 1 else sizes[0] * jitter
            anchor_y = float(mean_gains.loc[sizes[1], model]) if len(sizes) > 1 else float(mean_gains.loc[sizes[0], model])
            right.annotate(f"Control: {gain} at {sizes[0]} rows",
                           (anchor_x, anchor_y), xytext=(6, 12),
                           textcoords="offset points", ha="left", va="bottom", fontsize=8.0,
                           color=style["color"], fontweight="bold",
                           bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.0))
        else:
            anchor_x = sizes[1] * jitter if len(sizes) > 1 else sizes[0] * jitter
            anchor_y = float(mean_gains.loc[sizes[1], model]) if len(sizes) > 1 else float(mean_gains.loc[sizes[0], model])
            right.annotate(f"Real-TabPFN: {gain} at {sizes[0]} rows",
                           (anchor_x, anchor_y), xytext=(4, -14),
                           textcoords="offset points", ha="left", va="top", fontsize=8.0,
                           color=style["color"], fontweight="bold",
                           bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.0))
    right.axhline(0, color="#5a5a5a", lw=1.0, ls=":", zorder=1)
    right.margins(y=0.16)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{n:,}" for n in sizes])
        ax.set_xlim(sizes[0] / 1.6, sizes[-1] * 1.45)
        ax.set_xlabel("Labeled Vehicle Loan context rows (log scale)", fontsize=9.2)
        ax.tick_params(labelsize=8.8)
        ax.grid(True, color="#e6e6e6", lw=.6)
        ax.grid(False, which="minor")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_ylabel("Mean held-out AUC", fontsize=9.6, fontweight="bold")
    right.set_ylabel("AUC gain over TabPFNv2 (same context)", fontsize=9.6, fontweight="bold")
    left.set_title("A · Held-out AUC vs. context size", fontsize=10.2, fontweight="bold", loc="left")
    right.set_title("B · Paired gain over TabPFNv2 (dots = folds)", fontsize=10.2, fontweight="bold", loc="left")
    handles = [Line2D([], [], lw=1.7, ms=5, color=s["color"], marker=s["marker"], ls=s["ls"],
                      label=s["label"]) for s in styles.values()]
    fig.suptitle("Vehicle Loan · Testing for pretraining memorization (Real-TabPFN vs. TabPFNv2)",
                 fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, .15, 1, .94), w_pad=2.0)
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, fontsize=8.4,
               bbox_to_anchor=(.5, 0.0), handlelength=2.6)
    _save(fig, out_dir, "pd_vehicle_context_checks")
    return means.join(mean_gains.add_prefix("Difference: "))


def add_hmeq_ablation(frame, folder):
    protocol = folder / "protocol.json"
    if not protocol.is_file():
        return frame
    if json.loads(protocol.read_bytes()).get("method") != "tabpfn_v3_5":
        raise ValueError("The HMEQ refits must use TabPFN-3.5.")
    rows = []
    for fold in range(1, 6):
        target = None
        for variant, name in (
            ("all", "TabPFN-3.5 refit: all features"),
            ("without_debtinc", "TabPFN-3.5 refit: without DEBTINC"),
        ):
            path = folder / f"{fold}-{variant}.npz"
            if not path.is_file():
                return frame
            with np.load(path) as rec:
                if target is None:
                    target = rec["y"]
                elif not np.array_equal(target, rec["y"]):
                    raise ValueError("HMEQ ablation test panels differ")
                rows.append({"fold": fold, "model": name, "auc": float(rec["auc"])})
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


_FOUNDATION_BLUE, _BOOSTING_ORANGE, _BASELINE_GREY = "#0072B2", "#E69F00", "#6b6b6b"


def plot_hmeq(scores, out_dir):
    """Is HMEQ's near-perfect AUC an artefact of leakage, or real signal?

    Four blocks, each answering one question. (A) Is TabPFN-3.5 alone? The
    benchmark models on the same test folds. (B) Do near-duplicate rows or the
    debt-to-income field drive it? The same TabPFN-3.5 predictions scored on
    restricted test rows. (C) Where is the signal? A boosting model refitted
    with information removed or labels shuffled. (D) Paired TabPFN-3.5 refits,
    when available. Dots are folds; the diamond and printed value are the mean.
    """
    from matplotlib.lines import Line2D

    groups = [
        ("A · Benchmark models, same test folds", [
            ("tabpfn_v3_5", "TabPFN-3.5", _FOUNDATION_BLUE),
            ("catboost", "CatBoost", _BOOSTING_ORANGE),
            ("LogReg", "Logistic regression", _BASELINE_GREY)]),
        ("B · Same TabPFN-3.5 predictions, restricted test rows", [
            ("TabPFN-3.5: near matches excluded", "Near-duplicate rows removed", _FOUNDATION_BLUE),
            ("TabPFN-3.5: DEBTINC present", "Debt-to-income recorded", _FOUNDATION_BLUE),
            ("TabPFN-3.5: DEBTINC missing", "Debt-to-income missing", _FOUNDATION_BLUE)]),
        ("C · Boosting refitted with altered inputs", [
            ("Boosting: All features", "All features", _BOOSTING_ORANGE),
            ("Boosting: Without DEBTINC", "Without debt-to-income", _BOOSTING_ORANGE),
            ("Boosting: Missingness only", "Missingness flags only", _BOOSTING_ORANGE),
            ("DEBTINC missing indicator", "Debt-to-income missing flag alone", _BASELINE_GREY),
            ("Boosting: Shuffled training labels", "Shuffled training labels", _BOOSTING_ORANGE)]),
        ("D · TabPFN-3.5 refitted", [
            ("TabPFN-3.5 refit: all features", "All features", _FOUNDATION_BLUE),
            ("TabPFN-3.5 refit: without DEBTINC", "Without debt-to-income", _FOUNDATION_BLUE)]),
    ]
    present = set(scores.model)
    entries = [(heading, [item for item in items if item[0] in present]) for heading, items in groups]
    entries = [(heading, items) for heading, items in entries if items]
    if not entries:
        return
    n_rows = sum(len(items) for _, items in entries)
    fig, axes = plt.subplots(len(entries), 1, sharex=True, squeeze=False,
                             figsize=(7.4, 1.25 + .3 * n_rows + .42 * len(entries)),
                             height_ratios=[len(items) for _, items in entries])
    axes = axes[:, 0]
    reference = scores.loc[scores.model.eq("tabpfn_v3_5"), "auc"].mean()
    for ax, (heading, items) in zip(axes, entries, strict=False):
        for y, (model, _, colour) in enumerate(items):
            vals = scores.loc[scores.model.eq(model), "auc"].dropna()
            ax.scatter(vals, y + np.linspace(-.13, .13, len(vals)), s=14, facecolor="white",
                       edgecolor=colour, lw=.9, zorder=3)
            ax.scatter(vals.mean(), y, s=38, marker="D", color=colour, edgecolor="black",
                       lw=.5, zorder=4)
            ax.text(1.012, y, f"{vals.mean():.3f}", va="center", fontsize=8.8,
                    transform=ax.get_yaxis_transform())
        ax.set_yticks(range(len(items)), [label for _, label, _ in items])
        ax.set_ylim(len(items) - .45, -.55)
        ax.set_title(heading, loc="left", fontsize=9.5, fontweight="bold", pad=3)
        ax.axvline(.5, ls=":", lw=1, color="#7a7a7a", zorder=1)
        if np.isfinite(reference):
            ax.axvline(reference, ls="--", lw=.9, color=_FOUNDATION_BLUE, alpha=.6, zorder=1)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e6e6e6", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].text(1.012, -.95, "Mean", transform=axes[0].get_yaxis_transform(), fontsize=8.8,
                 fontweight="bold", va="center")
    axes[-1].set_xlim(.4, 1.02)
    axes[-1].set_xlabel("Held-out AUC", fontsize=10)
    fig.suptitle("HMEQ · Is the near-perfect AUC an artefact?", fontsize=12.5, fontweight="bold")
    handles = [Line2D([], [], ls="", marker="o", mec="#4d4d4d", mfc="white", ms=5, label="One fold"),
               Line2D([], [], ls="", marker="D", color="#4d4d4d", ms=5, label="Mean of five folds"),
               Line2D([], [], ls="--", color=_FOUNDATION_BLUE, alpha=.6, label="TabPFN-3.5 benchmark mean"),
               Line2D([], [], ls=":", color="#7a7a7a", label="Chance (0.5)")]
    fig.tight_layout(rect=(0, .06, 1, 1), h_pad=.6)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    _save(fig, out_dir, "pd_hmeq_audit")
