"""Plots for the paired Vehicle Loan and HMEQ checks in the PD notebook."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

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
                        raise ValueError("Unexpected labeled context size")
                    if base is not None and not np.array_equal(support[:size], base):
                        raise ValueError("Models did not share the same base context")
                    base = support[:size]
                    records.append(
                        {"fold": fold, "context": size, "model": label, "auc": float(run["auc"])}
                    )
    return pd.DataFrame(records)


def plot_vehicle(frame, out_dir):
    """Compare continued pretraining with extra labels on Vehicle Loan.

    Left: mean AUC against the number of labeled loans for TabPFN v2,
    the same model given 96 extra labeled loans (a known head start), and
    Real-TabPFN, whose pretraining included Vehicle Loan. Right: the paired
    gain over TabPFNv2 on the same loans, fold by fold. Continued pretraining
    involved many tables, so the gap cannot be attributed to Vehicle Loan alone.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator

    wide = frame.pivot(index=["fold", "context"], columns="model", values="auc")
    means = wide.groupby("context").mean()
    gains = wide.sub(wide["TabPFNv2"], axis=0).drop(columns="TabPFNv2")
    mean_gains = gains.groupby("context").mean()
    sizes = means.index.to_numpy()
    styles = {
        "TabPFNv2": dict(color="#4D4D4D", marker="o", ls="-", label="TabPFNv2 on the base sample"),
        "TabPFNv2 + extra labels": dict(color="#2e9e44", marker="s", ls="--",
                                        label=f"TabPFNv2 with {HEAD_START} additional labeled observations"),
        "Real-TabPFN": dict(color="#0072B2", marker="D", ls="-",
                            label="Real-TabPFN on the base sample after continued pretraining on real tables"),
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
        extra = model != "Real-TabPFN"
        caption = f"+{HEAD_START} labels" if extra else "Real-TabPFN"
        right.annotate(
            f"{caption} at {sizes[0]}: {gain}",
            (sizes[0] * jitter, mean_gains.loc[sizes[0], model]),
            xytext=(21, 14 if extra else -10),
            textcoords="offset points",
            ha="left",
            va="bottom" if extra else "top",
            fontsize=8,
            color=style["color"],
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=style["color"], lw=0.85, shrinkB=4),
        )
    right.axhline(0, color="#5a5a5a", lw=1.0, ls=":", zorder=1)
    right.margins(y=0.20)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{n:,}" for n in sizes])
        ax.set_xlim(sizes[0] / 1.6, sizes[-1] * 1.45)
        ax.set_xlabel("Base training observations (log scale)", fontsize=9.2)
        ax.tick_params(labelsize=8.8)
        ax.grid(True, color="#e6e6e6", lw=.6)
        ax.grid(False, which="minor")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_ylabel("Mean AUC", fontsize=9.6, fontweight="bold")
    right.set_ylabel("AUC difference from TabPFNv2", fontsize=9.6, fontweight="bold")
    left.set_title("A · Discrimination", fontsize=10.2, fontweight="bold", loc="left")
    right.set_title("B · Paired differences (dots show folds)", fontsize=10.2, fontweight="bold", loc="left")
    handles = [Line2D([], [], lw=1.7, ms=5, color=s["color"], marker=s["marker"], ls=s["ls"],
                      label=s["label"]) for s in styles.values()]
    fig.suptitle("Vehicle Loan · Continued pretraining versus additional labels",
                 fontsize=11.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, .15, 1, .94), w_pad=2.0)
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, fontsize=8.4,
               bbox_to_anchor=(.5, 0.0), handlelength=2.6)
    _save(fig, out_dir, "pd_vehicle_context_checks")
    return means.join(mean_gains.add_prefix("Difference: "))


_HMEQ_MODELS = {"tabpfn_v3": "TabPFN-3", "tabpfn_v3_5": "TabPFN-3.5"}


def add_hmeq_ablation(frame, folder):
    """Include complete refits with their recorded checkpoint and matched test panels."""
    protocol = folder / "protocol.json"
    if not protocol.is_file():
        return frame
    manifest = json.loads(protocol.read_bytes())
    model = _HMEQ_MODELS.get(manifest.get("method"))
    if model is None:
        raise ValueError("Unknown TabPFN version in the HMEQ refits")
    variants = {"all": "all features", "without_debtinc": "without DEBTINC"}
    if "shuffle" in manifest:
        variants["shuffled"] = "shuffled labels"
    rows = []
    for fold in range(1, 6):
        for variant, name in variants.items():
            path = folder / f"{fold}-{variant}.npz"
            if not path.is_file():
                return frame
            with np.load(path, allow_pickle=False) as rec:
                if rec["fold"] != fold or rec["variant"] != variant:
                    raise ValueError("HMEQ refit identity mismatch")
                if variant == "all":
                    target, test = rec["y"], rec.get("test")
                elif not (np.array_equal(target, rec["y"]) and np.array_equal(test, rec.get("test"))):
                    raise ValueError("HMEQ ablation test panels differ")
                prob = rec["prob"].ravel()
                if prob.size != target.size or not np.all((prob >= 0) & (prob <= 1)):
                    raise ValueError("Invalid HMEQ probabilities")
                score = roc_auc_score(target.ravel(), prob)
                if not np.isclose(score, rec["auc"], rtol=0, atol=1e-10):
                    raise ValueError("HMEQ refit AUC differs from held-out predictions")
                rows.append({"fold": fold, "model": f"{model} refit: {name}", "auc": score})
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


_FOUNDATION_BLUE, _BOOSTING_ORANGE, _BASELINE_GREY = "#0072B2", "#E69F00", "#6b6b6b"


def plot_hmeq(scores, out_dir):
    """Is HMEQ's near-perfect AUC an artifact of leakage, or real signal?

    Four blocks, each answering one question. (A) Is TabPFN-3.5 alone? The
    benchmark models on the same test folds. (B) Do near-duplicate rows or the
    debt-to-income field drive it? The same TabPFN-3.5 predictions scored on
    restricted test observations. (C) Where is the signal? A boosting model refitted
    with information removed or labels shuffled. (D) Paired TabPFN refits,
    when available. Dots are folds; the diamond and printed value are the mean.
    """
    from matplotlib.lines import Line2D

    groups = [
        ("A · Benchmark models, same test folds", [
            ("tabpfn_v3_5", "TabPFN-3.5", _FOUNDATION_BLUE),
            ("catboost", "CatBoost", _BOOSTING_ORANGE),
            ("LogReg", "Logistic regression", _BASELINE_GREY)]),
        ("B · Same TabPFN-3.5 predictions, restricted test observations", [
            ("TabPFN-3.5: near matches excluded", "Near-duplicate observations removed", _FOUNDATION_BLUE),
            ("TabPFN-3.5: DEBTINC present", "Debt-to-income recorded", _FOUNDATION_BLUE),
            ("TabPFN-3.5: DEBTINC missing", "Debt-to-income missing", _FOUNDATION_BLUE)]),
        ("C · Boosting refitted with altered inputs", [
            ("Boosting: All features", "All features", _BOOSTING_ORANGE),
            ("Boosting: Without DEBTINC", "Without debt-to-income", _BOOSTING_ORANGE),
            ("Boosting: Missingness only", "Missingness flags only", _BOOSTING_ORANGE),
            ("DEBTINC missing indicator", "Debt-to-income missing flag alone", _BASELINE_GREY),
            ("Boosting: Shuffled training labels", "Shuffled training labels", _BOOSTING_ORANGE)]),
    ]
    present = set(scores.model)
    for model in _HMEQ_MODELS.values():
        if f"{model} refit: all features" in present:
            groups.append((f"{chr(65 + len(groups))} · {model} refitted", [
                (f"{model} refit: all features", "All features", _FOUNDATION_BLUE),
                (f"{model} refit: without DEBTINC", "Without debt-to-income", _FOUNDATION_BLUE),
                (f"{model} refit: shuffled labels", "Shuffled training labels", _FOUNDATION_BLUE),
            ]))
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
            ax.text(1.012, y, f"{vals.mean():.4f}", va="center", fontsize=8.8,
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
    left = min(.4, np.floor((scores.auc.min() - .02) * 10) / 10)
    axes[-1].set_xlim(left, 1.02)
    axes[-1].set_xlabel("AUC", fontsize=10)
    fig.suptitle("HMEQ · Robustness of the observed AUC", fontsize=12.5, fontweight="bold")
    handles = [Line2D([], [], ls="", marker="o", mec="#4d4d4d", mfc="white", ms=5, label="One fold"),
               Line2D([], [], ls="", marker="D", color="#4d4d4d", ms=5, label="Mean of five folds"),
               Line2D([], [], ls="--", color=_FOUNDATION_BLUE, alpha=.6, label="TabPFN-3.5 benchmark mean"),
               Line2D([], [], ls=":", color="#7a7a7a", label="Chance (0.5)")]
    fig.tight_layout(rect=(0, .06, 1, 1), h_pad=.6)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    _save(fig, out_dir, "pd_hmeq_audit")
