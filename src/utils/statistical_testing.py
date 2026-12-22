"""Statistical comparison of methods over multiple datasets.

Implements the full recommended methodology of:

* Demšar (2006), "Statistical Comparisons of Classifiers over Multiple Data
  Sets", JMLR 7 -- average ranks, Friedman test, Iman-Davenport correction,
  Nemenyi post-hoc + critical-difference (CD) diagrams, Bonferroni-Dunn
  comparison with a control, Wilcoxon signed-ranks test, sign test.
* García & Herrera (2008), "An Extension on 'Statistical Comparisons of
  Classifiers over Multiple Data Sets' for all Pairwise Comparisons", JMLR 9
  -- adjusted p-values (APVs) for all-pairwise comparisons: Nemenyi, Holm,
  Shaffer's static procedure, Bergmann-Hommel's dynamic procedure.
* Plus the standard one-vs-control step procedures often used alongside them:
  Holm, Hochberg, Hommel, Holland, Finner, Li.
* Benchmark summaries include paired dataset wins, losses and ties, and the
  share of fold wins after dividing each tie equally among its leaders.

Input convention
----------------
Everything operates on a **metric matrix**: a pandas DataFrame with datasets
as rows and methods as columns, one scalar per cell (the fold-mean of a
metric). Build it from the benchmark's per-method summary CSV with
:func:`metric_matrix`. ``N`` = number of datasets, ``k`` = number of methods.

All tests treat datasets as the independent samples (one measurement per
dataset per method), exactly as prescribed by Demšar.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats as ss

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt

from src.methods.method_names import FOUNDATION_LABEL_COLOR  # noqa: E402
from src.methods.method_names import display_name as _display_name  # noqa: E402

# Shared styling so the stats figures match the experiment notebooks exactly
# (same fonts, the crimson foundation-model highlight, R2 -> R²).
from src.visualizations.experiment_plots import (  # noqa: E402
    EDGE_LW,
    LABEL_FS,
    MATRIX_CBAR_KW,
    NOTE_FS,
    TICK_FS,
    TITLE_FS,
    VALUE_FS,
    _color_foundation_ticks,
    _foundation_methods,
    _hbar_figsize,
    _matrix_geometry,
    _pretty_metric,
    method_class_colors,
    method_class_legend,
    style_method_labels,
)


def _longest_label(methods) -> int:
    """Longest DISPLAY name in ``methods`` -- drives how much vertical room the
    45-degree column labels need in :func:`_matrix_geometry`."""
    return max((len(_display_name(m)) for m in methods), default=10)


# ============================================================================
#  Matrix construction + ranks
# ============================================================================

def metric_matrix(
    df: pd.DataFrame,
    metric: str,
    *,
    hpo_mode: str | None = None,
    min_datasets: int = 1,
    expected_folds: int | None = None,
    datasets: Sequence[str] | None = None,
    report_missing: bool = True,
) -> pd.DataFrame:
    """datasets x methods matrix of ``metric`` means from a summary DataFrame.

    ``df`` is the per-method summary CSV (columns ``dataset``, ``method``,
    ``hpo_mode``, ``{metric}_mean`` or ``metric.{metric}_mean``). Methods with
    missing values on any dataset are DROPPED (rank tests need a complete
    matrix), with a printed note so holes are never silent.
    """
    col = next(
        (c for c in (f"metric.{metric}_mean", f"{metric}_mean", metric) if c in df.columns),
        None,
    )
    if col is None:
        raise KeyError(f"No column for metric {metric!r} in {list(df.columns)[:15]}")
    sub = df
    if hpo_mode is not None and "hpo_mode" in df.columns:
        sub = df[df["hpo_mode"] == hpo_mode]
    if datasets is None:
        datasets = sub["dataset"].drop_duplicates()
    if expected_folds is not None and "n_folds" in sub:
        sub = sub.loc[sub.n_folds.eq(expected_folds)]
    mat = (sub.pivot_table(index="dataset", columns="method", values=col, aggfunc="mean", dropna=False)
           .replace([np.inf, -np.inf], np.nan).reindex(datasets))
    # Dataset rows in PAPER order (public alphabetical, then proprietary). The
    # tests themselves are row-order invariant, but this matrix is also printed.
    from src.data.dataset_names import sort_key as _ds_sort_key
    mat = mat.reindex(sorted(mat.index, key=_ds_sort_key))
    incomplete = mat.columns[mat.isna().any()].tolist()
    if incomplete:
        if report_missing:
            print(f"[stat] dropping methods with missing datasets: {incomplete}")
        mat = mat.drop(columns=incomplete)
    mat = mat.dropna(axis=0, how="any")
    if mat.shape[0] < min_datasets:
        raise ValueError(f"Only {mat.shape[0]} complete dataset rows for {metric}")
    return mat


def paired_effect_table(matrix: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Summarize higher-is-better score differences on matched datasets."""
    baseline = matrix.reindex(columns=[reference])[reference]
    differences = matrix.drop(columns=reference, errors="ignore").sub(baseline, axis=0)
    differences = differences.dropna(axis=1, how="all")
    return pd.DataFrame({
        "Datasets": differences.count(), "Mean gain": differences.mean(), "Median gain": differences.median(),
        "Wins": differences.gt(0).sum(), "Ties": differences.eq(0).sum(),
        "Losses": differences.lt(0).sum(),
    }).sort_values("Mean gain", ascending=False)


def average_ranks(matrix: pd.DataFrame, *, higher_is_better: bool = True) -> pd.Series:
    """Average rank per method (rank 1 = best; ties get average ranks)."""
    ranks = matrix.rank(axis=1, ascending=not higher_is_better)
    return ranks.mean(axis=0).sort_values()


# ============================================================================
#  Demšar (2006): omnibus tests
# ============================================================================

def friedman_test(matrix: pd.DataFrame, *, higher_is_better: bool = True) -> dict[str, float]:
    """Friedman test + Iman-Davenport correction (Demšar 2006, §3.2.2).

    Rank the fold means within each dataset. Without ties,
    chi2_F = 12N / (k(k+1)) * [sum_j R_j^2 - k(k+1)^2 / 4].
    With ties, use midranks and the observed rank variance. In both cases,
    F_F    = (N-1) chi2_F / (N(k-1) - chi2_F)   ~  F((k-1), (k-1)(N-1))
    """
    N, k = matrix.shape
    if N < 2 or k < 2 or not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Friedman requires a complete panel of at least two datasets and methods")
    ranks = matrix.rank(axis=1, ascending=not higher_is_better).to_numpy()
    centered = ranks - (k + 1) / 2
    # The observed within-block rank variance accounts for tied observations.
    variance = np.square(centered).sum()
    chi2 = (k - 1) * np.square(centered.sum(axis=0)).sum() / variance if variance else 0.0
    p_chi2 = float(ss.chi2.sf(chi2, k - 1))
    denom = N * (k - 1) - chi2
    if denom <= 0:  # extreme case: chi2 at its maximum
        ff, p_ff = float("inf"), 0.0
    else:
        ff = (N - 1) * chi2 / denom
        p_ff = float(ss.f.sf(ff, k - 1, (k - 1) * (N - 1)))
    return {
        "N": N, "k": k,
        "chi2_F": float(chi2), "p_chi2": p_chi2,
        "iman_davenport_F": float(ff), "p_iman_davenport": p_ff,
    }


def friedman_aligned_ranks_test(matrix: pd.DataFrame, *, higher_is_better: bool = True) -> dict[str, float]:
    """Friedman Aligned Ranks test (Hodges & Lehmann 1962; García, Fernández,
    Luengo & Herrera 2010, *Information Sciences*).

    A more powerful omnibus alternative to Friedman when the number of methods
    ``k`` is small-to-moderate: instead of ranking within each dataset only,
    each observation is *aligned* by subtracting its dataset's mean across
    methods, then ALL ``N*k`` aligned values are ranked together. ~chi² with
    ``k-1`` df.
    """
    N, k = matrix.shape
    vals = matrix.to_numpy(dtype=float)
    aligned = vals - vals.mean(axis=1, keepdims=True)          # subtract per-dataset mean
    flat = aligned.ravel()
    # rank descending for higher-is-better so rank 1 = best (direction does not
    # affect the (squared) statistic, but keeps semantics consistent).
    ranks = pd.Series(flat).rank(ascending=not higher_is_better).to_numpy().reshape(N, k)
    Rj = ranks.sum(axis=0)                                     # per-method rank sums
    Ri = ranks.sum(axis=1)                                     # per-dataset rank sums
    kN = k * N
    # numerator: (k-1) [ Σ R_j² − (k N² / 4)(kN+1)² ]
    num = (k - 1) * (float((Rj ** 2).sum()) - (k * N ** 2 / 4.0) * (kN + 1) ** 2)
    den = float(np.square(ranks - Ri[:, None] / k).sum())
    T = num / den if den else 0.0
    return {"N": N, "k": k, "aligned_ranks_chi2": float(T),
            "p": float(ss.chi2.sf(T, k - 1))}


def quade_test(matrix: pd.DataFrame, *, higher_is_better: bool = True) -> dict[str, float]:
    """Quade test (Quade 1979; Conover 1999; Demšar 2006).

    Weights each dataset by its performance *range* (datasets that discriminate
    more between methods count more), then tests for a treatment effect. Often
    more powerful than Friedman for a small number of datasets. ~F with
    ``(k-1, (N-1)(k-1))`` df.
    """
    N, k = matrix.shape
    vals = matrix.to_numpy(dtype=float)
    # within-dataset ranks (1 = best), dataset weights from the range rank
    within = pd.DataFrame(vals).rank(axis=1, ascending=not higher_is_better).to_numpy()
    ranges = vals.max(axis=1) - vals.min(axis=1)
    Q = pd.Series(ranges).rank().to_numpy()                    # rank of the ranges, 1..N
    S = Q[:, None] * (within - (k + 1) / 2.0)
    Sj = S.sum(axis=0)
    A = float((S ** 2).sum())
    B = float((Sj ** 2).sum()) / N
    if A == 0:
        return {"N": N, "k": k, "quade_F": 0.0, "p": 1.0}
    if A == B:
        return {"N": N, "k": k, "quade_F": float("inf"), "p": 0.0}
    F = (N - 1) * B / (A - B)
    return {"N": N, "k": k, "quade_F": float(F),
            "p": float(ss.f.sf(F, k - 1, (N - 1) * (k - 1)))}


def omnibus_table(matrix: pd.DataFrame, *, higher_is_better: bool = True) -> pd.DataFrame:
    """Keep the primary F approximation, reference chi-square and sensitivity tests paired with their tails."""
    f = friedman_test(matrix, higher_is_better=higher_is_better)
    aligned = friedman_aligned_ranks_test(matrix, higher_is_better=higher_is_better)
    quade = quade_test(matrix, higher_is_better=higher_is_better)
    n, k = matrix.shape
    f_df = f"{k - 1}, {(k - 1) * (n - 1)}"
    return pd.DataFrame.from_records([
        ("Iman–Davenport F", f_df, f["iman_davenport_F"], f["p_iman_davenport"]),
        ("Friedman χ²", str(k - 1), f["chi2_F"], f["p_chi2"]),
        ("Aligned ranks χ²", str(k - 1), aligned["aligned_ranks_chi2"], aligned["p"]),
        ("Quade F", f_df, quade["quade_F"], quade["p"]),
    ], columns=["Test", "df", "Statistic", "p-value"]).set_index("Test")


def nemenyi_cd(k: int, N: int, alpha: float = 0.05) -> float:
    """Critical difference CD = q_alpha * sqrt(k(k+1)/(6N)) (Demšar Eq. after Tab.5).

    ``q_alpha`` is the Studentized-range quantile divided by sqrt(2), computed
    exactly via scipy (matches Demšar's Table 5(a) for any k).
    """
    q = ss.studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2)
    return float(q * math.sqrt(k * (k + 1) / (6.0 * N)))


def bonferroni_dunn_cd(k: int, N: int, alpha: float = 0.05) -> float:
    """CD for comparisons against ONE control (Demšar §3.2.2, Table 5(b))."""
    z = ss.norm.ppf(1 - alpha / (2 * (k - 1)))
    return float(z * math.sqrt(k * (k + 1) / (6.0 * N)))


# ============================================================================
#  Demšar (2006): two-classifier tests
# ============================================================================

def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """Wilcoxon signed-ranks test over datasets (Demšar §3.1.3).

    SciPy's ``zsplit`` convention divides zero ranks evenly between both signs.
    """
    res = ss.wilcoxon(np.asarray(a, float), np.asarray(b, float),
                      zero_method="zsplit", alternative="two-sided")
    return {"statistic": float(res.statistic), "p": float(res.pvalue)}


def _rope_differences(a, b, rope, prior_strength, n_samples):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 1 or a.shape != b.shape or not len(a):
        raise ValueError("The Bayesian comparison requires two equally sized, nonempty score vectors")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("The Bayesian comparison requires finite scores on all paired datasets")
    if not np.isfinite(rope) or rope < 0:
        raise ValueError("The practical margin must be finite and nonnegative")
    if not np.isfinite(prior_strength) or prior_strength <= 0 or n_samples < 1:
        raise ValueError("The prior strength and the number of posterior draws must be positive")
    return a - b


def bayesian_sign_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    rope: float = 0.01,
    prior_strength: float = 1.0,
    n_samples: int = 50_000,
    seed: int = 0,
) -> dict[str, float]:
    """Bayesian sign test with a region of practical equivalence (ROPE)
    (Benavoli, Corani, Demšar & Zaffalon 2017, *JMLR* 18 — "Time for a change").

    Each dataset contributes one paired difference to the left, equivalent
    or right region. A symmetric Dirichlet prior of total mass
    ``prior_strength`` gives posterior mean region probabilities ``P_left``,
    ``P_rope`` and ``P_right``. The ``*_is_max`` fields estimate how often
    each region has the largest probability in posterior draws. These
    quantities describe the selected pair under the specified margin.
    """
    d = _rope_differences(a, b, rope, prior_strength, n_samples)
    n_left = int((d < -rope).sum())          # b practically better
    n_rope = int((np.abs(d) <= rope).sum())  # practically equivalent
    n_right = int((d > rope).sum())          # a practically better
    alpha = np.array([prior_strength / 3.0] * 3) + np.array([n_left, n_rope, n_right])
    total = float(alpha.sum())
    samp = np.random.default_rng(seed).dirichlet(alpha, size=n_samples)
    region = np.argmax(samp, axis=1)
    return {
        "rope": rope, "n_left": n_left, "n_rope": n_rope, "n_right": n_right,
        "P_left": float(alpha[0] / total),    # posterior mean P(b better)
        "P_rope": float(alpha[1] / total),    # posterior mean P(equivalent)
        "P_right": float(alpha[2] / total),   # posterior mean P(a better)
        "P_left_is_max": float((region == 0).mean()),
        "P_rope_is_max": float((region == 1).mean()),
        "P_right_is_max": float((region == 2).mean()),
    }


def bayesian_signed_rank_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    rope: float = 0.01,
    s: float = 0.5,
    n_samples: int = 50_000,
    seed: int = 0,
) -> dict[str, float]:
    """Bayesian signed-rank test with a ROPE (Benavoli, Mangili, Corani,
    Zaffalon & Ruggeri 2014; Benavoli, Corani, Demšar & Zaffalon 2017).

    The Bayesian analogue of the Wilcoxon *signed-rank* test, and the procedure
    used by **Gunnarsson et al. (2021)** for credit scoring. Unlike the Bayesian
    SIGN test (:func:`bayesian_sign_test`), it uses the *magnitudes* of the
    per-dataset differences via their Walsh averages ``(z_i + z_j)/2``, under a
    Dirichlet-process prior (one pseudo-observation at 0 with concentration
    ``s``). The ``P_left``, ``P_rope`` and ``P_right`` fields give the mean
    posterior mass of Walsh averages in each region. The ``*_is_max`` fields
    give the fraction of posterior draws in which that region has the
    largest mass.
    """
    summary, _ = bayesian_signed_rank_posterior(a, b, rope=rope, s=s, n_samples=n_samples, seed=seed)
    return summary


def bayesian_signed_rank_posterior(
    a: Sequence[float], b: Sequence[float], *, rope: float = 0.01,
    s: float = 0.5, n_samples: int = 50_000, seed: int = 0,
) -> tuple[dict[str, float], np.ndarray]:
    """Return the usual summary and its draws (first method higher, ROPE, second higher)."""
    z = _rope_differences(a, b, rope, s, n_samples)
    n = z.size
    z_aug = np.concatenate(([0.0], z))                  # DP pseudo-observation at 0
    walsh = (z_aug[:, None] + z_aug[None, :]) / 2.0     # Walsh averages (m x m)
    # The Bayesian signed-rank kernel gives a half weight to each boundary.
    left = (walsh < -rope).astype(float) + 0.5 * (walsh == -rope)
    right = (walsh > rope).astype(float) + 0.5 * (walsh == rope)
    alpha = np.ones(n + 1)
    alpha[0] = s
    ws = np.random.default_rng(seed).dirichlet(alpha, size=n_samples)
    # p_region = w^T M_region w  (quadratic form; the three regions partition
    # all (i, j) pairs, so they sum to 1 for every sample).
    pl = np.einsum("si,ij,sj->s", ws, left, ws)
    pr = np.einsum("si,ij,sj->s", ws, right, ws)
    prope = np.clip(1.0 - pl - pr, 0, 1) if rope else np.zeros_like(pl)
    draws = np.column_stack((pr, prope, pl))
    largest = np.isclose(draws, draws.max(axis=1, keepdims=True), rtol=0, atol=1e-14)
    dominant = (largest / largest.sum(axis=1, keepdims=True)).mean(axis=0)
    summary = {
        "rope": rope,
        "P_left": float(pl.mean()),
        "P_rope": float(prope.mean()),
        "P_right": float(pr.mean()),
        "P_left_is_max": float(dominant[2]),
        "P_rope_is_max": float(dominant[1]),
        "P_right_is_max": float(dominant[0]),
    }
    return summary, draws


def format_apv_table(tab: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """Round every numeric column of an APV / p-value table for compact,
    readable display (the raw tables carry ~15 digits)."""
    out = tab.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(decimals)
    return out


def sign_test(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """Exact two-sided sign test conditional on the number of non-tied pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    wins = int((a > b).sum())
    n = wins + int((a < b).sum())
    p = float(ss.binomtest(wins, n, 0.5).pvalue) if n else 1.0
    return {"wins": wins, "n": n, "ties": int((a == b).sum()), "p": p}


def paired_portfolio_effect(gains: pd.Series, confidence: float = 0.95) -> pd.Series:
    """Mean and median paired gains, with a distribution-free interval for the median."""
    values = np.sort(gains.dropna().to_numpy(dtype=float))
    if not len(values) or not np.isfinite(values).all() or not 0 < confidence < 1:
        raise ValueError("Expected finite paired differences and a confidence level between zero and one")
    n = len(values)
    # Invert the two-sided binomial sign test. Small samples can require
    # unbounded endpoints to attain the requested coverage.
    indices = np.arange(1, (n + 1) // 2 + 1)
    coverage = 1 - 2 * ss.binom.cdf(indices - 1, n, 0.5)
    eligible = indices[coverage >= confidence]
    k = int(eligible[-1]) if len(eligible) else 0
    test = sign_test(values, np.zeros(n))
    return pd.Series({"Datasets": n, "Mean difference": values.mean(), "Median difference": np.median(values),
                      "Median interval, lower": values[k - 1] if k else -np.inf,
                      "Median interval, upper": values[-k] if k else np.inf,
                      "Wins": test["wins"], "Ties": test["ties"], "Losses": test["n"] - test["wins"],
                      "Exact two-sided sign p": test["p"]})


# ============================================================================
#  Pairwise rank z-statistics (basis of every post-hoc below)
# ============================================================================

def _pairwise_rank_pvalues(
    matrix: pd.DataFrame, *, higher_is_better: bool = True
) -> pd.DataFrame:
    """Unadjusted p-values for all method pairs from the rank statistic
    z = (R_i - R_j) / sqrt(k(k+1)/(6N))  (Demšar §3.2.2; García & Herrera §2).
    """
    N, k = matrix.shape
    R = average_ranks(matrix, higher_is_better=higher_is_better)
    se = math.sqrt(k * (k + 1) / (6.0 * N))
    rows = []
    for m1, m2 in itertools.combinations(R.index, 2):
        z = (R[m1] - R[m2]) / se
        rows.append({"method_1": m1, "method_2": m2, "z": float(z),
                     "p_unadjusted": float(2 * ss.norm.sf(abs(z)))})
    return pd.DataFrame(rows).sort_values("p_unadjusted").reset_index(drop=True)


# ============================================================================
#  Step procedures: one-vs-control APVs
#  (Bonferroni-Dunn per Demšar; Holm/Hochberg/Hommel/Holland/Finner/Rom/Li
#   as in the post-hoc literature extending it)
# ============================================================================

def _control_pvalues(matrix, control, *, higher_is_better=True) -> pd.DataFrame:
    N, k = matrix.shape
    R = average_ranks(matrix, higher_is_better=higher_is_better)
    se = math.sqrt(k * (k + 1) / (6.0 * N))
    rows = []
    for m in R.index:
        if m == control:
            continue
        z = (R[m] - R[control]) / se
        rows.append({"method": m, "z": float(z),
                     "p_unadjusted": float(2 * ss.norm.sf(abs(z)))})
    return pd.DataFrame(rows).sort_values("p_unadjusted").reset_index(drop=True)


def control_apv_table(
    matrix: pd.DataFrame,
    control: str | None = None,
    *,
    higher_is_better: bool = True,
) -> pd.DataFrame:
    """All one-vs-control adjusted p-values. Control defaults to the best-ranked.

    An outcome-selected control gives an exploratory comparison. For planned
    inference, specify a control chosen independently of these outcomes.

    Columns: Bonferroni-Dunn, Holm, Hochberg, Hommel, Holland, Finner, Li.
    """
    R = average_ranks(matrix, higher_is_better=higher_is_better)
    control = control or R.index[0]
    tab = _control_pvalues(matrix, control, higher_is_better=higher_is_better)
    p = tab["p_unadjusted"].to_numpy()
    m = len(p)
    idx = np.arange(1, m + 1)

    tab["bonferroni_dunn"] = np.minimum(p * m, 1.0)
    tab["holm"] = np.minimum.reduce([np.maximum.accumulate((m - idx + 1) * p), np.ones(m)])
    # Hochberg (step-up): APV_i = min_{j>=i} ((m-j+1) p_j), monotone from the back
    hoch = (m - idx + 1) * p
    tab["hochberg"] = np.minimum(np.minimum.accumulate(hoch[::-1])[::-1], 1.0)
    tab["hommel"] = _hommel_apv(p)
    tab["holland"] = np.minimum(np.maximum.accumulate(1 - (1 - p) ** (m - idx + 1)), 1.0)
    tab["finner"] = np.minimum(np.maximum.accumulate(1 - (1 - p) ** (m / idx)), 1.0)
    tab["li"] = p / (p + 1 - p[-1]) if p[-1] < 1 else np.ones(m)
    tab.insert(0, "control", control)
    return tab


def _hommel_apv(p: np.ndarray) -> np.ndarray:
    """Hommel adjusted p-values (Wright 1992 algorithm)."""
    m = len(p)
    q = p.astype(float).copy()
    pa = p.astype(float).copy()
    for mm in range(m, 1, -1):
        i1 = np.arange(m - mm + 1)            # indices 1..m-mm+1 (0-based)
        i2 = np.arange(m - mm + 1, m)         # indices m-mm+2..m (0-based)
        q1 = np.min(mm * p[i2] / np.arange(2, mm + 1)) if len(i2) else np.inf
        q[i1] = np.minimum(mm * p[i1], q1)
        q[i2] = q[m - mm]
        pa = np.maximum(pa, q)
    return np.minimum(pa, 1.0)


# ============================================================================
#  García & Herrera (2008): all-pairwise APVs
# ============================================================================

@cache
def _shaffer_true_counts(k: int) -> frozenset:
    """S(k): possible numbers of simultaneously-true hypotheses among k(k-1)/2
    pairwise hypotheses (García & Herrera 2008, after Shaffer 1986):
    S(k) = U_{j=1..k} { C(j,2) + x : x in S(k-j) },  S(0) = S(1) = {0}.
    """
    if k <= 1:
        return frozenset({0})
    out = set()
    for j in range(1, k + 1):
        cj2 = j * (j - 1) // 2
        for x in _shaffer_true_counts(k - j):
            out.add(cj2 + x)
    return frozenset(out)


def _exhaustive_sets(methods: tuple[str, ...]) -> list[frozenset]:
    """All exhaustive sets of pairwise hypotheses over ``methods``
    (García & Herrera 2008, Appendix: a set of hypotheses is exhaustive iff it
    is exactly the within-group pairs of some partition of the methods).
    """
    @cache
    def parts(items: tuple[str, ...]) -> tuple[frozenset, ...]:
        if len(items) <= 1:
            return (frozenset(),)
        first, rest = items[0], items[1:]
        out = set()
        # choose the block containing `first`
        for r in range(len(rest) + 1):
            for combo in itertools.combinations(rest, r):
                block = (first,) + combo
                block_pairs = frozenset(itertools.combinations(sorted(block), 2))
                remaining = tuple(x for x in rest if x not in combo)
                for sub in parts(remaining):
                    out.add(block_pairs | sub)
        return tuple(out)

    return [e for e in parts(tuple(sorted(methods))) if e]


def pairwise_apv_table(
    matrix: pd.DataFrame,
    *,
    higher_is_better: bool = True,
    bergmann_max_k: int = 8,
) -> pd.DataFrame:
    """All-pairwise comparisons with the García & Herrera (2008) APVs.

    Columns include the studentized-range ``nemenyi``, ``bonferroni``, ``holm``, ``shaffer`` (static),
    ``bergmann_hommel`` (dynamic; only computed when k <= ``bergmann_max_k``
    because it enumerates exhaustive hypothesis sets, which grows
    super-exponentially in k).
    """
    tab = _pairwise_rank_pvalues(matrix, higher_is_better=higher_is_better)
    p = tab["p_unadjusted"].to_numpy()
    m = len(p)
    k = matrix.shape[1]
    idx = np.arange(1, m + 1)

    distances, inverse = np.unique(np.abs(tab["z"].to_numpy()), return_inverse=True)
    tab["nemenyi"] = ss.studentized_range.sf(math.sqrt(2) * distances, k, np.inf)[inverse]
    tab["bonferroni"] = np.minimum(p * m, 1.0)
    tab["holm"] = np.minimum(np.maximum.accumulate((m - idx + 1) * p), 1.0)

    # Shaffer static: t_i = max #hypotheses that can be simultaneously true
    # given i-1 rejections = max{ s in S(k) : s <= m - i + 1 }.
    S = sorted(_shaffer_true_counts(k))
    t = np.array([max(s for s in S if s <= m - i + 1) for i in idx], dtype=float)
    t = np.maximum(t, 1.0)
    tab["shaffer"] = np.minimum(np.maximum.accumulate(t * p), 1.0)

    if k <= bergmann_max_k:
        # APV_h = max{ |I| * min_{j in I} p_j : I exhaustive, h in I }
        # (Garcia & Herrera 2008, Sec. 2.3 + Appendix). Hypotheses are stored
        # as sorted 2-tuples inside each exhaustive set.
        hyp_p = {tuple(sorted((r.method_1, r.method_2))): r.p_unadjusted
                 for r in tab.itertuples()}
        exhaustive = _exhaustive_sets(tuple(matrix.columns))
        ex_stats = [(group, len(group) * min(hyp_p[h] for h in group)) for group in exhaustive]
        bh = []
        for r in tab.itertuples():
            h = tuple(sorted((r.method_1, r.method_2)))
            v = max((val for group, val in ex_stats if h in group), default=r.p_unadjusted)
            bh.append(min(v, 1.0))
        tab["bergmann_hommel"] = bh
    else:
        tab["bergmann_hommel"] = np.nan
        print(f"[stat] Bergmann-Hommel skipped (k={k} > {bergmann_max_k}; "
              f"exhaustive-set enumeration infeasible) -- use Shaffer instead.")
    return tab


# ============================================================================
#  Win / loss / tie + PAMA
# ============================================================================

def win_loss_tie(matrix: pd.DataFrame, *, higher_is_better: bool = True) -> pd.DataFrame:
    """Pairwise matrix: entry (i, j) = #datasets where method i beats j."""
    cols = list(matrix.columns)
    sign = 1 if higher_is_better else -1
    out = pd.DataFrame(0, index=cols, columns=cols, dtype=int)
    for m1, m2 in itertools.permutations(cols, 2):
        out.loc[m1, m2] = int((sign * (matrix[m1] - matrix[m2]) > 0).sum())
    return out


def wlt_summary(matrix: pd.DataFrame, *, higher_is_better: bool = True) -> pd.DataFrame:
    """Per-method total wins / losses / ties across all pairwise duels."""
    W = win_loss_tie(matrix, higher_is_better=higher_is_better)
    n_duels = (matrix.shape[1] - 1) * matrix.shape[0]
    wins = W.sum(axis=1)
    losses = W.sum(axis=0)
    ties = n_duels - wins - losses
    return (pd.DataFrame({"wins": wins, "losses": losses, "ties": ties})
            .sort_values("wins", ascending=False))


def percent_of_max(matrix: pd.DataFrame, *, higher_is_better: bool = True,
                   p_threshold: float = 0.95) -> pd.DataFrame:
    """Percentage of maximum performance (NOT PAMA -- see :func:`pama_fold_level`).

    Per dataset, the % of the best method's metric a method achieves, averaged
    over datasets; plus the share of datasets where the method reaches
    ``p_threshold`` (e.g. 95%) of the best ("P95").
    """
    if (matrix.max(axis=1) <= 0).any() or (not higher_is_better and (matrix <= 0).any().any()):
        raise ValueError("A percentage of the best score needs a positive denominator.")
    if higher_is_better:
        frac = matrix.div(matrix.max(axis=1), axis=0)
    else:
        frac = pd.DataFrame(
            matrix.min(axis=1).to_numpy()[:, None] / matrix.to_numpy(),
            index=matrix.index, columns=matrix.columns,
        )
    return (pd.DataFrame({
        "PctOfMax_%": 100 * frac.mean(axis=0),
        f"P{int(p_threshold*100)}_%": 100 * (frac >= p_threshold).mean(axis=0),
    }).sort_values("PctOfMax_%", ascending=False))


def pama_fold_level(
    per_fold_df: pd.DataFrame,
    metric: str,
    *,
    higher_is_better: bool = True,
    panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Share of wins across matched dataset–fold cells, splitting first-place ties.

    This is a fold-level variant of the dataset win share in Fernández-Delgado
    et al. (2014, §3.2). The folds are descriptive, correlated observations.

    ``per_fold_df`` is the per-fold summary CSV (columns ``dataset``,
    ``method``, ``fold_id``, ``metric.<metric>``). Only (dataset, fold) cells
    with scores for every method in the rank-test roster are counted. The
    default roster includes methods observed on every dataset. Each of k
    methods tied for first receives 1/k of the fold's win. Scores within
    one floating-point step of the leader are treated as tied. When given,
    ``panel`` specifies the dataset index and method columns for the comparison.

    Returns a DataFrame with ``wins``, ``n_folds`` and ``PAMA_%`` per method.
    """
    return _pama_table(_fold_winners(per_fold_df, metric, higher_is_better, panel))


def _fold_winners(per_fold_df, metric, higher_is_better, panel=None) -> pd.DataFrame:
    col = next((c for c in (f"metric.{metric}", metric) if c in per_fold_df.columns), None)
    if col is None:
        raise KeyError(f"No fold-level column for {metric!r}")
    fold_key = "fold_id" if "fold_id" in per_fold_df else "fold"
    if panel is not None:
        per_fold_df = per_fold_df.loc[per_fold_df["dataset"].isin(panel.index)
                                      & per_fold_df["method"].isin(panel.columns)]
    piv = per_fold_df.pivot_table(index=["dataset", fold_key], columns="method",
                                  values=col, aggfunc="mean")
    if panel is None:
        # Match the rank-test roster before matching folds. An unfinished method on
        # one dataset must not shrink the test panel for every other method.
        complete = piv.notna().groupby(level="dataset").any().all(axis=0)
        piv = piv.loc[:, complete]
    else:
        piv = piv.reindex(columns=panel.columns)
    piv = piv.dropna(axis=0, how="any")  # complete fold observations only
    best = piv.max(axis=1) if higher_is_better else piv.min(axis=1)
    # A perfect AUC can be stored as 1 or the adjacent float just below it.
    # Limit the allowance to one representable step, never rounded display values.
    boundary = np.nextafter(best, -np.inf if higher_is_better else np.inf)
    return piv.ge(boundary, axis=0) if higher_is_better else piv.le(boundary, axis=0)


def _pama_table(winners: pd.DataFrame) -> pd.DataFrame:
    if winners.empty:
        return pd.DataFrame(columns=["wins", "n_folds", "PAMA_%"]).rename_axis("method")
    credits = winners.div(winners.sum(axis=1), axis=0)
    wins = credits.apply(math.fsum)
    return pd.DataFrame({
        "wins": wins,
        "n_folds": len(winners),
        "PAMA_%": 100.0 * wins / len(winners),
    }).sort_values("PAMA_%", ascending=False, kind="stable")


def _win_label(wins: float) -> str:
    """Display integer totals without decimals and fractional totals to two places."""
    return f"{wins:.2f}".rstrip("0").rstrip(".")


def fold_win_summary(table: pd.DataFrame) -> str:
    """Describe the observed leaders on the same roster used to rank the methods."""
    if table.empty:
        return "No matched folds are available for this comparison."
    wins = table["wins"].max()
    folds = int(table["n_folds"].iloc[0])
    leaders = [_display_name(m) for m in table.index[table["wins"].eq(wins)]]
    each = " each" if len(leaders) > 1 else ""
    return (f"{' and '.join(leaders)}{each} earned {_win_label(wins)} of {folds} fold wins "
            f"({100 * wins / folds:.1f}%) in the {len(table)}-method comparison.")


# ============================================================================
#  Pairwise Wilcoxon signed-rank tests with Holm correction (benchmark-paper
#  methodology: Wilcoxon over datasets per pair, Holm step-down over ALL pairs,
#  reported as a Win/Loss matrix with significance asterisks)
# ============================================================================

def wilcoxon_holm_pairwise(
    matrix: pd.DataFrame,
    *,
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """All-pairs Wilcoxon signed-rank tests + Holm step-down adjustment.

    For every method pair the null is that the distribution of paired
    differences is symmetric about zero. Zero differences use zsplit. Holm's
    correction is applied over ALL k(k-1)/2 pairs. Returns one row per pair:
    wins/losses/ties (from ``higher_is_better`` direction), ``p_unadjusted``,
    ``p_holm`` and ``significant`` (p_holm <= alpha).
    """
    sign = 1.0 if higher_is_better else -1.0
    rows = []
    for m1, m2 in itertools.combinations(matrix.columns, 2):
        a, b = matrix[m1].to_numpy(float), matrix[m2].to_numpy(float)
        d = sign * (a - b)
        if np.all(d == 0):
            p = 1.0
        else:
            p = float(ss.wilcoxon(a, b, zero_method="zsplit",
                                  alternative="two-sided").pvalue)
        rows.append({"method_1": m1, "method_2": m2,
                     "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                     "ties": int((d == 0).sum()), "p_unadjusted": p})
    tab = pd.DataFrame(rows).sort_values("p_unadjusted").reset_index(drop=True)
    p = tab["p_unadjusted"].to_numpy()
    m = len(p)
    idx = np.arange(1, m + 1)
    tab["p_holm"] = np.minimum(np.maximum.accumulate((m - idx + 1) * p), 1.0)
    tab["significant"] = tab["p_holm"] <= alpha
    return tab


def ttest_holm_pairwise(
    matrix: pd.DataFrame,
    *,
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """All-pairs PAIRED Student's t-test + Holm step-down adjustment.

    The parametric companion to :func:`wilcoxon_holm_pairwise`: each pair's
    per-dataset performance differences are compared with a paired t-test
    (assumes roughly normal differences), and the p-values are Holm-corrected
    over all k(k-1)/2 pairs to control the family-wise error. This t-test +
    Holm procedure is the one adopted by several recent tabular-ML benchmarks
    (e.g. Ye et al., 2024; Liu et al., 2024). Returns one row per pair with
    wins/losses, ``mean_diff``, ``t_stat``, ``p_unadjusted``, ``p_holm`` and
    ``significant``.
    """
    sign = 1.0 if higher_is_better else -1.0
    rows = []
    for m1, m2 in itertools.combinations(matrix.columns, 2):
        a, b = matrix[m1].to_numpy(float), matrix[m2].to_numpy(float)
        d = sign * (a - b)
        if np.all(d == 0):
            t_stat, p = 0.0, 1.0
        elif np.ptp(d) == 0:
            t_stat, p = float(np.copysign(np.inf, a[0] - b[0])), 0.0
        else:
            res = ss.ttest_rel(a, b)
            t_stat, p = float(res.statistic), float(res.pvalue)
        rows.append({"method_1": m1, "method_2": m2,
                     "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                     "mean_diff": float(np.mean(a - b)), "t_stat": t_stat,
                     "p_unadjusted": p})
    tab = pd.DataFrame(rows).sort_values("p_unadjusted").reset_index(drop=True)
    p = tab["p_unadjusted"].to_numpy()
    m = len(p)
    idx = np.arange(1, m + 1)
    tab["p_holm"] = np.minimum(np.maximum.accumulate((m - idx + 1) * p), 1.0)
    tab["significant"] = tab["p_holm"] <= alpha
    return tab


# ============================================================================
#  Plots
# ============================================================================

def plot_cd_diagram(
    ranks: pd.Series,
    cd: float,
    *,
    title: str = "Critical difference diagram",
    out_path: Path | None = None,
    compact: bool = False,
):
    """Demšar-style critical difference diagram.

    Layout (top to bottom): CD ruler, the rank axis (rank 1 = best, on the
    LEFT), a dedicated band with one row per clique bar (methods whose rank
    difference is below ``cd``), then the method labels -- best half on the
    left margin, worst half on the right, each label on its OWN row so the
    connector lines never overlap.
    """
    ranks = ranks.sort_values()
    k = len(ranks)
    vals = ranks.to_numpy()

    # ---- cliques: maximal intervals of methods within CD of each other ----
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] <= cd:
            j += 1
        if j > i:
            cliques.append((i, j))
    cliques = [c for c in cliques
               if not any(o[0] <= c[0] and c[1] <= o[1] and o != c for o in cliques)]
    n_cl = len(cliques)

    # ---- geometry (data units on the y axis are inches) ----
    # Demšar's convention: the axis runs over all attainable ranks 1..k.
    lo, hi = 1, max(k, 2)
    span = hi - lo
    half = math.ceil(k / 2)                  # labels per side
    row_h = (0.22 if compact else 0.25) if k > 8 else (0.24 if compact else 0.30)
    cl_h = 0.11 if compact else 0.13         # gap between clique bars
    axis_y = 0.0
    clique_top = axis_y - (0.18 if compact else 0.22)
    label_top = clique_top - max(n_cl - 1, 0) * cl_h - (0.24 if compact else 0.30)
    y_bottom = label_top - (half - 1) * row_h - (0.12 if compact else 0.15)
    y_top = axis_y + (0.72 if compact else 0.85)
    fig_w = 5.6 if compact else 7.4
    axis_w = (3.4 if k > 8 else 2.4) if compact else (3.4 if k > 8 else 2.6)
    margin = span * (fig_w - axis_w) / 2 / axis_w   # x room for the labels
    fig_h = y_top - y_bottom
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(lo - margin, hi + margin)
    ax.set_ylim(y_bottom, y_top)
    ax.axis("off")

    # ---- rank axis + ticks ----
    if span <= 10:
        major = list(range(lo, hi + 1))
    else:
        major = [lo, *range(5, hi + 1, 5)]
        if hi - major[-1] >= 2:
            major.append(hi)
    ax.plot([lo, hi], [axis_y, axis_y], c="black", lw=1.1)
    for t in range(lo, hi + 1):
        size = 0.08 if t in major else 0.04
        ax.plot([t, t], [axis_y, axis_y + size], c="black", lw=1.0 if t in major else 0.6)
    for t in major:
        ax.text(t, axis_y + 0.11, str(t), ha="center", va="bottom", fontsize=9)
    ax.text(lo - 0.02 * span, axis_y + 0.03, "Mean rank", ha="right", va="bottom",
            fontsize=8.5, color="0.35", style="italic")

    # ---- CD ruler (above the axis, anchored at the left end) ----
    ruler_y = axis_y + 0.50
    ax.plot([lo, lo + cd], [ruler_y, ruler_y], lw=1.4, c="black")
    for xx in (lo, lo + cd):
        ax.plot([xx, xx], [ruler_y - 0.04, ruler_y + 0.04], lw=1.4, c="black")
    ax.text(lo + cd / 2, ruler_y + 0.06, f"CD = {cd:.2f}",
            ha="center", va="bottom", fontsize=9)

    # ---- clique bars: one row each, just below the axis ----
    pad = 0.012 * span
    for h, (i, j) in enumerate(cliques):
        y = clique_top - h * cl_h
        ax.plot([vals[i] - pad, vals[j] + pad], [y, y],
                c="#3a3a3a", lw=2.2, solid_capstyle="round", zorder=3)

    # ---- labels: best half left, worst half right; one row per label ----
    # The connector ends exactly at the text anchor and the text grows AWAY
    # from the plot (left labels right-aligned, right labels left-aligned), so
    # a name can never cross its own connector line. bbox_inches="tight" on the
    # save captures any name that extends past the axes.
    fnd = _foundation_methods()
    x_left = lo - 0.06 * span - 0.15
    x_right = hi + 0.06 * span + 0.15
    for i, (name, r) in enumerate(ranks.items()):
        left_side = i < half
        row = i if left_side else (k - 1 - i)        # best/worst closest to top
        y = label_top - row * row_h
        anchor = x_left if left_side else x_right
        ax.plot([r, r], [axis_y, y], c="0.45", lw=0.6, zorder=1)        # stem
        ax.plot([r, anchor], [y, y], c="0.45", lw=0.6, zorder=1)        # connector to anchor
        ax.text(anchor + (-0.012 * span if left_side else 0.012 * span), y,
                f"{_display_name(name)} ({r:.2f})",
                ha="right" if left_side else "left", va="center",
                fontsize=9.5 if k > 8 else 10, color=FOUNDATION_LABEL_COLOR if name in fnd else "black",
                fontweight="bold" if name in fnd else "normal")

    fig.suptitle(title, fontweight="bold", fontsize=12.5, y=1.0, va="bottom")
    return _finish(fig, out_path)


def plot_significance_matrix(
    apv_table: pd.DataFrame,
    methods: Sequence[str],
    *,
    procedure: str = "shaffer",
    alpha: float = 0.05,
    order: Sequence[str] | None = None,
    title: str | None = None,
    out_path: Path | None = None,
):
    """Plot all adjusted mean-rank p-values in the requested method order."""
    methods = list(order) if order is not None else list(methods)
    geo = _matrix_geometry(len(methods), n_chars=7, cbar=True,
                           label_chars=_longest_label(methods))
    fig, ax = plt.subplots(figsize=geo["figsize"])
    _adjusted_p_heatmap(ax, apv_table, methods, procedure, alpha,
                        title, geo["title_fs"], geo["tick_fs"], square=False)
    return _finish(fig, out_path)


def _adjusted_p_heatmap(ax, apv_table, methods, procedure, alpha, title,
                        title_fs, tick_fs, *, square, annotate=True):
    import seaborn as sns
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.textpath import TextToPath
    from seaborn.utils import relative_luminance

    p = pd.DataFrame(np.nan, index=methods, columns=methods)
    for row in apv_table.itertuples():
        if row.method_1 in p.index and row.method_2 in p.columns:
            value = getattr(row, procedure)
            p.loc[row.method_1, row.method_2] = value
            p.loc[row.method_2, row.method_1] = value
    dense = len(methods) >= 12

    def format_p(value):
        if pd.isna(value):
            return ""
        if value == 1:
            return "1"
        number = "<0.001" if value < .001 else f"{value:.3f}"
        return number.replace("0.", ".") if dense else number

    ax.set_facecolor("#e6e6e6")
    sns.heatmap(p, annot=p.map(format_p) if annotate else False, fmt="", cmap="RdYlGn_r",
                norm=TwoSlopeNorm(vmin=0, vcenter=alpha, vmax=1), linewidths=.5, linecolor="white",
                square=square, xticklabels=True, yticklabels=True,
                cbar_kws={"label": "Adjusted p-value", "ticks": [0, alpha, .5, 1], **MATRIX_CBAR_KW},
                ax=ax)
    procedure_label = procedure.replace("_", "–").title()
    ax.set_title(title or f"{procedure_label}-adjusted mean-rank p-values\n"
                 f"Bold values indicate adjusted p ≤ {alpha:g}",
                 fontsize=title_fs, fontweight="bold", pad=10)
    _style_matrix_ticks(ax, tick_fs)
    ax.grid(False)
    fig = ax.figure
    fig.tight_layout()
    if not ax.texts:
        return

    # Fit the type to the final tiles, after the colour bar and method names take their space.
    cell_w, cell_h = ax.get_position().size * fig.get_size_inches() * 72 / len(methods)
    luminance = relative_luminance(ax.collections[0].get_facecolors()).reshape(p.shape)
    glyphs = TextToPath()
    widths = {}
    for label in ax.texts:
        col, row = map(int, label.get_position())
        weight = "bold" if p.iat[row, col] <= alpha else "normal"
        label.set_fontweight(weight)
        # Pick the higher-contrast ink on each tile.
        label.set_color("black" if luminance[row, col] > .179 else "white")
        key = (label.get_text(), weight)
        if key not in widths:
            font = label.get_fontproperties().copy()
            font.set_size(1)
            widths[key] = glyphs.get_text_width_height_descent(key[0], font, False)[0]

    # A rare '<.001' label can use a slightly smaller size without shrinking a whole dense grid.
    ordinary = [w for (s, _), w in widths.items() if not (dense and s.startswith("<"))]
    size = min(24, .62 * cell_h, .90 * cell_w / max(ordinary or widths.values()))
    for label in ax.texts:
        width = widths[label.get_text(), label.get_fontweight()]
        label.set_fontsize(min(size, .90 * cell_w / width))


def plot_win_loss_matrix(
    matrix: pd.DataFrame,
    *,
    higher_is_better: bool = True,
    title: str = "Pairwise wins (row beats column)",
    out_path: Path | None = None,
):
    import seaborn as sns
    W = win_loss_tie(matrix, higher_is_better=higher_is_better)
    order = wlt_summary(matrix, higher_is_better=higher_is_better).index
    W = W.loc[order, order]
    k = len(order)
    # A4-true sizing; win counts are at most 2 digits.
    geo = _matrix_geometry(k, n_chars=2, cbar=True, label_chars=_longest_label(order))
    fig, ax = plt.subplots(figsize=geo["figsize"])
    sns.heatmap(W, annot=True, fmt="d", cmap="Blues", linewidths=0.5,
                annot_kws={"fontsize": geo["annot_fs"]},
                xticklabels=True, yticklabels=True,
                cbar_kws={"label": "Datasets won", **MATRIX_CBAR_KW}, ax=ax)
    ax.set_title(title, fontweight="bold", fontsize=geo["title_fs"])
    ax.tick_params(labelsize=geo["tick_fs"])
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(45)
        lbl.set_horizontalalignment("right")
    _color_foundation_ticks(ax, axis="x")
    _color_foundation_ticks(ax, axis="y")
    fig.tight_layout()
    return _finish(fig, out_path)


def plot_percent_of_max_bars(
    matrix: pd.DataFrame,
    *,
    higher_is_better: bool = True,
    metric_name: str = "",
    out_path: Path | None = None,
):
    """Bars of the percentage-of-maximum-performance summary (NOT PAMA)."""
    t = percent_of_max(matrix, higher_is_better=higher_is_better)
    nm = _pretty_metric(metric_name)
    n = len(t)
    # Same look as the experiment bar plots: best-first (top), bars coloured by
    # MODEL CLASS + black border (the percentage is printed on every bar, so a
    # value gradient would be redundant). Data reversed for barh so index[0]
    # sits on top; colours reversed with it to stay aligned.
    colors = method_class_colors(t.index)[::-1]
    fig, ax = plt.subplots(figsize=_hbar_figsize(n))
    ax.set_axisbelow(True)
    ax.barh(t.index[::-1], t["PctOfMax_%"][::-1], color=colors,
            edgecolor="black", linewidth=EDGE_LW, zorder=3)
    ax.set_xlabel(f"Mean % of best-per-dataset {nm}".strip(),
                  fontsize=LABEL_FS, fontweight="bold")
    ax.set_xlim(max(0.0, t["PctOfMax_%"].min() - 5), 104)
    ax.set_title(f"Percentage of maximum performance ({nm})"
                 if nm else "Percentage of maximum performance",
                 fontweight="bold", fontsize=TITLE_FS)
    ax.tick_params(labelsize=TICK_FS)
    _color_foundation_ticks(ax, axis="y")     # foundation names in crimson
    for y, v in enumerate(t["PctOfMax_%"][::-1]):
        ax.text(v + 0.4, y, f"{v:.1f}", va="center", fontsize=VALUE_FS,
                fontweight="bold", color="0.15")
    method_class_legend(ax, t.index)      # centred strip above; bar colour = model class
    fig.tight_layout()
    return _finish(fig, out_path)


def plot_pama_bars(
    per_fold_df: pd.DataFrame,
    metric: str,
    *,
    higher_is_better: bool = True,
    metric_name: str = "",
    foundation_methods: Sequence[str] | None = None,
    min_wins: int = 1,
    panel: pd.DataFrame | None = None,
    figsize: tuple[float, float] | None = None,
    out_path: Path | None = None,
):
    """Show every positive credit by default, including fractional wins below one.

    The two-win view filters on credited wins. The TFM total always uses
    the complete comparison roster, including methods hidden by the filter.
    """
    winners = _fold_winners(per_fold_df, metric, higher_is_better, panel)
    full = _pama_table(winners)
    n_folds = int(full["n_folds"].iloc[0]) if len(full) else 0
    t = full[full["wins"] >= min_wins] if min_wins > 1 else full[full["wins"] > 0]
    if t.empty:
        return None
    fm = set(foundation_methods or [])
    n = len(t)
    # Same look as the experiment bar plots: best-first (top), bars coloured by
    # MODEL CLASS + black border (the percentage is printed on every bar, so a
    # value gradient would be redundant ink). Foundation models are ALSO flagged
    # by their crimson NAME, as in every other figure. Data is reversed for barh
    # so index[0] sits on top; colours reversed with it to stay aligned.
    colors = method_class_colors(t.index)[::-1]
    fig, ax = plt.subplots(figsize=figsize or _hbar_figsize(n))
    ax.set_axisbelow(True)
    ax.barh(t.index[::-1], t["PAMA_%"][::-1], color=colors,
            edgecolor="black", linewidth=EDGE_LW, zorder=3)
    nm = _pretty_metric(metric_name or metric)
    n_datasets = winners.index.get_level_values("dataset").nunique()
    thresh = f" · ≥{min_wins} credited wins" if min_wins > 1 else ""
    ax.set_xlabel("Share of fold wins (%)",
                  fontsize=LABEL_FS, fontweight="bold")
    ax.set_title(f"{nm} leaders · {len(full)} methods on {n_datasets} datasets{thresh}",
                 fontweight="bold", fontsize=TITLE_FS)
    # Shares are often far below 100%. End the axis where the longest label fits.
    limit = min(100, 10 * int(np.ceil(t["PAMA_%"].max() * 1.35 / 10)))
    ax.set_xlim(0, limit)
    for y, (v, w) in enumerate(zip(t["PAMA_%"][::-1], t["wins"][::-1], strict=False)):
        inside = v > 82
        ax.text(v - .01 * limit if inside else v + .01 * limit, y, f"{v:.1f}%  ({_win_label(w)})", va="center",
                ha="right" if inside else "left", fontsize=VALUE_FS, fontweight="bold",
                color="white" if inside and np.mean(matplotlib.colors.to_rgb(colors[y])) < .55 else "0.15")
    ax.tick_params(labelsize=TICK_FS)
    # Foundation-model names in the shared crimson, like every other figure.
    _color_foundation_ticks(ax, axis="y")
    method_class_legend(ax, t.index)      # centred strip above; bar colour = model class
    if fm:
        group_wins = math.fsum(full.loc[full.index.isin(fm), "wins"])
        # Leave space for the badge if one long bar fills the bottom row.
        if t["PAMA_%"].iloc[-1] > limit / 2:
            ax.set_ylim(-1.6, n - .5)
        ax.text(.975, .08, f"TFMs combined  {100 * group_wins / n_folds:.1f}%",
                transform=ax.transAxes, ha="right", va="bottom", zorder=5,
                fontsize=NOTE_FS, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=.35", facecolor=FOUNDATION_LABEL_COLOR, edgecolor="none"))
    fig.tight_layout()
    return _finish(fig, out_path)


def pairwise_win_percentages(matrix: pd.DataFrame, *, higher_is_better: bool = True) -> pd.DataFrame:
    """Percentage of matched datasets on which the row method strictly beats the column method."""
    finite = matrix.replace([np.inf, -np.inf], np.nan)
    observed = finite.notna().astype(int)
    matched = observed.T.dot(observed)
    wins = win_loss_tie(finite, higher_is_better=higher_is_better)
    percentages = wins.mul(100).div(matched.where(matched.gt(0)))
    return percentages.mask(np.eye(len(percentages), dtype=bool))


def plot_win_percentage_matrix(
    matrix: pd.DataFrame,
    *,
    higher_is_better: bool = True,
    metric_name: str = "",
    compact: bool = False,
    out_path: Path | None = None,
):
    """Show whole-number strict win percentages on a fixed 0–100 colour scale."""
    import seaborn as sns

    order = average_ranks(matrix, higher_is_better=higher_is_better).index
    shares = pairwise_win_percentages(matrix, higher_is_better=higher_is_better).loc[order, order]
    if compact:
        figsize, tick_fs, annot_fs, _, title_fs = _matrix_layout(len(order))
    else:
        geo = _matrix_geometry(len(order), n_chars=3, cbar=False, label_chars=_longest_label(order))
        figsize, tick_fs, annot_fs, title_fs = (geo[k] for k in ("figsize", "tick_fs", "annot_fs", "title_fs"))
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("#e6e6e6")
    sns.heatmap(shares, vmin=0, vmax=100, cmap="RdYlGn", annot=True, fmt=".0f",
                cbar=False, square=compact, linewidths=.4, linecolor="white",
                xticklabels=True, yticklabels=True, annot_kws={"fontsize": annot_fs}, ax=ax)
    metric = f" · {_pretty_metric(metric_name)}" if metric_name else ""
    ax.set_title(f"Row method wins (% of datasets){metric}", fontsize=title_fs,
                 fontweight="bold", pad=10)
    _style_matrix_ticks(ax, tick_fs)
    ax.grid(False)
    fig.tight_layout()
    return _finish(fig, out_path)


def plot_wilcoxon_wl_matrix(
    matrix: pd.DataFrame,
    *,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    metric_name: str = "",
    out_path: Path | None = None,
):
    """Draw the descriptive dataset win matrix using the original plotting interface."""
    return plot_win_percentage_matrix(matrix, higher_is_better=higher_is_better,
                                      metric_name=metric_name, out_path=out_path)


def _matrix_layout(k: int):
    """Adaptive sizing for a SMALL k x k method-pair heatmap (the family/champion
    notebooks), so the cells stay square and the labels never collide. Returns
    ``(figsize, tick_fs, annot_fs, show_annot, title_fs)``."""
    side = max(6.0, min(0.46 * k + 3.0, 22.0))          # square plotting area (inches)
    tick_fs = int(max(7, min(13, 230 / max(k, 1))))     # k=4->13, 20->11, 30->7
    # Big in-cell numbers when there are few methods (family matrices have roomy
    # cells); shrink only once the grid gets dense.
    annot_fs = int(max(8, min(16, 220 / max(k, 1))))    # k=4->16, 12->16, 18->12
    show_annot = k <= 16                                # past this, per-cell text is illegible
    title_fs = TITLE_FS if k <= 12 else 14
    return (side + 2.5, side), tick_fs, annot_fs, show_annot, title_fs


def _style_matrix_ticks(ax, tick_fs: int) -> None:
    """Map ticks to display names + crimson foundation names, then force the
    orientation EXPLICITLY -- diagonal (45 deg) on the x axis, horizontal on the
    y axis -- so it renders identically regardless of the installed seaborn
    version (some versions default heatmap y-labels to vertical)."""
    _color_foundation_ticks(ax, axis="x")
    _color_foundation_ticks(ax, axis="y")
    ax.tick_params(labelsize=tick_fs)
    for lbl in ax.get_xticklabels():            # horizontal axis: diagonal labels
        lbl.set_rotation(45)
        lbl.set_horizontalalignment("right")
        lbl.set_rotation_mode("anchor")
    for lbl in ax.get_yticklabels():            # vertical axis: horizontal labels
        lbl.set_rotation(0)
        lbl.set_horizontalalignment("right")
        lbl.set_verticalalignment("center")
    ax.set_xlabel("")
    ax.set_ylabel("")


def plot_significance_matrix_compact(
    apv_table: pd.DataFrame,
    methods: Sequence[str],
    *,
    procedure: str = "shaffer",
    alpha: float = 0.05,
    order: Sequence[str] | None = None,
    title: str | None = None,
    out_path: Path | None = None,
):
    """Plot adjusted mean-rank p-values for a small panel using square cells."""
    methods = list(order) if order is not None else list(methods)
    figsize, tick_fs, _, show_annot, title_fs = _matrix_layout(len(methods))
    fig, ax = plt.subplots(figsize=figsize)
    _adjusted_p_heatmap(ax, apv_table, methods, procedure, alpha,
                        title, title_fs, tick_fs, square=True, annotate=show_annot)
    return _finish(fig, out_path)


def plot_wilcoxon_wl_matrix_compact(
    matrix: pd.DataFrame,
    *,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    metric_name: str = "",
    out_path: Path | None = None,
):
    """Draw the family win matrix using the original compact plotting interface."""
    return plot_win_percentage_matrix(matrix, higher_is_better=higher_is_better,
                                      metric_name=metric_name, compact=True, out_path=out_path)


def _paired_result_line(row, matrix):
    a, b = row.method_1, row.method_2
    ties = len(matrix) - row.wins - row.losses
    if hasattr(row, "mean_diff"):
        effect = f"mean difference {row.mean_diff:+.4g}"
    else:
        diff = matrix[a] - matrix[b]
        effect = f"mean difference {diff.mean():+.4g}, median {diff.median():+.4g}"
    return (f"{_display_name(a)} vs {_display_name(b)} "
            f"(first method W/L/T {row.wins}/{row.losses}/{ties}, "
            f"{effect}, Holm p = {row.p_holm:.3g})")


def significant_pairs_text(
    matrix: pd.DataFrame,
    *,
    test: str = "wilcoxon",
    higher_is_better: bool = True,
    alpha: float = 0.05,
    metric_name: str = "",
    results: pd.DataFrame | None = None,
) -> str:
    """Plain-text list of the method pairs whose performance differs
    significantly, Holm-corrected over all pairs. ``test`` selects the pairwise
    test: ``"wilcoxon"`` (signed-rank, non-parametric -- default) or ``"ttest"``
    (paired Student's t-test). Printed as its own section so the W/L matrix
    stays uncluttered."""
    if test not in {"wilcoxon", "ttest"}:
        raise ValueError(f"Unknown paired test {test!r}")
    runner = ttest_holm_pairwise if test == "ttest" else wilcoxon_holm_pairwise
    label = "paired t-test" if test == "ttest" else "Wilcoxon signed-rank"
    tab = results if results is not None else runner(matrix, higher_is_better=higher_is_better, alpha=alpha)
    sig = tab[tab["p_holm"].le(alpha)]
    nm = _pretty_metric(metric_name) or "metric"
    lines = [f"Significant pairwise differences in {nm} "
             f"({label}, Holm-corrected, alpha = {alpha}):",
             f"  {int(sig.shape[0])} of {len(tab)} pairs significant.", ""]
    if sig.empty:
        lines.append("  (none reach significance after Holm correction)")
    else:
        lines.extend("  " + _paired_result_line(r, matrix)
                     for r in sig.sort_values("p_holm").itertuples())
    text = "\n".join(lines)
    print(text)
    return text


def statistical_report(
    df: pd.DataFrame,
    per_fold_df: pd.DataFrame,
    *,
    metric: str,
    task_name: str = "",
    higher_is_better: bool = True,
    focus: Sequence[str] | None = None,
    control: str | None = None,
    alpha: float = 0.05,
    datasets: Sequence[str] | None = None,
) -> str:
    """Summarize ranks, omnibus tests and pairwise comparisons across datasets."""
    matrix = metric_matrix(df, metric, datasets=datasets, expected_folds=5)
    # Means can conceal missing scores. Check the five distinct observations
    # for the actual metric before running tests on the selected panel.
    col = next((c for c in (f"metric.{metric}", metric) if c in per_fold_df), None)
    fold_key = "fold_id" if "fold_id" in per_fold_df else "fold"
    if col is not None and fold_key in per_fold_df:
        rows = per_fold_df.loc[per_fold_df["dataset"].isin(matrix.index)
                               & per_fold_df["method"].isin(matrix.columns)]
        counts = rows.assign(valid=np.isfinite(rows[col])).groupby(["dataset", "method"])
        required = pd.MultiIndex.from_product([matrix.index, matrix.columns])
        if not (counts.size().reindex(required).eq(5).all()
                and counts[fold_key].nunique().reindex(required).eq(5).all()
                and counts["valid"].sum().reindex(required).eq(5).all()):
            raise ValueError(f"{metric} rank tests require five complete folds per dataset and method.")
    k, N = matrix.shape[1], matrix.shape[0]
    pm = _pretty_metric(metric)
    direction = "higher is better" if higher_is_better else "lower is better"
    out: list[str] = []
    rule = "=" * 78
    out += [rule,
            f"STATISTICAL SUMMARY — {task_name} {pm}  "
            f"({N} datasets x {k} methods; {direction}; alpha = {alpha})",
            rule]

    try:
        pama = pama_fold_level(per_fold_df, metric, higher_is_better=higher_is_better, panel=matrix)
        out.append("\n[1] Fold-level win share for the rank-test roster "
                   "(one win per fold, split equally among tied leaders):")
        out.append("      " + fold_win_summary(pama))
        for m, r in pama.head(15).iterrows():
            out.append(f"      {m:20s} {r['PAMA_%']:5.1f}%   ({_win_label(r['wins'])}/{int(r['n_folds'])})")
    except Exception as exc:  # noqa: BLE001
        out.append(f"\n[1] PAMA — unavailable ({exc})")

    ranks = average_ranks(matrix, higher_is_better=higher_is_better)
    out.append("\n[2] Average ranks across datasets (1 = best, lower is better):")
    out += [f"      {m:20s} {v:5.2f}" for m, v in ranks.items()]

    f = friedman_test(matrix, higher_is_better=higher_is_better)
    verdict = "REJECT H0 -> methods differ" if f["p_iman_davenport"] <= alpha else "cannot reject H0"
    out.append(f"\n[3] Friedman omnibus (Iman-Davenport): F({k-1}, {(k-1)*(N-1)}) = {f['iman_davenport_F']:.3f}, "
               f"p = {f['p_iman_davenport']:.3g}  ->  {verdict}.")
    fa = friedman_aligned_ranks_test(matrix, higher_is_better=higher_is_better)
    qu = quade_test(matrix, higher_is_better=higher_is_better)
    out.append(f"[4] Omnibus sensitivity analyses: Friedman Aligned Ranks "
               f"chi2 = {fa['aligned_ranks_chi2']:.2f}, p = {fa['p']:.3g};  "
               f"Quade F = {qu['quade_F']:.3f}, p = {qu['p']:.3g}.")
    cd = nemenyi_cd(k, N, alpha)
    out.append(f"[5] Nemenyi critical difference (alpha = {alpha}): CD = {cd:.3f} "
               f"(two methods differ significantly iff their mean ranks differ by more than CD).")

    for tag, label, runner in (("6a", "Wilcoxon signed-rank", wilcoxon_holm_pairwise),
                               ("6b", "paired Student t-test", ttest_holm_pairwise)):
        tab = runner(matrix, higher_is_better=higher_is_better, alpha=alpha)
        sig = tab[tab["significant"]]
        out.append(f"\n[{tag}] Significant pairwise differences — {label} "
                   f"(Holm-corrected, alpha = {alpha}): {len(sig)} of {len(tab)} pairs.")
        out.extend("      " + _paired_result_line(r, matrix)
                   for r in sig.sort_values("p_holm").itertuples())

    try:
        apv = pairwise_apv_table(matrix, higher_is_better=higher_is_better)
        out.append("\n[7] All-pairwise adjusted p-values (García & Herrera) — "
                   "significant pairs per procedure:")
        for col in ("nemenyi", "holm", "shaffer", "bergmann_hommel"):
            if col in apv.columns and apv[col].notna().any():
                out.append(f"      {col:18s}: {int((apv[col] <= alpha).sum())} / {len(apv)} significant")
    except Exception as exc:  # noqa: BLE001
        out.append(f"\n[7] All-pairwise APVs — unavailable ({exc})")

    foc = [m for m in (focus or []) if m in matrix.columns]
    auto = ""
    if focus is None:
        foc = [m for m in ranks.sort_values().index[:4]]
        auto = " (auto-selected: the 4 best-ranked methods; pass focus= to choose)"
    if len(foc) >= 2:
        out.append(f"\n[8] Bayesian signed-rank test (ROPE = +/-0.01) for "
                   f"{[str(m) for m in foc]}{auto}:")
        for x, y in itertools.combinations(foc, 2):
            direction = 1 if higher_is_better else -1
            r = bayesian_signed_rank_test(direction * matrix[x], direction * matrix[y], rope=0.01)
            out.append(f"      {_display_name(x)} vs {_display_name(y)}, posterior mean signed-rank mass: "
                       f"P(Walsh average > margin) = {r['P_right']:.3f}, "
                       f"P(within margin) = {r['P_rope']:.3f}, "
                       f"P(Walsh average < -margin) = {r['P_left']:.3f}")
    else:
        out.append("\n[8] Bayesian signed-rank test — fewer than two selected methods have results.")

    if control is not None:
        if control not in matrix.columns:
            out.append(f"\n[9] Control comparison — unavailable "
                       f"(control {control!r} not among the {k} methods).")
        else:
            try:
                cd_bd = bonferroni_dunn_cd(k, N, alpha)
                ctrl = control_apv_table(matrix, control=control,
                                         higher_is_better=higher_is_better)
                out.append(f"\n[9] Control comparison — every method vs "
                           f"{control} (Bonferroni-Dunn CD = {cd_bd:.3f}, alpha = {alpha}):")
                # Print the table rather than picking one p-value column: the
                # procedures disagree in power, and a reader auditing the paper
                # needs to see which one a claim rests on.
                wanted = ["method", "z", "p_unadjusted", "bonferroni_dunn", "holm",
                          "finner", "li"]
                show = ctrl[[c for c in wanted if c in ctrl.columns]].copy()
                for line in show.round(4).to_string(index=False).splitlines():
                    out.append("      " + line)
                if "bonferroni_dunn" in ctrl.columns:
                    n_sig = int((ctrl["bonferroni_dunn"] <= alpha).sum())
                    out.append(f"      -> {n_sig} of {len(ctrl)} differ significantly "
                               f"from {control} (Bonferroni-Dunn, alpha = {alpha}).")
            except Exception as exc:  # noqa: BLE001
                out.append(f"\n[9] Control comparison — unavailable ({exc})")

    out.append(rule)
    text = "\n".join(out)
    print(text)
    return text


def _finish(fig, out_path: Path | None):
    style_method_labels(fig)
    saved = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", dpi=200)   # crisp on disk
        saved = out_path
        from src.utils.generate_captions import refresh_captions_for_saved_figure
        refresh_captions_for_saved_figure(saved)
    try:
        from src.visualizations.data_exploration import _display_inline
        _display_inline(fig, dpi=96, path=saved)                          # small inline PNG
    except Exception:
        pass
    plt.close(fig)
    return saved


__all__ = [
    "metric_matrix", "average_ranks",
    "friedman_test", "friedman_aligned_ranks_test", "quade_test", "omnibus_table",
    "nemenyi_cd", "bonferroni_dunn_cd",
    "wilcoxon_signed_rank", "sign_test",
    "bayesian_sign_test", "bayesian_signed_rank_test",
    "control_apv_table", "pairwise_apv_table", "format_apv_table",
    "wilcoxon_holm_pairwise", "ttest_holm_pairwise", "significant_pairs_text",
    "statistical_report",
    "win_loss_tie", "wlt_summary", "pairwise_win_percentages", "plot_win_percentage_matrix",
    "percent_of_max", "pama_fold_level", "fold_win_summary", "bayesian_signed_rank_posterior",
    "plot_cd_diagram", "plot_significance_matrix",
    "plot_win_loss_matrix", "plot_pama_bars",
    "plot_percent_of_max_bars", "plot_wilcoxon_wl_matrix",
    "plot_significance_matrix_compact", "plot_wilcoxon_wl_matrix_compact",
]
