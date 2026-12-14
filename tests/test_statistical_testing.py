"""Regression checks for dataset-level rank tests and descriptive fold wins."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from scipy import stats

from src.utils import statistical_testing as st


@pytest.mark.parametrize("ties", [False, True])
def test_iman_davenport_matches_rank_anova_and_scipy(ties):
    matrix = pd.DataFrame([[3, 1, 4, 2], [4, 3, 2, 1], [1, 3, 4, 2],
                           [4, 1, 3, 2], [3, 2, 4, 1]])
    if ties:
        matrix.iloc[0, 0] = 4
        matrix.iloc[3, :3] = 3
    n, k = matrix.shape
    ranks = stats.rankdata(-matrix.to_numpy(), axis=1)
    between = n * np.square(ranks.mean(axis=0) - ranks.mean()).sum()
    residual = np.square(ranks - ranks.mean(axis=0)).sum()
    f = (n - 1) * between / residual
    reference = stats.friedmanchisquare(*matrix.to_numpy().T)
    table = st.omnibus_table(matrix)
    primary = table.iloc[0]
    assert primary.name == "Iman–Davenport F"
    assert primary["df"] == "3, 12"
    assert primary["Statistic"] == pytest.approx(f)
    assert primary["p-value"] == pytest.approx(stats.f.sf(f, 3, 12))
    assert table.loc["Friedman χ²", "Statistic"] == pytest.approx(reference.statistic)
    assert table.loc["Friedman χ²", "p-value"] == pytest.approx(reference.pvalue)
    permuted = st.friedman_test(matrix.iloc[::-1, ::-1], higher_is_better=False)
    assert permuted["iman_davenport_F"] == pytest.approx(f)


def test_iman_davenport_boundaries():
    same = st.friedman_test(pd.DataFrame([[1, 1, 1], [2, 2, 2]]))
    assert (same["iman_davenport_F"], same["p_iman_davenport"]) == (0, 1)
    ordered = st.friedman_test(pd.DataFrame([[1, 2, 3], [4, 5, 6]]))
    assert (ordered["iman_davenport_F"], ordered["p_iman_davenport"]) == (np.inf, 0)
    with pytest.raises(ValueError, match="complete panel"):
        st.friedman_test(pd.DataFrame([[1, 2, 3], [2, 3, np.nan]]))


def _folds(scores):
    frame = pd.DataFrame(scores, columns=["causilo", "catboost", "tabfm"])
    return frame.rename_axis("fold_id").reset_index().melt(
        id_vars="fold_id", var_name="method", value_name="metric.AUC"
    ).assign(dataset="demo")


@pytest.mark.parametrize("higher", [True, False])
def test_ties_split_one_win_per_complete_fold(higher):
    folds = _folds([[1, np.nextafter(1., 0.), 1], [.8, .8, .5],
                    [1, 1 - 1e-12, .5], [.1, .9, np.nan]])
    if not higher:
        folds["metric.AUC"] *= -1
    table = st.pama_fold_level(folds, "AUC", higher_is_better=higher)
    assert table["n_folds"].eq(3).all()
    assert table["wins"].to_dict() == pytest.approx({
        "causilo": 1 + 1/2 + 1/3, "catboost": 1/2 + 1/3, "tabfm": 1/3,
    })
    assert table["PAMA_%"].sum() == pytest.approx(100)
    assert "1.83 of 3" in st.fold_win_summary(table)


def test_badge_uses_label_color_and_includes_filtered_methods(monkeypatch):
    folds = _folds([[1, .5, .2], [1, .4, .2], [.4, .9, .9], [1, 1, .8]])
    monkeypatch.setattr(st, "_finish", lambda fig, path: fig)
    fig = st.plot_pama_bars(folds, "AUC", foundation_methods=["causilo", "tabfm"], min_wins=2)
    try:
        ax = fig.axes[0]
        assert len(ax.get_yticklabels()) == 1
        assert any("62.5%  (2.5)" in text.get_text() for text in ax.texts)
        badge = next(text for text in ax.texts if text.get_text().startswith("TFMs combined"))
        assert "75.0%" in badge.get_text()
        assert badge.get_bbox_patch().get_facecolor() == to_rgba(ax.get_yticklabels()[0].get_color())
    finally:
        plt.close(fig)
