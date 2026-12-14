"""Regression tests for the mixed benchmark and published curve tables."""

import pandas as pd
import pytest

from src.utils import results_checking
from src.visualizations.revision_curves import _median_curve, curve_table


def test_refits_keep_their_task_and_missing_additions_are_expected(monkeypatch):
    paper = {("pd", "a", "LogReg__HPO"), ("lgd", "b", "LinearRegression__HPO")}
    monkeypatch.setattr(results_checking, "expected_points", lambda *a, **kw: (paper.copy(), 5))
    rule = {"source": "archive", "methods": {"LogReg": "new", "causilo_v1_0": "new"},
            "additional_methods": ["seldon"]}
    expected, folds = results_checking._mixed_benchmark_points(rule)
    assert folds == 5
    assert expected == paper | {
        (task, ds, method + "__HPO")
        for task, ds in [("pd", "a"), ("lgd", "b")]
        for method in ["causilo_v1_0", "seldon"]
    }


def test_curve_table_preserves_negative_scores_and_missing_settings():
    plans = {ds: {"settings": [50, 55]} for ds in "abcd"}
    scores = pd.DataFrame({
        "method": ["LinearRegression"] * 5,
        "dataset": list("abcda"),
        "setting": [50, 50, 50, 50, 55],
        "score": [-2.4, -.4, .2, .6, .9],
    })
    args = ("fixed_context", "lgd", plans, scores)
    frame = _median_curve(*args)
    assert frame.loc[50, "LinearRegression"] == pytest.approx(-.1)
    assert pd.isna(frame.loc[55, "LinearRegression"])
    text = curve_table(*args)
    assert "-0.100000" in text and "0.900000" not in text
    assert _median_curve("fixed_context", "lgd", {"a": plans["a"]}, scores) is None
