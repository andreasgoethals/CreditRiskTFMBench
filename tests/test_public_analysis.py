"""Regression tests for the private release and published curve tables."""

import pandas as pd
import pytest

from src.utils import results_checking
from src.visualizations.revision_curves import _mean_curve, curve_table


def test_missing_release_cells_are_expected(tmp_path):
    import json

    folder = tmp_path / "experiment1/releases"
    folder.mkdir(parents=True)
    records = [
        dict(task=task, dataset=ds, method=model, path=f"{task}/{ds}/{model.lower()}/v1",
             metrics_sha256="a" * 64, predictions_sha256="b" * 64, native_fit_predict_timing=False)
        for task, ds, model in [("pd", "a", "LogReg"), ("lgd", "b", "LinearRegression")]
    ]
    (folder / "v1.json").write_text(json.dumps(dict(version="v1", folds=5, records=records)))
    audit = results_checking.audit_experiment("Experiment1", tmp_path)
    assert audit.cv_splits == 5
    assert audit.missing == {("pd", "a", "LogReg__HPO"), ("lgd", "b", "LinearRegression__HPO")}


def test_curve_table_preserves_negative_scores_and_missing_settings():
    plans = {ds: {"settings": [50, 55]} for ds in "abcd"}
    scores = pd.DataFrame({
        "method": ["LinearRegression"] * 5,
        "dataset": list("abcda"),
        "setting": [50, 50, 50, 50, 55],
        "score": [-2.4, -.4, .2, .6, .9],
    })
    args = ("fixed_context", "lgd", plans, scores)
    frame = _mean_curve(*args)
    assert frame.loc[50, "LinearRegression"] == pytest.approx(-.5)
    assert pd.isna(frame.loc[55, "LinearRegression"])
    text = curve_table(*args)
    assert "-0.500000" in text and "0.900000" not in text
    assert _mean_curve("fixed_context", "lgd", {"a": plans["a"]}, scores) is None


def test_audit_plot_uses_stable_positions_and_matching_labels(monkeypatch):
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    audit = SimpleNamespace(
        experiment="Experiment1",
        table=pd.DataFrame({"base_method": ["Z", "A", "Z"], "AUC": [0.8, 0.5, 1.0]}),
    )
    monkeypatch.setattr(results_checking, "_import_plt", lambda: (plt, None))
    boxplot = plt.Axes.boxplot

    def check_order(ax, values, **kwargs):
        assert [group.tolist() for group in values] == [[0.8, 1.0], [0.5]]
        return boxplot(ax, values, **kwargs)

    monkeypatch.setattr(plt.Axes, "boxplot", check_order)
    positions = []
    for _ in range(2):
        fig = results_checking.plot_metric_distributions(audit)
        try:
            ax = fig.axes[0]
            assert [label.get_text() for label in ax.get_xticklabels()] == ["Z", "A"]
            assert len(ax.collections) == 2
            positions.append([points.get_offsets().tolist() for points in ax.collections])
        finally:
            plt.close(fig)
    assert positions[0] == positions[1]
