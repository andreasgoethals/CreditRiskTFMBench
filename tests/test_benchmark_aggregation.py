"""Use skewed inputs so the order of the two reductions matters."""

import numpy as np
import pandas as pd
import pytest

from src.utils.result_summary import benchmark_medians, dataset_averages
from src.visualizations import experiment_plots as plots
from src.visualizations.experiment1_costs import timing_summary
from src.visualizations.revision_curves import _paired_gap


def test_failed_aggregation_preserves_previous_summaries(tmp_path, monkeypatch):
    from src.utils import result_summary

    tables = [tmp_path / f"experiment1_per_{name}.csv" for name in ("fold", "method")]
    for path in tables:
        path.write_bytes(b"previous")
    frame = _panel()
    if result_summary._HAS_POLARS:
        frame = result_summary.pl.from_pandas(frame)
    monkeypatch.setattr(result_summary, "collect_fold_results", lambda *args: frame)

    def fail(_frame):
        raise ValueError("invalid input")

    monkeypatch.setattr(result_summary, "aggregate_by_method", fail)
    with pytest.raises(ValueError, match="invalid input"):
        result_summary.summarize_to_csv(tmp_path, "experiment1", tmp_path)
    assert all(path.read_bytes() == b"previous" for path in tables)


def _panel():
    return pd.DataFrame({
        "dataset": list("aaabbbccc"),
        "fold_id": [1, 2, 3] * 3,
        "method": "catboost",
        "metric.AUC": [.1, .1, .1, .2, .2, .8, .9, .9, .9],
        "hpo_time": [0.] * 9,
        "fit_time": [10.] * 3 + [1.] * 3 + [4.] * 3,
        "predict_time": [1.] * 3 + [1., 1., 22.] + [2.] * 3,
        "seconds_per_1000": [1.] * 3 + [1., 1., 7.] + [5.] * 3,
        "timing_source": "talent_phases",
        "used_hpo": False,
    })


def test_dataset_summary_averages_repeats_before_folds():
    panel = _panel()
    extra = panel.iloc[[5]].copy()
    extra["metric.AUC"] = .6
    panel = pd.concat([panel, extra], ignore_index=True)
    values = panel[["metric.AUC"]]
    means = dataset_averages(panel, values)
    assert means.loc[("b", "catboost"), "metric.AUC"] == pytest.approx((.2 + .2 + .7) / 3)
    assert benchmark_medians(panel, values).iloc[0, 0] == pytest.approx(1.1 / 3)


def test_total_is_formed_before_reducing_and_missing_times_stay_missing():
    panel = _panel()
    row = timing_summary(panel).loc["catboost"]
    assert row.fit_time == 4 and row.predict_time == 2
    assert row.total == 9
    assert row.seconds_per_1000 == 3
    panel.loc[3, ["used_hpo", "hpo_time"]] = [True, np.nan]
    assert pd.isna(timing_summary(panel).loc["catboost", "total"])


def test_bars_summary_and_frontier_use_mean_scores_and_median_times(monkeypatch):
    panel = _panel()
    recorded = {}

    def save(fig, folder, stem):
        recorded[stem] = fig
        plots.plt.close(fig)

    monkeypatch.setattr(plots, "_save", save)
    plots.metric_bars(panel, "AUC")
    assert recorded["pd_bar_mean_auc"].axes[0].patches[0].get_height() == pytest.approx(1.4 / 3)
    assert "0.4667" in plots.pd_summary_text(panel)
    plots.runtime_performance_scatter(panel, "AUC", task_name="PD", include_inference=True)
    fig = recorded["pd_cost_quality_auc"]
    for ax, x in zip(fig.axes, [9., 3.], strict=True):
        assert any(np.allclose(point, [x, 1 - 1.4 / 3]) for c in ax.collections for point in c.get_offsets())


def test_calibration_gives_equal_weight_to_unequal_folds(tmp_path):
    path = tmp_path / "experiment1" / "pd" / "a" / "catboost__HPO.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, fold_1_y_true=[1], fold_1_y_prob=[.6],
             fold_2_y_true=[0, 0], fold_2_y_prob=[.2, .2])
    row = plots.calibration_bias_table(_panel().iloc[:3], results_root=tmp_path, task="pd").iloc[0]
    assert row.observed_mean == .5
    assert row.predicted_mean == pytest.approx(.4)
    assert row.calibration_bias == pytest.approx(.1)


def test_paired_curves_use_mean_of_matched_gains():
    scores = pd.DataFrame({
        "setting": 50, "dataset": list("abcabc"), "method": ["x"] * 3 + ["y"] * 3,
        "score": [.2, .6, .9, .1, .8, .2],
    })
    assert _paired_gap(scores, "x", "y").loc[50] == pytest.approx(.2)
