"""Use skewed inputs so the order of the two reductions matters."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.utils.result_summary import benchmark_medians, dataset_averages
from src.visualizations import experiment1_costs as costs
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


@pytest.mark.parametrize("gap", ["dataset", "fold", "hpo", "inference"])
def test_timing_eligibility_precedes_dataset_filtering(tmp_path, monkeypatch, gap):
    results = {}
    for dataset in ("german", "hmeq"):
        for method in ("catboost", "mlp"):
            path = tmp_path / f"{dataset}-{method}.json"
            folds = {
                str(i): {
                    "metrics": {"AUC": 0.7}, "used_hpo": True, "hpo_time": 3.0,
                    "measurements": {"seeds": [
                        {"fit_seconds": 1.0, "predict_seconds": 0.1, "query_rows": 100}
                    ]},
                } for i in range(1, 6)
            }
            partial = dataset == "hmeq" and method == "mlp"
            if partial and gap == "fold":
                del folds["5"]
            if partial and gap == "hpo":
                folds["4"]["hpo_time"] = 0.0
            if partial and gap == "inference":
                del folds["2"]["measurements"]["seeds"][0]["predict_seconds"]
            path.write_text(json.dumps({"folds": folds}))
            results["pd", dataset, method] = SimpleNamespace(
                metrics=path, timed=not (partial and gap == "dataset")
            )
    monkeypatch.setattr(costs, "release", lambda _: results)
    for selected in (["german"], ["german", "hmeq"]):
        panel, coverage = costs.load_cost_panel("pd", selected, tmp_path)
        assert set(panel.method) == {"catboost"}
        assert set(panel.dataset) == set(selected)
        assert len(panel) == 5 * len(selected)
        assert coverage["Timed datasets"].tolist() == [len(selected)]


@pytest.mark.parametrize("gap", ["time", "fold", "dataset"])
def test_plots_exclude_incomplete_times_without_hiding_scores(gap):
    full = _panel()
    partial = full.assign(method="mlp")
    if gap == "time":
        partial.loc[3:, ["fit_time", "predict_time"]] = np.nan
    elif gap == "fold":
        partial = partial.drop(index=5)
    else:
        partial = partial[partial.dataset != "b"]
    panel = pd.concat([full, partial], ignore_index=True)
    phases = plots._timing_phases(panel)
    assert phases.loc[panel.method == "catboost", "fit_time"].notna().all()
    assert phases.loc[panel.method == "mlp"].isna().all().all()
    assert panel["metric.AUC"].notna().all()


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
