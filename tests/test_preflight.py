"""Exercise the same public preflight that contributors and maintainers run."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.methods.contributor import load_method, predictions, run_fold, score_predictions
from src.utils.check_method import check_method, main, read_dataset


def test_example_runs_without_talent_or_private_loaders(monkeypatch, capsys):
    for name in (
        "TALENT",
        "TALENT.benchmark",
        "src.data.dataset_preprocessing",
        "src.data.dataset_registry",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    main([])
    output = capsys.readouterr().out
    assert "PD passed 2 folds" in output and "LGD passed 2 folds" in output


@pytest.mark.parametrize(("task", "target"), [("pd", "default"), ("lgd", "loss")])
def test_documented_single_task_csv_examples(task, target, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "TALENT.benchmark", None)
    sample = Path(__file__).resolve().parents[1] / "examples/creditarena" / f"synthetic_{task}.csv"
    args = ["--task", task, "--dataset", str(sample), "--target", target]
    main([*args, "--validate-only"])
    check = capsys.readouterr().out
    assert f"{task.upper()} CSV passed input checks" in check
    assert ("1 means default" if task == "pd" else "1 means total loss") in check
    main(args)
    message = capsys.readouterr().out
    assert message.startswith(f"{task.upper()} passed 2 folds")
    assert len(message.splitlines()) == 1


def test_rare_default_csv_can_be_validated_without_loading_code(tmp_path, monkeypatch, capsys):
    path = tmp_path / "rare.csv"
    path.write_text("product,y\n" + "private_label,0\n" * 999 + "private_label,1\n" * 4)
    args = ["--task", "pd", "--dataset", str(path), "--target", "y"]
    with pytest.raises(SystemExit):
        main(args)
    failure = capsys.readouterr().err
    assert "--validate-only" in failure and "private_label" not in failure

    def unexpected(*args, **kwargs):
        pytest.fail("A CSV-only check must not import or fit a method")

    monkeypatch.setattr("src.utils.check_method.load_method", unexpected)
    main([*args, "--validate-only"])
    message = capsys.readouterr().out
    assert "No folds or scores" in message and "private_label" not in message
    for extra in (["--score"], ["adapter.py"]):
        with pytest.raises(SystemExit):
            main([*args, "--validate-only", *extra])
    path.write_text("x,y\n0,0\n1,1\n")
    with pytest.raises(SystemExit):
        main([*args, "--validate-only"])
    assert "duplicates the target" in capsys.readouterr().err


def test_adapter_executes_current_source_even_with_a_stale_cache(tmp_path):
    import os
    import py_compile

    from src.utils.file_hash import file_hash

    path = tmp_path / "model.py"
    path.write_text("class CreditArenaMethod: version = 1")
    original = file_hash(path)
    timestamp = path.stat().st_mtime
    py_compile.compile(
        str(path), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP
    )
    path.write_text("class CreditArenaMethod: version = 2")
    os.utime(path, (timestamp, timestamp))
    with pytest.raises(ValueError, match="changed"), load_method(path, expected_sha256=original):
        pytest.fail("A modified adapter must fail before import")
    with load_method(path, expected_sha256=file_hash(path)) as factory:
        assert factory.version == 2


def test_common_adapter_shape_errors_have_actionable_guidance():
    class Adapter:
        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

        def predict(self, X):
            return 0.1

    with pytest.raises(ValueError, match="probability for class 1"):
        predictions(Adapter(), "pd", [1, 2])
    with pytest.raises(ValueError, match="one-element vector"):
        predictions(Adapter(), "lgd", [1])
    with pytest.raises(ValueError, match="--task pd or --task lgd"):
        predictions(object(), "pd", [1])


def test_reviewed_adapter_receives_only_predictors_and_cannot_mutate_scoring_inputs(tmp_path):
    module = tmp_path / "adapter.py"
    module.write_text(
        """
import numpy as np

class CreditArenaMethod:
    def __init__(self, *, task, seed, device, params):
        assert (task, seed, device, params) == ('pd', 42, 'cpu', {})
    def fit(self, X_train, y_train, X_val, y_val):
        assert list(X_train) == list(X_val) == ['x']
        y_train[:] = y_val[:] = 0
        X_val['x'] = 1
    def predict_proba(self, X):
        assert list(X) == ['x']
        assert X.index.equals(type(X.index)(len(X)))
        assert (X['x'] == 0).all()
        return np.full(len(X), 0.3)
""",
        encoding="utf-8",
    )
    frame = pd.DataFrame({"x": np.zeros(60)})
    targets = np.tile([0, 1], 30)
    before = sys.path.copy()
    with load_method(module) as factory:
        rows = check_method(factory, "pd", data=(frame, targets), score=True)
    assert sys.path == before
    for row in rows:
        scores = row["metrics"]
        assert scores["AUC"] == 0.5
        assert scores["CalibrationBias"] == pytest.approx(0.2)
        assert scores["Brier"] == pytest.approx(0.29)
        assert scores["Optimal_Threshold"] <= 0.3


def test_import_failure_restores_import_state(tmp_path):
    module = tmp_path / "missing.py"
    module.write_text("invalid_name = 3")
    before = sys.path.copy()
    with pytest.raises(ValueError, match="CreditArenaMethod"), load_method(module):
        pytest.fail("The missing factory must fail during import")
    assert sys.path == before


def test_scoring_uses_validation_threshold_even_if_test_labels_change():
    y = np.array([0, 0, 1, 1])
    validation = np.array([0.05, 0.1, 0.15, 0.2])
    test = np.array([0.13, 0.2, 0.25, 0.5])
    first, second = [score_predictions("pd", y, validation, labels, test) for labels in (y, 1 - y)]
    assert first["Optimal_Threshold"] == second["Optimal_Threshold"]
    assert 0.1 < first["Optimal_Threshold"] <= 0.15
    assert (first["AUC"], second["AUC"]) == (1, 0)


def test_lgd_scores_clipped_predictions():
    scores = score_predictions(
        "lgd", None, None, np.array([0.0, 0.5, 1.0]), np.array([-0.9, 0.5, 2.3])
    )
    assert scores["CalibrationBias"] == scores["RMSE"] == 0
    assert scores["R2"] == 1


def test_invalid_adapter_fails_with_interface_guidance():
    with pytest.raises(ValueError, match="fit"):
        run_fold(lambda **kw: object(), "lgd", None, None, None, seed=42, device="cpu")


@pytest.mark.parametrize("task", ["pd", "lgd"])
def test_local_dataset_is_capped_and_never_appears_in_console(tmp_path, task, capsys):
    data = tmp_path / "proposed.csv"
    x = np.arange(257)
    y = x % 2 if task == "pd" else x / 256
    pd.DataFrame({"x": x, "y": y, "product": "sensitive_value"}).to_csv(data, index=False)
    frame, targets = read_dataset(data, "y", task)
    assert list(frame) == ["x", "product"]
    assert isinstance(frame["product"].dtype, pd.CategoricalDtype)
    np.testing.assert_array_equal(targets, y)
    main(["--task", task, "--dataset", str(data), "--target", "y", "--score"])
    message = capsys.readouterr().out
    assert "Scoring passed." in message and "sensitive_value" not in message
    assert list(tmp_path.iterdir()) == [data]


@pytest.mark.parametrize(
    ("data", "task", "reason"),
    [
        ("a,a,y\n1,0,1", "pd", "distinct"),
        ("a, a,y\n1,0,1", "pd", "distinct"),
        ("y,x,z\n0,1,foo\n1,3", "pd", "line 3"),
        ("y,x\n0,1,2\n1,3,4", "pd", "line 2"),
        ('y,x\n0,"a\n1,b', "pd", "quoting"),
        ("y,x\n0,  \n1, ", "pd", "no observed"),
        ("a;y\n1;0", "pd", "comma-separated"),
        ("a,Y\n1,0", "pd", "Match --target"),
        ("x,y\n0,0\n1,1", "pd", "duplicates"),
        ("x,y\n1,0\n0,1", "pd", "one minus"),
        ("x,y\n0.7,0.3\n0.2,0.8", "lgd", "one minus"),
        ("x,y\npaid,0\npaid,0\ndefault,1\ndefault,1", "pd", "perfectly"),
        ("x,y\n3,0\n4,0.5", "pd", "0 or 1"),
        ("x,y\n3,-0.01\n4,0.5", "lgd", "LGD"),
        ("x,y\n3,0\n4,", "lgd", "finite"),
        ("x,y\ninf,0\n4,1", "pd", "infinite"),
    ],
)
def test_bad_proposed_datasets_are_rejected(tmp_path, data, task, reason):
    path = tmp_path / "data.csv"
    path.write_text(data)
    with pytest.raises(ValueError, match=reason):
        read_dataset(path, "y", task)


def test_local_csv_supports_quoted_commas_newlines_and_explicit_empty_fields(tmp_path):
    path = tmp_path / "synthetic.csv"
    path.write_text('y,x,z\n0,"a,b",1\n1,"a\nb",\n1,foo,  \n', encoding="utf-8-sig", newline="")
    frame, y = read_dataset(path, "y", "pd")
    assert len(y) == 3 and list(frame["x"]) == ["a,b", "a\nb", "foo"]
    assert frame["z"].isna().sum() == 2


def test_explicit_version_and_complete_release_required(monkeypatch, tmp_path, capsys):
    calls = []

    def verify(path, version):
        calls.append((path, version))
        return 2

    monkeypatch.setattr("src.utils.releases.verify_release", verify)
    main(["--release-root", str(tmp_path), "--version", "v2"])
    assert calls == [(tmp_path, "v2")]
    assert "Verified 2" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--release-root", str(tmp_path), "--task", "pd", "--version", "v2"])
    assert len(calls) == 1


@pytest.mark.parametrize("outcome", ["skip", "fail", "missing", "done"])
def test_registered_method_preflight_requires_each_requested_fit(monkeypatch, outcome):
    from typer.testing import CliRunner

    from src.utils import cli

    monkeypatch.delenv("TABPFN_REVISION", raising=False)
    monkeypatch.delenv("TABPFN_TFM_METHODS", raising=False)
    monkeypatch.setattr(cli, "_on_vsc", lambda: False)
    monkeypatch.setattr(cli, "configure_quiet_runtime", lambda: None)
    monkeypatch.setattr(cli, "_summarize_now", lambda *args: None)
    monkeypatch.setattr(
        cli,
        "_preprocess_if_needed",
        lambda cells: {("pd", cells[0]["dataset"])} if outcome == "missing" else set(),
    )
    monkeypatch.setattr(cli, "_run_one_point", lambda *args: outcome)
    result = CliRunner().invoke(cli.app, ["experiment", "Experiment0", "--method", "xgboost"])
    assert result.exit_code == {"done": 0, "missing": 2, "skip": 1, "fail": 1}[outcome], (
        result.output
    )


@pytest.mark.parametrize("task", ["pd", "lgd"])
def test_private_candidate_import(tmp_path, monkeypatch, task):
    import json

    from src.utils import evaluate_submission
    from src.utils.check_method import _local_folds, example_data
    from src.utils.releases import build_release, verify_release

    def artificial_folds(track, dataset, split):
        assert dataset == "portfolio" and task == track
        return _local_folds(task, example_data(track), {**split, "row_limit": 256})

    monkeypatch.setattr(evaluate_submission, "prepared_folds", artificial_folds)
    monkeypatch.setattr("src.data.dataset_inventory.row_count", lambda task, dataset: 256)
    output = tmp_path / "candidate"
    args = [
        str(Path("examples/creditarena/method.py")),
        "--task",
        task,
        "--dataset",
        "portfolio",
        "--name",
        "candidate",
        "--output",
        str(output),
    ]
    evaluate_submission.main(args)
    (source,) = output.rglob("candidate.json")
    payload = json.loads(source.read_text())
    assert payload["n_folds"] == 5
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as arrays:
        for i, fold in payload["folds"].items():
            values = (
                arrays[f"fold_{i}_y_prob"][:, 1] if task == "pd" else arrays[f"fold_{i}_y_pred"]
            )
            assert fold["metrics"]["CalibrationBias"] == pytest.approx(
                (arrays[f"fold_{i}_y_true"] - values).mean()
            )
            assert fold["fit_time"] > 0 and fold["predict_time"] > 0
    plan = {
        "version": "v2",
        "folds": 5,
        "records": [
            {
                "task": task,
                "dataset": "portfolio",
                "method": "candidate",
                "path": f"{task}/portfolio/candidate/v2",
                "source": str(source.relative_to(tmp_path)),
            }
        ],
    }
    spec = tmp_path / "plan.json"
    spec.write_text(json.dumps(plan))
    build_release(tmp_path / "private", spec)
    assert verify_release(tmp_path / "private", "v2") == 1
    with pytest.raises(SystemExit):
        evaluate_submission.main(args)


@pytest.mark.parametrize("kind", ["method", "dataset"])
def test_public_contribution_forms_match_the_documented_routes(kind):
    import yaml

    root = Path(__file__).resolve().parents[1]
    form = yaml.safe_load((root / ".github/ISSUE_TEMPLATE" / f"{kind}.yml").read_bytes())
    guide = (root / "documentation/CONTRIBUTING.md").read_text(encoding="utf-8")
    assert f"issues/new?template={kind}.yml" in guide
    assert f"## Propose a {kind}" in guide
    intro = form["body"][0]["attributes"]["value"]
    assert "This issue is public" in intro and f"#propose-a-{kind}" in intro
    required = {
        item["id"]: item for item in form["body"] if item.get("validations", {}).get("required")
    }
    assert set(required) == {"source", "task", "details"}
    assert required["task"]["attributes"]["options"] == [
        "Probability of default (PD)",
        "Loss given default (LGD)",
        "Both",
    ]

    if kind == "dataset":
        assert (
            "loss calculation and recovery period"
            in required["details"]["attributes"]["description"]
        )


def test_issue_chooser_directs_private_resources_to_the_confidential_guide():
    from urllib.parse import parse_qs, urlparse

    import yaml

    root = Path(__file__).resolve().parents[1]
    templates = root / ".github/ISSUE_TEMPLATE"
    chooser = yaml.safe_load((templates / "config.yml").read_bytes())
    guide = (root / "documentation/CONTRIBUTING.md").read_text(encoding="utf-8")
    destination = (
        "https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/"
        "documentation/CONTRIBUTING.md#confidential-enquiries"
    )
    assert destination in {link["url"] for link in chooser["contact_links"]}
    assert "## Confidential enquiries" in guide
    for kind in ("method", "dataset"):
        form = yaml.safe_load((templates / f"{kind}.yml").read_bytes())
        assert destination in form["body"][0]["attributes"]["value"]
        prefix = f"[email-{kind}]: "
        target = next(
            line.removeprefix(prefix) for line in guide.splitlines() if line.startswith(prefix)
        )
        draft = urlparse(target)
        assert draft.scheme == "mailto" and draft.path
        fields = parse_qs(draft.query)
        assert fields["subject"] == [f"CreditArena · confidential {kind} enquiry"]
        assert "Access restrictions:" in fields["body"][0]
        assert "Which fold-level results may be published:" in fields["body"][0]


def test_strong_but_imperfect_status_is_not_an_outcome_copy(tmp_path):
    p = tmp_path / "example.csv"
    p.write_text("status,y\na,1\na,1\nb,0\nb,1\n")
    frame, _ = read_dataset(p, "y", "pd")
    assert len(frame) == 4


@pytest.mark.parametrize(("phase", "exception"), [("fit", "ValueError"), ("predict", "KeyError")])
def test_local_adapter_failure_hides_values_but_keeps_line(tmp_path, capsys, phase, exception):
    module = tmp_path / "model.py"
    fail = f"raise {exception}('private_cell_value')"
    module.write_text(
        "class CreditArenaMethod:\n"
        "    def __init__(self, **kw): pass\n"
        f"    def fit(self, *args): {fail if phase == 'fit' else 'pass'}\n"
        f"    def predict_proba(self, X): {fail}\n"
    )
    csv = Path(__file__).resolve().parents[1] / "examples/creditarena/synthetic_pd.csv"
    with pytest.raises(SystemExit) as result:
        main([str(module), "--dataset", str(csv), "--task", "pd", "--target", "default"])
    assert result.value.code != 0
    captured = capsys.readouterr()
    assert "private_cell_value" not in captured.err + captured.out
    assert exception in captured.err and f"line {3 if phase == 'fit' else 4}" in captured.err
    with pytest.raises((ValueError, KeyError), match="private_cell_value"):
        main([str(module), "--task", "pd"])


def test_scoring_fails_before_fit_when_talent_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "TALENT", None)

    def unexpected(**kwargs):
        pytest.fail("Do not start fitting when scoring is unavailable")

    with pytest.raises(ValueError, match="full installation"):
        check_method(unexpected, "pd", score=True)


@pytest.mark.parametrize(("kind", "message"), [("sort", "reversed"), ("mean", "scored alone")])
def test_preflight_warns_without_altering_estimates_or_timing(kind, message):
    calls = []

    class Adapter:
        def __init__(self, **kw):
            pass

        def fit(self, *args):
            pass

        def predict(self, X):
            calls.append(len(X))
            x = X["x"].to_numpy()
            return np.sort(x) if kind == "sort" else x - x.mean()

    frame = pd.DataFrame({"x": [0.1, 0.2, 0.9]})
    labeled = frame, np.zeros(3)
    args = Adapter, "lgd", labeled, labeled, frame
    _, baseline = run_fold(*args, seed=42, device="cpu")
    assert calls == [3, 3]
    calls.clear()
    with pytest.warns(UserWarning, match=message):
        _, checked = run_fold(*args, seed=42, device="cpu", check_single=True)
    assert calls == [3, 3, 1, 3]
    np.testing.assert_array_equal(checked, baseline)


@pytest.mark.parametrize(
    ("task", "expected"), [("pd", "0001.gmsc"), ("lgd", "0007.lgd_lendingclub")]
)
def test_prepared_defaults_and_anonymous_features(task, expected, monkeypatch):
    from src.data.data_feeder import DataFeeder
    from src.utils import check_method as checks

    def fake_prepare(self):
        numeric = {part: np.arange(20).reshape(-1, 1) for part in ("train", "val", "test")}
        labels = {part: np.tile([0, 1], 10) for part in numeric}
        categories = {part: np.full((20, 1), "x") for part in numeric}
        return {i: ((numeric, categories, labels), {}) for i in [0, 1]}

    def find(task, dataset):
        assert dataset == expected
        return Path("unused")

    monkeypatch.setattr("src.utils.paths.find_processed_dir", find)
    monkeypatch.setattr(DataFeeder, "prepare", fake_prepare)
    example = Path(__file__).resolve().parents[1] / "examples/creditarena/method.py"
    with load_method(example) as factory:
        rows = checks.check_method(factory, task, prepared=True)
    assert len(rows) == 2
    inputs = next(checks.prepared_folds(task, expected, checks.load_config("Experiment0")["split"]))
    assert all(list(frame) == ["num_0", "cat_0"] for frame, _ in inputs.values())
