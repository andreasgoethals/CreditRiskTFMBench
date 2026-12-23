"""Use disposable fixtures to verify cleanup and shard consolidation boundaries."""

import json

import numpy as np
import pytest

from src.utils import consolidate_shards, remove_results


@pytest.fixture
def worker(tmp_path):
    root = tmp_path / "output"
    cell = root / "experiment1/results/pd/example"
    cell.mkdir(parents=True)
    path = cell / "model.json"
    path.write_text(json.dumps({"folds": dict.fromkeys("123", {"metrics": {"AUC": 0.8}})}))
    np.savez(path.with_suffix(".npz"), **{f"fold_{k}_y_true": [0, 1] for k in "123"})
    return root, path


@pytest.mark.parametrize("flag", ["--method", "--task", "--experiment", "--dataset", "--folds"])
def test_empty_option_cannot_delete_all(worker, flag):
    root, path = worker
    with pytest.raises(SystemExit) as exc:
        remove_results.main(["--results-root", str(root), flag])
    assert exc.value.code == 2
    assert path.is_file() and path.with_suffix(".npz").is_file()


@pytest.mark.parametrize("options", [{"methods": []}, {"datasets": [" "]}, {"folds": []}])
def test_explicit_empty_selection_is_not_a_wildcard(worker, options):
    root, path = worker
    with pytest.raises(ValueError, match="filter"):
        remove_results.remove_results(results_root=root, **options)
    assert path.is_file()


def test_repeated_folds_and_reported_paths(worker):
    root, path = worker
    preview = remove_results.remove_results(results_root=root, folds=[1, 2], dry_run=True)
    assert preview["fold_trimmed"] == [path.relative_to(root).as_posix()]
    assert len(json.loads(path.read_bytes())["folds"]) == 3
    remove_results.main(["--results-root", str(root), "--folds", "1", "--folds", "2"])
    assert list(json.loads(path.read_bytes())["folds"]) == ["3"]
    with np.load(path.with_suffix(".npz")) as arrays:
        assert arrays.files == ["fold_3_y_true"]


def test_failed_archive_trim_preserves_json(worker):
    root, path = worker
    before = path.read_bytes()
    path.with_suffix(".npz").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        remove_results.remove_results(results_root=root, folds=[1])
    assert path.read_bytes() == before
    assert path.with_suffix(".npz").read_bytes() == b"damaged"


def test_locked_archive_restores_the_original_fold_list(worker, monkeypatch):
    root, path = worker
    before = path.read_bytes()
    replace = remove_results.os.replace

    def locked(source, destination):
        if destination.suffix == ".npz":
            raise PermissionError("locked archive")
        replace(source, destination)

    monkeypatch.setattr(remove_results.os, "replace", locked)
    with pytest.raises(PermissionError, match="locked archive"):
        remove_results.remove_results(results_root=root, folds=[1])
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad_index", [0, 2])
@pytest.mark.parametrize("broken", ["{", '{"folds": {}}', '{"points": null}'])
def test_consolidation_keeps_entire_cell_when_one_input_is_invalid(tmp_path, bad_index, broken):
    cell = tmp_path / "experiment2/pd/example"
    cell.mkdir(parents=True)
    paths = [cell / f"model{suffix}.json" for suffix in ("", "__shard_1", "__shard_2")]
    for i, path in enumerate(paths):
        path.write_text(broken if i == bad_index else json.dumps({"points": {str(i): {}}}))
    before = {path: path.read_bytes() for path in paths}
    for dry_run in (True, False):
        with pytest.raises(ValueError, match="packed results"):
            consolidate_shards.consolidate_shards(tmp_path, dry_run=dry_run)
        assert {path: path.read_bytes() for path in paths} == before


def test_consolidation_retains_existing_points_and_merges_valid_shards(tmp_path):
    cell = tmp_path / "output/experiment2/results/pd/example"
    cell.mkdir(parents=True)
    for i, suffix in enumerate(("", "__shard_1", "__shard_2")):
        (cell / f"model{suffix}.json").write_text(json.dumps({"points": {str(i): {}}}))
    report = consolidate_shards.consolidate_shards(tmp_path / "output")
    assert report == {"cells": 1, "shards_merged": 2, "shards_deleted": 2}
    assert list(cell.iterdir()) == [cell / "model.json"]
    assert set(json.loads((cell / "model.json").read_bytes())["points"]) == set("012")


def test_consolidation_never_replaces_a_fuller_point(tmp_path):
    """Shard names sort as text, so shard_1000 is read before shard_999."""
    cell = tmp_path / "experiment2/pd/example"
    cell.mkdir(parents=True)
    for job, folds in ((999, "123"), (1000, "12345")):
        point = {"folds": {fold: {"score": int(fold)} for fold in folds}}
        (cell / f"model__shard_{job}_0.json").write_text(json.dumps({"points": {"row50": point}}))
    consolidate_shards.consolidate_shards(tmp_path)
    merged = json.loads((cell / "model.json").read_bytes())
    assert set(merged["points"]["row50"]["folds"]) == set("12345")


def test_truncated_weight_download_is_not_kept(tmp_path, monkeypatch):
    import io

    from src.utils import fetch_weights

    class Response(io.BytesIO):
        status, headers = 200, {"Content-Length": "10"}

    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response(b"short"))
    target = tmp_path / "weights.ckpt"
    with pytest.raises(RuntimeError, match="could not download"):
        fetch_weights._url_download("https://example.test/w", target, attempts=2)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response(b"0123456789"))
    assert fetch_weights._url_download("https://example.test/w", target).read_bytes() == b"0123456789"


def test_unknown_weight_name_is_an_error(capsys):
    from src.utils import fetch_weights

    with pytest.raises(SystemExit):
        fetch_weights.main(["--only", "tabpfn_v3x", "--list"])
    assert "tabpfn_v3x" in capsys.readouterr().err
