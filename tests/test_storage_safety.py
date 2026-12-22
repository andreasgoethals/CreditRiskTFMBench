"""Regression cases for legacy packed results."""

import json
import os

import pytest

from src.utils.consolidate_shards import consolidate_shards


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("incoming", [{"2": 1}, {"1": 2}, {"1": 2, "2": 1}])
def test_shards_with_distinct_evidence_are_preserved(tmp_path, dry_run, incoming):
    cell = tmp_path / "experiment3/results/pd/example"
    cell.mkdir(parents=True)
    original = cell / "model.json"
    shard = cell / "model__shard_1.json"
    for path, folds in [(original, {"1": 1}), (shard, incoming)]:
        path.write_text(json.dumps({"points": {"setting": {"folds": folds}}}))
    before = {p: p.read_bytes() for p in (original, shard)}
    with pytest.raises(ValueError, match="Conflicting"):
        consolidate_shards(tmp_path, dry_run=dry_run)
    assert {p: p.read_bytes() for p in cell.iterdir()} == before


def test_changed_shard_is_not_retired(tmp_path, monkeypatch):
    cell = tmp_path / "experiment2/results/lgd/example"
    cell.mkdir(parents=True)
    shard = cell / "model__shard_1.json"
    shard.write_text('{"points":{"one":{}}}')

    replace = os.replace

    def change(source, dest):
        replace(source, dest)
        shard.write_text('{"points":{"two":{}}}')

    monkeypatch.setattr(os, "replace", change)
    with pytest.raises(ValueError, match="changed"):
        consolidate_shards(tmp_path)
    assert json.loads(shard.read_bytes()) == {"points": {"two": {}}}


def test_consolidation_checks_metadata_and_leaves_other_experiments_alone(tmp_path):
    for experiment in ["experiment1", "experiment2"]:
        cell = tmp_path / experiment / "results/pd/example"
        cell.mkdir(parents=True)
        shard = cell / "model__shard_1.json"
        shard.write_text('{"points": {}, "method": "other"}')
    with pytest.raises(ValueError, match="Conflicting metadata"):
        consolidate_shards(tmp_path)
    assert len(list(tmp_path.rglob("*__shard_*.json"))) == 2
    assert not list(tmp_path.rglob("model.json"))


@pytest.mark.parametrize("broken", ["{", "[]", '{"points": null}'])
def test_resume_preserves_damaged_shard(tmp_path, broken):
    from src.utils.result_io import save_packed_point

    cell = tmp_path / "experiment3/pd/example"
    cell.mkdir(parents=True)
    existing = cell / "model__shard_1.json"
    existing.write_text(broken)
    with pytest.raises(ValueError, match="packed results"):
        save_packed_point(
            {1: {}},
            base=tmp_path,
            experiment="experiment3",
            task="pd",
            dataset="example",
            method_base="model",
            point_name="row50",
            shard="1",
        )
    assert existing.read_text() == broken
