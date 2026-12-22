"""Transient file locks must not split a worker's scores and predictions."""

import json

import numpy as np
import pytest

from src.utils import remove_results


@pytest.mark.parametrize("permanent", [False, True])
def test_locked_worker_files(tmp_path, monkeypatch, permanent):
    scores = tmp_path / "synthetic.json"
    archive = scores.with_suffix(".npz")
    scores.write_text(json.dumps({"folds": {"1": {}, "2": {}}}))
    np.savez(archive, fold_1_y_true=[1], fold_2_y_true=[0])
    before = (scores.read_bytes(), archive.read_bytes())
    calls = {scores: 0, archive: 0}
    replace = remove_results.os.replace

    def locked(source, destination):
        calls[destination] += 1
        if calls[destination] == 1 or (permanent and destination == archive):
            exc = PermissionError("locked")
            exc.winerror = 5
            raise exc
        replace(source, destination)

    monkeypatch.setattr(remove_results.os, "replace", locked)
    monkeypatch.setattr(remove_results.time, "sleep", lambda _: None)
    if permanent:
        with pytest.raises(PermissionError, match="locked"):
            remove_results._drop_folds_in_place(scores, {1}, False)
        assert calls[archive] == 5
        assert before == (scores.read_bytes(), archive.read_bytes())
    else:
        assert remove_results._drop_folds_in_place(scores, {1}, False)
        assert calls == {scores: 2, archive: 2}
        assert set(json.loads(scores.read_bytes())["folds"]) == {"2"}
        with np.load(archive) as npz:
            assert npz.files == ["fold_2_y_true"]
