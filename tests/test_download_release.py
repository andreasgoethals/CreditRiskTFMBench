"""Exercise the private downloader without connecting to VSC or reading paper data."""

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.utils.download_release import download_release
from src.utils.file_hash import file_hash
from src.utils.releases import verify_release

HOST = "researcher@login.example.org"
ROOT = "/project/CreditRiskTFMBench/output"
MANIFEST = Path("experiment1/releases/v1.json")
PAIR = Path("experiment1/results/pd/german/catboost/v1")
METRICS = PAIR / "metrics.json"
PREDICTIONS = PAIR / "predictions.npz"
DATABASE = Path("experiment1/results/pd/german/v1.sqlite3")


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    local = tmp_path / "private output"
    (remote / PAIR).mkdir(parents=True)
    fold = {"fit_time": None, "predict_time": None, "metrics": {"CalibrationBias": 0.0}}
    data = dict(task="pd", dataset="german", method="catboost", folds=dict.fromkeys("12345", fold))
    (remote / METRICS).write_text(json.dumps(data))
    np.savez(remote / PREDICTIONS, **{
        f"fold_{k}_{field}": [0, 1] for k in "12345" for field in ("y_true", "y_pred", "y_prob")
    })
    (remote / PAIR / "other.npz").write_bytes(b"never fetched")
    record = dict(
        task="pd",
        dataset="german",
        method="catboost",
        path="pd/german/catboost/v1",
        metrics_sha256=file_hash(remote / METRICS),
        predictions_sha256=file_hash(remote / PREDICTIONS),
        native_fit_predict_timing=False,
    )
    (remote / MANIFEST).parent.mkdir()
    (remote / MANIFEST).write_text(json.dumps(dict(version="v1", folds=5, records=[record])))
    requests = []

    def run(args, *, input, capture_output, timeout, cwd=None):
        assert capture_output and 0 < timeout <= 600
        assert args[-1] == HOST and args[args.index("-F") + 1] == "none"
        assert "StrictHostKeyChecking=yes" in args and "BatchMode=yes" in args
        assert b"\r" not in input and input.endswith(b"\n")
        if "-T" in args:
            if b"exit 7" in input:
                status, out, error = 7, "ok", "error"
            else:
                assert f"sha256sum < {ROOT}/{MANIFEST.as_posix()}".encode() in input
                status, out, error = 0, file_hash(remote / MANIFEST) + "  -\n", ""
            message = json.dumps([status, out, error]).encode()
            return subprocess.CompletedProcess(args, status, b"banner\nCREDITARENA " + message, b"")
        assert args[-3:-1] == ["-b", "-"]
        for line in input.decode().splitlines():
            action, source, destination = shlex.split(line)
            assert action == "get" and source == f"{ROOT}/{destination}"
            requests.append(Path(destination))
            if Path(destination) == DATABASE and not (remote / DATABASE).exists():
                # Emulate an immutable remote partition, even for deliberately invalid folds.
                from src.utils.release_store import _write
                from src.utils.releases import Result

                pair = Result(remote / METRICS, remote / PREDICTIONS,
                              file_hash(remote / METRICS), file_hash(remote / PREDICTIONS), False)
                _write(remote / DATABASE, {record["path"]: pair})
            shutil.copyfile(remote / destination, cwd / destination)
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", run)
    return remote, local, requests


def test_transfer_compact_release(transfer, tmp_path):
    from src.utils.release_store import copy_release

    remote, local, requests = transfer
    packed = tmp_path / "packed"
    copy_release(remote, packed, "v1")
    db = DATABASE
    shutil.copyfile(packed / db, remote / db)
    assert download_release(HOST, ROOT, "v1", local, compact=True) == 1
    assert requests == [MANIFEST, db]
    assert verify_release(local) == 1
    assert download_release(HOST, ROOT, "v1", local, compact=True) == 0
    assert not (local / PREDICTIONS).exists()


def test_missing_only_and_immutable_manifest(transfer):
    remote, local, requests = transfer
    expected = file_hash(remote / MANIFEST)
    assert download_release(HOST, ROOT, "v1", local, manifest_sha256=expected) == 1
    assert requests == [MANIFEST, DATABASE]
    assert verify_release(local) == 1
    requests.clear()
    assert download_release(HOST, ROOT, output=local) == 0
    assert not requests
    (local / DATABASE).unlink()
    assert download_release(HOST, ROOT, output=local) == 1
    assert requests == [DATABASE]
    (remote / MANIFEST).write_bytes((remote / MANIFEST).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Manifest checksum mismatch"):
        download_release(HOST, ROOT, output=local)
    assert file_hash(local / MANIFEST) == expected


def test_wrong_digest_prevents_transfers(transfer):
    _, local, requests = transfer
    with pytest.raises(ValueError, match="remote manifest checksum"):
        download_release(HOST, ROOT, output=local, manifest_sha256="0" * 64)
    assert not requests


def test_conflicting_local_file_is_never_replaced(transfer):
    _, local, requests = transfer
    (local / PAIR).mkdir(parents=True)
    (local / PREDICTIONS).write_bytes(b"existing private output")
    with pytest.raises(ValueError, match="Loose files already exist"):
        download_release(HOST, ROOT, output=local)
    assert requests == [MANIFEST]
    assert (local / PREDICTIONS).read_bytes() == b"existing private output"
    assert not (local / MANIFEST).exists()


def test_corrupt_file_does_not_publish_release(transfer):
    remote, local, _ = transfer
    (remote / PREDICTIONS).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_release(HOST, ROOT, output=local)
    assert not (local / MANIFEST).exists()
    assert not (local / PREDICTIONS).exists()
    assert not (local / METRICS).exists()
    assert not (local / DATABASE).exists()


def test_wrong_fold_coverage_rejected_even_when_hash_matches(transfer):
    remote, local, _ = transfer
    data = json.loads((remote / METRICS).read_bytes())
    del data["folds"]["5"]
    (remote / METRICS).write_text(json.dumps(data))
    manifest = json.loads((remote / MANIFEST).read_bytes())
    manifest["records"][0]["metrics_sha256"] = file_hash(remote / METRICS)
    (remote / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fold coverage"):
        download_release(HOST, ROOT, output=local)
    assert not (local / METRICS).exists()
    assert not (local / DATABASE).exists()
    assert not (local / MANIFEST).exists()


@pytest.mark.parametrize("bad", [None, [0.1], [float("nan"), 0.9]])
def test_invalid_predictions_rejected_even_when_hash_matches(transfer, bad):
    remote, local, _ = transfer
    with np.load(remote / PREDICTIONS) as archive:
        arrays = dict(archive)
    if bad is None:
        del arrays["fold_5_y_prob"]
    else:
        arrays["fold_5_y_prob"] = bad
    np.savez(remote / PREDICTIONS, **arrays)
    manifest = json.loads((remote / MANIFEST).read_bytes())
    manifest["records"][0]["predictions_sha256"] = file_hash(remote / PREDICTIONS)
    (remote / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="prediction archive|y_prob"):
        download_release(HOST, ROOT, output=local)
    assert not any((local / path).exists() for path in (MANIFEST, DATABASE, PREDICTIONS, METRICS))


def test_changed_remote_manifest_stops_publication(transfer, monkeypatch):
    remote, local, _ = transfer
    run = subprocess.run

    def modify_during_download(args, **kwargs):
        response = run(args, **kwargs)
        if b"v1.sqlite3" in kwargs["input"]:
            (remote / MANIFEST).write_text("{}")
        return response

    monkeypatch.setattr(subprocess, "run", modify_during_download)
    with pytest.raises(ValueError, match="Manifest changed"):
        download_release(HOST, ROOT, output=local)
    assert not (local / MANIFEST).exists()
    assert not (local / PREDICTIONS).exists()


def test_concurrent_file_never_overwritten(transfer, monkeypatch):
    _, local, _ = transfer
    run = subprocess.run

    def write_during_download(args, **kwargs):
        response = run(args, **kwargs)
        if b"v1.sqlite3" in kwargs["input"]:
            (local / PAIR).mkdir(parents=True)
            (local / DATABASE).write_bytes(b"concurrent")
        return response

    monkeypatch.setattr(subprocess, "run", write_during_download)
    with pytest.raises(FileExistsError):
        download_release(HOST, ROOT, output=local)
    assert (local / DATABASE).read_bytes() == b"concurrent"
    assert not (local / MANIFEST).exists()


@pytest.mark.parametrize(
    "path",
    [
        "../results/catboost/v1",
        "pd/german/../v1",
        "pd/german/con/v1",
        "pd/german./catboost/v1",
        "pd//german/catboost/v1",
        "pd/german/catboost/v2",
    ],
)
def test_noncanonical_or_unsafe_paths_are_not_fetched(transfer, path):
    remote, local, requests = transfer
    manifest = json.loads((remote / MANIFEST).read_bytes())
    manifest["records"][0]["path"] = path
    (remote / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        download_release(HOST, ROOT, output=local)
    assert requests == [MANIFEST]
    assert not (local / MANIFEST).exists()


@pytest.mark.parametrize(
    ("host", "root", "version"),
    [
        ("-oProxyCommand=bad", ROOT, "v1"),
        (HOST, "/path\nother", "v1"),
        (HOST, "/project/../output", "v1"),
        (HOST, ROOT, "../v1"),
        (HOST, ROOT, "latest"),
    ],
)
def test_invalid_arguments_rejected_before_connection(host, root, version, monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unexpected SSH call"))
    with pytest.raises(ValueError):
        download_release(host, root, version, tmp_path)


@pytest.mark.parametrize(
    ("status", "response"),
    [
        (0, b""),
        (7, b'CREDITARENA [0,"ok","error"]'),
        (7, b'CREDITARENA [7,"ok",""]'),
    ],
)
def test_unverified_gateway_stops_transfers(status, response, monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda args, **k: subprocess.CompletedProcess(args, status, response, b""),
    )
    with pytest.raises(RuntimeError):
        download_release(HOST, ROOT, output=tmp_path)
