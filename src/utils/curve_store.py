"""Transactional storage for train-only curves, one database per dataset and method."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import stat
import zlib
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import numpy as np

DATABASE = "points.sqlite3"
_SCHEMA = 1
_SHARED_DATABASE = "A writable curve database must have one physical path."


@contextmanager
def _directory_lock(folder, write):
    # GPFS workers may be on different nodes. Serialize short commits, never training.
    # Windows workstations use SQLite's own byte-range locks.
    if os.name == "nt":
        yield
        return
    import fcntl

    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        yield
    finally:
        os.close(fd)


@contextmanager
def _hold_drive_reader(path):
    """Allow a Windows sync client's temporary name only while writes are excluded."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wintypes.HANDLE
    kernel.CreateFileW.restype = kernel.FindFirstFileNameW.restype = handle
    invalid = handle(-1).value

    # FILE_SHARE_READ denies changes and renames through either name for the entire read.
    generic_read, share_read, open_existing = 0x80000000, 1, 3
    held = kernel.CreateFileW(str(path), generic_read, share_read, None, open_existing, 0, None)
    if held == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # Windows returns volume-relative paths, including the requested name.
        buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buf))
        search = kernel.FindFirstFileNameW(str(path), 0, ctypes.byref(size), buf)
        if search == invalid:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            names = {Path(path.anchor) / buf.value}
            size.value = len(buf)
            if kernel.FindNextFileNameW(handle(search), ctypes.byref(size), buf):
                names.add(Path(path.anchor) / buf.value)
        finally:
            kernel.FindClose(handle(search))

        names.discard(path)
        if len(names) != 1 or path.stat().st_nlink != 2:
            raise ValueError(_SHARED_DATABASE)
        alias = names.pop()
        if (
            alias.parent.name != ".tmp.driveupload"
            or alias.parent.parent not in path.parents
            or not alias.name.isdecimal()
            or not alias.samefile(path)
            or _has_sidecar(path)
            or _has_sidecar(alias)
        ):
            raise ValueError(_SHARED_DATABASE)
        yield
    finally:
        kernel.CloseHandle(handle(held))


def _has_sidecar(path):
    return any(os.path.lexists(str(path) + suffix) for suffix in ("-journal", "-wal", "-shm"))


@contextmanager
def database(path: Path, *, write=False):
    """Use rollback journals, never a shared-memory WAL on the cluster."""
    with _directory_lock(path.parent, write), ExitStack() as reader:
        if path.is_symlink():
            raise ValueError("A curve database cannot be a symbolic link.")
        mode = "rwc" if write else "ro"
        if path.exists() and path.stat().st_nlink != 1:
            # SQLite rollback journals are path-specific. Never write via an alias.
            if write or _has_sidecar(path):
                raise ValueError(_SHARED_DATABASE)
            info = path.stat()
            if not info.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                mode = "ro&immutable=1"
            elif os.name == "nt" and info.st_nlink == 2:
                # Drive temporarily links uploads. Keep the normal read-only SQLite checks.
                reader.enter_context(_hold_drive_reader(path.absolute()))
            else:
                raise ValueError(_SHARED_DATABASE)
        uri = path.absolute().as_uri() + "?mode=" + mode
        with closing(sqlite3.connect(uri, uri=True, timeout=120)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
            with db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if not version and write:
                    db.execute(
                        "CREATE TABLE fits (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, "
                        "identity TEXT UNIQUE NOT NULL, metadata TEXT NOT NULL, sha256 TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE predictions (id INTEGER PRIMARY KEY REFERENCES fits, "
                        "data BLOB NOT NULL)"
                    )
                    db.execute(f"PRAGMA user_version={_SCHEMA}")
                elif version != _SCHEMA:
                    raise ValueError(f"Unknown curve database schema in {path}")
                yield db


def _validate(metadata, raw, expected=None):
    point = json.loads(metadata)
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    if (
        not isinstance(point, dict)
        or not point.get("identity")
        or (expected is not None and point["identity"] != expected)
        or not isinstance(point.get("metrics"), dict)
        or not point["metrics"]
        or not all(type(v) in (int, float) and np.isfinite(v) for v in point["metrics"].values())
        or not isinstance(array, np.ndarray)
        or array.dtype.kind not in "biuf"
        or array.shape != (point.get("test_rows"),)
        or not np.isfinite(array).all()
    ):
        raise ValueError("Curve fit has different inputs or incomplete predictions.")
    return point, array


def _digest(metadata, raw):
    return hashlib.sha256(metadata.encode("utf-8") + b"\0" + raw).hexdigest()


def insert_fit(db, name, metadata, raw):
    """Keep the original JSON and NPY precision. Scores need no BLOB reads."""
    point, _ = _validate(metadata, raw)
    digest = _digest(metadata, raw)
    row = db.execute(
        "INSERT INTO fits(name,identity,metadata,sha256) VALUES (?,?,?,?)",
        (name, point["identity"], metadata, digest),
    )
    db.execute("INSERT INTO predictions VALUES (?,?)", (row.lastrowid, zlib.compress(raw, 1)))
    return digest


def _decode(metadata, digest, data, expected=None):
    if data is None:
        raise ValueError("Missing curve predictions.")
    try:
        raw = zlib.decompress(data)
    except (zlib.error, TypeError) as exc:
        raise ValueError("Corrupt curve predictions.") from exc
    if _digest(metadata, raw) != digest:
        raise ValueError("Corrupt curve fit.")
    return _validate(metadata, raw, expected)


def _existing(db, name, identity):
    row = db.execute(
        "SELECT metadata,sha256,data FROM fits LEFT JOIN predictions USING(id) WHERE name=?",
        (name,),
    ).fetchone()
    if row is None:
        return False
    _decode(*row, expected=identity)
    return True


def completed(path, name, identity):
    """A resume hit requires the same fit identity and intact predictions."""
    if not path.exists():
        return False
    # Opening for write also recovers a hot rollback journal after a killed worker.
    with database(path, write=True) as db:
        return _existing(db, name, identity)


def save_fit(path, name, record, predictions):
    raw = io.BytesIO()
    np.save(raw, predictions, allow_pickle=False)
    metadata = json.dumps(record, sort_keys=True, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with database(path, write=True) as db:
        if not _existing(db, name, record["identity"]):
            insert_fit(db, name, metadata, raw.getvalue())
            if not _existing(db, name, record["identity"]):
                raise ValueError("Fit was not saved.")


def read_fit(path, name):
    """Read one logical point by its original filename stem."""
    with database(path) as db:
        row = db.execute(
            "SELECT metadata,sha256,data FROM fits JOIN predictions USING(id) WHERE name=?", (name,)
        ).fetchone()
        if row is None:
            raise KeyError(name)
        return _decode(*row)


def metadata_rows(path):
    with database(path) as db:
        rows = db.execute(
            "SELECT name, metadata FROM fits JOIN predictions USING(id) ORDER BY name"
        ).fetchall()
        if db.execute("SELECT COUNT(*) FROM fits").fetchone()[0] != len(rows):
            raise ValueError(f"Missing prediction rows in {path}")
    return rows


def verify_database(path):
    """Read back every prediction and return the validated logical content hashes."""
    with database(path) as db:
        if (
            db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
            or db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError(f"Database integrity check failed for {path}")
        checks = {}
        for name, identity, meta, digest, data in db.execute(
            "SELECT name,identity,metadata,sha256,data FROM fits LEFT JOIN predictions USING(id)"
        ):
            _decode(meta, digest, data, expected=identity)
            checks[name] = digest
        return checks
