"""Immutable Experiment 1 partitions. Each row preserves both original byte streams."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from src.utils.file_hash import file_hash


def partition(path: Path) -> Path:
    """Map task/dataset/method/version/file to task/dataset/version.sqlite3."""
    return path.parents[2] / (path.parent.name + ".sqlite3")


@contextmanager
def _reader(path: Path):
    # immutable=1 ignores journals. A live or interrupted database is never an input.
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.resolve() != path.absolute() or any(
        os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal")
    ):
        raise ValueError(f"Expected a closed, unlinked database: {path}")
    try:
        with closing(
            sqlite3.connect(path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            db.execute("PRAGMA trusted_schema = OFF")
            if db.execute("PRAGMA user_version").fetchone() != (1,):
                raise ValueError(f"Unknown result partition format: {path}")
            yield db
    except sqlite3.Error as exc:
        raise ValueError(f"Invalid result partition: {path}") from exc


@dataclass(frozen=True)
class Member:
    """Read-only release file. Keep its original logical path distinct from the database."""

    logical: Path
    digest: str

    @property
    def database(self):
        return partition(self.logical)

    @property
    def key(self):
        return "/".join(self.logical.parts[-5:-1])

    @property
    def name(self):
        return self.logical.name

    @property
    def parts(self):
        return self.logical.parts

    @property
    def parent(self):
        return self.logical.parent

    def is_file(self):
        if not self.database.is_file():
            return False
        with _reader(self.database) as db:
            return (
                db.execute("SELECT 1 FROM results WHERE path = ?", (self.key,)).fetchone()
                is not None
            )

    exists = is_file

    def read_bytes(self):
        if os.path.lexists(self.logical):
            if not self.database.exists():
                raise ValueError("Archived results require offline conversion with --compact")
            raise ValueError(f"Ambiguous loose and compact result: {self.logical}")
        field = {"metrics.json": "metrics", "predictions.npz": "predictions"}[self.name]
        with _reader(self.database) as db:
            row = db.execute(f"SELECT {field} FROM results WHERE path = ?", (self.key,)).fetchone()
        if row is None:
            raise FileNotFoundError(self.logical)
        if not isinstance(row[0], bytes) or hashlib.sha256(row[0]).hexdigest() != self.digest:
            raise ValueError(f"Checksum mismatch: {self.logical}")
        return row[0]

    def read_text(self, encoding="utf-8"):
        return self.read_bytes().decode(encoding)

    def open(self, mode="rb"):
        if mode != "rb":
            raise ValueError("Release members are read-only binary streams.")
        return io.BytesIO(self.read_bytes())


def array_input(path: Path | Member):
    """Supply NumPy a real path or a fresh seekable stream for one packed result."""
    return path.open("rb") if isinstance(path, Member) else path


def check_partition(path: Path, keys: set[str]):
    with _reader(path) as db:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError(f"Corrupt partition: {path}")
        rows = db.execute("SELECT path FROM results").fetchall()
        if len(rows) != len(keys) or {row[0] for row in rows} != keys:
            raise ValueError(f"Unexpected result inventory: {path}")


def _write(path: Path, entries):
    # Create SQLite only on local temporary storage. The destination sees a sealed file.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA user_version = 1")
        db.execute(
            "CREATE TABLE results(path TEXT PRIMARY KEY, metrics BLOB NOT NULL, "
            "predictions BLOB NOT NULL)"
        )
        for key, pair in sorted(entries.items()):
            db.execute(
                "INSERT INTO results VALUES(?, ?, ?)",
                (key, pair.metrics.read_bytes(), pair.predictions.read_bytes()),
            )


def _publish(source: Path, target: Path):
    """Install a verified file without clobbering another publisher."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() != target.absolute():
        raise ValueError(f"Unsafe destination: {target}")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".incoming-") as work:
        candidate = Path(work) / target.name
        shutil.copyfile(source, candidate)
        if file_hash(source) != file_hash(candidate):
            raise ValueError(f"Copy mismatch: {target}")
        os.link(candidate, target)


def write_partitions(target: Path, records, *, unpack: bool = False):
    """Resume a checked copy without replacing existing partitions or loose files."""
    groups = defaultdict(dict)
    for row, pair in records:
        key = row["path"]
        logical = target / key / "metrics.json"
        if logical.resolve() != logical.absolute() or not logical.absolute().is_relative_to(
            target.absolute()
        ):
            raise ValueError(f"Unsafe destination: {logical}")
        if unpack:
            if partition(logical).exists():
                raise ValueError(f"Refusing a mixed destination: {logical}")
            for src in (pair.metrics, pair.predictions):
                dst = logical.parent / src.name
                if dst.resolve() != dst.absolute():
                    raise ValueError(f"Unsafe destination: {dst}")
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".restore-") as work:
                        staged = Path(work) / src.name
                        staged.write_bytes(src.read_bytes())
                        os.link(staged, dst)
        else:
            if logical.parent.exists():
                raise ValueError(f"Refusing a mixed destination: {logical.parent}")
            groups[partition(logical)][key] = pair
    for path, entries in groups.items():
        if not path.exists():
            with tempfile.TemporaryDirectory(prefix="release-") as work:
                source = Path(work) / path.name
                _write(source, entries)
                check_partition(source, set(entries))
                _publish(source, path)
        check_partition(path, set(entries))


def copy_release(base: Path, dest: Path, version: str, *, unpack=False):
    """Copy an immutable release and its ancestors. Publish each original manifest last."""
    from src.utils.releases import _index, _verify, _version_key

    base, dest = Path(base).resolve(), Path(dest).absolute()
    if dest.resolve() != dest or base.is_relative_to(dest) or dest.is_relative_to(base):
        raise ValueError("Use a separate, unlinked output tree.")
    _version_key(version)
    complete = set()

    def copy_version(v):
        if v in complete:
            return
        rel = Path("experiment1/releases") / (v + ".json")
        manifest = base / rel
        original = manifest.read_bytes()
        plan = json.loads(original)
        pairs = _index(manifest, plan, compact=None)
        _verify(pairs, version=v)
        target = dest / rel
        if target.resolve() != target or (target.exists() and target.read_bytes() != original):
            raise ValueError(f"Conflicting release manifest: {target}")
        for origin in sorted({record["path"].split("/")[-1] for record in plan["records"]} - {v}):
            if _version_key(origin) >= _version_key(v):
                raise ValueError(f"Invalid inherited version: {origin}")
            copy_version(origin)
        fresh = [
            (row, pairs[row["task"], row["dataset"], row["method"]])
            for row in plan["records"]
            if row["path"].endswith("/" + v)
        ]
        write_partitions(dest / "experiment1/results", fresh, unpack=unpack)
        _verify(_index(target, plan, compact=not unpack), version=v)
        if manifest.read_bytes() != original:
            raise ValueError(f"Source manifest changed: {manifest}")
        if not target.exists():
            with tempfile.TemporaryDirectory(prefix="manifest-") as work:
                sealed = Path(work) / target.name
                sealed.write_bytes(original)
                _publish(sealed, target)
        complete.add(v)

    copy_version(version)
    return dest / "experiment1/releases" / (version + ".json")
