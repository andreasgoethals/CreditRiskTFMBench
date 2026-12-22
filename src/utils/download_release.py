"""Download an immutable, private Experiment 1 release from VSC to the workstation."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from src.utils.file_hash import file_hash
from src.utils.release_store import Member, partition
from src.utils.releases import PAPER_RELEASE, _index, _verify, _version_key

_OPTIONS = [
    "-F",
    "none",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ConnectionAttempts=1",
    "-o",
    "ServerAliveInterval=5",
    "-o",
    "ServerAliveCountMax=2",
]
_DIGEST = re.compile("[0-9a-f]{64}")


def _client(name: str) -> str:
    if os.name == "nt":
        return str(Path(os.environ["WINDIR"]) / "System32" / "OpenSSH" / f"{name}.exe")
    return name


def _remote(host: str, script: str, expected: int = 0) -> tuple[str, str]:
    # Some VSC gateways drop raw stderr and ignore commands after the host.
    # Send LF bytes on stdin and verify the captured status against SSH itself.
    envelope = f"""python3 - <<'PY'
import json, subprocess
p = subprocess.run(["bash", "-c", {script!r}], capture_output=True, text=True, timeout=20)
print("CREDITARENA " + json.dumps([p.returncode, p.stdout, p.stderr]))
raise SystemExit(p.returncode)
PY
exit $?
"""
    proc = subprocess.run(
        [_client("ssh"), "-T", *_OPTIONS, host],
        input=envelope.encode(),
        capture_output=True,
        timeout=30,
    )
    marker = b"CREDITARENA "
    messages = [
        line.removeprefix(marker) for line in proc.stdout.splitlines() if line.startswith(marker)
    ]
    if len(messages) != 1 or proc.returncode != expected:
        detail = proc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"Unverified VSC command channel (status {proc.returncode}): {detail}")
    status, stdout, stderr = json.loads(messages[0])
    if status != proc.returncode:
        raise RuntimeError("SSH and VSC command status disagree")
    return stdout, stderr


def _fetch(host: str, root: str, paths: list[Path], stage: Path) -> None:
    """Fetch explicit paths over a single OpenSSH session per batch."""
    for path in paths:
        (stage / path).parent.mkdir(parents=True, exist_ok=True)
    batch = "".join(f'get "{root}/{p.as_posix()}" "{p.as_posix()}"\n' for p in paths)
    proc = subprocess.run(
        [_client("sftp"), "-S", _client("ssh"), *_OPTIONS, "-b", "-", host],
        cwd=stage,
        input=batch.encode(),
        capture_output=True,
        timeout=600,
    )
    if proc.returncode:
        raise RuntimeError(f"VSC download failed: {proc.stderr.decode(errors='replace').strip()}")


def _checked_path(path: Path) -> Path:
    if path.resolve() != path or (path.exists() and not path.is_file()):
        raise ValueError(f"Unsafe local release path: {path}")
    return path


def _publish(source: Path, destination: Path) -> None:
    # Hard links on the same volume are atomic and fail if another writer won.
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, _checked_path(destination))


def download_release(
    host: str,
    root: str,
    version: str = PAPER_RELEASE,
    output: Path = Path("output"),
    *,
    manifest_sha256: str | None = None,
    compact: bool = False,
) -> int:
    """Return the number of missing result files fetched, preserving all local files."""
    _version_key(version)
    if not re.fullmatch(r"(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
        raise ValueError("Use an explicit SSH hostname, optionally prefixed with user@")
    root = root.rstrip("/")
    if not re.fullmatch(r"(?:/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)+", root):
        raise ValueError("Expected an absolute VSC output directory")
    if manifest_sha256 is not None and not _DIGEST.fullmatch(manifest_sha256):
        raise ValueError("Expected a lowercase SHA-256 manifest digest")
    if _remote(host, "printf ok; printf error >&2; exit 7", 7) != ("ok", "error"):
        raise RuntimeError("Unverified VSC output streams")

    relative = Path("experiment1/releases") / f"{version}.json"
    checksum = f"sha256sum < {root}/{relative.as_posix()}"
    remote_hash, error = _remote(host, checksum)
    digest = remote_hash.split(" ", 1)[0]
    if error or not _DIGEST.fullmatch(digest) or (manifest_sha256 and manifest_sha256 != digest):
        raise ValueError("Unexpected remote manifest checksum")

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = _checked_path(output / relative)
    with tempfile.TemporaryDirectory(dir=output, prefix=".creditarena-") as work:
        stage = Path(work)
        manifest = target
        if not target.exists():
            _fetch(host, root, [relative], stage)
            manifest = stage / relative
        if file_hash(manifest) != digest:
            raise ValueError(f"Manifest checksum mismatch: {manifest}")

        data = json.loads(manifest.read_bytes())
        index = _index(target, data, compact=compact)
        missing = []

        def locate(path: Path | Member, sha: str) -> Path | Member:
            if not isinstance(sha, str) or not _DIGEST.fullmatch(sha):
                raise ValueError(f"Invalid checksum for {path}")
            if isinstance(path, Member):
                if _checked_path(path.logical).exists():
                    raise ValueError("Loose files already exist. Use a separate compact tree.")
                if _checked_path(path.database).exists():
                    return path
                relative_db = path.database.relative_to(output)
                if relative_db not in missing:
                    missing.append(relative_db)
                return Member(stage / path.logical.relative_to(output), path.digest)
            if partition(path).exists():
                raise ValueError("Compact results already exist. Use --compact or a separate tree.")
            if _checked_path(path).exists():
                if file_hash(path) != sha:
                    raise ValueError(f"Existing file checksum mismatch: {path}")
                return path
            relative_path = path.relative_to(output)
            missing.append(relative_path)
            return stage / relative_path

        incoming = {
            key: replace(
                entry,
                metrics=locate(entry.metrics, entry.metrics_sha256),
                predictions=locate(entry.predictions, entry.predictions_sha256),
            )
            for key, entry in index.items()
        }
        for offset in range(0, len(missing), 128):
            _fetch(host, root, missing[offset : offset + 128], stage)

        # Verify checksums, identities, folds, bias and timing before publishing any file.
        _verify(incoming, version=version)
        if (missing or manifest != target) and (
            _remote(host, checksum) != (remote_hash, "") or file_hash(manifest) != digest
        ):
            raise ValueError("Manifest changed during transfer")
        for path in missing:
            _publish(stage / path, output / path)
        if manifest != target:
            _publish(manifest, target)
    return len(missing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="user@hostname for native OpenSSH")
    parser.add_argument(
        "--root", required=True, help="Absolute VSC output path containing experiment1/"
    )
    parser.add_argument("--version", default=PAPER_RELEASE, help="Explicit release, e.g. v1")
    parser.add_argument("--compact", action="store_true", help="Fetch sealed dataset partitions from a compact source")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--manifest-sha256", help="Optional independently recorded manifest digest")
    args = parser.parse_args()
    try:
        count = download_release(**vars(args))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"Download failed: {exc}\n")
    print(f"Verified {args.version} in {args.output}. Downloaded {count} missing result files.")


if __name__ == "__main__":
    main()
