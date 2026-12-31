"""Execute the analysis notebooks and collect their final reports.

Each notebook runs in a fresh kernel from the project environment. The runner
builds shared summaries before starting its independent workers. Each successful
run updates the corresponding file in ``notebooks/``. The runner collects the
reports in notebook order in ``output/All_Results.md``. Partial reruns
replace only the corresponding report sections. The results audit runs without
contributing a report. See RUN_SKIP for the opt-in notebooks.

Use --analysis-only for the reviewed offline notebooks without model fits.
Use --all to include the training example, diagnostics and browser capture.
Use --list to inspect discovery, a group or group/name for a partial run,
--output-only to keep a run separate, and --md-only to collect
existing outputs. See --help for kernel and concurrency options.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from contextlib import suppress
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.paths import (  # noqa: E402
    PROJECT_ROOT,
    analysis_results_root,
    cache_root,
    experiment_results_dir,
    figure_root,
)
from src.utils.releases import published  # noqa: E402

# Training examples, paired diagnostics and browser captures have extra requirements.
RUN_SKIP = {"Individual_Method_Runner", "Benchmark_diagnostics", "Response_letter", "Supplement_CreditArena"}
# Opt in by explicit path after review. The general PD notebook also fits HMEQ
# controls, even though its other plots only read recorded predictions.
ANALYSIS_ONLY = frozenset({
    "general/Data_Exploration", "general/Results_Checking",
    "general/Experiment1.2-PD-Stat", "general/Experiment1.3-PD-FamilyStat",
    "general/Experiment1.4-LGD", "general/Experiment1.5-LGD-Stat",
    "general/Experiment1.6-LGD-FamilyStat", "general/Experiment2.1-PD",
    "general/Experiment2.2-LGD", "general/Experiment3",
    "paper/Data_Exploration", "paper/Experiment1", "paper/Experiment2", "paper/Experiment3",
})
NO_COLLECT = RUN_SKIP | {"Results_Checking"}
# Back-compat alias (older callers / tests referenced this name).
EXEMPT_STEMS = NO_COLLECT


def _default_venv() -> Path:
    """Prefer the environment owned by this checkout, keeping historical launchers usable."""
    from src.utils.dev_paths import checked_child, work_dir

    active = os.environ.get("UV_PROJECT_ENVIRONMENT")
    if active and Path(sys.prefix) == Path(active):
        return Path(sys.prefix)
    if not os.environ.get("VSC_DATA"):
        try:
            work = work_dir()
            candidate = checked_child(work, ".venv")
            if (work / ".project-root").is_file() and venv_python(candidate):
                return candidate
        except (ValueError, OSError):
            # Another checkout may own the default work folder.
            pass
    for name in ("creditrisktfmbenchvenv", "tabpfncreditvenv"):
        legacy = PROJECT_ROOT / name
        if venv_python(legacy):
            return legacy
    return Path(sys.prefix)


NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
RESULTS_MD_NAME = "All_Results.md"
# Wall-clock time of each notebook's last successful run (untracked), used to
# start the slowest notebooks first under ``-j``. Notebooks without a record
# use the seed below, which reflects the curve notebooks' large receipt sets.
DURATIONS_FILE = cache_root() / "notebook_durations.json"
_SEED_SECONDS = {"Experiment2.1-PD": 900, "Results_Checking": 800, "Experiment3": 700,
                 "Experiment2.2-LGD": 300, "Experiment1.1-PD": 200, "Experiment1.4-LGD": 170}


def _load_durations() -> dict[str, float]:
    try:
        data = json.loads(DURATIONS_FILE.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in data.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _save_durations(update: dict[str, float]) -> None:
    if not update:
        return
    try:
        merged = {**_load_durations(), **{k: round(v, 1) for k, v in update.items()}}
        DURATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        DURATIONS_FILE.write_text(json.dumps(merged, indent=1, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def longest_first(targets: Sequence[Path]) -> list[Path]:
    """Order for parallel submission: expected duration descending, folder order on ties."""
    known = {**_SEED_SECONDS, **_load_durations()}
    return sorted(targets, key=lambda p: -known.get(_notebook_key(p), known.get(p.stem, 60.0)))


# ============================================================================
#  Notebook discovery / ordering
# ============================================================================

def _natural_key(name: str):
    """Sort key so Experiment1.2 < Experiment1.10 < Experiment2.1 (folder order)."""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", name)]


def _notebook_key(path: Path, notebooks_dir: Path = NOTEBOOKS_DIR) -> str:
    """Stable display/section identifier: ``stem`` at root, ``group/stem`` when nested."""
    try:
        rel = path.resolve().relative_to(notebooks_dir.resolve())
        return rel.with_suffix("").as_posix()
    except ValueError:
        return path.stem


def discover_notebooks(notebooks_dir: Path = NOTEBOOKS_DIR,
                       *, include_exempt: bool = False) -> list[Path]:
    """All runnable ``.ipynb`` in folder (natural-sort) order. ``Results_Checking``
    IS included (it gets re-run). Pass ``include_exempt`` to include opt-in
    notebooks as well. Checkpoint notebooks are ignored."""
    nbs = [p for p in notebooks_dir.rglob("*.ipynb")
           if ".ipynb_checkpoints" not in p.parts]
    if not include_exempt:
        nbs = [p for p in nbs if p.stem not in RUN_SKIP]
    return sorted(nbs, key=lambda p: _natural_key(_notebook_key(p, notebooks_dir)))


def resolve_targets(names: Sequence[str], notebooks_dir: Path = NOTEBOOKS_DIR) -> list[Path]:
    """Map user-supplied names/stems/groups/paths to notebook paths, preserving folder
    order. Accepts ``Experiment2.1-PD``, ``general/Experiment2.1-PD``, ``paper``,
    ``Experiment2.1-PD.ipynb`` or a path."""
    if not names:
        return discover_notebooks(notebooks_dir)
    all_nbs = [p for p in notebooks_dir.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts]
    by_key = {_notebook_key(p, notebooks_dir): p for p in all_nbs}
    by_stem: dict[str, list[Path]] = {}
    for p in all_nbs:
        by_stem.setdefault(p.stem, []).append(p)
    chosen: list[Path] = []
    for n in names:
        cand = Path(n)
        if cand.exists() and cand.suffix == ".ipynb":
            chosen.append(cand.resolve())
            continue
        norm = str(n).replace("\\", "/").strip("/")
        if norm.endswith(".ipynb"):
            norm = norm[:-len(".ipynb")]
        group_dir = notebooks_dir / norm
        if group_dir.is_dir():
            chosen.extend(discover_notebooks(group_dir))
            continue
        if norm in by_key:
            chosen.append(by_key[norm])
            continue
        stem = cand.stem if cand.suffix == ".ipynb" else norm
        if stem in by_stem:
            chosen.extend(by_stem[stem])
        else:
            raise SystemExit(f"Unknown notebook: {n!r}. Known: {sorted(by_key)}")
    # de-dup, keep folder order
    uniq = {p.resolve(): p for p in chosen}
    return sorted(uniq.values(), key=lambda p: _natural_key(_notebook_key(p, notebooks_dir)))


# ============================================================================
#  Notebook file I/O
# ============================================================================

# Sync clients and scanners can briefly lock an executed notebook on Windows.
# Eight attempts with exponential backoff allow about 51 seconds for release.
_IO_ATTEMPTS = 8
_IO_BACKOFF_S = 0.4

# Serialize atomic replacements, while kernels continue in parallel.
_WRITE_LOCK = threading.Lock()


def _retry_io(action, path: Path, what: str):
    """Run ``action`` , retrying transient OSErrors on ``path``."""
    delay = _IO_BACKOFF_S
    for attempt in range(1, _IO_ATTEMPTS + 1):
        try:
            return action()
        except FileNotFoundError:
            raise
        except OSError as exc:
            if attempt == _IO_ATTEMPTS:
                raise OSError(
                    f"could not {what} {path.name} after {_IO_ATTEMPTS} attempts "
                    f"over ~{_IO_BACKOFF_S * (2 ** (_IO_ATTEMPTS - 1) - 1):.0f}s "
                    f"({type(exc).__name__}: {exc}). If this repo sits in a "
                    f"OneDrive/Google Drive folder, pause syncing or exclude it "
                    f"-- or rerun with -j 1."
                ) from exc
            time.sleep(delay)
            delay *= 2


def read_notebook_text(path: Path) -> str:
    """``path.read_text`` with retries (see :func:`_retry_io`)."""
    return _retry_io(lambda: path.read_text(encoding="utf-8"), path, "read")


def write_notebook_text(path: Path, text: str) -> None:
    """Atomically replace ``path``'s contents, with retries.

    ``Path.write_text`` truncates the file and then fills it, so a concurrent
    reader can see an empty or partial notebook. Writing a sibling temp file and
    ``os.replace``-ing it is atomic on Windows and POSIX alike, which removes
    that window entirely.
    """
    def _do() -> None:
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".notebook-") as work:
            tmp = Path(work) / "notebook.tmp"
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)

    with _WRITE_LOCK:                # see _WRITE_LOCK: never two replaces at once
        _retry_io(_do, path, "write")


def clear_notebook(path: Path) -> None:
    """Strip every code cell's outputs and reset its execution count, in place."""
    nb = json.loads(read_notebook_text(path))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    write_notebook_text(path, json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


# ============================================================================
#  Output harvesting -> Markdown
# ============================================================================

def _as_text(value) -> str:
    """nbformat stores stream/text either as a str or a list of str lines."""
    if isinstance(value, list):
        return "".join(value)
    return value or ""


def harvest_stdout(nb: dict, *, include_results: bool = False,
                   include_errors: bool = True) -> str:
    """Concatenate the printed (stdout) text of every code cell, in cell order.

    ``include_results`` also pulls ``text/plain`` execute_result / display_data
    (off by default -- it tends to duplicate printed text as an ugly repr).
    ``include_errors`` appends a one-line marker for any cell that raised, so a
    failed run is never silently blank.
    """
    chunks: list[str] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            ot = out.get("output_type")
            if ot == "stream" and out.get("name") == "stdout":
                chunks.append(_as_text(out.get("text")))
            elif ot in ("execute_result", "display_data") and include_results:
                txt = (out.get("data") or {}).get("text/plain")
                if txt is not None:
                    chunks.append(_as_text(txt) + "\n")
            elif ot == "error" and include_errors:
                ename, evalue = out.get("ename", "Error"), out.get("evalue", "")
                chunks.append(f"\n[!] cell raised {ename}: {evalue}\n")
    return "".join(chunks).strip("\n")


def notebook_title(nb: dict, fallback: str) -> str:
    """First top-level Markdown heading (``# ...``) in the notebook, else fallback."""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            for line in _as_text("".join(cell.get("source", []))).splitlines():
                m = re.match(r"#{1,3}\s+(.*\S)", line.strip())
                if m:
                    return m.group(1).strip()
    return fallback


def _fence_for(body: str) -> str:
    """A code fence longer than any backtick run in ``body`` (so it never breaks)."""
    longest = max((len(m) for m in re.findall(r"`+", body)), default=0)
    return "`" * max(3, longest + 1)


def render_block(stem: str, title: str, rel_path: str, body: str, stamp: str) -> str:
    """One self-delimited All_Results.md section, fenced as monospace text."""
    body = "\n".join(line.rstrip() for line in body.splitlines()).strip("\n") or "(no printed output)"
    fence = _fence_for(body)
    return (
        f"<!-- nb:START {stem} -->\n"
        f"## {title}\n\n"
        f"*Source: `notebooks/{rel_path}` — collected {stamp}*\n\n"
        f"{fence}text\n{body}\n{fence}\n"
        f"<!-- nb:END {stem} -->"
    )


_BLOCK_RE = re.compile(r"<!-- nb:START (?P<stem>\S+) -->.*?<!-- nb:END (?P=stem) -->",
                       re.DOTALL)


def parse_existing_blocks(md_text: str) -> dict[str, str]:
    """Map ``stem -> full block text`` (markers included) from an All_Results.md."""
    return {m.group("stem"): m.group(0) for m in _BLOCK_RE.finditer(md_text)}


def update_all_results_md(md_path: Path, fresh_blocks: dict[str, str],
                          ordered_stems: list[str], *, stamp: str) -> None:
    """Rewrite ``All_Results.md`` so each notebook keeps one section in folder
    order: freshly-run notebooks get a new block, the rest are preserved verbatim,
    and sections whose stem is no longer in ``ordered_stems`` (a renamed or removed
    notebook) are pruned so the file never accumulates stale sections.

    ``ordered_stems`` is the canonical (folder-order) list of *collected* notebook
    stems; a section appears only if its stem is in that list and it was either
    just run or already present.
    """
    existing = parse_existing_blocks(md_path.read_text(encoding="utf-8")) if md_path.exists() else {}
    merged = {**existing, **fresh_blocks}

    blocks = [merged[s] for s in ordered_stems if s in merged]
    # Drop any pre-existing section whose stem is no longer a collected notebook
    # (e.g. a renamed or removed notebook) so the file never accumulates stale
    # sections -- but report what was pruned, never silently.
    orphans = sorted(s for s in existing if s not in ordered_stems)
    if orphans:
        print(f"   (pruned {len(orphans)} stale All_Results.md section(s): {', '.join(orphans)})")

    header = (
        "# CreditRiskTFMBench — All Results\n\n"
        f"*Auto-generated by `src/utils/run_notebooks.py` — last updated {stamp}.*\n\n"
        "The general notebooks report the benchmark and coverage of the learning curves. "
        "The paper notebooks produce the manuscript figures.\n\n"
        "See [the notebooks](../notebooks/) for code and inline figures. "
        "For figure descriptions see [the captions](CAPTIONS.md).\n"
    )
    md_path.parent.mkdir(parents=True, exist_ok=True)
    write_notebook_text(md_path, header + "\n" + "\n\n".join(blocks) + "\n")


# ============================================================================
#  Execution (shell out to the venv interpreter so the kernel is the venv)
# ============================================================================

def venv_python(venv_dir: Path) -> Path | None:
    """The interpreter inside ``venv_dir`` (Windows ``Scripts`` or POSIX ``bin``)."""
    for cand in (venv_dir / "Scripts" / "python.exe", venv_dir / "bin" / "python"):
        if cand.exists():
            return cand
    return None


DEFAULT_VENV = _default_venv()


def _check_nbconvert(py: Path) -> None:
    """Fail early, naming exactly which notebook-execution package is missing."""
    probe = subprocess.run(
        [str(py), "-c",
         "import importlib.util as u;"
         "print(' '.join(m for m in ('nbconvert', 'ipykernel') if u.find_spec(m) is None))"],
        capture_output=True, text=True)
    missing = (probe.stdout or "").strip() or ("nbconvert ipykernel" if probe.returncode else "")
    if missing:
        raise SystemExit(
            f"The venv at {py} is missing: {missing.replace(' ', ', ')} "
            "(needed to run notebooks).\n"
            f"   With the venv active:  python -m pip install {missing}\n"
            f"   Or explicitly:         \"{py}\" -m pip install {missing}")


def execute_notebook(path: Path, py: Path, *, timeout: int, allow_errors: bool,
                     kernel_name: str, out_dir: Path, verbose: bool = False,
                     extra_env: dict[str, str] | None = None) -> Path:
    """Restart-and-run ``path`` with a fresh venv kernel; return the executed copy.

    The executed notebook is written into ``out_dir`` (keep that OFF a synced
    filesystem) and the input is left untouched -- see the comment on ``cmd``.

    Quiet by default: nbconvert's own chatter and the harmless Windows
    ``zmq`` ``add_reader`` RuntimeWarning are captured (shown only on failure).
    ``verbose=True`` streams everything live for debugging. ``extra_env`` adds
    variables to the kernel's environment (e.g. the skip-auto-summarize flag)."""
    # Execute from the original directory for project discovery. Keep the
    # temporary output off the synced tree until the kernel has finished.
    cmd = [str(py), "-m", "nbconvert", "--to", "notebook", "--execute",
           "--output-dir", str(out_dir), "--output", path.name,
           "--log-level", "WARN",
           "--ExecutePreprocessor.record_timing=False",
           f"--ExecutePreprocessor.timeout={timeout}",
           f"--ExecutePreprocessor.kernel_name={kernel_name}"]
    if allow_errors:
        cmd.append("--ExecutePreprocessor.allow_errors=True")
    cmd.append(str(path))
    # Silence the cosmetic "Proactor event loop ... add_reader" zmq warning the
    # kernel emits on Windows (kept alongside any filter the user already set).
    zmq_filter = "ignore::RuntimeWarning:zmq._future"
    prior = os.environ.get("PYTHONWARNINGS")
    env = {
        **os.environ,
        "PYTHONWARNINGS": f"{zmq_filter},{prior}" if prior else zmq_filter,
        # Direct Jupyter/VS Code notebook runs refresh captions after each
        # saved project figure. Here we run headlessly and refresh once below,
        # so suppress the per-save hook to avoid repeated CAPTIONS.md writes.
        "CREDITRISKTFMBENCH_AUTO_CAPTIONS": "0",
        **(extra_env or {}),
    }
    if verbose:
        subprocess.run(cmd, check=True, env=env)
    else:
        subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    executed = out_dir / path.name
    if not executed.exists():                 # nbconvert changed its naming
        candidates = sorted(out_dir.glob("*.ipynb"))
        if not candidates:
            raise FileNotFoundError(
                f"nbconvert reported success but wrote no notebook into {out_dir}")
        executed = candidates[0]
    return executed


# ============================================================================
#  Up-front summary build (once per experiment, instead of once per kernel)
# ============================================================================

_EXP_STEM_RE = re.compile(r"^Experiment(\d+)", re.IGNORECASE)


def _experiments_of(targets: Sequence[Path]) -> list[str]:
    """The ``experimentN`` result folders the target notebooks read from."""
    experiments = {f"experiment{m.group(1)}"
                   for p in targets if p.stem != "Experiment0" and (m := _EXP_STEM_RE.match(p.stem))}
    if any(p.stem in {"Benchmark_diagnostics", "Response_letter"} for p in targets):
        experiments.add("experiment1")
    return sorted(experiments)


def _cpu_budget() -> int:
    """Respect process affinity even on interpreters predating process_cpu_count."""
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    try:
        import psutil
    except ImportError:
        return cpus
    if hasattr(psutil.Process, "cpu_affinity"):
        with suppress(psutil.Error, OSError, NotImplementedError):
            return max(1, min(cpus, len(psutil.Process().cpu_affinity())))
    return cpus


def _worker_count(requested: int, count: int) -> int:
    """Reserve desktop headroom and allow about 4 GiB per independent kernel."""
    if requested < 0:
        raise ValueError("jobs must be zero (automatic) or positive")
    if requested or count <= 1:
        return max(1, min(count, requested or 1))
    cpus = _cpu_budget()
    try:
        import psutil

        free = psutil.virtual_memory().available
        memory_slots = (free - 2 * 1024**3) // (4 * 1024**3)
    except (ImportError, OSError, NotImplementedError):
        memory_slots = 2
    return max(1, min(count, cpus, memory_slots))


def _thread_limits(jobs: int) -> dict[str, str]:
    """Share the CPU budget across kernels, keeping stricter inherited limits."""
    if jobs <= 1:
        return {}
    budget = max(1, min(2, _cpu_budget() // jobs))
    limits = {}
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "BLIS_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "LOKY_MAX_CPU_COUNT",
                 "CREDITRISK_READ_THREADS"):
        previous = os.environ.get(name, "")
        limits[name] = str(min(budget, int(previous)) if previous.isdigit() and int(previous) > 0 else budget)
    return limits


def presummarize_experiments(py: Path, targets: Sequence[Path], *,
                             jobs: int = 1, verbose: bool = False) -> bool:
    """Build each target experiment's summary CSVs ONCE, before any kernel starts.

    Every notebook otherwise refreshes its experiment's CSVs on kernel start
    (``load_summary(auto_summarize=True)``): on a full run that is six identical
    experiment1 rebuilds, and under parallel execution it is a write race on the
    shared CSVs. Building them here (in venv subprocesses, so this controller
    stays stdlib-only) and setting ``CREDITRISKTFMBENCH_SKIP_AUTO_SUMMARIZE`` for the
    kernels fixes both. CSV-only downloads can still read their tables as-is.
    A release inventory requires verification even if every pair is missing.
    Stop on a failed rebuild so a stale CSV cannot mask the error.
    """
    root = analysis_results_root()
    # The current curve notebooks query their databases and row plans directly.
    # Only the legacy JSON analyses consume separate curve summary CSVs.
    todo = []
    for exp in _experiments_of(targets):
        directory = experiment_results_dir(root, exp)
        if exp in {"experiment2", "experiment3"} and next(directory.rglob("points.sqlite3"), None):
            continue
        if published(root, exp) or next(directory.rglob("*.json"), None):
            todo.append(exp)
    if not todo:
        return False
    code = ("import sys; from src.utils.result_summary import summarize_to_csv; "
            "from src.utils.paths import analysis_results_root, summary_dir; base = analysis_results_root(); "
            "summarize_to_csv(base=base, experiment=sys.argv[1], out_dir=summary_dir(sys.argv[1]))")

    def _one(exp: str) -> None:
        subprocess.run([str(py), "-c", code, exp], check=True, cwd=str(PROJECT_ROOT),
                       env={**os.environ, **_thread_limits(min(jobs, len(todo)))},
                       capture_output=not verbose, text=True)

    t0 = time.perf_counter()
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, min(jobs, len(todo)))) as pool:
        futs = {pool.submit(_one, exp): exp for exp in todo}
        for fut in as_completed(futs):
            try:
                fut.result()
            except subprocess.CalledProcessError as exc:
                failures.append(futs[fut])
                tail = ((exc.stderr or "") + (exc.stdout or "")).strip().splitlines()[-4:]
                print(f"   Summary failed for {futs[fut]}: " + " | ".join(tail))
    kept = [e for e in todo if e not in failures]
    print(f"summaries: rebuilt {', '.join(kept) or '(none)'} once up front "
          f"({time.perf_counter() - t0:.1f}s)"
          + (f" -- FAILED: {', '.join(failures)}" if failures else ""))
    if failures:
        raise RuntimeError(f"Could not rebuild summaries for {', '.join(sorted(failures))}")
    return True


def _print_error_tail(exc: subprocess.CalledProcessError, n: int = 18) -> None:
    """Show the tail of a failed nbconvert run (the actual cell traceback)."""
    txt = ((exc.stderr or "") + (exc.stdout or "")).strip()
    if not txt:
        return
    print("        ---- nbconvert output (tail) ----")
    for line in txt.splitlines()[-n:]:
        print(f"        {line}")


# ============================================================================
#  Orchestration
# ============================================================================

def _process_notebook(nb_path: Path, *, py: Path | None, do_clear: bool,
                      do_execute: bool, do_md: bool, is_collected: bool,
                      timeout: int, allow_errors: bool, kernel_name: str,
                      verbose: bool, include_results: bool, stamp: str,
                      extra_env: dict[str, str] | None,
                      update_notebooks: bool = True) -> tuple[list[str], str | None, float]:
    """Clear + execute + harvest ONE notebook (the unit of parallel work).

    Everything here touches only this notebook's own files (its .ipynb, its
    figure directory); the shared All_Results.md is assembled by the caller.
    Returns ``(step descriptions, md block or None, seconds)``; raises on failure.
    """
    t0 = time.perf_counter()
    steps: list[str] = []
    block: str | None = None
    # Clearing on disk is only worth a synced-file write when we are NOT about to
    # execute: --execute re-runs every cell and replaces every output, and the
    # result is copied back below, so a pre-clear would be a second write for no
    # observable difference.
    destination = nb_path
    evidence = None
    nb_root = (PROJECT_ROOT / "notebooks").resolve()
    try:
        rel_nb = nb_path.resolve().relative_to(nb_root)
    except ValueError:
        rel_nb = None
    if rel_nb is not None:
        if not update_notebooks:
            destination = cache_root() / "notebook-checks" / rel_nb
            destination.parent.mkdir(parents=True, exist_ok=True)
        if len(rel_nb.parts) >= 2:
            group = rel_nb.parts[0]
            evidence = figure_root(PROJECT_ROOT) / "figures" / group / nb_path.stem
        else:
            experiment = nb_path.stem.split(".")[0].lower()
            evidence = figure_root(PROJECT_ROOT) / experiment / "figures" / nb_path.stem
    # A long run must never silently discard edits made in an open editor.
    original = nb_path.stat().st_mtime_ns if do_execute and destination == nb_path else None
    if do_clear and not do_execute:
        if destination != nb_path and not destination.exists():
            shutil.copy2(nb_path, destination)
        clear_notebook(destination)
        steps.append("cleared")
    source = destination if destination.exists() else nb_path
    tmp_dir: tempfile.TemporaryDirectory | None = None
    try:
        if do_execute:
            # tempfile uses %TEMP% / $TMPDIR -- local disk, never synced.
            tmp_dir = tempfile.TemporaryDirectory(prefix="creditrisktfmbench_nb_", ignore_cleanup_errors=True)
            source = execute_notebook(
                nb_path, py, timeout=timeout, allow_errors=allow_errors,
                kernel_name=kernel_name, out_dir=Path(tmp_dir.name),
                verbose=verbose, extra_env=extra_env)
            steps.append("ran")
        # Reports, diagnostic evidence and the executed copy share one read.
        if do_execute or (do_md and is_collected):
            text = read_notebook_text(source)
            nb = json.loads(text)
        if do_md and is_collected:
            final_cell = next((cell for cell in reversed(nb["cells"])
                               if cell.get("cell_type") == "code"), None)
            # General notebooks print their complete report in the last cell.
            report = ({"cells": [final_cell]} if final_cell and
                      "notebook_report(" in "".join(final_cell.get("source", ())) else nb)
            body = harvest_stdout(report, include_results=include_results)
            key = _notebook_key(nb_path)
            if key.startswith("paper/") and not body.strip():
                panels = sum("image/png" in output.get("data", {})
                             for cell in nb["cells"] for output in cell.get("outputs", ()))
                if panels:
                    body = f"{panels} panels displayed. See CAPTIONS.md under {key}."
            block = render_block(key, notebook_title(nb, nb_path.stem),
                                 key + ".ipynb", body, stamp)
            steps.append(f"{len(body):,} chars")
        elif do_md:
            steps.append("not collected")
        if do_execute and evidence is not None:
            evidence.mkdir(parents=True, exist_ok=True)
            final = next((cell for cell in reversed(nb["cells"]) if cell.get("cell_type") == "code"
                          and harvest_stdout({"cells": [cell]})), None)
            (evidence / "_stdout.txt").write_text(harvest_stdout({"cells": [final]}) if final else "", encoding="utf8")
            errors = [out for cell in nb["cells"] for out in cell.get("outputs", []) if out.get("output_type") == "error"]
            if errors:
                (evidence / "_failure.txt").write_text(str(errors[0].get("evalue")), encoding="utf8")
            else:
                (evidence / "_failure.txt").unlink(missing_ok=True)
        if do_execute:
            if original is not None and nb_path.stat().st_mtime_ns != original:
                raise RuntimeError(f"{nb_path.name} changed during execution. Preserved the edited file.")
            write_notebook_text(destination, text)
    except Exception as exc:
        if do_execute and evidence is not None:
            evidence.mkdir(parents=True, exist_ok=True)
            (evidence / "_failure.txt").write_text(str(exc), encoding="utf8")
        raise
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
    return steps, block, time.perf_counter() - t0


def run(targets: list[Path], *, py: Path | None, do_clear: bool, do_execute: bool,
        do_md: bool, md_path: Path, timeout: int, allow_errors: bool,
        kernel_name: str, continue_on_error: bool, include_results: bool,
        verbose: bool = False, do_captions: bool = True, jobs: int = 1,
        update_notebooks: bool = True) -> int:
    """Drive clear/execute/collect across ``targets``. Returns a process exit code.

    One concise line per notebook: ``[i/N] <name> … ✓  12.3s  (cleared, ran, 5,512 chars)``.
    On failure the tail of nbconvert's output is shown so the error is visible.
    ``jobs > 1`` runs that many notebooks concurrently (each is its own kernel
    subprocess); completion lines then appear in finish order, and on a failure
    without ``--continue-on-error`` the queued notebooks are canceled while the
    already-running ones finish.
    """
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    # Folder-order list of the notebooks that DO get an All_Results.md section
    # (Results_Checking is run but excluded here, so it isn't collected).
    included_order = [_notebook_key(p) for p in discover_notebooks() if p.stem not in NO_COLLECT]
    fresh: dict[str, str] = {}
    ok, failed, cancelled = [], [], []
    n = len(targets)
    width = max((len(_notebook_key(p)) for p in targets), default=10)
    # Status glyphs degrade to ASCII on a non-UTF-8 console (Windows cp1252)
    # so a tick/cross never raises UnicodeEncodeError mid-run.
    _uni = "utf" in (getattr(sys.stdout, "encoding", "") or "").lower()
    M_OK, M_FAIL = ("✓", "✗") if _uni else ("ok", "FAIL")

    # Build each target experiment's summary CSVs once, up front, and tell the
    # kernels to skip their own per-session refresh (see presummarize_experiments).
    extra_env = _thread_limits(jobs)
    if do_execute and py is not None:
        try:
            if presummarize_experiments(py, targets, jobs=max(1, jobs), verbose=verbose):
                extra_env["CREDITRISKTFMBENCH_SKIP_AUTO_SUMMARIZE"] = "1"
        except RuntimeError as exc:
            print(f"{exc}. Stopping before notebook execution.")
            return 1

    def _kwargs(nb_path: Path) -> dict:
        key = _notebook_key(nb_path)
        return dict(py=py, do_clear=do_clear, do_execute=do_execute, do_md=do_md,
                    is_collected=key in included_order, timeout=timeout,
                    allow_errors=allow_errors, kernel_name=kernel_name, verbose=verbose,
                    include_results=include_results, stamp=stamp, extra_env=extra_env,
                    update_notebooks=update_notebooks)

    def _tag(nb_path: Path) -> str:
        return "" if _notebook_key(nb_path) in included_order else " (run-only)"

    t_all = time.perf_counter()
    durations: dict[str, float] = {}
    if jobs <= 1:
        for i, nb_path in enumerate(targets, 1):
            stem = _notebook_key(nb_path)
            print(f"[{i}/{n}] {stem:<{width}}{_tag(nb_path)} ... ",
                  end="\n" if verbose else "", flush=True)
            try:
                steps, block, dt = _process_notebook(nb_path, **_kwargs(nb_path))
                if block is not None:
                    fresh[stem] = block
                print(f"{M_OK} {dt:5.1f}s  ({', '.join(steps) or 'ok'})")
                ok.append(stem)
                if do_execute:
                    durations[stem] = dt
            except subprocess.CalledProcessError as exc:
                print(f"{M_FAIL}  (exit {exc.returncode})")
                failed.append(stem)
                if not verbose:                     # in verbose the tail already streamed
                    _print_error_tail(exc)
                if not continue_on_error:
                    print("        stopped -- fix the error, or pass --continue-on-error.")
                    break
            except Exception as exc:  # noqa: BLE001
                print(f"{M_FAIL}  {type(exc).__name__}: {exc}")
                failed.append(stem)
                if not continue_on_error:
                    break
    else:
        # Submit the slowest notebooks first (longest-processing-time scheduling),
        # so a long notebook never starts last and stretches the whole run. Print
        # in completion order (prefixed by name). All printing happens here.
        stopping = False
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = {pool.submit(_process_notebook, p, **_kwargs(p)): p for p in longest_first(targets)}
            done_count = 0
            for fut in as_completed(futs):
                nb_path = futs[fut]
                stem = _notebook_key(nb_path)
                done_count += 1
                prefix = f"[{done_count}/{n}] {stem:<{width}}{_tag(nb_path)} ... "
                try:
                    steps, block, dt = fut.result()
                except CancelledError:
                    cancelled.append(stem)
                    print(f"{prefix}-- canceled (earlier failure)")
                    continue
                except subprocess.CalledProcessError as exc:
                    print(f"{prefix}{M_FAIL}  (exit {exc.returncode})")
                    failed.append(stem)
                    _print_error_tail(exc)
                    if not continue_on_error and not stopping:
                        stopping = True
                        n_cancelled = sum(f.cancel() for f in futs)
                        if n_cancelled:
                            print(f"        cancelling {n_cancelled} queued notebook(s); "
                                  "already-running ones finish. "
                                  "(--continue-on-error disables this.)")
                    continue
                except Exception as exc:  # noqa: BLE001
                    print(f"{prefix}{M_FAIL}  {type(exc).__name__}: {exc}")
                    failed.append(stem)
                    if not continue_on_error and not stopping:
                        stopping = True
                        for f in futs:
                            f.cancel()
                    continue
                if block is not None:
                    fresh[stem] = block
                print(f"{prefix}{M_OK} {dt:5.1f}s  ({', '.join(steps) or 'ok'})")
                ok.append(stem)
                if do_execute:
                    durations[stem] = dt

    _save_durations(durations)
    if do_md and fresh:
        update_all_results_md(md_path, fresh, included_order, stamp=stamp)
        print(f"\nAll_Results.md  ->  {md_path}  ({len(fresh)} section{'s' if len(fresh) != 1 else ''})")

    # Refresh the consolidated figure captions from whatever figures the run wrote.
    if do_captions and do_execute and ok:
        try:
            from src.utils.generate_captions import generate_captions
            written = generate_captions(figure_root(PROJECT_ROOT))
            print(f"captions      ->  {written[0] if written else '(no figures found)'}")
        except Exception as exc:  # noqa: BLE001
            print(f"Caption regeneration failed: {type(exc).__name__}: {exc}")
            return 1

    summary = f"\nDone: {len(ok)}/{n} ok in {time.perf_counter() - t_all:.0f}s"
    if failed:
        summary += f", {len(failed)} FAILED: {', '.join(failed)}"
    if cancelled:
        summary += f", {len(cancelled)} canceled"
    print(summary)
    return 1 if failed else 0


def run_all_notebooks(*, jobs: int = 0, python: Path | None = None, kernel_name: str = "python3") -> int:
    """Run every notebook, including the small training example and browser capture.

    Zero selects parallelism from available resources. Use one for a serial pass.
    Successful runs update the tracked notebooks. Return zero only on success.
    """
    return main(["--all", "--jobs", str(jobs), "--python", str(python or sys.executable),
                 "--kernel-name", kernel_name])


def main(argv: list[str] | None = None) -> int:
    # Print UTF-8 regardless of the console code page (Windows cp1252 would
    # otherwise crash on a tick/arrow). errors="replace" keeps it crash-proof.
    for _stream in (sys.stdout, sys.stderr):
        with suppress(Exception):
            _stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("notebooks", nargs="*",
                    help="specific notebooks (name/stem/path); default: all included, in folder order")
    ap.add_argument("--list", action="store_true", help="print the run order and exit")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true",
                           help="include the local training example, paired diagnostics and online browser capture")
    selection.add_argument("--analysis-only", action="store_true",
                           help="select reviewed offline notebooks without training or diagnostic fits")
    destination = ap.add_mutually_exclusive_group()
    destination.add_argument("--output-only", dest="update_notebooks", action="store_false",
                             help="save a diagnostic copy under <cache>/notebook-checks/ instead of updating tracked notebooks")
    destination.add_argument("--update-notebooks", action="store_true",
                             help="update tracked notebooks in place (default)")
    ap.set_defaults(update_notebooks=None)
    ap.add_argument("--md-only", action="store_true",
                    help="don't clear/run; only (re)collect current outputs into All_Results.md")
    ap.add_argument("--clear-only", action="store_true", help="clear outputs in separate copies unless --update-notebooks is set")
    ap.add_argument("--no-md", action="store_true", help="run but leave All_Results.md untouched")
    ap.add_argument("--no-clear", action="store_true", help="skip the pre-run clear step")
    ap.add_argument("--allow-errors", action="store_true",
                    help="continue after cell errors and use separate copies unless --update-notebooks is set")
    ap.add_argument("--continue-on-error", action="store_true",
                    help="keep processing the remaining notebooks if one fails")
    ap.add_argument("--include-results", action="store_true",
                    help="also collect text/plain Out[] results, not just printed stdout")
    ap.add_argument("-j", "--jobs", type=int, default=0,
                    help="notebooks to run concurrently, each in its own kernel process "
                         "(default: 0 = automatic CPU and memory budget, 1 = strictly sequential)")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="stream raw nbconvert/kernel output live (default: quiet, shown only on failure; implies -j 1)")
    ap.add_argument("--no-captions", action="store_true",
                    help="don't regenerate output/CAPTIONS.md after running")
    ap.add_argument("--venv", type=Path, default=DEFAULT_VENV,
                    help=f"project venv whose kernel runs the notebooks (default: {DEFAULT_VENV})")
    ap.add_argument("--python", type=Path, default=None,
                    help="explicit interpreter to run the notebooks (overrides --venv)")
    ap.add_argument("--kernel-name", default="python3", help="ipykernel spec name (default: python3)")
    ap.add_argument("--timeout", type=int, default=-1, help="per-cell timeout in s (default: -1 = none)")
    ap.add_argument("--results-md", type=Path, default=None,
                    help=f"All_Results.md location (default: <output>/{RESULTS_MD_NAME})")
    args = ap.parse_args(argv)

    if args.update_notebooks is None:
        # Keep destructive clears and diagnostic runs away from published copies.
        args.update_notebooks = not (args.clear_only or args.allow_errors)
    if args.jobs < 0:
        ap.error("--jobs must be zero or positive")
    if (args.all or args.analysis_only) and args.notebooks:
        ap.error("Choose --all, --analysis-only or specific notebooks.")
    if args.analysis_only:
        targets = resolve_targets(sorted(ANALYSIS_ONLY))
    else:
        targets = discover_notebooks(include_exempt=True) if args.all else resolve_targets(args.notebooks)
    if args.list:
        print("Selected notebooks (report order):")
        for p in targets:
            note = "  (run-only, not collected)" if p.stem in NO_COLLECT else ""
            print(f"  {_notebook_key(p)}{note}")
        if args.analysis_only:
            print("\nOffline analyses only. Training, diagnostic fits and browser capture are excluded.")
        elif not args.all:
            print(f"\nOpt-in notebooks: {sorted(RUN_SKIP)}")
        return 0

    do_clear = not (args.md_only or args.no_clear)
    do_execute = not (args.md_only or args.clear_only)
    do_md = not (args.no_md or args.clear_only)
    md_path = args.results_md or (figure_root(PROJECT_ROOT) / RESULTS_MD_NAME)

    py: Path | None = None
    if do_execute:
        py = args.python or venv_python(args.venv)
        if py is None or not Path(py).exists():
            raise SystemExit(
                f"No interpreter found (looked in {args.venv}). "
                f"Pass --venv <dir> or --python <path>.")
        _check_nbconvert(Path(py))

    # Keep verbose kernel output readable. Collection alone needs no workers.
    jobs = _worker_count(args.jobs, len(targets))
    if args.verbose and jobs > 1:
        print("(-v streams kernel output live; forcing -j 1)")
        jobs = 1
    if not do_execute:
        jobs = 1

    steps = "+".join(s for s, on in (("clear", do_clear), ("run", do_execute), ("collect", do_md)) if on)
    print(f"{len(targets)} notebook(s) | {steps} | python: {py.name if py else '(none)'} "
          f"| kernel: {args.kernel_name} "
          f"| jobs: {jobs} | md: {md_path.name if do_md else 'skipped'}")

    return run(targets, py=py, do_clear=do_clear, do_execute=do_execute, do_md=do_md,
               md_path=md_path, timeout=args.timeout, allow_errors=args.allow_errors,
               kernel_name=args.kernel_name, continue_on_error=args.continue_on_error,
               include_results=args.include_results, verbose=args.verbose,
               do_captions=not args.no_captions, jobs=jobs,
               update_notebooks=args.update_notebooks)


__all__ = [
    "discover_notebooks", "resolve_targets", "clear_notebook", "harvest_stdout",
    "notebook_title", "render_block", "parse_existing_blocks", "update_all_results_md",
    "venv_python", "execute_notebook", "presummarize_experiments", "run", "run_all_notebooks", "main",
    "RUN_SKIP", "NO_COLLECT", "EXEMPT_STEMS", "DEFAULT_VENV", "RESULTS_MD_NAME",
]


if __name__ == "__main__":
    raise SystemExit(main())
