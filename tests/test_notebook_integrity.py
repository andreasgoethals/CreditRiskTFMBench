"""Check notebook cells in execution order, including both publication groups."""

from __future__ import annotations

import base64
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from src.utils.run_notebooks import discover_notebooks
from src.visualizations.rendering import INLINE_DPI

NOTEBOOKS = discover_notebooks(include_exempt=True)


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_published_notebooks_include_executed_outputs(nb_path: Path):
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    assert all(c.get("execution_count") is not None for c in cells)
    outputs = [out for cell in cells for out in cell["outputs"]]
    assert outputs and all(out["output_type"] != "error" for out in outputs)
    # The preflight and training examples report scores in tables.
    if nb_path.stem in {"Experiment0", "Individual_Method_Runner"}:
        assert any("text/html" in out.get("data", {}) for out in outputs)
        return
    images = [out["data"]["image/png"] for out in outputs if "image/png" in out.get("data", {})]
    assert images
    for image in images:
        with Image.open(io.BytesIO(base64.b64decode("".join(image)))) as preview:
            assert preview.format == "PNG"
            assert preview.info["dpi"] == pytest.approx((INLINE_DPI, INLINE_DPI), abs=0.02)
            preview.verify()


def test_notebook_groups_are_covered():
    assert {"general", "paper"} <= {path.parent.name for path in NOTEBOOKS}


#: Names an IPython kernel injects into the user namespace, so a notebook may
#: use them without importing anything. Declared here so the check models the
#: kernel accurately instead of reporting them as undefined.
_KERNEL_BUILTINS = (
    "from IPython.display import display, display_html, display_markdown, HTML, Markdown",
    "get_ipython = None",
)


def _flatten(nb_path: Path) -> str:
    """All code cells, in order, as one module, after the kernel's own injections.

    IPython-only lines (``%magic``, ``!shell``) are blanked -- they are not
    Python and would be reported as syntax errors.
    """
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out: list[str] = [*_KERNEL_BUILTINS, ""]
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        for line in "".join(cell.get("source", [])).splitlines():
            out.append("" if re.match(r"\s*[%!]", line) else line)
        out.append("")
    return "\n".join(out) + "\n"


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_code_cell_parses(nb_path: Path):
    """A saved notebook must never contain unparseable Python."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for index, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if re.match(r"\s*[%!]", source):        # magic-only cell
            continue
        try:
            compile(_blank_magics(source), f"{nb_path.name}#cell{index}", "exec")
        except SyntaxError as exc:              # pragma: no cover -- the point
            pytest.fail(f"{nb_path.name} cell {index}: {exc.msg} (line {exc.lineno})")


def _blank_magics(source: str) -> str:
    return "\n".join("" if re.match(r"\s*[%!]", ln) else ln
                     for ln in source.splitlines())


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_no_undefined_names(nb_path: Path, tmp_path: Path):
    """No cell may use a name that no earlier cell imports or defines."""

    flat = tmp_path / f"{nb_path.stem}.py"
    flat.write_text(_flatten(nb_path), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--isolated", "--select", "F821,F823", str(flat)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _report_calls(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return "\n".join("".join(c.get("source", []))
                     for c in nb.get("cells", []) if c.get("cell_type") == "code")


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_statistical_sections_pass_what_they_promise(nb_path: Path):
    src = _report_calls(nb_path)
    if "st.bayesian_signed_rank_posterior" in src and "st.statistical_report" not in src:
        notebook = json.loads(nb_path.read_text(encoding="utf-8"))
        report = "".join(notebook["cells"][-1]["source"])
        for side in ("left", "rope", "right"):
            assert f'"P_{side}_is_max"' in report
            assert f'"P_{side}"' in report
        if "st.control_apv_table" in src:
            assert "Bonferroni" in report and "ctrl" in report
        return
    if "statistical_report" not in src:
        pytest.skip("no statistical report in this notebook")

    call = src[src.index("st.statistical_report"):]
    call = call[:call.index("))") + 2] if "))" in call else call

    titles = " ".join(re.findall(r"section\(\s*['\"]([^'\"]+)", src)).lower()

    if "rope" in titles or "bayesian" in titles:
        assert "focus=" in call, (
            f"{nb_path.name} promises a Bayesian ROPE section but does not pass "
            f"focus= to statistical_report, so the block is auto-selected rather "
            f"than the methods the notebook actually shows")
    if "control" in titles:
        assert "control=" in call, (
            f"{nb_path.name} promises a control-based section but does not pass "
            f"control= to statistical_report, so the control table is never printed")
