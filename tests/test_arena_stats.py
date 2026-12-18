"""Verify the static Space's browser calculations against SciPy and rank ANOVA."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

NODE = shutil.which("node")
SCRIPT = Path(__file__).resolve().parents[1] / "creditarena" / "stats.js"
pytestmark = pytest.mark.skipif(
    NODE is None, reason="Node.js is required to exercise the browser module"
)


def _compare(panels):
    # Load as an ES module even on Node versions which treat .js as CommonJS.
    runner = """
        import {readFileSync} from "node:fs";
        const source = readFileSync(process.argv[1], "base64");
        const {compare} = await import("data:text/javascript;base64," + source);
        const results = JSON.parse(readFileSync(0, "utf8")).map(panel => {
            try {
                const result = compare(panel);
                if (result.statistic === Infinity) result.statistic = "Infinity";
                return result;
            } catch (error) {
                if (error instanceof RangeError) return error.message;
                throw error;
            }
        });
        console.log(JSON.stringify(results));
    """
    completed = subprocess.run(
        [NODE, "--input-type=module", "-e", runner, str(SCRIPT)],
        input=json.dumps(panels, allow_nan=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    return json.loads(completed.stdout)


def test_arena_matches_scipy_with_ties_and_tiny_p_values():
    rng = np.random.default_rng(42)
    panels = []
    for n, k in [(2, 2), (3, 5), (7, 40), (14, 46), (14, 4), (7, 4), (19, 100)]:
        noise = rng.normal(size=(n, k))
        panels.extend([noise, np.round(noise), noise + np.linspace(-2, 2, k)])
    results = _compare([panel.tolist() for panel in panels])
    for panel, result in zip(panels, results, strict=True):
        n, k = panel.shape
        ranks = stats.rankdata(-panel, axis=1)
        means = ranks.mean(axis=0)
        assert result["ranks"] == pytest.approx(means)
        assert (result["df1"], result["df2"]) == (k - 1, (k - 1) * (n - 1))
        if k >= 3:
            assert result["friedman"] == pytest.approx(stats.friedmanchisquare(*panel.T).statistic)
        between = n * np.square(means - ranks.mean()).sum()
        residual = np.square(ranks - means).sum()
        f = (n - 1) * between / residual if residual else (np.inf if between else 0)
        assert float(result["statistic"]) == pytest.approx(f, rel=1e-12)
        p = stats.f.sf(f, k - 1, (k - 1) * (n - 1))
        assert result["p"] == pytest.approx(p, rel=1e-10, abs=1e-300)


def test_arena_nemenyi_table():
    methods = np.arange(2, 101)
    results = _compare([[list(range(k)), [1] * k] for k in methods])
    q = stats.studentized_range.ppf(0.95, methods, np.inf) / np.sqrt(2)
    expected = q * np.sqrt(methods * (methods + 1) / 12)
    assert [r["cd"] for r in results] == pytest.approx(expected, rel=1e-12)


def test_arena_boundaries():
    tied, ordered, balanced = _compare(
        [
            [[1, 1, 1], [2, 2, 2]],
            [[1, 3, 3], [0, 4, 4]],
            [[1, 2], [2, 1]],
        ]
    )
    assert tied["ranks"] == [2, 2, 2]
    assert (tied["friedman"], tied["statistic"], tied["p"]) == (0, 0, 1)
    assert ordered["ranks"] == [3, 1.5, 1.5]
    assert (ordered["friedman"], ordered["statistic"], ordered["p"]) == (4, "Infinity", 0)
    assert (balanced["statistic"], balanced["p"]) == (0, 1)


def test_arena_rejects_incomplete_panels():
    results = _compare(
        [
            [],
            [[1, 2]],
            [[1], [2]],
            [[1, 2], [3]],
            [[1, 2], [3, None]],
            [[1, "2"], [3, 4]],
            [[1] * 101, [1] * 101],
        ]
    )
    assert all(isinstance(error, str) for error in results)
