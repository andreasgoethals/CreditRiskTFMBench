"""Keep notebook panels, caption groups and the two evaluation protocols distinct."""

import io
import json

import matplotlib.pyplot as plt
import pytest
from PIL import Image

from src.utils.generate_captions import generate_captions, latex_caption_block
from src.utils.paper_figures import BY_PANEL, DIAGNOSTICS, FIGURES, RESPONSES, panel_caption
from src.visualizations.revision_curves import _axis


def test_paper_index_groups_panels_in_reading_order(tmp_path):
    root = tmp_path / "output"
    folder = root / "figures" / "paper" / "Experiment1"
    folder.mkdir(parents=True)
    panels = [name for figure in FIGURES for name in figure.panels]
    assert len(panels) == len(set(panels)) == 60
    assert [f.number for f in FIGURES] == (
        [str(i) for i in range(1, 14)] + [f"S{i}" for i in range(1, 36)]
    )
    for name in reversed(panels):
        (folder / f"{name}.pdf").touch()
    [index] = generate_captions(root)
    body = index.read_text(encoding="utf-8")
    entries = json.loads((folder / "_figures.json").read_text(encoding="utf-8"))
    assert [entry["file"] for entry in entries] == [f"{name}.pdf" for name in panels]
    assert body.count(r"\caption{") == len(FIGURES)
    for figure in FIGURES:
        assert not figure.subcaptions or len(figure.subcaptions) == len(figure.panels)
        assert r"\caption{" + figure.caption + "}" in body
        assert f"(#figure-{figure.number.lower()})" in body
        if len(figure.panels) == 1:
            name = figure.panels[0]
            assert latex_caption_block(name, f"paper/Experiment1/{name}") in body
        inline = "\n".join(panel_caption(name) for name in figure.panels)
        assert inline.count(f"**Figure {figure.number}.**") == 1
        assert r"\n" not in inline


def test_diagnostic_captions_follow_the_notebook_and_stay_out_of_the_paper_index(tmp_path):
    root = tmp_path / "output"
    directory = root / "figures" / "paper" / "Benchmark_diagnostics"
    directory.mkdir(parents=True)
    assert [fig.number for fig in DIAGNOSTICS] == [f"R{i}" for i in range(1, 11)]
    for figure in reversed(DIAGNOSTICS):
        (stem,) = figure.panels
        (directory / f"{stem}.pdf").touch()

    generate_captions(root, dry_run=True)
    assert not (directory / "_figures.json").exists()
    assert generate_captions(root) == []
    entries = json.loads((directory / "_figures.json").read_text("utf-8"))
    for entry, figure in zip(entries, DIAGNOSTICS, strict=True):
        (stem,) = figure.panels
        assert entry["file"] == f"{stem}.pdf"
        assert entry["figure"] == figure.number
        assert entry["caption"] == latex_caption_block(stem, f"paper/{directory.name}/{stem}")
        assert entry["caption"].startswith(r"\caption{" + figure.caption + "}")
        inline = panel_caption(stem)
        assert inline.startswith(f"**Figure {figure.number}.**")
        assert "$" not in inline and "\\" not in inline


def test_response_captions_have_their_own_numbering(tmp_path):
    root = tmp_path / "output"
    directory = root / "figures" / "paper" / "Response_letter"
    directory.mkdir(parents=True)
    for figure in RESPONSES:
        (stem,) = figure.panels
        (directory / f"{stem}.pdf").touch()
    assert generate_captions(root) == []
    entries = json.loads((directory / "_figures.json").read_text("utf-8"))
    assert [entry["figure"] for entry in entries] == ["R3", "R4", "R5", "R6"]


def test_partial_paper_run_does_not_claim_missing_panels(tmp_path):
    folder = tmp_path / "output" / "figures" / "paper" / "Experiment1"
    folder.mkdir(parents=True)
    (folder / "pd_cd_auc.pdf").touch()
    [index] = generate_captions(tmp_path / "output")
    body = index.read_text(encoding="utf-8")
    assert "pd_cd_auc.pdf" in body
    assert "lgd_cd_r2.pdf" not in body
    assert "#### Figure 4" not in body


@pytest.mark.parametrize("task", ["pd", "lgd"])
def test_pairwise_rates_and_fold_credit_have_different_units(task):
    pairwise = BY_PANEL[f"{task}_winloss"].caption
    assert "percentage of datasets" in pairwise and "strictly higher" in pairwise
    pama = BY_PANEL[f"{task}_pama_min2wins"].caption
    assert "folds" in pama and "split one win equally" in pama
    normalized = latex_caption_block(f"{task}_dataset_dots_normalized_" + ("auc" if task == "pd" else "r2"))
    assert "five-fold mean" in normalized


@pytest.mark.parametrize("compact", [False, True])
def test_prevalence_ticks_show_actual_endpoints(compact):
    fig, ax = plt.subplots()
    try:
        _axis(ax, "fixed_prevalence", [0.0025, 0.05, 0.15], compact=compact)
        labels = [tick.get_text() for tick in ax.get_xticklabels()]
        assert (labels[0], labels[-1]) == ("0.25%", "15%")
        assert "0%" not in labels
    finally:
        plt.close(fig)


def test_creditarena_separates_browser_previews_from_print_panels(tmp_path, monkeypatch):
    from src.visualizations import creditarena as ca

    capture = io.BytesIO()
    Image.new("RGB", (3 * ca.WIDTH, ca.WIDTH), "white").save(capture, format="PNG")
    png = capture.getvalue()
    with Image.open(io.BytesIO(ca.preview(png))) as preview:
        assert preview.width == ca.WIDTH
        assert preview.info["dpi"] == pytest.approx((110, 110), abs=0.02)

    pdfs = {}

    def record(fig, dest, **kwargs):
        image = fig.axes[0].images[0]
        assert kwargs["dpi"] == 300
        assert image.get_array().shape[1] == round(fig.get_figwidth() * 300)
        pdfs[dest.stem] = fig.get_figwidth()

    monkeypatch.setattr(ca, "figure_root", lambda: tmp_path)
    monkeypatch.setattr(ca.Figure, "savefig", record)
    ca.save_panels((png, png))
    assert pdfs == dict.fromkeys(ca.PANELS, ca.PAPER_WIDTH)


def test_creditarena_checks_release_and_assets_before_launching_browser(monkeypatch):
    from src.visualizations import creditarena

    manifest = {"version": "v1", "revision": "unexpected"}
    files = {name: b"" for name in creditarena.FILES}
    files["release.json"] = json.dumps(manifest).encode()
    monkeypatch.setattr(creditarena, "_download", lambda: files)
    with pytest.raises(ValueError, match="dataset release"):
        creditarena._snapshot()

    files["release.json"] = creditarena.release_manifest("v1", creditarena.V1_REVISION)
    with pytest.raises(ValueError, match="Space contents"):
        creditarena._snapshot()


def test_creditarena_reuses_only_verified_snapshots(tmp_path, monkeypatch):
    import hashlib

    from src.visualizations import creditarena as ca

    files = {name: name.encode() for name in ca.FILES}
    files["release.json"] = ca.release_manifest("v1", ca.V1_REVISION)
    calls = []

    def download():
        calls.append(True)
        return files

    monkeypatch.setattr(ca, "_download", download)
    digest = hashlib.sha256(b"".join(files[k] for k in ca.FILES)).hexdigest()
    monkeypatch.setattr(ca, "DIGEST", digest)
    assert ca._snapshot(tmp_path) == ca._snapshot(tmp_path) == files
    assert len(calls) == 1
    cache = tmp_path / (ca.SPACE_REVISION + ".json")
    payload = json.loads(cache.read_bytes())
    for key in ("app.js", "releases.js", "release.json", "v1/lgd.json"):
        changed = dict(payload)
        changed[key] = (json.dumps({**json.loads(payload[key]), "notes": {}})
                        if key == "release.json" else "changed")
        cache.write_text(json.dumps(changed))
        assert ca._snapshot(tmp_path) == files
    assert len(calls) == 5


def test_creditarena_figure_uses_only_display_assets_from_archived_space(monkeypatch):
    from src.utils import arena
    from src.visualizations import creditarena as ca

    requested = []
    manifest = json.loads(ca.release_manifest("v1", ca.V1_REVISION))
    manifest.update(notes=arena.release_notes(["v1"]), profiles=["v1"])

    def get(self, url, **kwargs):
        from types import SimpleNamespace

        requested.append(url.rsplit("/", 1)[1])
        content = arena.encode(manifest) if requested[-1] == "release.json" else b"interface"
        return SimpleNamespace(content=content, raise_for_status=lambda: None)

    dataset = {"pd/example.parquet": b"scores"}
    monkeypatch.setattr(ca.requests.Session, "get", get)
    monkeypatch.setattr(ca, "public_snapshot", lambda version: (ca.V1_REVISION, dataset))

    def build(files, version):
        assert files == dataset and version == "v1"
        raw = arena.encode({"methods": {"svm": {"name": "SVM"}}, "folds": [0.125]})
        return {"v1/pd.json": raw, "v1/lgd.json": raw}

    monkeypatch.setattr(arena, "bundle", build)
    files = ca._download()
    assert tuple(requested) == ca.INTERFACE
    for task, name in (("pd", "SVM"), ("lgd", "SVR")):
        view = json.loads(files[f"v1/{task}.json"])
        assert view["methods"]["svm"]["name"] == name
        assert view["folds"] == [0.125]
    assert "releases.js" in requested
    assert json.loads(files["release.json"]) == manifest
