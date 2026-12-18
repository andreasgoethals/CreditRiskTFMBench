"""Bind resumable worker outputs to their original inputs and protocol."""

import json
import os
import tempfile
from pathlib import Path

from filelock import FileLock

from src.utils.paths import experiment_results_dir, writable_results
from src.utils.releases import published


def verify_revision_inputs(root: Path, experiment: str, task: str, dataset: str, config: dict, *, record: bool = True) -> None:
    """Keep resumed revision cells on the same data, split, tuning and runtime."""
    from importlib.metadata import distribution

    from src.methods.method_runner import _fold_inputs
    from src.utils.paths import PROJECT_ROOT, find_processed_dir

    if root.resolve().is_relative_to((PROJECT_ROOT / "results").resolve()) or published(root, experiment):
        raise ValueError("Use a separate directory for revision training")
    writable_results(root)
    cells = experiment_results_dir(root, experiment) / task / dataset
    processed = find_processed_dir(task, dataset)
    if processed is None:
        if next(cells.glob("*.json"), None):
            raise ValueError("Cannot resume without the processed inputs")
        return  # The first fit can create the processed data.
    identity = {
        "inputs": dict(_fold_inputs(processed)),
        "split": config["split"], "training": config["training"], "tuning": config["tuning"],
        "talent": distribution("TALENT").read_text("direct_url.json"),
        "image": os.environ.get("TABPFN_CONTAINER_IMAGE"),
    }
    marker = root / ".revision" / experiment.lower() / task / (dataset + ".json")
    if root.name == "output":
        marker = root / experiment.lower() / "manifests" / "inputs" / task / (dataset + ".json")
    if not record:
        if marker.is_file():
            if json.loads(marker.read_text()) != identity:
                raise ValueError(f"Inputs or settings changed for {dataset}; choose a new revision directory")
        elif next(cells.glob("*.json"), None):
            raise ValueError(f"Existing results for {dataset} have no revision identity")
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(marker) + ".lock"):
        if marker.is_file():
            if json.loads(marker.read_text()) != identity:
                raise ValueError(f"Inputs or settings changed for {dataset}; choose a new revision directory")
        else:
            if next(cells.glob("*.json"), None):
                raise ValueError(f"Existing results for {dataset} have no revision identity")
            with tempfile.TemporaryDirectory(dir=marker.parent) as temp:
                pending = Path(temp) / "inputs.json"
                pending.write_text(json.dumps(identity, sort_keys=True))
                os.replace(pending, marker)
