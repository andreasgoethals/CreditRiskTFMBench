"""Paired learning curves on Vehicle Loan and an optional simulated control."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data.data_feeder import DataFeeder
from src.data.dataset_names import canonical_slug, display_name
from src.utils.paths import PROJECT_ROOT, find_processed_dir

DATASET = "0003.vehicle_loan"
CONTROL = display_name("LGD3")
SIMULATION_SEED = 20261229
PILOT_SIZE = 4096
SIZES = (32, 128, 512, 1024)
HEAD_START = 96
PANEL = 1024
HASH_SEED = "42"
CONDITIONS = (
    ("base", "tabpfn_v2", False),
    ("real", "tabpfn_real", False),
    ("extra", "tabpfn_v2", True),
)
FILES = {
    "tabpfn_v2": (
        "tabpfn-v2-classifier.ckpt",
        "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f",
    ),
    "tabpfn_real": (
        "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt",
        "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49",
    ),
}
OUTPUT = PROJECT_ROOT / "output/experiment1/diagnostics/vehicle_loan"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def simulated_task(predictors):
    """Simulate a new binary task on private predictors without reading any LGD values.

    A disjoint pilot sample defines the scales of the predictors and the random score.
    Clipping and mean imputation apply only to the label generator. Both checkpoints
    receive the original features. Indices in the saved splits refer to the retained
    rows, in the order returned here.
    """
    x = np.asarray(predictors)
    if x.ndim != 2 or len(x) <= PILOT_SIZE or not x.shape[1] or np.isinf(x).any():
        raise ValueError("Expected a numeric feature matrix larger than the pilot sample")
    rng = np.random.default_rng(SIMULATION_SEED)
    order = rng.permutation(len(x))
    pilot = x[order[:PILOT_SIZE]].astype(float)
    retained = x[order[PILOT_SIZE:]]
    if np.isnan(pilot).all(axis=0).any():
        raise ValueError("Cannot standardize a predictor missing throughout the pilot")
    means, scales = np.nanmean(pilot, axis=0), np.nanstd(pilot, axis=0)
    scales[scales == 0] = 1
    coefficients = rng.standard_normal(x.shape[1])

    def score(values):
        z = np.nan_to_num((values - means) / scales, nan=0.0)
        return np.clip(z, -3, 3) @ coefficients

    reference = score(pilot)
    if reference.std() == 0:
        raise ValueError("The simulation requires variation in the pilot")
    z = (score(retained) - reference.mean()) / reference.std()
    probability = expit(-1.4 + 0.6 * z)
    labels = (rng.random(len(z)) < probability).astype(np.int64)
    return retained, labels


def task_inputs(*, control=False):
    """Return predictors, labels and the input identities for a paired comparison."""
    if control:
        folder = find_processed_dir("lgd", canonical_slug(CONTROL))
        if folder is None:
            raise FileNotFoundError(f"Missing processed predictors for {CONTROL}")
        path = folder / "N.npy"
        n, y = simulated_task(np.load(path, allow_pickle=False))
        return (
            n,
            None,
            y,
            {
                "dataset": CONTROL,
                "data_sha256": {"N.npy": digest(path)},
                "simulation": {
                    "seed": SIMULATION_SEED,
                    "pilot_rows": PILOT_SIZE,
                    "label_sha256": hashlib.sha256(y.astype("<i8").tobytes()).hexdigest(),
                },
            },
        )

    folder = find_processed_dir("pd", DATASET)
    if folder is None:
        raise FileNotFoundError(f"Missing processed dataset {DATASET}")
    n, c, y = (np.load(folder / f"{k}.npy", allow_pickle=True) for k in ("N", "C", "y"))
    return (
        n,
        c,
        y.ravel(),
        {
            "dataset": DATASET,
            "data_sha256": {k: digest(folder / k) for k in ("N.npy", "C.npy", "y.npy")},
        },
    )


def draw(rows, labels, size, seed):
    return train_test_split(rows, train_size=size, stratify=labels[rows], random_state=seed)


def panels(train, val, test, y, seed):
    test, _ = draw(test, y, PANEL, seed)
    val, _ = draw(val, y, 128, seed)
    extra, pool = draw(train, y, HEAD_START, seed)
    # Build each context by extending the previous one with a stratified draw.
    support = np.empty(0, dtype=int)
    for size in SIZES:
        added, pool = draw(pool, y, size - len(support), seed + size)
        support = np.concatenate((support, added))
        yield size, support, extra, val, test


def checked_auc(path, *, fold, size, method, bonus, support, validation, test, targets):
    """Reject stale or unpaired runs, then recompute AUC from held-out probabilities."""
    expected = dict(
        fold=fold,
        size=size,
        method=method,
        bonus=bonus,
        support=support,
        validation=validation,
        test=test,
        y=targets,
    )
    with np.load(path, allow_pickle=False) as saved:
        for key, value in expected.items():
            if key not in saved or not np.array_equal(saved[key], value):
                raise ValueError(f"Incompatible {key} at {path}")
        p = saved["prob"]
        if p.shape != targets.shape or not np.all((p >= 0) & (p <= 1)):
            raise ValueError(f"Invalid probabilities at {path}")
        score = roc_auc_score(targets, p)
        if not np.isclose(score, saved["auc"], rtol=0, atol=1e-10):
            raise ValueError(f"AUC disagrees with saved predictions at {path}")
    return score


def run(device, destination, weights, *, control=False):
    import TALENT
    import torch
    from TALENT.model.method_registry import download_from_hf_hub, resolve_bundled_path

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation is needed for --device cuda")
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        raise RuntimeError("Start the diagnostic with python -m src.utils.vehicle_context.")
    os.environ["TABPFN_MODEL_CACHE_DIR"] = str(weights.resolve())
    hashes = {}
    for method, (name, expected) in FILES.items():
        path = resolve_bundled_path("model/models/models_tabpfn/" + name)
        if not path and method == "tabpfn_real":
            path = download_from_hf_hub("Prior-Labs/TabPFN-v2-clf", name)
        file = Path(path) if path else weights / name
        if digest(file) != expected:
            raise ValueError(f"Unexpected weights for {method} at {file}")
        hashes[method] = expected

    n, c, y, inputs = task_inputs(control=control)
    feeder = DataFeeder("pd", inputs["dataset"], 0.2, 0.2, 5, 42, remove_outliers=False)
    from importlib import metadata

    from TALENT import api

    protocol = {
        **inputs,
        "weights_sha256": hashes,
        "sizes": SIZES,
        "extra": HEAD_START,
        "query_rows": PANEL,
        "split_seed": 42,
        "python_hash_seed": HASH_SEED,
        "python": sys.version.split()[0],
        "folds": 5,
        "ensemble_members": 4,
        "device": device,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "torch": str(torch.__version__),
        "sklearn": metadata.version("scikit-learn"),
        "talent_api_sha256": digest(Path(api.__file__)),
        "implementation_sha256": digest(Path(__file__)),
    }
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "protocol.json"
    encoded = json.dumps(protocol, indent=2)
    if manifest.exists():
        if manifest.read_text() != encoded:
            raise ValueError("Use a separate destination for a different protocol or environment.")
    elif any(destination.glob("*.npz")):
        raise ValueError("Cannot resume predictions without the original protocol")
    else:
        manifest.write_text(encoded)
    for fold, (tr, va, te) in enumerate(feeder._iter_fold_indices(y), 1):
        for size, base, extra, val, test in panels(tr, va, te, y, 42 + fold):
            for _, method, bonus in CONDITIONS:
                path = (
                    destination / f"fold{fold}-{size}-{method}{'-headstart' if bonus else ''}.npz"
                )
                support = np.r_[base, extra] if bonus else base
                if path.is_file():
                    checked_auc(
                        path,
                        fold=fold,
                        size=size,
                        method=method,
                        bonus=bonus,
                        support=support,
                        validation=val,
                        test=test,
                        targets=y[test],
                    )
                    continue
                if len(np.unique(np.r_[support, val, test])) != len(support) + len(val) + len(test):
                    raise ValueError("Context, validation and test rows overlap")
                cats = (None, None, None) if c is None else (c[support], c[val], c[test])
                a, b, d, e, f, g, labels = feeder._apply_post_split_preprocessing(
                    n[support], n[val], n[test], *cats, y[support], fold
                )
                train = (
                    {"train": a, "val": b},
                    None if e is None else {"train": e, "val": f},
                    {"train": labels, "val": y[val]},
                )
                held = ({"test": d}, None if g is None else {"test": g}, {"test": y[test]})
                info = {
                    "task_type": "binclass",
                    "n_num_features": a.shape[1],
                    "n_cat_features": 0 if e is None else e.shape[1],
                }
                with TemporaryDirectory() as folder:
                    result = TALENT.run(
                        method,
                        train,
                        held,
                        info,
                        config={"general": {"n_estimators": 4}},
                        device=device,
                        seed=42 + fold,
                        seed_num=1,
                        tune=False,
                        tune_threshold=False,
                        save_path=folder,
                        measure=True,
                    )
                prob = np.asarray(result.predict_proba)[:, 1]
                if prob.shape != y[test].shape or not np.all((prob >= 0) & (prob <= 1)):
                    raise ValueError("Invalid held-out probabilities")
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    fold=fold,
                    size=size,
                    method=method,
                    bonus=bonus,
                    support=support,
                    validation=val,
                    test=test,
                    y=y[test],
                    prob=prob,
                    auc=roc_auc_score(y[test], prob),
                    fit_time=result.fit_time,
                    predict_time=result.predict_time,
                )
                os.replace(tmp, path)
                print(path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--control", action="store_true", help=f"Simulate binary outcomes on {CONTROL} predictors"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "checkpoints/tabpfn")
    args = parser.parse_args()
    # The v2 row fingerprint uses Python's bytes hash, whose seed is set at process startup.
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        sys.exit(
            subprocess.call(
                [sys.executable, "-m", "src.utils.vehicle_context", *sys.argv[1:]],
                env={**os.environ, "PYTHONHASHSEED": HASH_SEED},
            )
        )
    default = OUTPUT.with_name("simulated_control") if args.control else OUTPUT
    run(args.device, args.output or default, args.weights, control=args.control)
