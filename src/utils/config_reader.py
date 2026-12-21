"""
Unified YAML configuration loader for CreditRiskTFMBench experiments.

Experiment 0 overlays preflight.yaml on Experiment 1. Research experiments
under ``config/experimentN/`` define their settings in YAML:

* ``data.yaml``       -- split settings, dataset toggles, paths.
* ``methods.yaml``     -- per-task method enable/disable.
* ``training.yaml`` -- training / HPO parameters.

The original row sweep remains available for archive readers. The current
training-size grid lives in experiment2/context.yaml. Experiment 3 inherits
the PD methods from Experiment 2 and defines its prevalence grid in training.yaml.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# --------------------------------------------------------------------------- #
# Experiment specification
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ExperimentSpec:
    """Declarative spec for an experiment's extra config section(s).

    Attributes:
        name: Experiment identifier (directory name, e.g. ``"Experiment2"``).
        extra_section: Optional key under which extra parameters are stored in
            the final config dict (``"learning_curve"``, ``"imbalance"``, ...).
        extra_params: List of keys in ``training.yaml`` that must
            exist under the extra section. All required; missing keys raise
            ``ValueError``.
        validator: Optional function called with the extra-section dict that
            raises ``ValueError`` on invalid parameter relationships.
        datasets_from_row_max: When True, the dataset selection is derived
            from ``<extra_section>.<task>.row_max`` (datasets with at least
            that many rows) instead of from ``data.yaml``'s dataset blocks.
            Used by Experiment 2 so the learning-curve ceiling (row_max) and
            the dataset inclusion threshold are a single knob that can't
            drift apart.
        filter_by_minority_max: When True, the PD dataset list is additionally
            filtered to datasets whose natural minority-class proportion
            EXCEEDS ``<extra_section>.minority_proportion_max``. Used by
            Experiment 3: you can only subsample the minority class down, so
            a dataset that's already less imbalanced than the top of the
            sweep can't take part.
    """

    name: str
    extra_section: str | None = None
    extra_params: list[str] = field(default_factory=list)
    validator: Callable[[dict[str, Any]], None] | None = None
    datasets_from_row_max: bool = False
    filter_by_minority_max: bool = False


# --------------------------------------------------------------------------- #
# Per-experiment validators
# --------------------------------------------------------------------------- #

def _validate_learning_curve(params: dict[str, Any]) -> None:
    """Validate the per-task learning_curve block.

    Shape::

        learning_curve:
          pd:  {row_max: ..., row_min: ..., row_step: ...}
          lgd: {row_max: ..., row_min: ..., row_step: ...}

    ``row_max`` does double duty: it's both the top of the training-size
    sweep AND the dataset-inclusion threshold (a dataset is used iff it has
    at least ``row_max`` rows -- see ``ExperimentSpec.datasets_from_row_max``).
    So there is exactly one knob per task.

    The legacy flat shape (``row_max`` / ``row_min`` / ``row_step`` at the
    top level) is still accepted for backwards compatibility; it gets
    duplicated into both ``pd`` and ``lgd`` so the per-task helpers can
    read a unified shape downstream.
    """
    # Backwards-compat: legacy flat keys
    if "row_max" in params and "pd" not in params:
        legacy = {
            "row_max": params["row_max"],
            "row_min": params["row_min"],
            "row_step": params["row_step"],
        }
        params["pd"] = dict(legacy)
        params["lgd"] = dict(legacy)
        for k in ("row_max", "row_min", "row_step", "min_dataset_size"):
            params.pop(k, None)

    for task in ("pd", "lgd"):
        if task not in params:
            raise ValueError(
                f"learning_curve.{task} block missing; "
                f"required keys: row_max, row_min, row_step"
            )
        block = params[task]
        for key in ("row_max", "row_min", "row_step"):
            if key not in block:
                raise ValueError(f"learning_curve.{task}.{key} is required")
        if block["row_min"] > block["row_max"]:
            raise ValueError(
                f"learning_curve.{task}: row_min ({block['row_min']}) "
                f"cannot exceed row_max ({block['row_max']})"
            )
        if block["row_step"] <= 0:
            raise ValueError(
                f"learning_curve.{task}: row_step must be positive, got {block['row_step']}"
            )


def _validate_imbalance(params: dict[str, Any]) -> None:
    p_min = params["minority_proportion_min"]
    p_max = params["minority_proportion_max"]
    p_step = params["minority_proportion_step"]
    if p_min > p_max:
        raise ValueError(
            f"minority_proportion_min ({p_min}) cannot exceed "
            f"minority_proportion_max ({p_max})"
        )
    if p_step <= 0:
        raise ValueError(f"minority_proportion_step must be positive, got {p_step}")
    if p_min < 0 or p_max > 0.5:
        raise ValueError(
            f"minority_proportion must be in [0, 0.5]; got min={p_min}, max={p_max}"
        )


# --------------------------------------------------------------------------- #
# Registry of known experiments
# --------------------------------------------------------------------------- #

_EXPERIMENT_REGISTRY: dict[str, ExperimentSpec] = {
    "Experiment0": ExperimentSpec(name="Experiment0"),
    "Experiment1": ExperimentSpec(name="Experiment1"),
    "Experiment2": ExperimentSpec(
        name="Experiment2",
        extra_section="learning_curve",
        # Per-task block now lives at learning_curve.{pd,lgd}; the validator
        # also accepts legacy flat keys for backwards-compat.
        extra_params=[],
        validator=_validate_learning_curve,
        # Datasets are chosen by learning_curve.<task>.row_max (a dataset is
        # included iff it has >= row_max rows). data.yaml's dataset blocks
        # are intentionally empty for Experiment 2.
        datasets_from_row_max=True,
    ),
    "Experiment3": ExperimentSpec(
        name="Experiment3",
        extra_section="imbalance",
        extra_params=[
            "minority_proportion_max",
            "minority_proportion_min",
            "minority_proportion_step",
        ],
        validator=_validate_imbalance,
        # Beyond the min_rows filter in data.yaml, keep only PD datasets
        # whose natural minority proportion exceeds minority_proportion_max
        # (otherwise the sweep can't start at the top).
        filter_by_minority_max=True,
    ),
}


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #

def get_config_dir(experiment_name: str) -> Path:
    """Return the config directory for an experiment, or raise FileNotFoundError."""
    project_root = Path(__file__).resolve().parent.parent.parent
    config_dir = project_root / "config" / experiment_name.lower()
    if config_dir.is_dir():
        return config_dir
    legacy_dir = project_root / "scripts" / experiment_name.capitalize() / "config"
    if legacy_dir.is_dir():
        return legacy_dir
    raise FileNotFoundError(f"Config directory not found for {experiment_name!r}: {config_dir}")


_LEGACY_CONFIG_NAMES = {
    "data": "CONFIG_DATA.yaml",
    "methods": "CONFIG_METHOD.yaml",
    "training": "CONFIG_EXPERIMENT.yaml",
    "paper_methods": "PAPER_METHODS.yaml",
}


def _experiment_file(directory: Path, kind: str) -> Path:
    path = directory / f"{kind}.yaml"
    legacy = directory / _LEGACY_CONFIG_NAMES[kind]
    return legacy if not path.is_file() and legacy.is_file() else path


def get_config_file(experiment_name: str, kind: str) -> Path:
    """Resolve the canonical YAML file, including historical checkout paths."""
    return _experiment_file(get_config_dir(experiment_name), kind)


# --------------------------------------------------------------------------- #
# Core loader
# --------------------------------------------------------------------------- #

def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _resolve_dataset_block(task: str, block: Any) -> dict[str, bool]:
    """Turn a ``dataset_pd`` / ``dataset_lgd`` YAML block into ``{name: True}``.

    Two shapes are accepted:

    1. **Per-dataset toggle**::

           dataset_pd:
             0001.gmsc: true
             0002.taiwan_creditcard: false

    2. **Minimum-row filter**::

           dataset_pd:
             min_rows: 30000

       The selection is "every dataset whose row count is >= min_rows".
       Row counts come from ``src.data.dataset_inventory.row_counts``.

    Returns a ``{dataset_name: True}`` dict for the selected datasets.
    """
    if not block:
        return {}
    if isinstance(block, dict) and "min_rows" in block:
        from src.data.dataset_inventory import datasets_with_min_rows
        try:
            min_rows = int(block["min_rows"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"dataset_{task}.min_rows must be an integer, got {block['min_rows']!r}"
            ) from exc
        selected = datasets_with_min_rows(task, min_rows)

        # Selecting by row count means a dataset that is missing from disk is
        # not "missing", it is simply NOT SELECTED -- so the benchmark silently
        # shrinks. That happened: deleting two processed datasets whose raw files
        # were not on the cluster dropped them from every experiment, and
        # `resubmit` then reported "nothing to do" for 203 deleted results.
        #
        # `expect_datasets` turns that into a hard error. It is a count, so it
        # carries no dataset identity and is safe to publish.
        expected = block.get("expect_datasets")
        if expected is not None:
            try:
                expected = int(expected)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"dataset_{task}.expect_datasets must be an integer, "
                    f"got {block['expect_datasets']!r}"
                ) from exc
            if len(selected) != expected:
                raise ValueError(
                    f"dataset_{task}: expected {expected} dataset(s) with "
                    f">= {min_rows} rows but found {len(selected)}. A dataset is "
                    f"unreadable or missing from data/raw and data/processed, so "
                    f"it would be dropped from the experiment instead of failing. "
                    f"Restore it (or update expect_datasets deliberately)."
                )
        return {name: True for name in selected}
    # Per-dataset toggle dict.
    return {k: True for k, v in block.items() if v}


def _base_config(
    data_config: dict[str, Any],
    method_config: dict[str, Any],
    experiment_config: dict[str, Any],
) -> dict[str, Any]:
    """Shared skeleton for every experiment."""
    return {
        "split": data_config["split"],
        "paths": data_config["paths"],
        "datasets": {
            "pd": _resolve_dataset_block("pd", data_config.get("dataset_pd")),
            "lgd": _resolve_dataset_block("lgd", data_config.get("dataset_lgd")),
        },
        "methods": {
            "pd": {k: v for k, v in method_config["methods"]["pd"].items() if v},
            "lgd": {k: v for k, v in method_config["methods"]["lgd"].items() if v},
        },
        "training": {
            "max_epochs": experiment_config["max_epochs"],
            "batch_size": experiment_config["batch_size"],
            "early_stopping": experiment_config["early_stopping"],
            "early_stopping_patience": experiment_config["early_stopping_patience"],
            # Optional: TALENT's packaged defaults would otherwise refit every
            # model 15x per fold and report only the last fit. Absent from a
            # config file => 1 (fit once), which is what every downstream
            # consumer in this repo assumes.
            "seed_num": int(experiment_config.get("seed_num", 1)),
        },
        "tuning": {
            "n_trials": experiment_config["n_trials"],
        },
    }


def candidate_settings(task: str, dataset: str) -> tuple[dict, set[str]]:
    """Read the fixed Experiment 1 protocol for a worker limited to one approved dataset."""
    import re

    from src.data.dataset_inventory import row_count

    if task not in ("pd", "lgd") or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", dataset):
        raise ValueError("Invalid task or dataset identifier")
    folder = get_config_dir("Experiment1")
    data = _read_yaml(_experiment_file(folder, "data"))
    block = data[f"dataset_{task}"]
    if "min_rows" in block:
        count = row_count(task, dataset)
        if count is None or count < int(block["min_rows"]):
            raise ValueError("The selected dataset is missing or too small")
    elif not block.get(dataset):
        raise ValueError("The selected dataset is disabled")
    methods = _read_yaml(_experiment_file(folder, "methods"))["methods"][task]
    return data["split"], set(methods)


def load_config(experiment_name: str, *, paper_methods: bool = False) -> dict[str, Any]:
    """
    Load and validate the config for a given experiment.

    Dispatches to a single generic implementation driven by
    :data:`_EXPERIMENT_REGISTRY`. Each experiment can declare additional
    required parameters via an :class:`ExperimentSpec`. ``paper_methods``
    selects the original Experiment 1 roster for archive audits.
    """
    if not experiment_name:
        raise ValueError(
            "experiment_name must be provided (e.g. 'Experiment0', 'Experiment1')"
        )
    if experiment_name not in _EXPERIMENT_REGISTRY:
        raise NotImplementedError(
            f"Unknown experiment '{experiment_name}'. "
            f"Known experiments: {sorted(_EXPERIMENT_REGISTRY)}"
        )

    import os
    if experiment_name == "Experiment0":
        # No discovery of the full private benchmark for a two-dataset check.
        directory = get_config_dir("Experiment1")
        data = _read_yaml(_experiment_file(directory, "data"))
        training = _read_yaml(_experiment_file(directory, "training"))
        roster = _read_yaml(_experiment_file(directory, "methods"))["methods"]
        # Some checkpoints are registered only in the versioned runtime roster.
        for task, names in _read_yaml(directory / "versioned_methods.yaml").items():
            roster[task].update(dict.fromkeys(names, True))
        check = _read_yaml(get_config_dir("Experiment0") / "preflight.yaml")
        for task in ("pd", "lgd"):
            data["dataset_" + task] = {check["datasets"][task]: True}
        data["split"].update(check["split"])
        training.update(check["training"])
        config = _base_config(data, {"methods": {task: dict.fromkeys(names, True)
                                                  for task, names in roster.items()}}, training)
        config["preflight"] = True
        config["tuning"]["boosting_search_spaces"] = training.get("boosting_search_spaces", {})
        return config

    spec = _EXPERIMENT_REGISTRY[experiment_name]
    config_dir = get_config_dir(experiment_name)

    try:
        data_config = _read_yaml(_experiment_file(config_dir, "data"))
        timing = experiment_name == "Experiment1" and os.environ.get("TABPFN_TIMING_COMPARISON") == "1"
        versioned = experiment_name == "Experiment1" and os.environ.get("TABPFN_VERSIONED_TFMS") == "1"
        if experiment_name == "Experiment1" and (paper_methods or timing or versioned):
            roster_path = _experiment_file(config_dir, "paper_methods") if paper_methods else config_dir / (
                "versioned_methods.yaml" if versioned else "timing_methods.yaml"
            )
            roster = _read_yaml(roster_path)
            method_config = {"methods": {task: dict.fromkeys(names, True) for task, names in roster.items()}}
        else:
            method_config = _read_yaml(_experiment_file(config_dir, "methods"))
        experiment_config = _read_yaml(_experiment_file(config_dir, "training"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing required YAML config file in {config_dir}.\nError: {exc}"
        ) from exc

    if experiment_name in ("Experiment2", "Experiment3"):
        curve_folder = get_config_dir("Experiment2")
        if paper_methods:
            historical = _read_yaml(curve_folder / "paper_methods.yaml")
            method_config = {"methods": {task: dict.fromkeys(names, True) for task, names in historical.items()}}
            data_config["split"]["val_size"] = 0.2
            experiment_config["early_stopping"] = True
        else:
            if experiment_name == "Experiment3":
                if method_config.get("inherit_pd_from") != "Experiment2":
                    raise ValueError("Experiment 3 requires the Experiment 2 PD methods.")
                method_config = _read_yaml(_experiment_file(curve_folder, "methods"))
            for track, names in method_config["foundation_models"].items():
                from src.methods.method_names import FOUNDATION, N_SELECTED_TFMS, method_class
                if (not isinstance(names, list) or len(names) > N_SELECTED_TFMS
                        or len(names) != len(set(names))
                        or any(method_class(name) != FOUNDATION for name in names)):
                    raise ValueError(f"Invalid foundation-model selection for {track}")
                if any(enabled and method_class(name) == FOUNDATION
                       for name, enabled in method_config["methods"][track].items()):
                    raise ValueError(f"List ranked TFMs only under foundation_models for {track}.")
                method_config["methods"][track].update(dict.fromkeys(names, True))
        if experiment_name == "Experiment3":
            method_config["methods"]["lgd"] = {}

    config = _base_config(data_config, method_config, experiment_config)
    if "foundation_models" in method_config and not paper_methods:
        config["foundation_models"] = method_config["foundation_models"]
    if experiment_name == "Experiment1" and not paper_methods:
        if "execution" in experiment_config:
            config["execution"] = experiment_config["execution"]
        if "boosting_search_spaces" in experiment_config:
            config["tuning"]["boosting_search_spaces"] = experiment_config["boosting_search_spaces"]

    # Append extra section if this experiment declares one.
    #
    # Two shapes are supported per experiment:
    #   1. A nested block keyed by ``spec.extra_section`` (current Experiment 2):
    #        learning_curve:
    #          pd:  {row_max: ..., row_min: ..., row_step: ..., ...}
    #          lgd: {row_max: ..., row_min: ..., row_step: ..., ...}
    #   2. Legacy flat keys (Experiment 3 still uses this):
    #        minority_proportion_min: ...
    #        minority_proportion_max: ...
    #        minority_proportion_step: ...
    if spec.extra_section is not None:
        if spec.extra_section in experiment_config:
            # Nested shape -- copy the block verbatim
            extras = dict(experiment_config[spec.extra_section])
        else:
            # Legacy flat shape -- collect ``extra_params`` keys
            for param in spec.extra_params:
                if param not in experiment_config:
                    raise ValueError(
                        f"Missing required parameter '{param}' in training.yaml "
                        f"for {spec.name}"
                    )
            extras = {p: experiment_config[p] for p in spec.extra_params}
        if spec.validator is not None:
            spec.validator(extras)
        config[spec.extra_section] = extras

    # Experiment 2: derive the dataset selection from the per-task
    # learning-curve ceiling (row_max). A dataset is included iff it has at
    # least row_max rows -- otherwise the curve could never reach the top of
    # the sweep for that dataset. This keeps the sweep ceiling and the
    # dataset filter as ONE knob (data.yaml's dataset blocks are empty).
    if spec.datasets_from_row_max and spec.extra_section:
        from src.data.dataset_inventory import datasets_with_min_rows
        sweep = config.get(spec.extra_section, {})
        for task in ("pd", "lgd"):
            block = sweep.get(task) or {}
            row_max = block.get("row_max")
            if row_max:
                config["datasets"][task] = {
                    name: True for name in datasets_with_min_rows(task, int(row_max))
                }
            else:
                config["datasets"][task] = {}

    # Experiment 3: on top of the min_rows filter, keep only PD datasets
    # whose natural minority proportion EXCEEDS minority_proportion_max --
    # the sweep subsamples the minority class DOWN from that ceiling, so a
    # dataset that's already less imbalanced can't participate.
    if spec.filter_by_minority_max and spec.extra_section:
        from src.data.dataset_inventory import datasets_with_min_minority
        imb = config.get(spec.extra_section, {})
        p_max = imb.get("minority_proportion_max")
        if p_max is not None:
            kept = datasets_with_min_minority(
                "pd", list(config["datasets"]["pd"]), float(p_max)
            )
            config["datasets"]["pd"] = {name: True for name in kept}

    return config


if __name__ == "__main__":
    for exp in _EXPERIMENT_REGISTRY:
        try:
            cfg = load_config(exp)
            print(f"[OK] {exp} config loaded successfully.")
            spec = _EXPERIMENT_REGISTRY[exp]
            if spec.extra_section:
                print(f"  {spec.extra_section}: {cfg[spec.extra_section]}")
        except FileNotFoundError:
            print(f"[--] {exp} config not found (directory doesn't exist yet)")
        except Exception as exc:
            print(f"[ERR] {exp} error: {exc}")
