# Reproducing the analyses

The [versioned fold results](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1) support comparisons of the methods in Experiment 1. To work with those results alone, follow the [local preview instructions](CREDITARENA.md#rebuild-the-space-from-a-public-release). The procedures below require additional inputs and a [full installation](../README.md#try-the-code).

## Run one dataset and method

For a workstation example, put the prepared German Credit data in `data/processed/pd/0008.german/`. The loader expects `y.npy` and `info.json` plus `N.npy` for numerical features and `C.npy` for categorical features, as applicable. See the [loader](../src/data/preprocessing.py) and [fold construction](../src/data/data_feeder.py).

In a local copy of [data.yaml](../config/experiment1/data.yaml), replace the two dataset selection blocks with `dataset_pd: {0008.german: true}` and `dataset_lgd: {}`. Enable `LogReg` under `methods.pd` in [methods.yaml](../config/experiment1/methods.yaml). The filters below narrow the enabled methods and datasets. Use a fresh output directory for a new protocol.

```bash
creditrisktfmbench experiment Experiment1 --task pd --dataset 0008.german --method LogReg
```

A fresh checkout writes worker results under `output/experiment1/results/`. If you already have a sealed release, set `TABPFN_RESULTS_ROOT` to a separate working directory before running a method. The [interactive example](../notebooks/general/Individual_Method_Runner.ipynb) demonstrates two local XGBoost folds on Give Me Some Credit. It runs only when explicitly selected.

Each private Experiment 1 result JSON records fold sizes, predictive metrics, calibration summaries and any available timings. `CalibrationBias` equals `ObservedMean` minus `PredictedMean`, so a positive value indicates underprediction. PD uses default probabilities and LGD uses predictions clipped to [0, 1]. The calibration tables average the five folds equally. Missing timings are unavailable and must never be treated as zero. The separate NPZ files contain individual outcomes and predictions and should remain private.

## Check a method before a larger run

With the default prepared PD dataset available, use `creditrisktfmbench experiment Experiment0 --method LogReg --task pd`. The [preflight configuration](../config/experiment0/preflight.yaml) limits a check to 256 rows, two folds and two trials for tunable methods. For an example that requires no prepared files, use the [synthetic adapter checks](CONTRIBUTING.md#try-your-adapter-locally).

## Rebuild the reports

The Experiment 1 notebooks use **CreditArena v1**. The private release contains 924 evaluations and 4,620 folds. Each dataset and method has one metrics file and one compressed prediction archive for the five folds.

```text
output/experiment1/
├── releases/v1.json
├── results/pd/german/catboost/v1/
│   ├── metrics.json
│   └── predictions.npz
└── summaries/v1/
```

The [release inventory](../src/utils/releases.py) selects the exact file pairs. Later releases can reuse unchanged pairs. The 399 evaluations without comparable timing have empty time fields. [`load_method`](../src/utils/result_io.py) returns `None` for missing optional fold fields, including tuning configurations and provenance. Individual outcomes, validation arrays, predictions and the private inventory stay out of public releases.

With the private results and prepared datasets in place, verify the release and run the analyses from the activated environment.

```powershell
python -m src.utils.releases output --version v1
python -m src.utils.run_notebooks --python (Get-Command python).Source
```

By default the runner writes executed copies under `output/notebooks/`, figures under `output/figures/` and the numerical report to `output/All_Results.md`.

Experiments 2 and 3 use separate row plans and [curve databases](../src/utils/curve_store.py). Each `points.sqlite3` holds all settings, folds and draws for one dataset and method. The analysis reads the scores without loading the held-out predictions.

The standard run executes the general analyses and the four paper notebooks. Pass `--update-notebooks` to replace the tracked copies after inspecting the outputs. The [individual method example](../notebooks/general/Individual_Method_Runner.ipynb) and [additional diagnostics](../notebooks/paper/Benchmark_diagnostics.ipynb) are opt-in. The latter requires the paired predictions and additional inputs listed in its first cell.
