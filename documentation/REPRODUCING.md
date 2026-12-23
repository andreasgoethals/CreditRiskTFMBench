# Reproducing the analyses

The [versioned fold results](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1-parquet) support comparisons of the methods in Experiment 1. To work with those results alone, follow the [local preview instructions](CREDITARENA.md#rebuild-the-space-from-a-public-release). Start with the [full installation](../README.md#try-the-code) and run the commands below from the repository root. The experiments require prepared data or private results. The [CreditArena figure](#reproduce-the-creditarena-figure) uses only public inputs.

## Run one dataset and method

For a workstation example, put the prepared German Credit data in `data/processed/pd/0008.german/`. The loader expects `y.npy` and `info.json` plus `N.npy` for numerical features and `C.npy` for categorical features, as applicable. See the [loader](../src/data/preprocessing.py) and [fold construction](../src/data/data_feeder.py).

In your checkout, edit [config/experiment1/data.yaml](../config/experiment1/data.yaml). Replace the two dataset selection blocks with `dataset_pd: {0008.german: true}` and `dataset_lgd: {}`. Enable `LogReg` under `methods.pd` in [methods.yaml](../config/experiment1/methods.yaml). The command filters the enabled methods and datasets. Keep these configuration changes local. Use a fresh output directory for a new protocol.

```bash
python -B -m src.utils.dev run --extra dev -- creditrisktfmbench experiment Experiment1 --task pd --dataset 0008.german --method LogReg
```

A fresh checkout writes worker results under `output/experiment1/results/`. If you already have a sealed release, set `TABPFN_RESULTS_ROOT` to a separate working directory before running a method. The [interactive example](../notebooks/general/Individual_Method_Runner.ipynb) demonstrates two local XGBoost folds on Give Me Some Credit. It runs only when explicitly selected.

Each private Experiment 1 result JSON records fold sizes, predictive metrics, calibration summaries and any available timings. `CalibrationBias` equals `ObservedMean` minus `PredictedMean`, so a positive value indicates underprediction. PD uses default probabilities and LGD uses predictions clipped to [0, 1]. The calibration tables average the five folds equally. Missing timings are unavailable and must never be treated as zero. The separate NPZ files contain individual outcomes and predictions and should remain private.

## Check a method before a larger run

Experiment 0 uses Give Me Some Credit (`data/processed/pd/0001.gmsc/`) for PD and LendingClub (`data/processed/lgd/0007.lgd_lendingclub/`) for LGD by default. The following check requires only the PD dataset.

```bash
python -B -m src.utils.dev run --extra dev -- creditrisktfmbench experiment Experiment0 --method LogReg --task pd
```

The [preflight configuration](../config/experiment0/preflight.yaml) limits a check to 256 rows, two folds and two trials for tunable methods. For an example that requires no prepared files, use the [synthetic adapter checks](CONTRIBUTING.md#try-your-adapter-locally).

## Rebuild the reports

The Experiment 1 notebooks use **CreditArena v1**. Its 924 evaluations cover 4,620 folds. The private inventory identifies the metrics and predictions for each dataset and method. The reader accepts either the original files or immutable SQLite partitions. Both use the same inventory and verify the same checksums. The [public Parquet files](CREDITARENA.md#use-the-fold-results) contain the approved fold summaries. Analyses of individual predictions still require the private results.

```text
output/experiment1/
├── releases/v1.json
├── results/pd/german/v1.sqlite3
└── summaries/v1/
```

In the original tree, each method has a directory such as `results/pd/german/catboost/v1/` containing `metrics.json` and `predictions.npz`. Each partition stores both files byte for byte for all methods added to a dataset in that version. Later versions reference unchanged results without copying them. The 399 evaluations without comparable timing have empty time fields. [`load_method`](../src/utils/result_io.py) returns `None` for missing optional fields. Individual outcomes, validation arrays, predictions and the private inventory stay out of public releases.

To convert a private release, use a separate output directory. These commands create and verify a compact copy and then restore the original layout to another directory. They leave the source intact. Keep the existing row plans and curve databases for Experiments 2 and 3.

```bash
python -B -m src.utils.dev run --extra dev -- python -m src.utils.releases output --compact /private/compact/output
python -B -m src.utils.dev run --extra dev -- python -m src.utils.releases /private/compact/output --restore /private/restored/output
```

With the private results and prepared datasets in place, verify the release and run the analyses from the checkout root.

```powershell
python -B -m src.utils.dev run --extra dev -- python -m src.utils.releases output --version v1
python -B -m src.utils.dev run --extra dev -- python -m src.utils.run_notebooks -j 1
```

The runner saves each completed notebook with its figures and tables in `notebooks/`. It writes publication figures to `output/figures/` and the two reports to [All_Results.md](../output/All_Results.md) and [CAPTIONS.md](../output/CAPTIONS.md). To compare a new run without overwriting existing reports, pass `--output-only` to save separate copies under `<output>/notebooks/`, point `TABPFN_OUTPUT_ROOT` at an empty directory and `TABPFN_ANALYSIS_ROOT` at the complete result tree.

Experiments 2 and 3 use separate row plans and [curve databases](../src/utils/curve_store.py). Each `points.sqlite3` holds all settings, folds and draws for one dataset and method. The analysis reads the scores without loading the held-out predictions.

The standard run covers 16 notebooks. To run **all 19**, including the [XGBoost example](../notebooks/general/Individual_Method_Runner.ipynb), [paired diagnostics](../notebooks/paper/Benchmark_diagnostics.ipynb) and [CreditArena capture](#reproduce-the-creditarena-figure), use the command below. The diagnostics require the private inputs listed in their notebook. The capture needs a browser and internet access on the first run.

```bash
python -B -m src.utils.dev run --extra dev -- python -m src.utils.run_notebooks --all
```

In Python, call `run_all_notebooks()` from `src.utils.run_notebooks` in the project environment. Both entry points choose the number of kernels from available memory and CPUs. They build shared tables once, start the longest notebooks first and assemble reports in notebook order. Set `--jobs 1` or `jobs=1` for sequential execution. Use `--list --all` to inspect the selection. The diagnostic options `--clear-only` and `--allow-errors` use separate copies unless you pass `--update-notebooks`. Before committing, review the embedded outputs for errors, local paths and confidential information.

## Reproduce the CreditArena figure

[Figure S35](../notebooks/paper/Supplement_CreditArena.ipynb) uses the archived public Space and requires no private data. The first run downloads the public assets and verifies their checksums. Later runs reuse the verified cache. To run just this notebook, install Chromium once or use the Chrome option below.

```bash
python -B -m src.utils.dev run --extra dev -- python -m playwright install chromium
python -B -m src.utils.dev run --extra dev -- python -m src.utils.run_notebooks paper/Supplement_CreditArena -j 1 --no-md
```

The notebook checks the Space assets and Dataset revision before rendering both panels under `output/figures/paper/Supplement_CreditArena/`. To use an installed Google Chrome instead of downloading Chromium, set `CREDITARENA_BROWSER=chrome` and omit the browser installation step.
