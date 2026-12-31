# Reproducing the analyses

Choose a starting point based on the inputs you have.

| Goal | What you need |
| --- | --- |
| [Compare Experiment 1 results](CREDITARENA.md#use-the-fold-results) or [rebuild the leaderboard](CREDITARENA.md#rebuild-the-space-from-a-public-release) | The public [v1 Parquet release](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1). Both examples work without a Hugging Face account. |
| [Check a method or CSV](CONTRIBUTING.md#optional-local-checks) | The lightweight dependencies and synthetic examples in this repository. |
| [Run a registered method](#run-one-dataset-and-method) | Prepared data for the selected dataset and any required model weights. |
| [Rebuild the reports](#rebuild-the-reports) | Prepared datasets, private results and sampling plans. |
| [Reproduce Figure S35](#reproduce-the-creditarena-figure) | The archived interface, the public v1 Dataset and a browser. |

The commands below use the [full installation](../README.md#try-the-code). Run them from the repository root.

For exact paper comparisons, use the frozen v1 results. A fresh fit uses the [pinned TALENT registry](../pyproject.toml) and the model weights you supply. The registry has changed since v1. For example, v1 limited the training data to 50,000 rows for TabPFN-2.5 and 10,000 for Mitra-v2. The current registry allows 100,000 rows for TabPFN-2.5 and lets Mitra-v2 select its context from the full training fold. These limits apply before prediction. All methods are evaluated on the same test rows.

## Run one dataset and method

For a workstation example, put the prepared German Credit data in `data/processed/pd/0008.german/`. The [loader](../src/data/preprocessing.py) expects the following files, with the same observations in the same order across arrays.

| File | Contents |
| --- | --- |
| `y.npy` | One outcome per row. PD uses 0 or 1, with 1 for default. LGD uses loss fractions in [0, 1]. |
| `N.npy` | A two-dimensional array of numerical predictors, if present. |
| `C.npy` | A two-dimensional array of integer-coded categorical predictors, if present. |
| `info.json` | Dataset name, task type (`binclass` or `regression`), sample and feature counts, and column names. See the loader for the exact keys. |

Supply at least one predictor array. The [data feeder](../src/data/data_feeder.py) constructs the folds. A CSV that passes the contribution checks still requires dataset-specific preparation for a benchmark run.

Preprocessing is fitted on each training fold. With more than 99 retained predictors, the feeder combines the numerical and integer-coded categorical columns, imputes missing values with training means and fits at most 99 principal components. It clips component scores in all partitions to the training percentiles (0.1 and 99.9). Without this reduction, the feeder clips numerical predictors only in validation and test data. TALENT uses training means for missing numerical values by default.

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

The [preflight configuration](../config/experiment0/preflight.yaml) limits each check to 256 rows, two folds and two trials for tunable methods. To check LGD instead, use `--method LinearRegression --task lgd` with the prepared LendingClub inputs. These small runs test the integration. Only a separate five-fold Experiment 1 evaluation can supply leaderboard results.

For tunable methods, each fold needs a finite validation score for every trial in the budget (two in Experiment 0 and 20 in Experiment 1). If the search falls short, the run stops before the final fit. Check the first trial error and the time limit, resolve the cause and rerun the affected method.

## Rebuild the reports

The Experiment 1 notebooks use **CreditArena v1**. Its 924 evaluations cover 4,620 folds. The private inventory identifies the metrics and predictions for each dataset and method. The reader verifies the private release against that inventory and reads one immutable SQLite database per dataset. The [public Parquet files](CREDITARENA.md#use-the-fold-results) reproduce the main scores. Analyses of individual predictions still require private results.

```text
output/experiment1/
├── releases/v1.json
├── results/pd/german/v1.sqlite3
└── summaries/v1/
```

Each partition stores the original metrics and prediction bytes for all methods added to a dataset in that version. Later versions reference unchanged results without copying them. [`load_method`](../src/utils/result_io.py) returns `None` for missing optional fields. The cost analyses require native Train/Fit and Inference times for every fold of every dataset in the task, plus the HPO time whenever tuning was used. Individual outcomes, validation arrays, predictions and the private inventory stay out of public releases.

With the private results and prepared datasets in place, verify the release and run the 14 offline notebooks that read existing results without fitting models. Run these commands from the checkout root.

```powershell
python -B -m src.utils.dev run --extra dev -- python -m src.utils.releases output --version v1
python -B -m src.utils.dev run --extra dev -- python -m src.utils.run_notebooks --analysis-only -j 1
```

The runner saves each completed notebook in place under `notebooks/`, with tables and 110 DPI PNG previews. The PDFs under `output/figures/` keep text and lines as vectors and use 300 DPI for raster elements. See [All_Results.md](../output/All_Results.md) for numerical summaries and [CAPTIONS.md](../output/CAPTIONS.md) for the figure index.

For a separate validation run, set `TABPFN_ANALYSIS_ROOT` to the complete result tree and `TABPFN_OUTPUT_ROOT` to an empty report directory. Pass `--output-only` to keep the tracked notebooks unchanged. Diagnostic notebooks go to `notebook-checks/` under the benchmark cache. The development launcher keeps that cache, Ruff, pytest and Jupyter scratch outside the checkout.

Experiments 2 and 3 use separate row plans and [curve databases](../src/utils/curve_store.py). Each `points.sqlite3` holds all settings, folds and draws for one dataset and method. The analysis reads the scores without loading the test-fold predictions.

Use `--list` to preview a selection. The default run adds two notebooks that can train models. Experiment 0 runs a small preflight and the [general PD analysis](../notebooks/general/Experiment1.1-PD.ipynb) fits HMEQ controls when the inputs are available.

To run **all 20**, first prepare the [paired diagnostics](#reproduce-the-paired-diagnostics) and the [learning curves for the response figures](#reproduce-the-response-figures). The full run also trains the [XGBoost example](../notebooks/general/Individual_Method_Runner.ipynb) and captures [CreditArena](#reproduce-the-creditarena-figure). The capture needs a browser and internet access on the first run.

```bash
python -B -m src.utils.dev run --extra dev -- python -m src.utils.run_notebooks --all
```

In Python, call `run_all_notebooks()` from `src.utils.run_notebooks` in the project environment. Both entry points choose the number of kernels from available memory and CPUs. They build shared tables once, start the longest notebooks first and assemble reports in notebook order. Set `--jobs 1` or `jobs=1` for sequential execution. Use `--list --all` to inspect the selection. The diagnostic options `--clear-only` and `--allow-errors` use separate copies unless you pass `--update-notebooks`. Before committing, review the embedded outputs for errors, local paths and confidential information.

## Reproduce the paired diagnostics

The [diagnostics notebook](../notebooks/paper/Benchmark_diagnostics.ipynb) contains the executed figures and the commands for the additional fits. These checks are independent of the frozen v1 scores and do not enter CreditArena.

- **Vehicle Loan.** Compare two checkpoints on identical samples and measure the gain from 96 additional labels. Repeat with newly simulated outcomes on private predictors. Both tasks use the same checkpoint versions and runtime.
- **HMEQ.** Verify the ordering of test pairs, check repeated predictors and compare refits with and without debt-to-income and with shuffled labels.

Rerunning these checks requires private inputs. The paired runs are stored separately under `output/experiment1/diagnostics/paired/`. The general PD notebook reads the paired Vehicle Loan run when available and can also read the earlier standalone run. Keep predictions and split indices private.

## Reproduce the response figures

The [response notebook](../notebooks/paper/Response_letter.ipynb) draws all figures in the response to the reviewers. It repeats the efficiency frontiers of the paper and adds the figures that appear only in the letter.

One figure needs extra fits. [`exposure_curves.py`](../src/utils/exposure_curves.py) repeats Experiment 2 on Vehicle Loan with TabPFNv2 and Real-TabPFN. It reuses the planned rows after checking that the data and the selection are unchanged. Run it in an environment with a CUDA build of PyTorch. Use `--parts` and `--part` to divide the work between processes.

```bash
python -m src.utils.exposure_curves
python -B -m src.utils.dev run --extra dev -- python -m src.utils.run_notebooks paper/Response_letter -j 1 --no-md
```

The diagnostic plan and fits live under `experiment1/diagnostics/exposure_curves/` in the results tree (by default, `output/`). The notebook reads both checkpoints from the same analysis tree as the main results. It requires all 1,825 fits per checkpoint, with matching row plans. If these files are already available, run only the notebook command.

Figure R5 compares both checkpoints at 76 training sizes. The dashed line estimates the gain from 100 additional labels using the mean TabPFNv2 learning curve. The notebook interpolates between measured sizes on the log scale. The earlier 96-label diagnostic above uses separate paired fits and a different test panel.

## Reproduce the CreditArena figure

[Figure S35](../notebooks/paper/Supplement_CreditArena.ipynb) uses the [archived interface](https://huggingface.co/spaces/AndreasG2001/CreditArena/tree/b34e384f5c960e6c0fd40b43922a8a49b0afe22a) shown in the paper. The live controls may change over time. The first run retrieves the archived display assets, rebuilds both task views from the public v1 Parquet files and verifies the result against the paper snapshot. Later runs reuse the verified cache. To run just this notebook, install Chromium once or use the Chrome option below.

```bash
python -B -m src.utils.dev run --extra dev -- python -m playwright install chromium
python -B -m src.utils.dev run --extra dev -- python -m src.utils.run_notebooks paper/Supplement_CreditArena -j 1 --no-md
```

The notebook checks the Space assets and Dataset revision before rendering both panels under `output/figures/paper/Supplement_CreditArena/`. To use an installed Google Chrome instead of downloading Chromium, set `CREDITARENA_BROWSER=chrome` and omit the browser installation step.
