# CreditRiskTFMBench

[![arXiv](https://img.shields.io/badge/arXiv-2605.18147-b31b1b.svg)](https://arxiv.org/abs/2605.18147)
[![License MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.txt)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](pyproject.toml)

**[Explore CreditArena on Hugging Face](https://huggingface.co/spaces/AndreasG2001/CreditArena)** · [Download fold results](https://huggingface.co/datasets/AndreasG2001/CreditArena) · [Contribute](docs/CONTRIBUTING.md)

How well can a pretrained model predict **whether a borrower will default** and **how much a lender will lose if they do**? CreditRiskTFMBench compares tabular foundation models (TFMs) with gradient boosting, deep neural networks and classical credit models. It also measures how performance changes when labeled examples or defaults are scarce.

**[Results tables](output/All_Results.md) · [Paper figures](notebooks/paper/) · [Dataset profiles](notebooks/general/Data_Exploration.ipynb) · [Coverage audit](notebooks/general/Results_Checking.ipynb)**

This repository accompanies *Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison* by Baesens et al. The [October 2026 preprint](https://arxiv.org/abs/2605.18147v3) reports 33 classifiers and 27 regressors. The notebooks on `main` cover the expanded benchmark below. The [original submission tables](archive/results/All_Results.md) preserve the earlier predictive results. Use the expanded benchmark for timing comparisons.

## Benchmark

| Task | Datasets | Methods | Five-fold evaluations | Primary metric |
| --- | ---: | ---: | ---: | --- |
| Probability of default (PD) | 14 | 46 | 644 | Area under the ROC curve (AUC) |
| Loss given default (LGD) | 7 | 40 | 280 | Coefficient of determination (R²) |

Each method is evaluated on the same held-out observations within a dataset and fold. We average the five folds of each dataset, then average predictive scores across datasets with equal weight. Causilo 1.5 has the highest mean AUC (0.774) and R² (0.595). Kumo Tabular is close on LGD (0.592). Tuned CatBoost achieves 0.755 and 0.489, respectively.

## CreditArena

[![CreditArena](creditarena/cover.svg)](https://huggingface.co/spaces/AndreasG2001/CreditArena)

Choose PD or LGD, filter by model family and compare all versions or just the newest generation of each model. The leaderboard shows mean or median scores and ranks in a table or bar chart. Select a method to inspect its five folds.

- **Datasets** summarizes the full release. Choose columns for features, missing values, outcomes and the distribution of performance across methods.
- **Performance by dataset** shows scores or ranks. **Win/loss matrix** compares every pair of methods. Select a cell to see the dataset breakdown in **Head to head**.
- **Efficiency frontier** shows how performance changes with the time budget. Compare total compute, hyperparameter optimization (HPO), training or inference. Switch between **Per fold** and **Per 1,000 rows** to express any of these costs per 1,000 test predictions.

The Space covers Experiment 1. Each public row summarizes one test fold. The underlying portfolios, targets and individual predictions stay private. To [rebuild the Space from a public Dataset tag](docs/CREDITARENA.md#rebuild-the-space-from-a-public-release), run these commands from the repository root with Python and Git. No private inputs or Hugging Face account are needed.

```bash
python -m src.utils.arena --from-hub --version v1 --preview ../creditarena-v1
python -m http.server 8000 --bind 127.0.0.1 --directory ../creditarena-v1/space
```

Open [the local preview](http://127.0.0.1:8000). Choose a new preview folder for each build.

[![Contribute a method](https://img.shields.io/badge/Contribute_a_method-1769AA?style=for-the-badge)](docs/CONTRIBUTING.md#propose-a-method) [![Contribute a dataset](https://img.shields.io/badge/Contribute_a_dataset-BD5100?style=for-the-badge)](docs/CONTRIBUTING.md#propose-a-dataset)

Suggest a public resource or discuss a confidential contribution privately. The [contribution guide](docs/CONTRIBUTING.md) explains both routes. A reference is enough to propose a method. We handle integration and official evaluation. For a dataset, you can [check a CSV locally](docs/CONTRIBUTING.md#check-a-csv-locally) without uploading records or training a model.

To test your own Python adapter, run the [example](examples/creditarena/method.py) on two synthetic portfolios. Replace `both` with `pd` or `lgd` for a single task. The checker needs NumPy, pandas, scikit-learn and PyYAML.

```bash
python -m src.utils.check_method examples/creditarena/method.py --task both
```

## Explore the results

The executed notebooks include their tables and figures. You can read them on GitHub without installing Python or obtaining borrower records.

| Question | PD | LGD |
| --- | --- | --- |
| **1.** How do prediction quality, calibration and computation time compare? | [PD benchmark](notebooks/general/Experiment1.1-PD.ipynb) | [LGD benchmark](notebooks/general/Experiment1.4-LGD.ipynb) |
| How consistent are the differences across datasets? | [All methods](notebooks/general/Experiment1.2-PD-Stat.ipynb) · [Family representatives](notebooks/general/Experiment1.3-PD-FamilyStat.ipynb) | [All methods](notebooks/general/Experiment1.5-LGD-Stat.ipynb) · [Family representatives](notebooks/general/Experiment1.6-LGD-FamilyStat.ipynb) |
| **2.** How much do additional labeled observations help? | [50–24,000 training rows](notebooks/general/Experiment2.1-PD.ipynb) | [50–3,600 training rows](notebooks/general/Experiment2.2-LGD.ipynb) |
| **3.** How does discrimination change as defaults become rarer? | [0.25%–15% target default rates](notebooks/general/Experiment3.ipynb) | — |

The four standard [paper notebooks](notebooks/paper/) generate 58 PDF panels for 13 manuscript figures and 34 supplementary figures. The [figure index](output/figures/CAPTIONS.md#paper-figures) groups the panels in reading order. Their inline captions and LaTeX snippets share [one source](src/utils/paper_figures.py). The [general captions](output/figures/CAPTIONS.md) describe each exploratory plot separately. Use the [Experiment 0 notebook](notebooks/general/Experiment0.ipynb) to check a proposed method or dataset before a benchmark run.

The [benchmark diagnostics](notebooks/paper/Benchmark_diagnostics.ipynb) include paired Mitra results, a Vehicle Loan comparison with extra labeled examples, HMEQ checks and six other figures. This notebook runs separately from the standard report. Run its cells in order with the private v1 results, sampling plans and saved diagnostic predictions described in the first cell. The historical HMEQ refits use TabPFN-3. The test subsets use TabPFN-3.5.

### Reading the comparisons

- **Performance.** Higher AUC and R² are better. A rank of 1 is best. Normalized scores place the worst method at 0 and the best at 1 within each dataset. The time–performance plots show one minus the corresponding score, so the lower left is preferable.
- **Paired comparisons.** We compare methods on the same datasets and report mean gains alongside median gains and dataset wins. In the auxiliary experiments we average repeated draws within folds, then folds within datasets, then datasets at each setting. Rank tests use the individual dataset scores and retain their standard mean ranks.
- **Statistical evidence.** The primary omnibus test uses the Iman–Davenport F approximation to Friedman’s statistic, with one observation per dataset and method. For the family comparison, we take the best mean rank in each of three groups (TFMs, gradient boosting and deep tabular models) and add logistic regression for PD or linear regression for LGD. We rank those four methods again within each dataset. This comparison is exploratory because we choose and evaluate the representatives on the same datasets. The descriptive fold-win charts give each fold one win, divided equally among tied leaders.
- **Cost.** The timed subset comprises 26 PD and 23 LGD methods. CPU baselines and GPU-based TFMs use different hardware. Total compute time sums hyperparameter optimization (HPO), final fitting or context preparation, and test inference within each fold. We report the median of the five-fold dataset means for typical runtime. The separate prediction benchmark scales each fold’s test time to 1,000 rows before aggregation. Separate validation prediction is recorded only where available. The fold field `used_hpo` records whether a search ran.
- **Learning curves.** The three best-ranked TFMs per task by mean dataset rank, with median rank breaking ties, compete against CatBoost and the regression baseline. These fits use fixed settings without a validation split. Experiment 2 holds the test panel fixed within each fold on nine PD and four LGD datasets. Experiment 3 changes default prevalence in both training and testing on six PD datasets. Its test panel therefore changes with prevalence.

## Data and reproducibility

All 14 PD datasets come from public sources. The LGD panel includes [Freddie Mac](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), [LendingClub](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and five proprietary datasets shown under aliases. Access and redistribution terms vary by provider.

The current checkout includes code, configurations, aggregate reports and executed notebooks. Rebuilding the full analysis requires the original measurement files, row plans and prepared data. Some diagnostics also read raw inputs. The private dataset registry and dataset-specific cleaning rules are excluded. Without the registry, local outputs can display dataset identifiers directly. Check them before sharing.

### Install and verify the checkout

From a fresh environment with Python 3.12 and Git, run the following commands. Use an editable install so the CLI can find the repository's configurations and scripts.

```bash
git clone https://github.com/andreasgoethals/CreditRiskTFMBench.git
cd CreditRiskTFMBench
python -m pip install -e ".[local]"
creditrisktfmbench list --show-profile
python -m src.utils.run_notebooks --list
python -m pytest -q tests/test_run_notebooks.py tests/test_notebook_integrity.py
```

These checks require no borrower data. The [package specification](pyproject.toml) pins the TALENT fork and declares dependency ranges. Some methods require additional packages, licensed checkpoints or GPU access.

### Run one dataset and method

For a workstation example, put the prepared German Credit data in `data/processed/pd/0008.german/`. The loader expects `y.npy` and `info.json` plus `N.npy` for numerical features and `C.npy` for categorical features, as applicable. See the [loader](src/data/preprocessing.py) and [fold construction](src/data/data_feeder.py).

In a local copy of [data.yaml](config/experiment1/data.yaml), replace the two dataset selection blocks with `dataset_pd: {0008.german: true}` and `dataset_lgd: {}`. Enable `LogReg` under `methods.pd` in [methods.yaml](config/experiment1/methods.yaml). The filters below narrow the enabled methods and datasets. Use a fresh output directory for a new protocol.

```bash
creditrisktfmbench experiment Experiment1 --task pd --dataset 0008.german --method LogReg
```

A fresh checkout writes worker results under `output/experiment1/results/`. If you already have a sealed release, set `TABPFN_RESULTS_ROOT` to a separate working directory before running a method. The [interactive example](notebooks/general/Individual_Method_Runner.ipynb) demonstrates two local XGBoost folds on Give Me Some Credit. It runs only when explicitly selected.

Each private Experiment 1 result JSON records fold sizes, predictive metrics, calibration summaries and any available timings. `CalibrationBias` equals `ObservedMean` minus `PredictedMean`, so a positive value indicates underprediction. PD uses default probabilities and LGD uses predictions clipped to [0, 1]. The calibration tables average the five folds equally. Missing timings are unavailable and must never be treated as zero. The separate NPZ files contain individual outcomes and predictions and should remain private.

### Rebuild the reports

The Experiment 1 notebooks use **CreditArena v1**. The private release contains 924 evaluations and 4,620 folds. Each dataset and method has one metrics file and one compressed prediction archive for the five folds.

```text
output/experiment1/
├── releases/v1.json
├── results/pd/german/catboost/v1/
│   ├── metrics.json
│   └── predictions.npz
└── summaries/v1/
```

The [release inventory](src/utils/releases.py) selects the exact file pairs. Later releases can reuse unchanged pairs. The 399 evaluations without comparable timing have empty time fields. [`load_method`](src/utils/result_io.py) returns `None` for missing optional fold fields, including tuning configurations and provenance. Individual outcomes, validation arrays, predictions and the private inventory stay out of public releases.

With the private results and prepared datasets in place, verify the release and run the analyses from the activated environment.

```powershell
python -m src.utils.releases output --version v1
python -m src.utils.run_notebooks --python (Get-Command python).Source
```

By default the runner writes executed copies under `output/notebooks/`, figures under `output/figures/` and the numerical report to `output/All_Results.md`.

Experiments 2 and 3 use separate row plans and [curve databases](src/utils/curve_store.py). Each `points.sqlite3` holds all settings, folds and draws for one dataset and method. The analysis reads the scores without loading the held-out predictions.

## Citation

Please cite the [paper](https://doi.org/10.48550/arXiv.2605.18147) and record the Git commit used for the benchmark. [CITATION.cff](CITATION.cff) contains the software and paper metadata.

```bibtex
@article{baesens2026tabular,
  title   = {Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison},
  author  = {Baesens, Bart and Goethals, Andreas and Lessmann, Stefan and De Vos, Simon and Bravo, Cristi{\'a}n
             and Martens, David and Medina-Olivares, Victor and Mues, Christophe and Oskarsd{\'o}ttir, Maria
             and vanden Broucke, Seppe and Van Gestel, Tony and Verdonck, Tim and Verbeke, Wouter},
  journal = {arXiv preprint arXiv:2605.18147},
  year    = {2026},
  doi     = {10.48550/arXiv.2605.18147}
}
```

## License and acknowledgments

The benchmark code uses the [MIT license](LICENSE.txt). Third-party software, datasets and model weights retain their own licenses. The benchmark uses [TALENT](https://github.com/andreasgoethals/TALENT) for model integration and draws on [TabArena](https://github.com/autogluon/tabarena) for normalized scores and efficiency plots. We thank the Flemish Supercomputer Center for providing computing resources.
