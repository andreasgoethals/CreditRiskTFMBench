# CreditRiskTFMBench

**A benchmark of tabular foundation models for credit risk prediction**

[![arXiv](https://img.shields.io/badge/arXiv-2605.18147-b31b1b.svg)](https://arxiv.org/abs/2605.18147)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](pyproject.toml)
[![Models: TALENT](https://img.shields.io/badge/models-TALENT-6f42c1.svg)](https://github.com/LAMDA-Tabular/TALENT)

Can a model pretrained on other tables predict credit risk from a small sample of borrowers?
CreditRiskTFMBench compares **tabular foundation models (TFMs)** with gradient boosting, deep tabular
networks and the conventional credit models on the two core tasks of credit risk modelling:

- **Probability of default (PD)**, the probability that a borrower defaults — 14 datasets;
- **Loss given default (LGD)**, the share of the exposure lost when a default occurs — 7 datasets.

This repository accompanies the paper *Tabular Foundation Models for Credit Risk Prediction: A Dedicated
Review and Empirical Comparison* (Baesens et al., 2026). It contains the benchmark code, the experiment
configurations, the executed analysis notebooks and the aggregate results.

[Paper](https://arxiv.org/abs/2605.18147) · [Results tables](archive/results/All_Results.md) ·
[Figure captions](output/CAPTIONS.md) · [Citation](#citation)

## Contents

- [Benchmark at a glance](#benchmark-at-a-glance)
- [Experiments and notebooks](#experiments-and-notebooks)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reproducing the analyses](#reproducing-the-analyses)
- [Repository structure](#repository-structure)
- [Data availability](#data-availability)
- [Citation](#citation)
- [Licence and acknowledgements](#licence-and-acknowledgements)

## Benchmark at a glance

| | Probability of default | Loss given default |
| --- | --- | --- |
| Datasets | 14 public datasets | 2 public (Freddie Mac, LendingClub) and 5 proprietary datasets |
| Primary metric | AUC | R² |
| Secondary metrics | Brier score, calibration bias | RMSE, MAE, correlation, calibration bias |
| Evaluation | five-fold cross-validation, tuned baselines | five-fold cross-validation, tuned baselines |

**Methods.** The benchmark uses [TALENT](https://github.com/LAMDA-Tabular/TALENT) for model fitting and
prediction on matched held-out folds. The compute comparisons use measurements from the timed runs.

| Family | Methods |
| --- | --- |
| Foundation models | TabPFN v1, TabPFN v2, Real-TabPFN, TabPFN-2.5, TabPFN-3, TabPFN-3.5, TabPFN-3.5-Fast, TabICL v1, TabICL v2, TabDPT, Mitra v1, Mitra v2, LimiX-2, Kumo Tabular (Large, Medium, and Small), EXAONE Tabular, Xiaomi-TabLDM, TabFM, Seldon, Causilo 1.0, Causilo 1.5 |
| Gradient boosting | CatBoost, LightGBM, XGBoost |
| Deep tabular | MLP, MLP-PLR, ResNet, RealMLP, TabM, FT-Transformer, T2G-Former, AMFormer, AutoInt, DCN2, DANets, ExcelFormer, ModernNCA, PTARL, SNN, SwitchTab, TabNet, TANGOS |
| Classical | logistic regression (PD), linear regression (LGD), random forest, SVM, KNN, naive Bayes, NCM |

The notebooks list the methods evaluated for each task. Following
[TabArena](https://github.com/autogluon/tabarena), cross-dataset summaries use mean dataset ranks and
normalized scores (0 = worst, 1 = best method on a dataset). The learning curves and calibration close-ups
use three foundation models per task, selected by mean dataset rank with median rank breaking ties.
The family comparisons use the highest-ranked method in each family and the regression baseline.

## Experiments and notebooks

The executed notebooks contain every figure and table and can be read directly on GitHub. Start with the
[data exploration](notebooks/Data_Exploration.ipynb) for sample sizes, predictors and target distributions.

| Research question | PD | LGD |
| --- | --- | --- |
| **1. Performance and cost.** How accurate and well calibrated are the models, and what compute do they need? | [Benchmark](notebooks/Experiment1.1-PD.ipynb) | [Benchmark](notebooks/Experiment1.4-LGD.ipynb) |
| **1b. Statistical comparison.** Do the differences recur across datasets? | [All methods](notebooks/Experiment1.2-PD-Stat.ipynb) · [Families](notebooks/Experiment1.3-PD-FamilyStat.ipynb) | [All methods](notebooks/Experiment1.5-LGD-Stat.ipynb) · [Families](notebooks/Experiment1.6-LGD-FamilyStat.ipynb) |
| **2. Limited data.** How does performance grow with the number of labelled borrowers, on a fixed test panel? | [Learning curves](notebooks/Experiment2.1-PD.ipynb) | [Learning curves](notebooks/Experiment2.2-LGD.ipynb) |
| **3. Scarce defaults.** How does discrimination change as defaults become rarer? | [Default prevalence](notebooks/Experiment3.ipynb) | — |

The statistical notebooks average the five held-out fold scores within each dataset, so each dataset
contributes one paired observation. They report Friedman-type omnibus tests, critical-difference diagrams,
Holm-corrected Wilcoxon tests, Shaffer-adjusted rank comparisons and Bayesian signed-rank tests with a
practical-equivalence margin. The family notebooks compare the regression baseline with the best-ranked
boosting, deep and foundation model; they are exploratory because the same datasets select and compare the
representatives. The PD benchmark also contains two dataset-specific robustness checks requested in review:
a head-start test for pretraining exposure on Vehicle Loan and a leakage audit of HMEQ.

## Installation

Use Python 3.12 (3.10–3.12 are supported) in a fresh virtual environment.

```bash
git clone https://github.com/andreasgoethals/CreditRiskTFMBench.git
cd CreditRiskTFMBench
python -m pip install -e ".[local]"
creditrisktfmbench list --show-profile   # registered methods and their hardware profiles
```

The benchmark runs the larger foundation models on GPUs and loads pretrained weights where required.
See the [cluster runbook](VSC_RUN.md) for the versioned container images.

## Quick start

Experiment settings live in [`config/experiment1/`](config/experiment1/),
[`config/experiment2/`](config/experiment2/) and [`config/experiment3/`](config/experiment3/). For a
single-dataset example, place the prepared German Credit arrays in `data/processed/pd/0008.german/`, select
`dataset_pd: {0008.german: true}` and `dataset_lgd: {}` in the
[data configuration](config/experiment1/data.yaml), enable `LogReg` under `methods.pd` in the
[method configuration](config/experiment1/methods.yaml), and run:

```bash
creditrisktfmbench experiment Experiment1 --task pd --dataset 0008.german --method LogReg
```

Experiment 1 records held-out predictions, fold scores and the time spent on hyperparameter search
(`hpo_time`), final fitting or context preparation (`fit_time`), test inference (`predict_time`),
and separate validation inference (`validation_predict_time`). Across runs without a validation timer,
cost comparisons use the same search, fit and test phases. Experiments
2 and 3 use saved row plans (`creditrisktfmbench context-plan` and `prevalence-plan`) and fixed model
settings; `creditrisktfmbench curve-point --help` runs a single setting.

## Reproducing the analyses

Local runs write measurements to `output/<experiment>/results/`. To rebuild the figures and tables,
merge the archived and new results into a read-only input view (in the untracked `.cache/` folder) and
run all notebooks against it, writing everything back into the repository (PowerShell):

```powershell
$view = Join-Path '.cache' (Get-Date -Format 'yyyyMMdd-HHmmss')
python -m src.utils.revision_results archive/results output $view --policy config/experiment1/timing_sources.yaml --allow-pending
$env:TABPFN_ANALYSIS_ROOT = (Resolve-Path $view).Path
$env:TABPFN_OUTPUT_ROOT = (Resolve-Path output).Path
python -m src.utils.run_notebooks -j 4 --update-notebooks
```

The executed notebooks replace those in `notebooks/`; publication-ready PDF figures, a consolidated
`All_Results.md` and LaTeX-ready `CAPTIONS.md` go to `output/`. The timestamp gives each assembled view
its own directory. The [source policy](config/experiment1/timing_sources.yaml) records which measurements
enter each experiment. Details are in the
[analysis instructions](VSC_RUN.md#reproduce-the-notebook-analyses).

## Repository structure

```text
config/          experiment, method, timing and cluster settings
src/data/        dataset loading and preprocessing
src/methods/     method registry, display names and metrics
src/utils/       CLI, experiment runner, result assembly, statistical tests, captions
src/visualizations/  figure code used by the notebooks
notebooks/       executed analysis notebooks
archive/results/ aggregate results of the submitted benchmark
scripts/         cluster planning and submission helpers
tests/           unit and integrity tests
```

## Data availability

All 14 PD datasets are publicly available. Of the LGD datasets, [Freddie Mac](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset)
and [LendingClub](https://www.kaggle.com/datasets/wordsforthewise/lending-club) are public; the five
others are proprietary and reported under anonymised labels. The repository distributes aggregate results
and notebooks, not raw borrower records or row-level predictions. Reproducing model fits requires the
processed inputs or the raw data together with the dataset-specific preprocessing.

## Citation

If you use this benchmark, please cite the paper:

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

Machine-readable metadata for the paper and the software are in [CITATION.cff](CITATION.cff).

## Licence and acknowledgements

The code is released under the [MIT licence](LICENSE.txt). Datasets and pretrained models keep their own
licences. Model implementations come from [TALENT](https://github.com/LAMDA-Tabular/TALENT); the
normalized-score and efficiency-frontier views follow [TabArena](https://github.com/autogluon/tabarena).
Computations ran on the infrastructure of the Flemish Supercomputer Center (VSC).
