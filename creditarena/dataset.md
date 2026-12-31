---
pretty_name: CreditArena
language: en
size_categories:
- 1K<n<10K
tags:
- finance
- credit-risk
- benchmark
- tabular
dataset_info:
- config_name: pd
  features:
  - name: task
    dtype: string
  - name: dataset
    dtype: string
  - name: method
    dtype: string
  - name: fold
    dtype: int64
  - name: AUC
    dtype: float64
  - name: Accuracy
    dtype: float64
  - name: Balanced_Accuracy
    dtype: float64
  - name: F1
    dtype: float64
  - name: Precision
    dtype: float64
  - name: Recall
    dtype: float64
  - name: MCC
    dtype: float64
  - name: LogLoss
    dtype: float64
  - name: Brier
    dtype: float64
  - name: ECE
    dtype: float64
  - name: Gini
    dtype: float64
  - name: KS
    dtype: float64
  - name: AP
    dtype: float64
  - name: AP_minus_baseline
    dtype: float64
  - name: AP_adjusted
    dtype: float64
  - name: H_Measure
    dtype: float64
  - name: Expected_Loss_Normalized
    dtype: float64
  - name: Optimal_Profit
    dtype: float64
  - name: CalibrationBias
    dtype: float64
  - name: fit_time
    dtype: float64
  - name: predict_time
    dtype: float64
  - name: hpo_time
    dtype: float64
  - name: total_time
    dtype: float64
- config_name: lgd
  features:
  - name: task
    dtype: string
  - name: dataset
    dtype: string
  - name: method
    dtype: string
  - name: fold
    dtype: int64
  - name: R2
    dtype: float64
  - name: RMSE
    dtype: float64
  - name: MAE
    dtype: float64
  - name: MedAE
    dtype: float64
  - name: MSE
    dtype: float64
  - name: MaxError
    dtype: float64
  - name: Explained_Variance
    dtype: float64
  - name: MAPE
    dtype: float64
  - name: Pearson_Corr
    dtype: float64
  - name: Spearman_Corr
    dtype: float64
  - name: CalibrationBias
    dtype: float64
  - name: fit_time
    dtype: float64
  - name: predict_time
    dtype: float64
  - name: hpo_time
    dtype: float64
  - name: total_time
    dtype: float64
configs:
- config_name: pd
  default: true
  data_files:
  - split: test
    path: "pd/*.parquet"
- config_name: lgd
  data_files:
  - split: test
    path: "lgd/*.parquet"
---
![CreditArena](cover.svg)

# CreditArena fold results

[Explore the leaderboard](https://huggingface.co/spaces/AndreasG2001/CreditArena) · [Read the paper](https://arxiv.org/abs/2605.18147) · [View the code](https://github.com/andreasgoethals/CreditRiskTFMBench) · [Suggest a method or dataset](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/documentation/CONTRIBUTING.md)

CreditArena compares methods for two credit risk prediction tasks. This Dataset contains the **test fold results from Experiment 1**. Each row describes one method on one test fold of one dataset. The release includes summary measures only. Borrower records and individual predictions stay private.

| Configuration | Primary measure | Datasets | Methods per dataset | Folds | Rows |
| --- | --- | ---: | ---: | ---: | ---: |
| `pd` · Probability of default | ROC AUC | 14 | 46 | 5 | 3,220 |
| `lgd` · Loss given default | R² | 7 | 40 | 5 | 1,400 |

The [v1 release](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1) contains **21 Parquet files**, one per dataset, under `pd/` and `lgd/`. All methods use the same test folds within a dataset. The columns `task`, `dataset`, `method` and `fold` (1–5) uniquely identify a row. The [catalog](https://huggingface.co/datasets/AndreasG2001/CreditArena/blob/v1/catalog.json) maps dataset and method identifiers to display names and method families.

**PropLGD5 update.** For the revised paper, we reran all 40 methods on the original five folds with 216 predictors after removing outcome-related and forward-looking fields. If you have an earlier copy of v1, refresh `lgd/proplgd5.parquet`. The other 20 Parquet files are unchanged.

## Reproduce the headline scores

Install `datasets` and `pandas`. The two configurations each have one split, `test`. Average the five folds within each dataset first. Then average the dataset scores, giving each dataset equal weight.

```python
from datasets import load_dataset

for task, metric in [("pd", "AUC"), ("lgd", "R2")]:
    folds = load_dataset("AndreasG2001/CreditArena", task, revision="v1", split="test")
    by_dataset = folds.to_pandas().groupby(["dataset", "method"])[metric].mean()
    by_method = by_dataset.groupby("method").mean()
    print(task, by_method.nlargest(5))
```

Compare these results with the [v1 tables](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/output/All_Results.md). The [leaderboard guide](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/documentation/CREDITARENA.md) explains ranks, normalization, statistical tests and how to rebuild the Space from this release.

## Read the measures

| Task | Columns | Interpretation |
| --- | --- | --- |
| Both | `CalibrationBias` | Mean observed outcome minus mean prediction. Zero is ideal. A positive value indicates underprediction. |
| PD | `AUC`, `Gini`, `KS`, `H_Measure` | Higher values indicate better discrimination. |
| PD | `AP`, `AP_minus_baseline`, `AP_adjusted` | Average precision, its improvement over the fold default rate, and that improvement divided by one minus the default rate. Higher is better. |
| PD | `Accuracy`, `Balanced_Accuracy`, `F1`, `Precision`, `Recall`, `MCC` | Higher is better for these measures of the recorded class decisions. |
| PD | `LogLoss`, `Brier`, `ECE` | Lower is better for these probability and calibration measures. |
| PD | `Expected_Loss_Normalized`, `Optimal_Profit` | Minimize loss relative to the better constant decision. Maximize profit under the [benchmark costs](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/src/methods/cost_metrics.py). The calculations use illustrative costs. |
| LGD | `R2`, `Explained_Variance`, `Pearson_Corr`, `Spearman_Corr` | Higher is better. |
| LGD | `RMSE`, `MAE`, `MedAE`, `MSE`, `MaxError`, `MAPE` | Lower is better. MAPE is a percentage and excludes zero realized losses. |

See the [metric implementation](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/src/methods/method_metrics.py) for details. Null means unavailable or undefined. For example, 1,190 PD folds have no recorded H-measure.

## Compare compute times

All times are in seconds per fold. `total_time` is the sum of three phases: HPO (hyperparameter optimization, `hpo_time`), Train/Fit (`fit_time`) and Inference on the entire test fold (`predict_time`). Train/Fit measures the final fit with the selected settings or, for a TFM, preparation of the labeled context. It excludes time spent tuning. HPO takes zero seconds for methods without tuning. Null means unmeasured.

The files retain all recorded timings. For comparable costs, CreditArena includes a method only when every fold of every dataset in the task has complete timing, even if you select a single dataset. This leaves 26 PD methods and 23 LGD methods in v1. All methods remain eligible for performance comparisons.

## Cite this release

Cite [Baesens et al. (2026)](https://doi.org/10.48550/arXiv.2605.18147) and identify **CreditArena v1** in your analysis. The [preprint](https://arxiv.org/abs/2605.18147v3) evaluates a smaller set of methods. The [repository citation](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/CITATION.cff) lists the authors. The [MIT license](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/LICENSE.txt) covers the benchmark code. Access to the underlying data and model weights remains subject to their respective terms.
