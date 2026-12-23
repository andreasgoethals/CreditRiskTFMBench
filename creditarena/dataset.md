---
pretty_name: CreditArena
language: en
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

# CreditArena results

[Explore the leaderboard](https://huggingface.co/spaces/AndreasG2001/CreditArena) · [Methods and reproducibility](https://github.com/andreasgoethals/CreditRiskTFMBench) · [Research paper](https://arxiv.org/abs/2605.18147)

Each row describes **one held-out fold** for one method on one dataset in Experiment 1. The PD configuration covers probability of default and the LGD configuration covers loss given default. The `v1` release contains 3,220 PD fold scores (14 datasets × 46 methods × 5 folds) and 1,400 LGD fold scores (7 datasets × 40 methods × 5 folds). The [v1-parquet tag](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1-parquet) contains one file per dataset. The [original v1 tag](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1) preserves the same results in CSV format.

```python
from datasets import load_dataset

folds = load_dataset("AndreasG2001/CreditArena", "pd", revision="v1-parquet", split="test")
print(folds.to_pandas().groupby(["dataset", "method"]).AUC.mean())
```

## Interpretation

- Use `catalog.json` for dataset aliases, method names and families. Each `pd/<dataset>.parquet` or `lgd/<dataset>.parquet` contains folds 1 to 5 for every method. Identify a row by `task`, `dataset`, `method` and `fold`. All methods share the split within each dataset. Average all five folds before summarizing across datasets. Each dataset carries equal weight.
- AUC and R² are the primary scores. Larger values are better. Signed calibration bias equals the average observed outcome minus the average forecast. A positive value means underprediction. The ideal bias is zero.
- For PD, classification rates use the recorded decisions. AP is average precision. AP_minus_baseline subtracts the event rate. AP_adjusted accounts for the event rate. Brier, log loss, expected calibration error (ECE) and normalized expected loss are minimized. Profit and loss depend on the benchmark cost assumptions.
- For LGD, minimize error measures and maximize R², explained variance and correlations. MAPE omits zero outcomes. See the [metric definitions](https://github.com/andreasgoethals/CreditRiskTFMBench/tree/main/src) for implementation details.
- Times are seconds per fold. Total time adds hyperparameter search, final fit and test inference. A skipped search contributes zero. Null values indicate unavailable or undefined measurements. Many older evaluations lack comparable timing. Inference is for the entire test fold, so workloads differ between datasets.

## Scope and reproducibility

The current benchmark expands the method roster in the [preprint](https://arxiv.org/abs/2605.18147v3). Use the [v1 results report](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/output/All_Results.md) for the corresponding tables. You can [rebuild the Space](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/documentation/CREDITARENA.md#rebuild-the-space-from-a-public-release) directly from a public tag.

The Parquet files contain fold summaries only. Access to the original portfolios and individual predictions remains restricted. The results describe these benchmark splits and compute settings. They do not establish suitability for a lending decision.
