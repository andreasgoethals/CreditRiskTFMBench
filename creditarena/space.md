---
title: CreditArena
emoji: 🏟️
colorFrom: blue
colorTo: yellow
license: mit
sdk: static
app_file: index.html
fullWidth: true
datasets:
- AndreasG2001/CreditArena
short_description: Compare default and loss prediction across credit datasets
---
![CreditArena](cover.svg)

# CreditArena

Compare methods for **probability of default (PD)** and **loss given default (LGD)**. Open **Release** beside the logo to read the release notes and expand the lists of methods and datasets. **Model versions** lets you compare all checkpoints or only the latest generation of each model within that release.

[CreditArena v1](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1) is Experiment 1 from the revised paper. It covers 46 methods on 14 PD datasets and 40 methods on seven LGD datasets. The [preprint](https://arxiv.org/abs/2605.18147v3) covers fewer methods.

- **Leaderboard** lets you compare ROC AUC for PD, R² for LGD and other measures. Each dataset contributes its five-fold mean and has equal weight. Choose a method to inspect its results.
- **Datasets** shows the size, feature counts and target summary of each dataset. Select a dataset to compare methods on that portfolio.
- **Efficiency frontier** compares performance with total time or one of its three phases: HPO, Train/Fit and Inference. Points toward the lower left combine better performance with less time.
- **Statistical tests** lets you compare all selected methods or one representative per family. The family comparison takes the best-ranked tabular foundation model, gradient boosting method and deep tabular model, then ranks them again alongside logistic regression for PD or linear regression for LGD. This comparison is exploratory because the same datasets determine the representatives and their relative performance.

The Space builds v1 from [21 public Parquet files](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1) containing 4,620 test fold summaries. The build verifies all five folds for each method and dataset. Use **CSV** to save the current leaderboard.

[User guide and rebuild instructions](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/documentation/CREDITARENA.md) · [Suggest a method or dataset](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/documentation/CONTRIBUTING.md) · [Code](https://github.com/andreasgoethals/CreditRiskTFMBench) · [Paper](https://arxiv.org/abs/2605.18147)
