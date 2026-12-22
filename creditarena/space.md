---
title: CreditArena
emoji: 🏟️
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
fullWidth: true
datasets:
- AndreasG2001/CreditArena
short_description: Compare default and loss prediction across credit datasets
---
![CreditArena](cover.svg)

Choose probability of default (PD) or loss given default (LGD). Start with **Leaderboard** to compare methods, then select a result to inspect individual folds. **Datasets** describes the full release. **Efficiency frontier** shows the trade-off between performance and time.

Under **Statistical tests**, the family comparison selects the best-ranked TFM, gradient boosting method and deep tabular model, then ranks them again alongside logistic or linear regression. This comparison is exploratory because it selects and evaluates the methods on the same datasets.

[Download the fold scores](https://huggingface.co/datasets/AndreasG2001/CreditArena) · [Rebuild the Space from a public tag](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/documentation/CREDITARENA.md) · [Contribute a method or dataset](https://github.com/andreasgoethals/CreditRiskTFMBench/blob/main/documentation/CONTRIBUTING.md)
