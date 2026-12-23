# CreditArena user guide

[Open the leaderboard](https://huggingface.co/spaces/AndreasG2001/CreditArena) · [Browse the Dataset](https://huggingface.co/datasets/AndreasG2001/CreditArena) · [Propose a method or dataset](CONTRIBUTING.md)

CreditArena presents the cross-validation results of Experiment 1. Select **PD** to compare default predictions or **LGD** to compare estimates of the loss following default. Each result starts with five held-out folds. Select a method to see its fold scores.

## Choose a comparison

**Datasets** describes the complete release. Use **Columns** to compare sample sizes, features, missing values, outcomes and the distribution of performance. The spread is the best five-fold mean minus the worst. Opening a dataset starts a comparison of all its methods and versions.

For method comparisons, select datasets, families and a metric. **Latest only** keeps the newest tested generation of each model in the selected release and task. Variants of that generation remain available. A method without a recorded time does not inherit one from an earlier version.

The **Leaderboard** averages the five folds of each dataset before comparing datasets. Each dataset contributes equally.

- **Score** shows performance in the chosen metric. **Rank** orders methods within each dataset, with rank 1 for the best result. Ties share the average of their positions.
- **Mean** and **Median** summarize the dataset scores or ranks. With one dataset the table shows the five-fold result and its fold range.
- **Raw** keeps the metric’s original units. **Normalized** maps each dataset’s worst score to 0 and its best to 1. A dataset with no score variation cannot be normalized. Signed bias is evaluated by distance from zero. Its sign is observed minus predicted, so a positive value indicates underprediction.
- A fold win goes to the best method on that fold. If *k* methods tie, each gets 1/*k* of the win. Search narrows the visible list. Changing the comparison group recomputes ranks, normalized scores, wins and tests.

The **Table** shows how results vary across datasets. The dot marks the selected mean or median, the thick band spans the middle 50% and the thin line shows the full range. With one dataset, the range shows the five original fold scores and the dot marks their mean.

**Bars** compares methods from a common zero. You can show the minimum and maximum across datasets, or across folds for a single dataset in Raw Score mode. **CSV** follows the current search and sort order and includes each dataset’s value. For a single dataset it includes all five original fold scores.

A method needs all five scores for the chosen metric on every selected dataset. If any methods lack scores, the leaderboard reports how many qualify.

## Inspect the evidence

**Performance by dataset** shows where a method performs well or poorly. Select a cell to inspect the folds. In the **Win/loss matrix**, each row method wins a dataset if its five-fold mean is strictly better than its opponent’s. Ties remain in the denominator. The color reflects wins minus losses. Open a cell for a **Head to head** comparison of the score differences.

**Statistical tests** compare ranks across datasets. The family comparison selects the lowest mean rank among TFMs, gradient boosting methods and deep tabular networks separately. Median rank breaks a tie. Logistic regression for PD or linear regression for LGD completes the comparison. The four methods are ranked again within each dataset. This analysis is exploratory because the same datasets determine the representatives and the test.

The Friedman test uses the Iman–Davenport F approximation. A p-value below 0.05 gives evidence against equal performance across methods. To see which methods differ from the leader, compare each gap in mean rank with the Nemenyi critical difference (CD). A gap above the CD crosses the 5% threshold. A smaller gap leaves the difference unresolved. For the family comparison, these thresholds are exploratory.

## Compare computational cost

The **Efficiency frontier** shows the best performance attainable at each observed time budget. Lower left is better. For AUC and R² the vertical axis shows one minus the score. Performance and time have separate aggregation controls. The defaults are mean performance and median time.

Choose hyperparameter optimization (HPO), training or fitting, inference, or total time. The total adds HPO, final fitting or context preparation, and test inference. A skipped tuning step contributes zero. Missing timings are excluded. The logarithmic axis separates zero from positive times.

**Per 1,000 rows** divides each fold’s measured seconds by its number of test rows and multiplies by 1,000 before averaging folds. For training and tuning, this spreads the cost across the predictions made in that fold. It does not estimate runtime for 1,000 training examples.

Select a point to see its folds. Zoom with the wheel, pinch or +/−. After zooming in, drag or use the arrow keys to pan. **Frontier detail** zooms to the leading methods and **Fit all** resets the view. **Locate** highlights a method and **SVG** downloads the chart. With the keyboard, use Tab to reach the chart and its points, Enter to open a point and Home to reset the view.

## Use the fold results

The [v1 Parquet release](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1-parquet) has one file per dataset. Each of the 14 PD files contains 230 rows (46 methods × 5 folds). Each of the seven LGD files contains 200 rows (40 methods × 5 folds). Use the columns `task`, `dataset`, `method` and `fold` to identify a result. A null means that a measure is unavailable or undefined.

For example, with the Python `datasets` package installed, load the PD results and compute the five-fold AUC for each method on each dataset.

```python
from datasets import load_dataset

pd = load_dataset("AndreasG2001/CreditArena", "pd", revision="v1-parquet", split="test")
auc = pd.to_pandas().groupby(["dataset", "method"])["AUC"].mean()
```

Use `"lgd"` and `"R2"` for loss prediction. The [original CSV archive](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1) and the Parquet release contain identical results. The **CSV** button in the Space exports the comparison on screen.

## Rebuild the Space from a public release

From the repository root, use Python 3.10–3.12 and choose a new preview directory. If you already installed the research environment, skip the first command.

```bash
python -m pip install "pyarrow>=14,<26" "huggingface-hub>=0.33.2,<2"
python -m src.utils.arena --from-hub --version v1 --preview ../creditarena-preview
python -m http.server 8000 --bind 127.0.0.1 --directory ../creditarena-preview/space
```

Open [the local preview](http://127.0.0.1:8000). The builder resolves benchmark version `v1` to the immutable `v1-parquet` tag, downloads the public files anonymously and verifies their hashes, schemas and fold coverage. It builds `v1/pd.json` and `v1/lgd.json` for the browser and records the Dataset tag and commit in `release.json`. Serve only the generated `space` directory. The site combines the public fold summaries with [dataset profiles](../creditarena/datasets-v1.json) drawn from the [benchmark report](../output/All_Results.md#the-credit-datasets).
