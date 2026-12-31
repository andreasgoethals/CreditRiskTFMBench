# CreditArena user guide

[Open the leaderboard](https://huggingface.co/spaces/AndreasG2001/CreditArena) · [Browse the Dataset](https://huggingface.co/datasets/AndreasG2001/CreditArena) · [Contribute a method or dataset](CONTRIBUTING.md)

CreditArena presents the cross-validation results of Experiment 1. Select **PD** to compare default predictions or **LGD** to compare estimates of the loss following default. Select a method to see its five fold scores per dataset.

## Choose a release

Open **Release** beside the logo to see what each benchmark release covers. Expand the dataset and method counts for either task to see the full lists. **Fold data** opens the exact Dataset revision behind the selected release.

**v1** is the original benchmark from the revised paper. It includes all 46 PD methods and 40 LGD methods. It is currently the only release. When another release becomes available, choose **Use** beside its description. Both tasks switch together and the comparison filters reset.

**Model versions** controls which checkpoints appear *within* a release. **All** includes every tested model. **Latest only** keeps each model's newest tested generation for the task, including its variants. A method without a recorded time does not inherit one from an earlier version.

## Choose a comparison

**Datasets** describes the complete release. Use **Columns** to compare sample sizes, features, missing values, outcomes and the distribution of performance. The spread is the best five-fold mean minus the worst. Opening a dataset starts a comparison of all its methods and versions.

The **Leaderboard** starts with a five-fold mean for each dataset. To reproduce the paper's headline scores, use v1 with all datasets, families and model versions. Select **Score**, **Mean** and **Raw**, then choose ROC AUC for PD or R² for LGD. Each dataset contributes equally.

- **Score** shows performance in the chosen metric. **Rank** orders methods within each dataset, with rank 1 for the best result. Ties share the average of their positions.
- **Mean** and **Median** summarize scores or ranks across datasets. With one dataset, the five folds are always averaged.
- **Raw** keeps the metric’s original units. **Normalized** maps each dataset’s worst score to 0 and its best to 1. Normalization applies only to scores and omits datasets where all methods tie. Signed bias is evaluated by distance from zero. Its sign is observed minus predicted, so a positive value indicates underprediction.
- A fold win goes to the best method on that fold. If *k* methods tie, each gets 1/*k* of the win. Search only hides rows. Changing the selected families or versions recomputes ranks, normalized scores, wins and tests.

The **Table** shows how results vary across datasets. The dot marks the selected mean or median, the thick band spans the middle 50% and the thin line shows the full range. With one dataset, the range spans the original fold scores and the dot marks their mean. Narrow screens hide the range column.

**Bars** compares methods from a common zero. You can show the minimum and maximum across datasets, or across folds for a single dataset in Raw Score mode. **CSV** follows the current search and sort order and includes each dataset’s value. For a single dataset it includes all five original fold scores.

A method needs all five scores for the chosen metric on every selected dataset. If any methods lack scores, the leaderboard reports how many qualify.

## Inspect the evidence

**Performance by dataset** shows where a method performs well or poorly. Select a cell to inspect the folds.

**Win/loss matrix**, **Head to head** and **Statistical tests** use each dataset’s original five-fold mean. The leaderboard’s aggregation and scale controls do not apply here.

- In the matrix, the row method wins a dataset only if its mean is strictly better than the column method’s. The win rate counts ties in the denominator. Color reflects wins minus losses.
- Select a cell to open **Head to head**. The gap is the absolute difference between scores. For signed bias, it compares distances from zero. Select a dataset name to see its leaderboard.

### Statistical tests

Start with **Included methods** to compare all eligible methods. **Family representatives** selects one tabular foundation model, one gradient boosting method and one deep tabular network. Within each family, the lowest mean rank across datasets wins, with ties broken by median rank and then by name. These ranks come from the full comparison. The app adds logistic regression for PD or linear regression for LGD and ranks the four methods again within each dataset.

The family comparison is exploratory because it selects and evaluates representatives on the same datasets. It needs all four families and at least two datasets. In v1, the deep tabular networks lack comparable timings, so choose a performance metric for this comparison.

The Friedman test uses the Iman–Davenport F approximation. A p-value below 0.05 gives evidence against equal performance across methods. To see which methods differ from the leader, compare each gap in mean rank with the Nemenyi critical difference (CD). A gap above the CD crosses the 5% threshold. A smaller gap leaves the difference unresolved.

## Compare computational cost

The **Efficiency frontier** shows the best observed performance within each time budget. Lower left is better. For raw AUC and R², the vertical axis shows one minus the score. In Rank mode it shows the selected mean or median rank. Performance and time have separate aggregation controls. The defaults are mean performance and median time.

Choose HPO (hyperparameter optimization), Train/Fit, Inference or total time. Total time is the sum of these three phases. Train/Fit measures the final fit with the selected settings or, for a TFM, preparation of the labeled context. It excludes time spent tuning. Inference is the time to predict the test fold. A method without tuning has zero HPO time. The logarithmic axis separates zero from positive times.

Timing comparisons require complete measurements for every fold of every dataset in the task. This rule applies before you filter datasets. A method measured on just one portfolio still appears in the performance rankings, but its time is shown as a dash.

**Per 1,000 observations** divides each fold’s measured seconds by its number of test observations and multiplies by 1,000 before averaging folds. For HPO and Train/Fit, this spreads the cost across the predictions made in that fold. It does not estimate runtime for 1,000 training examples.

Select a point to see its folds. Zoom with the wheel, pinch or +/−. After zooming in, drag or use the arrow keys to pan. **Frontier detail** zooms to the leading methods and **Fit all** resets the view. **Locate** highlights a method and **SVG** downloads the chart. With the keyboard, use Tab to reach the chart and its points, Enter to open a point and Home to reset the view.

## Use the fold results

The [v1 Parquet release](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1) has one file per dataset. Each of the 14 PD files contains 230 rows (46 methods × 5 folds). Each of the seven LGD files contains 200 rows (40 methods × 5 folds). Use the columns `task`, `dataset`, `method` and `fold` to identify a result. A null means that a measure is unavailable or undefined.

With the Python `datasets` and `pandas` packages installed, the following example reproduces the mean scores for both tasks. Change the release tag only when you want to compare a different benchmark.

```python
from datasets import load_dataset

for task, metric in [("pd", "AUC"), ("lgd", "R2")]:
    folds = load_dataset("AndreasG2001/CreditArena", task, revision="v1", split="test")
    by_dataset = folds.to_pandas().groupby(["dataset", "method"])[metric].mean()
    print(task, by_dataset.groupby("method").mean().nlargest(5))
```

The top scores for v1 round to 0.774 for PD and 0.506 for LGD. For other metrics, check for missing measurements before averaging. A simple mean in pandas skips missing values, whereas the leaderboard requires every selected fold.

## Rebuild the Space from a public release

From the repository root, use Python 3.10–3.12 and choose a new preview directory. If you already installed the research environment, skip the first command.

```bash
python -m pip install "pyarrow>=14,<26" "huggingface-hub>=0.33.2,<2"
python -m src.utils.arena --from-hub --version v1 --preview ../creditarena-preview
python -m http.server 8000 --bind 127.0.0.1 --directory ../creditarena-preview/space
```

Open [the local preview](http://127.0.0.1:8000). Serve only the generated `space` directory. A local preview contains the requested release. The published Space retains earlier releases too.

The builder resolves the `v1` tag to the verified Dataset commit, downloads the public files anonymously and checks their hashes, schemas and fold coverage. It builds `v1/pd.json` and `v1/lgd.json` for the browser. The manifest `release.json` records the release description and exact Dataset commit. The site combines the fold summaries with [dataset profiles](../creditarena/datasets-v1.json) drawn from the [benchmark report](../output/All_Results.md#the-credit-datasets).
