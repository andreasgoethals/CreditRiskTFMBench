# CreditArena releases

[Explore the Space](https://huggingface.co/spaces/AndreasG2001/CreditArena) · [Browse the Dataset](https://huggingface.co/datasets/AndreasG2001/CreditArena) · [Contribute a method or dataset](CONTRIBUTING.md)

CreditArena displays Experiment 1. The Hugging Face Dataset supplies the fold scores. The [site source](../creditarena/) supplies the interface and approved dataset profiles. The Space records its source Dataset commit in `release.json`. It serves static files and performs comparisons in the browser.

## Rebuild the Space from a public release

From a checkout with Git and Python 3.10–3.12, choose a new preview directory and run the following commands.

```bash
python -m src.utils.arena --from-hub --version v1 --preview ../creditarena-preview
python -m http.server 8000 --bind 127.0.0.1 --directory ../creditarena-preview/space
```

Open [the preview](http://127.0.0.1:8000). The command fetches the public tag anonymously in a single Git transfer. It checks the revision, catalog, file layout, panel coverage, folds, measures and timing fields before generating the browser data. It requires no private result files. Serve only the generated `space` directory.

After [checking the interface](#interface-checks), maintainers with Space write access can install the release dependencies, run `hf auth login` and refresh the live site.

```bash
python -m src.utils.arena --from-hub --version v1 --publish
```

This updates only the Space. Use the latest release tag. The version picker retains earlier releases. Hub edits alone do not trigger a rebuild.

## Review and publish

1. Test new methods or datasets with [Experiment 0](CONTRIBUTING.md). For reviewed fixed-setting adapters, follow the [private method procedure](CONTRIBUTING.md#evaluate-a-reviewed-private-method). Create a new release inventory for any official change. Reuse unchanged results and give updated results a new version. Keep distinct checkpoint versions as separate methods. Include each method on every dataset for its task.
2. Check disclosure permissions and register only public aliases, labels and families in [catalog.json](../creditarena/catalog.json). Review the measurement lists in [arena.py](../src/utils/arena.py). Some combinations of aggregate measures reveal portfolio statistics such as prevalence. Require permission for this level of disclosure before uploading.
3. Generate the proposed files with `python -m src.utils.arena --version v1 --preview ../creditarena-review`. Replace `v1` with the new release tag throughout. **Omitting `--from-hub` reads the private results.** Inspect the sibling `dataset` folder for aliases, headers and five rows per method and dataset. Compare both tasks with the benchmark report and confirm that missing timings are blank.
4. Sign in with write access to both repositories and run `python -m src.utils.arena --version v1 --publish` for the reviewed tag.

The exporter uploads only the generated catalog, card, cover and fold CSVs. It checks the Hub inventory and file hashes, tags the Dataset, then downloads the tag to build the Space. Published scores require a new tag to change. Unchanged files keep their paths. A card correction on the default branch leaves the tagged results intact.

If publication stops after the Dataset commit, fix the reported error and rerun with the same verified inputs. Check the live release, both task counts and the Dataset link afterwards.

## Interface checks

The [static site](../creditarena/) runs entirely in the browser. The leaderboard averages the five folds first. Select one or more families and choose **All** or **Latest only**. All method comparisons use this selection. The dataset explorer always shows the full release. Ranks, normalized scores, fold wins and tests use the selected methods with complete measurements. Searching the leaderboard only hides rows.

**Latest only** keeps each model's newest generation evaluated for the current release and task. It retains sibling variants, including both TabPFN-3.5 variants and all three Kumo sizes. Real-TabPFN belongs to the TabPFNv2 generation. Missing timings never bring back older versions. When releasing a new checkpoint, update the oldest-to-newest groups in [analysis.js](../creditarena/analysis.js). Models without a version group remain available.

- **Statistical tests** rank methods within each dataset. In the family view, the lowest mean rank in each of the TFM, gradient boosting and deep tabular groups selects its representative. Median rank breaks ties. Logistic regression (PD) or linear regression (LGD) is the fixed fourth method. Ranks are recomputed among the four before testing. The same datasets determine the representatives and the test, so treat this as exploratory. A comparison needs all four groups.
- **Leaderboard** shows the overall position, the selected summary, the number of datasets with rank at most three and the share of fold wins. Ties split a fold win equally. The table shows the middle 50% and full range. The bar chart can show min–max whiskers. With one dataset, the table shows the original five-fold range and the across-dataset choice is disabled.
- **Performance by dataset** uses the paper's dataset order, as does the leaderboard CSV. Colour shows rank within each dataset. An outline marks the best results, including ties unless every method ties. Select a dataset heading to open its leaderboard or a cell to inspect the five folds.
- **Win/loss matrix** compares every pair. A row method wins if its five-fold mean is strictly better. Ties count for neither method and remain in the denominator. The colour reflects wins minus losses. Both grids use the same gradient, with stronger results in teal.
- **Head to head** shows which datasets each method won and the score gaps. Select a cell in the win/loss matrix to open that pair.
- **Datasets** shows the full release, independently of comparison filters. Use **Columns** to choose data characteristics and summaries of ROC AUC for PD or R² for LGD. Each method contributes its five-fold mean. Spread is the best score minus the worst. Opening a dataset starts a comparison of all its methods and versions.

- **Efficiency frontier** recalculates the frontier among visible methods with complete timings. Performance and time have separate controls. The defaults match the paper’s mean performance and median time across datasets. Lower left is better. The steps show the best performance attainable within a time budget. Choose total compute time, hyperparameter optimization (HPO), training / fitting or inference. Total time adds HPO, final fitting or context preparation, and test inference. Missing timings are excluded. On the default logarithmic axis, a shaded band separates zero from positive times. Switch to linear to place zero on the same scale.
- **Time unit** switches all four measures between seconds per fold and seconds per 1,000 test rows. The latter divides the measured time by the number of predictions in that fold and multiplies by 1,000. CreditArena then averages the five folds and applies the selected mean or median across datasets. This spreads the actual tuning and fitting costs over the predictions served. It does not estimate runtime for a training set of 1,000 rows.
- **Chart navigation** supports wheel, pinch and +/− to zoom. Drag or use arrow keys to pan and press Home to reset. Select **Locate** to highlight a method or **SVG** to save a chart.

The [v1 profiles](../creditarena/datasets-v1.json) use the dimensions and outcomes in the [report](../output/All_Results.md#the-credit-datasets). Missing cells count null predictor values, excluding the target. Register approved aggregate fields for each new release and retain portfolio aliases. For v1, the first `n % 5` test folds contain one more row than the remaining folds, where `n` is the published dataset size. The browser uses that split rule and the public fold times. Verify the rule against all private test sizes before enabling this option for a new release.

Check that both PD and LGD work on desktop and a narrow screen. Try a metric with missing measurements, a single dataset, the family test, a CSV download and the public form and confidential draft for both contribution types. Verify a pinned v1 preview against the public report before refreshing the Space.

Run `python -m pytest tests` from the checkout. Node.js enables the JavaScript numerical checks. The browser has no build tool or third-party script dependency.
