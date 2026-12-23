# CreditRiskTFMBench

**[Paper](https://arxiv.org/abs/2605.18147) · [Live leaderboard](https://huggingface.co/spaces/AndreasG2001/CreditArena) · [Fold results](https://huggingface.co/datasets/AndreasG2001/CreditArena/tree/v1-parquet) · [Contribute](documentation/CONTRIBUTING.md)**

This repository accompanies [*Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison*](https://doi.org/10.48550/arXiv.2605.18147) by Baesens et al. We compare tabular foundation models (TFMs), gradient boosting, deep tabular networks and classical models on two credit risk tasks. The first estimates the probability of default. The second estimates the fraction of the exposure lost if a borrower defaults.

| Task | Datasets | Methods | Primary measure |
| --- | ---: | ---: | --- |
| Probability of default (PD) | 14 | 46 | Area under the ROC curve (AUC) |
| Loss given default (LGD) | 7 | 40 | Coefficient of determination (R²) |

These counts describe **CreditArena v1**, the release used throughout this repository. The [preprint](https://arxiv.org/abs/2605.18147v3) covers a smaller set of methods.

## Main results

In Experiment 1, TFMs predict from labeled examples supplied as context, with their weights fixed. We tune eligible baselines within each training fold. We average the five fold scores for each dataset, then give each dataset equal weight.

| | Best TFM | Strongest conventional method | Linear baseline |
| --- | --- | --- | --- |
| **PD**, mean AUC | 0.774 (Causilo 1.5) | 0.755 (CatBoost) | 0.716 (logistic regression) |
| **LGD**, mean R² | 0.595 (Causilo 1.5) | 0.489 (CatBoost) | 0.319 (linear regression) |
| Median time per fold, PD | 16 s on one GPU | 194 s on CPU | 2.6 s on CPU |
| Median time per fold, LGD | 2.5 s on one GPU | 311 s on CPU | 0.1 s on CPU |

- **Accuracy varies between TFMs.** The 16 highest mean AUCs and the 15 highest mean R² values belong to TFMs, but several earlier models score below CatBoost.
- **The lead holds with few labels.** The three TFMs selected for each task outperform CatBoost and the linear baseline at every training size from 50 rows upward. CatBoost uses its default settings in Experiments 2 and 3.
- **The gap widens as defaults become rarer.** Causilo 1.5 leads CatBoost by 0.014 in mean AUC at a 15% default rate and by 0.076 at 0.25%.

The [benchmark tables](output/All_Results.md) report every method, dataset and metric.

[![Explore CreditArena on Hugging Face](creditarena/cover.svg)](https://huggingface.co/spaces/AndreasG2001/CreditArena)

## Explore the experiments

[CreditArena](https://huggingface.co/spaces/AndreasG2001/CreditArena) lets you explore Experiment 1 without installing anything. Choose PD or LGD, then compare methods across datasets or inspect the five folds of a particular result. The [leaderboard guide](documentation/CREDITARENA.md) explains the filters, statistical tests and compute measures.

Open the notebooks below in GitHub or VS Code to see the figures alongside the analysis. The [reproduction guide](documentation/REPRODUCING.md#rebuild-the-reports) explains how to rerun them.

| Research question | PD | LGD |
| --- | --- | --- |
| **1.** How do predictive performance, calibration and computation time compare? | [PD benchmark](notebooks/general/Experiment1.1-PD.ipynb) | [LGD benchmark](notebooks/general/Experiment1.4-LGD.ipynb) |
| How consistent are the differences across datasets? | [All methods](notebooks/general/Experiment1.2-PD-Stat.ipynb) · [Family comparison](notebooks/general/Experiment1.3-PD-FamilyStat.ipynb) | [All methods](notebooks/general/Experiment1.5-LGD-Stat.ipynb) · [Family comparison](notebooks/general/Experiment1.6-LGD-FamilyStat.ipynb) |
| **2.** How much do additional labeled observations help? | [PD learning curves](notebooks/general/Experiment2.1-PD.ipynb) | [LGD learning curves](notebooks/general/Experiment2.2-LGD.ipynb) |
| **3.** How does default prediction change as defaults become rarer? | [Default prevalence](notebooks/general/Experiment3.ipynb) | — |

[Dataset profiles](notebooks/general/Data_Exploration.ipynb) · [Coverage checks](notebooks/general/Results_Checking.ipynb) · [Paper notebooks](notebooks/paper/) · [Figure captions](output/CAPTIONS.md#paper-figures)

### Reading the results

Methods share the same held-out observations within each dataset and fold. For rank comparisons, we rank the five-fold means within each dataset before averaging ranks across datasets. In Experiments 2 and 3, we first average repeated samples within each fold.

Computation time is the median of the dataset means. It covers tuning, fitting or context setup, and prediction. Comparable timings exist for 26 PD and 23 LGD methods. TFMs ran on a GPU and the other timed methods on CPUs, so compare times across the two groups with care.

## Data and reproducibility

The [public Dataset](https://huggingface.co/datasets/AndreasG2001/CreditArena) contains 4,620 fold summaries across 924 method–dataset pairs. Each of the 21 Parquet files covers one dataset and all its methods. You can [rebuild the leaderboard locally](documentation/CREDITARENA.md#rebuild-the-space-from-a-public-release) without borrower data or a Hugging Face account.

All 14 PD datasets come from public sources. The LGD panel comprises [Freddie Mac](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), [LendingClub](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and five proprietary portfolios. Access terms vary by source. The repository excludes borrower records, individual predictions, private dataset mappings and source-specific cleaning routines. The full analysis requires the prepared datasets, private results and sampling plans. Some models also require separately licensed checkpoints or GPU access.

### Try the code

To try a method or validate a CSV, start with the [lightweight Experiment 0 checks](documentation/CONTRIBUTING.md#optional-local-checks). They run locally with synthetic examples or your own inputs. The [Experiment 0 notebook](notebooks/general/Experiment0.ipynb) also checks scoring and needs the full installation below. Neither route uploads results.

For the full research environment, install Git, [uv](https://docs.astral.sh/uv/) and Python 3.10–3.12. We tested the locked environment with Python 3.12. Run these commands from the repository root. The launcher creates an isolated environment outside the checkout and runs commands in it without manual activation.

```bash
python -B -m src.utils.dev sync --extra dev
python -B -m src.utils.dev run --extra dev -- python -m src.utils.run_notebooks --list
python -B -m src.utils.dev run --extra dev -- python -m pytest -q tests/test_run_notebooks.py tests/test_notebook_integrity.py
```

The [package specification](pyproject.toml) pins the [TALENT](https://github.com/andreasgoethals/TALENT) revision used by the benchmark interface. The [reproduction guide](documentation/REPRODUCING.md) explains the input format, how to run a single method and how to rebuild the analyses with the required data.

### Repository layout

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Data loading, method adapters, metrics, statistical tests and figures |
| [`config/`](config/) | Datasets, methods and settings for each experiment |
| [`notebooks/general/`](notebooks/general/) | Analysis code for the three experiments |
| [`notebooks/paper/`](notebooks/paper/) | Figures of the manuscript and supplement |
| [`creditarena/`](creditarena/) | Source of the interactive leaderboard |
| [`examples/`](examples/creditarena/) | Synthetic data and an example method adapter |
| [`tests/`](tests/) | Automated checks |

## Cite and contribute

Please cite the paper and report the CreditArena release and code commit used. [CITATION.cff](CITATION.cff) provides the full author list in machine-readable form.

```bibtex
@article{baesens2026tabular,
  title   = {Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison},
  author  = {Baesens, Bart and Goethals, Andreas and others},
  journal = {arXiv preprint arXiv:2605.18147},
  year    = {2026},
  doi     = {10.48550/arXiv.2605.18147}
}
```

To suggest a public [method](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=method.yml) or [dataset](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=dataset.yml), send a link and a short description. We handle integration and evaluation. For a private resource, follow the [confidential enquiry instructions](documentation/CONTRIBUTING.md#confidential-enquiries).

The code is available under the [MIT license](LICENSE.txt). Third-party software, data and model weights retain their own licenses. The benchmark draws on [TabArena](https://github.com/autogluon/tabarena) for normalized scores and efficiency plots. We thank the Flemish Supercomputer Center for providing computing resources.
