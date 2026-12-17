# CreditRiskTFMBench

[![arXiv](https://img.shields.io/badge/arXiv-2605.18147-b31b1b.svg)](https://arxiv.org/abs/2605.18147)
[![License MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.txt)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](pyproject.toml)

How well can a pretrained model predict **whether a borrower will default** and **how much a lender will lose if they do**? CreditRiskTFMBench compares tabular foundation models (TFMs) with gradient boosting, deep neural networks and classical credit models. It also measures how performance changes when labeled examples or defaults are scarce.

**[Results tables](output/All_Results.md) · [Paper figures](notebooks/paper/) · [Dataset profiles](notebooks/general/Data_Exploration.ipynb) · [Coverage audit](notebooks/general/Results_Checking.ipynb)**

This repository accompanies *Tabular Foundation Models for Credit Risk Prediction: A Dedicated Review and Empirical Comparison* by Baesens et al. The [October 2026 preprint](https://arxiv.org/abs/2605.18147v3) reports 33 classifiers and 27 regressors. The notebooks on `main` cover the expanded benchmark below. The [original submission tables](archive/results/All_Results.md) preserve the earlier predictive results. Use the expanded benchmark for timing comparisons.

## Benchmark

| Task | Datasets | Methods | Five-fold evaluations | Primary metric |
| --- | ---: | ---: | ---: | --- |
| Probability of default (PD) | 14 | 46 | 644 | Area under the ROC curve (AUC) |
| Loss given default (LGD) | 7 | 40 | 280 | Coefficient of determination (R²) |

Each method is evaluated on the same held-out observations within a dataset and fold. We average the five folds of each dataset, then average predictive scores across datasets with equal weight. Causilo 1.5 has the highest mean AUC (0.774) and R² (0.595). Kumo Tabular is close on LGD (0.592). Tuned CatBoost achieves 0.755 and 0.489, respectively.

## Explore the results

The executed notebooks include their tables and figures. You can read them on GitHub without installing Python or obtaining borrower records.

| Question | PD | LGD |
| --- | --- | --- |
| **1.** How do prediction quality, calibration and computation time compare? | [PD benchmark](notebooks/general/Experiment1.1-PD.ipynb) | [LGD benchmark](notebooks/general/Experiment1.4-LGD.ipynb) |
| How consistent are the differences across datasets? | [All methods](notebooks/general/Experiment1.2-PD-Stat.ipynb) · [Family representatives](notebooks/general/Experiment1.3-PD-FamilyStat.ipynb) | [All methods](notebooks/general/Experiment1.5-LGD-Stat.ipynb) · [Family representatives](notebooks/general/Experiment1.6-LGD-FamilyStat.ipynb) |
| **2.** How much do additional labeled observations help? | [50–24,000 training rows](notebooks/general/Experiment2.1-PD.ipynb) | [50–3,600 training rows](notebooks/general/Experiment2.2-LGD.ipynb) |
| **3.** How does discrimination change as defaults become rarer? | [0.25%–15% target default rates](notebooks/general/Experiment3.ipynb) | — |

The four standard [paper notebooks](notebooks/paper/) generate 58 PDF panels for 13 manuscript figures and 34 supplementary figures. The [figure index](output/figures/CAPTIONS.md#paper-figures) groups the panels in reading order. Their inline captions and LaTeX snippets share [one source](src/utils/paper_figures.py). The [general captions](output/figures/CAPTIONS.md) describe each exploratory plot separately. The [pilot](notebooks/general/Experiment0.ipynb) records an earlier single-split experiment. Its coverage and diagnostic warnings are separate from the five-fold benchmark.

The [benchmark diagnostics](notebooks/paper/Benchmark_diagnostics.ipynb) include paired Mitra results, a Vehicle Loan comparison with extra labeled examples, HMEQ checks and six other figures. This notebook runs separately from the standard report. Run its cells in order with the assembled results, sampling plans and saved diagnostic predictions described in the first cell. The historical HMEQ refits use TabPFN-3. The test subsets use TabPFN-3.5.

### Reading the comparisons

- **Performance.** Higher AUC and R² are better. A rank of 1 is best. Normalized scores place the worst method at 0 and the best at 1 within each dataset. The time–performance plots show one minus the corresponding score, so the lower left is preferable.
- **Paired comparisons.** We compare methods on the same datasets and report mean gains alongside median gains and dataset wins. In the auxiliary experiments we average repeated draws within folds, then folds within datasets, then datasets at each setting. Rank tests use the individual dataset scores and retain their standard mean ranks.
- **Statistical evidence.** The primary omnibus test uses the Iman–Davenport F approximation to Friedman’s statistic, with one observation per dataset and method. Comparisons among family representatives are exploratory because selection and evaluation use the same datasets. The descriptive fold-win charts give each fold one win, divided equally among tied leaders.
- **Cost.** The timed subset comprises 26 PD and 23 LGD methods. CPU baselines and GPU-based TFMs use different hardware. The common total includes search, fitting or context preparation, and test prediction. We sum the measured stages within each fold for total time. We report the median of the five-fold dataset means for typical runtime. The separate prediction benchmark scales each fold’s test time to 1,000 rows before aggregation. Separate validation prediction is recorded only where available. The `__HPO` filename suffix identifies the headline result. The fold field `used_hpo` records whether a search ran.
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

These checks require no borrower data. The [package specification](pyproject.toml) pins the TALENT fork and declares dependency ranges. The [runtime records](config/vsc/) identify the actual cluster images. Some methods require additional packages, licensed checkpoints or GPU access. The optional VSC reference submodule is unnecessary for local use.

### Run one dataset and method

For a workstation example, put the prepared German Credit data in `data/processed/pd/0008.german/`. The loader expects `y.npy` and `info.json` plus `N.npy` for numerical features and `C.npy` for categorical features, as applicable. See the [loader](src/data/preprocessing.py) and [fold construction](src/data/data_feeder.py).

In a local copy of [data.yaml](config/experiment1/data.yaml), replace the two dataset selection blocks with `dataset_pd: {0008.german: true}` and `dataset_lgd: {}`. Enable `LogReg` under `methods.pd` in [methods.yaml](config/experiment1/methods.yaml). The filters below narrow the enabled methods and datasets. Use a fresh output directory for a new protocol.

```bash
creditrisktfmbench experiment Experiment1 --task pd --dataset 0008.german --method LogReg
```

A workstation run writes scores and predictions to `output/experiment1/results/` by default. The [interactive example](notebooks/general/Individual_Method_Runner.ipynb) demonstrates two local XGBoost folds on Give Me Some Credit. It runs only when explicitly selected.

Each Experiment 1 result JSON records the test-fold size and three metrics for probability or loss predictions. `CalibrationBias` equals `ObservedMean` minus `PredictedMean`, so a positive value indicates underprediction. PD uses default probabilities and LGD uses predictions clipped to [0, 1]. The calibration tables average the five folds equally. Missing timings are unavailable and must never be treated as zero. The separate NPZ files contain individual outcomes and predictions and should remain private.

### Rebuild the reports

If you have the archived and current results, follow the [workstation instructions](VSC_RUN.md#reproduce-the-notebook-analyses) to assemble a new snapshot with the [source policy](config/experiment1/timing_sources.yaml). The policy combines retained measurements, timed refits and newer models. The default experiment configuration alone runs only part of this roster.

The runner writes executed copies under `output/notebooks/` and PDFs under `output/figures/` within the selected snapshot. It also collects the numerical reports and captions. Use the [VSC runbook](VSC_RUN.md) for container profiles, Slurm submission, recovery and collection.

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

The benchmark code uses the [MIT license](LICENSE.txt). Third-party software, datasets and model weights retain their own licenses. The benchmark uses [TALENT](https://github.com/andreasgoethals/TALENT) for model integration and draws on [TabArena](https://github.com/autogluon/tabarena) for normalized scores and efficiency plots. Computations ran on the infrastructure of the Flemish Supercomputer Center (VSC).
