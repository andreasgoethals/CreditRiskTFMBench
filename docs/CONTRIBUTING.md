# Propose a method or dataset

[**Propose a method**](#propose-a-method) · [**Propose a dataset**](#propose-a-dataset)

A link and a short explanation are enough to get started. Maintainers review proposals, integrate accepted contributions and run the official evaluations. You do not need to modify TALENT or submit scores.

## Propose a method

- **Public method.** [Open a method proposal](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=method.yml) with the paper, code or checkpoint. Specify probability of default (PD), loss given default (LGD), or both. Include version, license and resource needs if known.
- **Private implementation.** [Contact the maintainers privately](mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20private%20method) with the task, computational requirements and what may be published. Leave out code, weights and credentials until we agree on transfer, review, access and retention. A reviewed Python adapter can be evaluated without adding it to TALENT.

### Try your adapter locally

Run Experiment 0 from the repository root with Python 3.10–3.12. The default [example](../examples/creditarena/method.py) uses a small random forest. Each synthetic portfolio has 256 rows, categorical and numerical features, and missing values. These checks need no account, borrower records or TALENT installation.

```bash
python -m pip install numpy "pandas>=2.2.2" scikit-learn pyyaml
python -m src.utils.check_method --task both
python -m src.utils.check_method path/to/your/method.py --task pd
```

Choose `pd`, `lgd` or `both`. Use `--device cuda` if your adapter requires it. The checker executes the supplied Python file locally. Only run code you trust. Keep confidential files outside this checkout.

Each fold creates a fresh `CreditArenaMethod(task, seed, device, params)`. Support an empty parameter dictionary. Implement only the prediction function for each supported task.

| Function | Contract |
|---|---|
| `fit(X_train, y_train, X_val, y_val)` | Fit on training data. Use validation data for model selection if needed. Features are pandas frames and outcomes are one-dimensional NumPy arrays. |
| `predict_proba(X)` for PD | Return one default probability in [0, 1] per row as a one-dimensional vector in input order. |
| `predict(X)` for LGD | Return one finite loss estimate per row as a one-dimensional vector in input order. The evaluator clips estimates to [0, 1] before scoring. |

The checker tests validation, held-out and single-row predictions. In a [full installation](../README.md), add `--score` to exercise the benchmark metrics. The evaluator chooses the PD decision threshold by validation F1 and checks that the primary score and signed bias are finite. The [preflight notebook](../notebooks/general/Experiment0.ipynb) demonstrates both tasks.

## Propose a dataset

- **Public dataset.** [Open a dataset proposal](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=dataset.yml) with its source, terms of use, outcome definition and the point in time when predictors are available. Preprocessing code is optional.
- **Confidential dataset.** [Contact the maintainers privately](mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20private%20dataset) with a general portfolio description and any access, execution or disclosure restrictions. Please leave out records, samples and identifying information.

### Check a CSV locally

This optional check reads one UTF-8 CSV with a header. Remove identifiers and information unavailable at prediction time. Supply a target column with both 0 and 1 for PD or varying loss fractions in [0, 1] for LGD. The checker removes that column before fitting the example adapter. It checks column names, outcomes, missing or infinite predictors and exact copies of the outcome. Missing predictor values are allowed unless the whole column is empty.

```bash
python -m src.utils.check_method --task pd --dataset path/to/portfolio.csv --target default
python -m src.utils.check_method --task lgd --dataset path/to/portfolio.csv --target loss
```

Only the selected command is needed. The checker reads the full file locally, then uses up to 256 rows for the two folds. PD needs enough defaults and non-defaults for each partition. A pass cannot establish whether predictors leak outcomes, borrowers repeat across folds, or the portfolio overlaps existing datasets. We review these issues and agree on permitted use before conducting an official evaluation.

## Maintainer checks

After reviewing the implementation, test it with the [prepared inputs](../config/experiment0/preflight.yaml) for its supported task. Registered TALENT methods use the regular experiment runner. The [cluster guide](VSC_RUN.md) covers hardware and publication checks.

```bash
python -m src.utils.check_method path/to/reviewed/method.py --task pd --prepared --score
creditrisktfmbench experiment Experiment0 --method LogReg --task pd
```

For a new registered-method run, select a fresh `TABPFN_RESULTS_ROOT`. A skipped local fit or a missing selected dataset fails the preflight. Use `--task pd` or `--task lgd` to test one task explicitly.

The [adapter interface](../src/methods/contributor.py) supplies test features only. The evaluator retains test outcomes and computes scores. Python code runs in the caller's process, so this interface alone cannot prevent access to other files. Restrict execution to reviewed code and use an isolated environment with only approved inputs, no credentials and no external network access for confidential evaluations.

### Evaluate a reviewed private method

For a fixed-setting adapter, use an isolated worker with the full benchmark environment. Give the worker access only to the approved dataset. Choose a new method identifier and a fresh private output directory for each dataset.

```bash
python -m src.utils.evaluate_submission /private/adapter.py --task pd --dataset 0008.german --name candidate_v1 --output /private/workers/candidate_v1/german
```

This command first runs the synthetic Experiment 0 scoring check. It then uses the five Experiment 1 folds for the named dataset, measures fit and prediction through TALENT, and writes a candidate JSON and NPZ pair. Keep the NPZ private. The evaluator records the SHA-256 of the supplied file. Retain the complete environment, checkpoint and dependency versions separately. For methods requiring a hyperparameter search, agree on the tuning protocol with the maintainers and integrate it through TALENT before evaluation.

### Verify a release

Before publishing a release, verify its private manifest and retained result files. Replace `output` and `v1` with the selected results root and release.

```bash
python -m src.utils.check_method --release-root output --version v1
```

The check verifies file hashes, result identities, fold coverage, bias and timing availability. Experiment 0 never publishes scores. Only reviewed Experiment 1 summaries enter CreditArena. Observation-level predictions and outcomes stay private.
