# Contribute to CreditArena

You can suggest a resource you found or contribute your own work. **One task is enough.** Probability of default (PD) predicts whether a borrower defaults. Loss given default (LGD) estimates the fraction lost following default.

| I have… | Public proposal | Confidential enquiry | Optional local check |
|---|---|---|---|
| A model, paper or implementation | [Open a method issue](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=method.yml) | [Email about a method](mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20%C2%B7%20confidential%20method%20enquiry) | [Test an adapter](#try-your-adapter-locally) |
| A credit risk dataset | [Open a dataset issue](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=dataset.yml) | [Email about a dataset](mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20%C2%B7%20confidential%20dataset%20enquiry) | [Check a CSV](#check-a-csv-locally) |

On [CreditArena](https://huggingface.co/spaces/AndreasG2001/CreditArena), choose **Contribute a method** or **Contribute a dataset**. For a public suggestion, sign in to GitHub, give the issue a descriptive title and complete the source, task and description fields. You can leave the technical details blank. Anyone can read the issue.

For a confidential enquiry, choose **Start email** or **Copy the email template**. Review the draft and send it from your own email account. Send only a general description and restrictions to **andreas.goethals@kuleuven.be**. Leave out records, samples, identifiers, private links, code, weights and credentials. Agree on access, transfer, execution and retention before sharing anything sensitive.

## Propose a method

[Open a public proposal](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=method.yml) with the paper, code or checkpoint, the supported task and why it would make a useful comparison. If known, include the version, license, dependencies, memory needs, CPU or GPU requirements and whether it runs offline.

For a [private implementation](mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20%C2%B7%20confidential%20method%20enquiry), describe how maintainers could review and run it and what they could publish. A reviewed fixed-setting adapter can run without adding it to TALENT. Mention any tuning needs or possible overlap between pretraining and evaluation data.

## Propose a dataset

[Open a public proposal](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=dataset.yml) with the source and terms of use. Explain what one row represents, when predictors become available, and how the outcome is measured. For PD, include the default definition and horizon. For LGD, include the loss calculation and recovery period. Flag repeat borrowers, overlapping portfolios and any required grouping or chronological split.

For a [confidential dataset](mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20%C2%B7%20confidential%20dataset%20enquiry), describe the portfolio in broad terms, where evaluation is allowed and whether the owner permits publication of fold-level metrics. Even aggregate measures can reveal portfolio statistics.

## What happens next

Maintainers review feasibility, rights, possible leakage and compatibility with the benchmark. We handle integration and official evaluation. You do not need a pull request, a TALENT change or a score file. If accepted for a release, a new method runs on every dataset for its task, and a new dataset is evaluated with the task's full method roster. Publication requires disclosure approval. Individual outcomes and predictions stay private.

## Optional local checks

[Download and extract the source](https://github.com/andreasgoethals/CreditRiskTFMBench/archive/refs/heads/main.zip) or use a clone. Open a terminal in the folder containing `src/`, `config/` and `examples/`. In a fresh Python 3.10–3.12 environment, install the four packages below once. These checks use no TALENT installation, benchmark data or account.

```bash
python -m pip install "numpy>=1.26.4" "pandas>=2.2.2" "scikit-learn>=1.4.2" PyYAML
```

### Try your adapter locally

After [setup](#optional-local-checks), try the [example random forest](../examples/creditarena/method.py) on two synthetic portfolios of 256 rows each. Expect `PD passed 2 folds` and `LGD passed 2 folds`.

```bash
python -m src.utils.check_method --task both
```

Copy the example outside the checkout, replace the estimator and run the command for your task. Choose one of the commands below. Run only trusted adapters. Python executes their code with your account's permissions.

```bash
python -m src.utils.check_method ../my_method.py --task pd
python -m src.utils.check_method ../my_method.py --task lgd
```

The checker calls `CreditArenaMethod(task=..., seed=..., device=..., params={})` once per fold. The default device is `cpu`. Use `--device cuda` for an adapter that needs it. Implement `fit` and only the prediction function for your task. Keep state within each fold.

| Function | Contract |
|---|---|
| `fit(X_train, y_train, X_val, y_val)` | Fit on training data. Use validation data for model selection if needed. Features are pandas frames and outcomes are one-dimensional NumPy arrays. |
| `predict_proba(X)` for PD | Return the probability of class 1 (default) in [0, 1] for each row. For a scikit-learn classifier with classes [0, 1], return `model.predict_proba(X)[:, 1]`. |
| `predict(X)` for LGD | Return one finite loss estimate per row as a one-dimensional vector in input order. The evaluator clips estimates to [0, 1] before scoring. |

Both functions must return a numeric vector in input order with shape `(len(X),)`, including `(1,)` for a single row. Expect missing values, numeric features and pandas categorical columns. Fit transformations on the training data and handle unseen categories. Validation and test columns may have different category codes.

Experiment 0 checks validation, held-out and single-row predictions. In a [full installation](../README.md), add `--score` to check benchmark metrics. The evaluator chooses the PD threshold by validation F1 and verifies finite primary scores and signed bias. The [preflight notebook](../notebooks/general/Experiment0.ipynb) demonstrates both tasks.

### Check a CSV locally

After [setup](#optional-local-checks), choose one synthetic example, [PD](../examples/creditarena/synthetic_pd.csv) or [LGD](../examples/creditarena/synthetic_lgd.csv). These commands validate the entire CSV locally without loading a model. Expect `CSV passed input checks`.

```bash
python -m src.utils.check_method --task pd --dataset examples/creditarena/synthetic_pd.csv --target default --validate-only
python -m src.utils.check_method --task lgd --dataset examples/creditarena/synthetic_lgd.csv --target loss --validate-only
```

To check your file, replace the path and target name. Keep confidential files outside the checkout. Use a comma-separated UTF-8 file with unique, nonempty headers, one outcome and at least one predictor. Match the target header exactly. Each record must have the same number of fields. Leave missing predictors empty, keeping the delimiters. Quote fields containing commas or line breaks. The checker uses pandas’ default missing-value markers, including `NA`. Remove identifiers, other outcomes and information unavailable at prediction time. Include both 0 and 1 for PD or varying loss fractions in [0, 1] for LGD. The checker rejects missing outcomes, empty predictor columns, numeric infinities and exact outcome copies. Individual predictor values can be missing.

Omit `--validate-only` to also fit the example adapter after removing the target. This uses up to 256 rows in two folds. Rare defaults may leave too few examples for both classes in every partition. A file can pass input checks even when that fit is infeasible. Neither check establishes that borrowers are independent or rules out leakage.

## Maintainer checks

For each candidate, record the source and version, supported tasks, approval to use the resource, permitted publication fields and the evaluation decision. Keep confidential review records outside the public repository.

- **Methods**. Pin the implementation and checkpoint. Check resource requirements, offline execution and possible overlap with the evaluation datasets. Use a reviewed adapter for a fixed private method or integrate a public model with TALENT.
- **Datasets**. Agree on the target, prediction date, eligible features, sample rules and split requirements. Perform a separate leakage and overlap review. Prepare the approved inputs through the [data workflow](../README.md#data-and-reproducibility) and verify the full method roster. If the required split differs from the benchmark protocol, resolve that difference before admitting the dataset.

After reviewing the implementation, test it with the [prepared inputs](../config/experiment0/preflight.yaml) for its supported task. Registered TALENT methods use the regular experiment runner.

```bash
python -m src.utils.check_method path/to/reviewed/method.py --task pd --prepared --score
creditrisktfmbench experiment Experiment0 --method LogReg --task pd
```

For a newly prepared dataset, replace `--prepared` with `--prepared-dataset ID` and choose one task. This checks the selected prepared inputs without changing the Experiment 1 roster. For example, with German Credit already prepared, run the following command.

```bash
python -m src.utils.check_method --task pd --prepared-dataset 0008.german --score
```

For a new registered-method run, select a fresh `TABPFN_RESULTS_ROOT`. A skipped local fit or a missing selected dataset fails the preflight. Use `--task pd` or `--task lgd` to test one task explicitly. Maintainers with a private release inventory can preview the entire roster with `creditrisktfmbench experiment Experiment0 --preflight-release v1 --no-submit`. Each method runs on one small dataset per supported task in that release. Check new methods separately with `--method` before adding them to a release.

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
