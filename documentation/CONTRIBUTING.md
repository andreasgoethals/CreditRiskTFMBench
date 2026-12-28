# Contribute to CreditArena

You can suggest a published resource or offer one you developed. A proposal can cover **PD** (probability of default), **LGD** (loss given default) or both. The maintainers handle integration and evaluation. You can start without writing code, installing TALENT or submitting scores.

| What you want to share | Public suggestion | Confidential enquiry | Optional local check |
|---|---|---|---|
| A method, paper or checkpoint | [Open the method form](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=method.yml) | [Draft a method enquiry][email-method] | [Test an adapter](#try-your-adapter-locally) |
| A credit risk dataset | [Open the dataset form](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=dataset.yml) | [Draft a dataset enquiry][email-dataset] | [Validate a CSV](#check-a-csv-locally) |

On [CreditArena](https://huggingface.co/spaces/AndreasG2001/CreditArena), **Contribute a method** and **Contribute a dataset** offer the same choices.

**Public suggestions** require a GitHub account. Name the resource in the title, link to a public source, choose the task and give a short description. The final field for implementation or split details is optional. Anyone can read an issue. Keep restricted material out of the form.

## Confidential enquiries

The draft links above open an email with prompts for your proposal. In the Space, select **Start email** or **Copy the email template**. Check the task before sending. The Space preselects the current PD or LGD view. If your mail client does not open, write to **andreas.goethals@kuleuven.be** using the prompts below.

Complete the prompts with a general description and the access and publication restrictions. Leave out attachments, borrower records, identifiers, private links, source code, weights and credentials. Agree on access, transfer, execution and retention before sharing sensitive material.

## Propose a method

- **[Public method](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=method.yml)** — Link to a paper, implementation or checkpoint. Explain why the comparison matters. If known, include the version, license, runtime requirements and possible overlap between pretraining and evaluation data.
- **[Private method][email-method]** — Describe the task, method and motivation. Explain what hardware it needs, whether it can run offline, how reviewers could evaluate it and which results may be public. Mention tuning or dependence on descriptive column names. A reviewed Python adapter with fixed settings can run without a TALENT integration.

## Propose a dataset

- **[Public dataset](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=dataset.yml)** — Link to the provider and describe the terms of use, what a row represents and which features are available at prediction time. Flag repeated borrowers, overlapping portfolios and any required grouping or chronological split.
- **[Private portfolio][email-dataset]** — Describe the portfolio in broad terms, where evaluation is allowed and whether the owner permits publication of fold-level scores, bias and timing. Even aggregate measures can reveal portfolio statistics.

For either route, explain the outcome. For PD, define default and the prediction horizon. For LGD, describe the loss calculation and recovery period.

## What happens next

Maintainers review the proposed use, data access, possible leakage and compatibility with the benchmark. We check permission to run the evaluation and to publish comparative scores, including any required notices or advance review. For an accepted method, we run it on every dataset for its task. For an accepted dataset, we run the task’s full method roster.

We publish approved [fold summaries](CREDITARENA.md#use-the-fold-results) in a [new benchmark release](CREDITARENA.md#choose-a-release). Earlier releases remain available. Individual outcomes and predictions stay private.

## Optional local checks

[Download and extract the source](https://github.com/andreasgoethals/CreditRiskTFMBench/archive/refs/heads/main.zip) or use a clone. Open a terminal in the folder containing `src/`, `config/` and `examples/`. In a fresh Python 3.10–3.12 environment, install the four packages below once. The examples run on CPU without a TALENT installation, benchmark data or an account.

```bash
python -m pip install "numpy>=1.26.4" "pandas>=2.2.2" "scikit-learn>=1.4.2" PyYAML
```

### Try your adapter locally

After [setup](#optional-local-checks), try the [example random forest](../examples/creditarena/method.py) on two synthetic portfolios of 256 rows each. Expect `PD passed 2 folds` and `LGD passed 2 folds`.

```bash
python -m src.utils.check_method --task both
```

Copy the example to `my_method.py` one directory above the checkout, replace the estimator and run **only the command for your task**. A classifier only needs the PD check. A regression model only needs the LGD check.

```bash
python -m src.utils.check_method ../my_method.py --task pd
python -m src.utils.check_method ../my_method.py --task lgd
```

Run only trusted adapters. Python executes their code with your account’s permissions. Start a fresh process after changing a method or its dependencies. If the maintainers request an implementation for review, agree on a transfer process and include the versions of the code, weights and dependencies.

The checker calls `CreditArenaMethod(task=..., seed=..., device=..., params={})` once per fold. The default device is `cpu`. Use `--device cuda` for an adapter that needs it. Implement `fit` and only the prediction function for your task. Keep state within each fold.

| Function | Contract |
|---|---|
| `fit(X_train, y_train, X_val, y_val)` | Fit on training data. Use validation data for model selection if needed. Features are pandas frames and outcomes are one-dimensional NumPy arrays. |
| `predict_proba(X)` for PD | Return the probability of class 1 (default) in [0, 1] for each row. For a scikit-learn classifier with classes [0, 1], return `model.predict_proba(X)[:, 1]`. |
| `predict(X)` for LGD | Return one finite loss estimate per row as a one-dimensional vector in input order. The evaluator clips estimates to [0, 1] before scoring. |

Both functions must return a numeric vector in input order with shape `(len(X),)`, including `(1,)` for a single row. Expect missing values, numeric features and pandas categorical columns. Fit transformations on the training data and handle unseen categories. Validation and test columns may have different category codes. Local CSVs retain their headers. Prepared benchmark data use generic names such as `num_0` and `cat_0`, so select columns by dtype.

Experiment 0 checks prediction shape, range and finiteness. It warns if reversing test rows or scoring one row alone changes the corresponding predictions. Check the output order, batch effects and randomness if you see a warning. A pass cannot guarantee alignment on other data.

With the [full installation](../README.md#try-the-code), try the [preflight notebook](../notebooks/general/Experiment0.ipynb) or run the example with benchmark scoring enabled. The evaluator chooses the PD threshold by validation F1 and checks that the primary scores and signed bias are finite.

```bash
python -B -m src.utils.dev run --extra dev -- python -m src.utils.check_method --task both --score
```

### Check a CSV locally

After [setup](#optional-local-checks), choose one synthetic example, [PD](../examples/creditarena/synthetic_pd.csv) or [LGD](../examples/creditarena/synthetic_lgd.csv). These commands validate the entire CSV locally without loading a model. Expect `CSV passed input checks`.

```bash
python -m src.utils.check_method --task pd --dataset examples/creditarena/synthetic_pd.csv --target default --validate-only
python -m src.utils.check_method --task lgd --dataset examples/creditarena/synthetic_lgd.csv --target loss --validate-only
```

To check your file, replace the path and target name. Keep confidential files outside the checkout. Use a comma-separated UTF-8 file with unique, nonempty headers, one outcome and at least one predictor. Match the target header exactly. Use the same number of fields in each record. Leave missing predictors empty, keeping the delimiters. Quote fields containing commas or line breaks. The checker uses pandas’ default missing-value markers, including `NA`. Remove identifiers, other outcomes and information unavailable at prediction time.

For PD, use 1 for default and 0 for no default. Include both classes. For LGD, use varying loss fractions in [0, 1], where 0 means no loss and 1 means total loss. Convert recovery rates to losses first. The checker cannot infer the meaning of your outcome.

The checker rejects missing outcomes, empty predictor columns, numeric infinities, exact copies of the outcome and its complement. For PD it also flags two-valued predictors that perfectly separate the classes. Review these for leakage before proceeding. Keep logs private. An adapter or its dependencies may print raw values.

To test a fit, omit `--validate-only`. The checker separates the target from the predictors and runs the example adapter on up to 256 rows in two folds. You can also specify your own adapter and CSV together.

```bash
python -m src.utils.check_method ../my_method.py --task pd --dataset examples/creditarena/synthetic_pd.csv --target default
```

If a PD file passes validation but a fit fails because defaults are rare, check whether both classes occur in every training, validation and test split. Keep the original data intact. Neither check establishes that borrowers are independent or rules out leakage.

[email-method]: mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20%C2%B7%20confidential%20method%20enquiry&body=Hello%20CreditArena%20team%2C%0D%0A%0D%0AI%20would%20like%20to%20discuss%20a%20confidential%20method%20for%20CreditArena.%0D%0A%0D%0ATask%3A%20PD%2C%20LGD%20or%20both%0D%0AMethod%20and%20motivation%3A%20%0D%0AHardware%2C%20offline%20execution%20and%20tuning%20requirements%3A%20%0D%0AAccess%20restrictions%3A%20%0D%0AWhich%20fold-level%20results%20may%20be%20published%3A%20%0D%0A%0D%0ACould%20we%20agree%20on%20a%20suitable%20review%20and%20secure%20transfer%20process%3F%0D%0A%0D%0ABest%20regards%2C
[email-dataset]: mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20%C2%B7%20confidential%20dataset%20enquiry&body=Hello%20CreditArena%20team%2C%0D%0A%0D%0AI%20would%20like%20to%20discuss%20a%20confidential%20dataset%20for%20CreditArena.%0D%0A%0D%0ATask%3A%20PD%2C%20LGD%20or%20both%0D%0APortfolio%20and%20prediction%20point%3A%20%0D%0AOutcome%20and%20time%20horizon%3A%20%0D%0AAccess%20restrictions%3A%20%0D%0AWhich%20fold-level%20results%20may%20be%20published%3A%20%0D%0A%0D%0ACould%20we%20agree%20on%20a%20suitable%20review%20and%20secure%20transfer%20process%3F%0D%0A%0D%0ABest%20regards%2C
