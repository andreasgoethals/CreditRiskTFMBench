# Propose a method or dataset

[**Propose a method**](#propose-a-method) · [**Propose a dataset**](#propose-a-dataset)

A link and a short explanation are enough to start. We review proposals, integrate accepted methods and datasets, and run the official evaluations. You do not need to implement anything in TALENT or submit benchmark scores.

## Propose a method

- **Public method.** [Open a method proposal](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=method.yml). Include a paper, implementation or checkpoint and indicate whether it predicts probability of default (PD), loss given default (LGD), or both. We handle TALENT integration where applicable.
- **Your own confidential method.** [Contact the maintainers privately](mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20private%20method). Describe the task, computational requirements and what may be published. Leave out source code, credentials and weights until we agree on transfer, access, retention and evaluation. We need to be able to inspect and run the implementation before considering it for confidential data.

### Try your adapter locally

Run these commands from the repository root in an environment with NumPy, pandas and scikit-learn. The checker uses two generated datasets with 256 synthetic rows each. No TALENT installation, borrower data, account or upload is needed.

```bash
python -m src.utils.check_method examples/creditarena/method.py --task both
python -m src.utils.check_method path/to/your/method.py --task pd
python -m src.utils.check_method path/to/your/method.py --task lgd
```

Choose the command matching your task. Use `--device cuda` if your adapter needs a GPU. The command imports and executes the Python file on your machine. Run it only on code you trust.

Start from the [example adapter](examples/creditarena/method.py). The checker creates a fresh `CreditArenaMethod(task, seed, device, params)` for each of two folds. The method must accept an empty parameter dictionary.

| Function | Contract |
|---|---|
| `fit(X_train, y_train, X_val, y_val)` | Fit on training data. Use the validation split for model selection if needed. Feature frames have numerical and categorical columns with missing values. Targets are one-dimensional NumPy arrays. |
| `predict_proba(X)` for PD | Return a one-dimensional vector of default probabilities in [0, 1], in input order. |
| `predict(X)` for LGD | Return a one-dimensional vector of finite loss estimates, in input order. |

Only implement the prediction function for each supported task. The checker tests validation, held-out and single-row predictions. It reports interface errors without producing a leaderboard score. It cannot certify model quality, security or full-dataset resource requirements. Keep private implementations outside this public checkout.

## Propose a dataset

- **Public dataset.** [Open a dataset proposal](https://github.com/andreasgoethals/CreditRiskTFMBench/issues/new?template=dataset.yml). Include a source, usage terms, target definition and the point in time at which predictors are available. Preprocessing code is optional.
- **Confidential dataset.** [Contact the maintainers privately](mailto:andreas.goethals@kuleuven.be?subject=CreditArena%20private%20dataset). Describe the portfolio in general terms and any restrictions on access, execution and reporting. Do not send records, samples or identifying information.

We check eligibility, prediction time, leakage, repeated borrowers, overlap with existing datasets and permitted uses. We agree on the evaluation and disclosure conditions with the data owner before using confidential data.

## Official evaluation

The benchmark controls data splits, tuning budgets, validation, timing, scoring and publication. Testing an adapter locally does not register it or grant access to data. Accepted evaluations enter a reviewed release. Observation-level predictions and outcomes stay private.
