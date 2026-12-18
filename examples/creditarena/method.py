"""Minimal CPU adapter for testing the CreditArena submission interface."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


class CreditArenaMethod:
    def __init__(self, task, seed, device, params):
        estimator = RandomForestClassifier if task == "pd" else RandomForestRegressor
        self.estimator = estimator(random_state=seed, **{"n_estimators": 10, **params})

    def fit(self, X_train, y_train, X_val, y_val):
        categorical = list(X_train.select_dtypes(include=["category"]).columns)
        numeric = list(X_train.columns.difference(categorical))
        features = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ])
        self.pipeline = make_pipeline(features, self.estimator).fit(X_train, y_train)
        return self

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, X):
        return self.pipeline.predict(X)
