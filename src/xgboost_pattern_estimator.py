"""XGBoost estimator compatible with the team's pattern-submodel trainer."""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor


def log_target_rmse(truth, prediction):
    return float(
        root_mean_squared_error(np.expm1(truth.astype(float)), np.expm1(prediction.astype(float)))
    )


class XGBoostRegressor(RegressorMixin, BaseEstimator):
    """Select tree count within each fit, then refit on all supplied training rows.

    The outer shared GridSearchCV validation fold is never passed to early stopping.
    The shared pipeline fits its scaler and encoder on the outer fold's training rows.
    Its inner stopping subset therefore shares that fitted preprocessing.
    """

    def __init__(
        self,
        max_depth=3,
        reg_lambda=10.0,
        learning_rate=0.05,
        target_scale="raw",
        n_estimators=600,
        patience=30,
        random_state=42,
        n_jobs=1,
    ):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.learning_rate = learning_rate
        self.target_scale = target_scale
        self.n_estimators = n_estimators
        self.patience = patience
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = X.toarray() if sparse.issparse(X) else np.asarray(X)
        target = np.asarray(y, dtype=float)
        if self.target_scale not in ("raw", "log1p"):
            raise ValueError("target_scale must be raw or log1p")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Site EUI targets must be finite and nonnegative")
        train, stopping = train_test_split(
            np.arange(len(target)), test_size=0.2, random_state=self.random_state
        )
        transformed = np.log1p(target) if self.target_scale == "log1p" else target
        parameters = dict(
            objective="reg:squarederror",
            tree_method="hist",
            max_bin=128,
            max_depth=self.max_depth,
            reg_lambda=self.reg_lambda,
            learning_rate=self.learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            missing=np.nan,
        )
        metric = log_target_rmse if self.target_scale == "log1p" else "rmse"
        stopping_model = XGBRegressor(
            **parameters,
            n_estimators=self.n_estimators,
            early_stopping_rounds=self.patience,
            eval_metric=metric
        )
        stopping_model.fit(
            X[train],
            transformed[train],
            eval_set=[(X[stopping], transformed[stopping])],
            verbose=False,
        )
        self.best_iteration_ = stopping_model.best_iteration
        self.stopping_rounds_run_ = len(
            stopping_model.evals_result()["validation_0"][
                metric if isinstance(metric, str) else metric.__name__
            ]
        )
        self.model_ = XGBRegressor(**parameters, n_estimators=self.best_iteration_ + 1)
        self.model_.fit(X, transformed)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        X = X.toarray() if sparse.issparse(X) else np.asarray(X)
        predictions = self.model_.predict(X).astype(float)
        return np.expm1(predictions) if self.target_scale == "log1p" else predictions

    @property
    def feature_importances_(self):
        check_is_fitted(self, "model_")
        return self.model_.feature_importances_
