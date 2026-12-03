"""Leakage-safe model pipelines: encode -> [SMOTENC, fit-time only] -> model adapter -> weighted model.

Every statistic (category vocabulary, scaler moments, sample weights, synthetic samples) is learned
inside ``fit`` from the data passed to it, i.e. from the training fold only. The sampler is an
imblearn step, so it runs in fit and is skipped at predict time: validation/test rows are never
resampled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight


class Encode(TransformerMixin, BaseEstimator):
    """Categoricals -> integer codes (vocabulary learned in fit; unseen -> -1); numerics passed through."""

    def __init__(self, cat_cols, num_cols):
        self.cat_cols, self.num_cols = cat_cols, num_cols

    def fit(self, X, y=None):
        self.enc_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=float)
        self.enc_.fit(X[self.cat_cols].astype(str))
        return self

    def transform(self, X):
        codes = self.enc_.transform(X[self.cat_cols].astype(str))
        return np.hstack([codes, X[self.num_cols].to_numpy(dtype=float)])

    def get_feature_names_out(self, input_features=None):
        return np.array(self.cat_cols + self.num_cols, dtype=object)


class Adapter(TransformerMixin, BaseEstimator):
    """Model-specific representation of the encoded matrix.
    onehot_scale: one-hot categoricals + standardised numerics (logistic regression)
    onehot:       one-hot categoricals + raw numerics (trees)
    native:       DataFrame with integer-coded categoricals (CatBoost) / string-coded (EBM)"""

    def __init__(self, kind, cat_cols, num_cols):
        self.kind, self.cat_cols, self.num_cols = kind, cat_cols, num_cols

    def fit(self, X, y=None):
        nc = len(self.cat_cols)
        if self.kind in ("onehot", "onehot_scale"):
            num = StandardScaler() if self.kind == "onehot_scale" else "passthrough"
            self.ct_ = ColumnTransformer([
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(range(nc))),
                ("num", num, list(range(nc, nc + len(self.num_cols))))]).fit(X)
        return self

    def transform(self, X):
        if self.kind in ("onehot", "onehot_scale"):
            return self.ct_.transform(X)
        df = pd.DataFrame(X, columns=self.cat_cols + self.num_cols)
        codes = df[self.cat_cols].round().astype(int)
        df[self.cat_cols] = codes.astype(str) if self.kind == "native_str" else codes
        return df


class Weighted(ClassifierMixin, BaseEstimator):
    """Wraps any classifier; ``weighting='balanced'`` passes sklearn 'balanced' sample weights,
    computed from the y given to fit (training fold), to the estimator's fit. Identical mechanism
    for all six model families. ``cat_features`` (CatBoost only) is passed to fit, not the
    constructor, because CatBoost rewrites that constructor argument and breaks sklearn cloning."""

    def __init__(self, estimator, weighting="none", cat_features=None):
        self.estimator, self.weighting, self.cat_features = estimator, weighting, cat_features

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        kw = {} if self.cat_features is None else {"cat_features": list(self.cat_features)}
        if self.weighting == "balanced":
            kw["sample_weight"] = compute_sample_weight("balanced", y)
        elif self.weighting != "none":
            raise ValueError(self.weighting)
        self.estimator_.fit(X, y, **kw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


ADAPTER_KIND = {"logistic_regression": "onehot_scale", "decision_tree": "onehot", "xgboost": "onehot",
                "lightgbm": "onehot", "catboost": "native_int", "ebm": "native_str"}


def base_estimator(name: str, params: dict, seed: int, n_cat: int, n_num: int):
    p = dict(params)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=5000, random_state=seed, **p)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **p)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=seed, **p)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(verbosity=-1, n_jobs=1, random_state=seed, subsample_freq=1, deterministic=True,
                              force_row_wise=True, **p)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(verbose=0, random_seed=seed, thread_count=1, allow_writing_files=False, **p)
    if name == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier
        # outer_bags fixed at 8 (default 14): halves cost, CV PR-AUC 0.6694 vs 0.6697 in the benchmark
        return ExplainableBoostingClassifier(random_state=seed, n_jobs=1, outer_bags=8,
                                             feature_types=["nominal"] * n_cat + ["continuous"] * n_num, **p)
    raise ValueError(name)


def build_pipeline(name: str, strategy: str, params: dict, cat_cols, num_cols, seed: int) -> Pipeline:
    if strategy not in ("none", "balanced", "smotenc"):
        raise ValueError(strategy)
    steps = [("encode", Encode(cat_cols, num_cols))]
    if strategy == "smotenc":
        steps.append(("smotenc", SMOTENC(categorical_features=list(range(len(cat_cols))), random_state=seed)))
    steps += [("adapt", Adapter(ADAPTER_KIND[name], cat_cols, num_cols)),
              ("model", Weighted(base_estimator(name, params, seed, len(cat_cols), len(num_cols)),
                                 weighting="balanced" if strategy == "balanced" else "none",
                                 cat_features=list(range(len(cat_cols))) if name == "catboost" else None))]
    return Pipeline(steps)


def suggest(trial, name: str) -> dict:
    """Optuna search spaces (fixed before tuning)."""
    f, i, c = trial.suggest_float, trial.suggest_int, trial.suggest_categorical
    if name == "logistic_regression":
        return {"C": f("C", 1e-3, 1e2, log=True)}
    if name == "decision_tree":
        return {"max_depth": i("max_depth", 2, 12), "min_samples_leaf": i("min_samples_leaf", 1, 100, log=True),
                "criterion": c("criterion", ["gini", "entropy"]),
                "ccp_alpha": f("ccp_alpha", 1e-6, 1e-2, log=True)}
    if name == "xgboost":
        return {"n_estimators": i("n_estimators", 100, 800), "max_depth": i("max_depth", 2, 8),
                "learning_rate": f("learning_rate", 0.01, 0.3, log=True), "subsample": f("subsample", 0.6, 1.0),
                "colsample_bytree": f("colsample_bytree", 0.5, 1.0),
                "min_child_weight": f("min_child_weight", 1.0, 20.0, log=True),
                "reg_lambda": f("reg_lambda", 1e-3, 10.0, log=True)}
    if name == "lightgbm":
        return {"n_estimators": i("n_estimators", 100, 800), "num_leaves": i("num_leaves", 4, 64, log=True),
                "learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "min_child_samples": i("min_child_samples", 5, 100, log=True), "subsample": f("subsample", 0.6, 1.0),
                "colsample_bytree": f("colsample_bytree", 0.5, 1.0),
                "reg_lambda": f("reg_lambda", 1e-3, 10.0, log=True)}
    if name == "catboost":
        return {"iterations": i("iterations", 200, 800), "depth": i("depth", 3, 8),
                "learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "l2_leaf_reg": f("l2_leaf_reg", 1.0, 10.0, log=True)}
    if name == "ebm":
        return {"learning_rate": f("learning_rate", 0.005, 0.1, log=True),
                "interactions": i("interactions", 0, 10), "max_leaves": i("max_leaves", 2, 4),
                "min_samples_leaf": i("min_samples_leaf", 2, 50, log=True),
                "max_bins": c("max_bins", [64, 128, 256])}
    raise ValueError(name)
