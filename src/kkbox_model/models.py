"""Leakage-safe preprocessing and model fitting for KKBox.

Every fitted statistic (category vocabulary, imputation medians, missing-indicator set, scaler moments, SMOTE
neighbours, sample weights) is learned in ``fit`` from the rows passed to it - a training fold or the approved
development data - never from validation or test rows.

Preprocessing per model family:
  logistic_regression : median imputation + missing indicators, one-hot categoricals, standardisation
  decision_tree       : median imputation + missing indicators, one-hot categoricals
  xgboost, lightgbm   : one-hot categoricals, numeric NaN kept (native missing-value handling)
  catboost, ebm       : native categoricals (string codes), numeric NaN kept
Categorical NaN is its own level ("<NA>"); levels unseen in fit are ignored (all-zero one-hot / unknown).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.kkbox_model import config as C
from src.kkbox_model import data as D

PREP_KIND = {"logistic_regression": "impute_onehot_scale", "decision_tree": "impute_onehot", "xgboost": "onehot",
             "lightgbm": "onehot", "catboost": "native", "ebm": "native"}
BOOSTED = ("xgboost", "lightgbm", "catboost")


class Prep(TransformerMixin, BaseEstimator):
    def __init__(self, kind: str, cat_cols, num_cols):
        self.kind, self.cat_cols, self.num_cols = kind, list(cat_cols), list(num_cols)

    def _cats(self, X):
        return X[self.cat_cols].astype("string").fillna("<NA>").astype(str)

    def fit(self, X: pd.DataFrame, y=None):
        if self.kind not in ("impute_onehot_scale", "impute_onehot", "onehot", "native"):
            raise ValueError(self.kind)
        num = X[self.num_cols].to_numpy(dtype=float)
        if self.kind.startswith("impute"):
            self.imputer_ = SimpleImputer(strategy="median", add_indicator=True).fit(num)
            num = self.imputer_.transform(num)
        if self.kind == "impute_onehot_scale":
            self.scaler_ = StandardScaler().fit(num)
        if self.kind != "native":
            self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(self._cats(X))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame):
        if self.kind == "native":
            out = X[self.cat_cols + self.num_cols].copy()
            out[self.cat_cols] = self._cats(X)
            for c in self.num_cols:
                out[c] = out[c].astype(float)
            return out
        num = X[self.num_cols].to_numpy(dtype=float)
        if self.kind.startswith("impute"):
            num = self.imputer_.transform(num)
        if self.kind == "impute_onehot_scale":
            num = self.scaler_.transform(num)
        return np.hstack([self.ohe_.transform(self._cats(X)), num])

    def n_binary_columns(self) -> int:
        """Leading one-hot columns plus trailing missing-indicator columns (for SMOTENC)."""
        return 0 if self.kind == "native" else self.ohe_.transform(
            pd.DataFrame({c: ["x"] for c in self.cat_cols})).shape[1]


def estimator(name: str, params: dict, n_iter: int | None, seed: int, cat_cols, num_cols, es: bool):
    p = dict(params)
    if name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=5000, random_state=seed, **p)
    if name == "decision_tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=seed, **p)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=n_iter or C.MAX_ITER[name], tree_method="hist", eval_metric="logloss",
                             early_stopping_rounds=C.ES_ROUNDS if es else None, n_jobs=C.N_THREADS,
                             random_state=seed, **p)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=n_iter or C.MAX_ITER[name], subsample_freq=1, deterministic=True,
                              force_row_wise=True, n_jobs=C.N_THREADS, random_state=seed, verbosity=-1, **p)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=n_iter or C.MAX_ITER[name], random_seed=seed, verbose=0,
                                  thread_count=C.N_THREADS, allow_writing_files=False, **p)
    if name == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier
        # outer_bags=8 as in the Telco pipeline; EBM's own early stopping uses its internal validation split
        return ExplainableBoostingClassifier(random_state=seed, n_jobs=C.N_THREADS, outer_bags=8,
                                             feature_types=["nominal"] * len(cat_cols) + ["continuous"] * len(num_cols),
                                             **p)
    raise ValueError(name)


class FittedModel:
    """Preprocessing + estimator (+ optional SMOTE at fit time only). predict_proba returns P(churn) as 1-D."""

    def __init__(self, name, params, cat_cols, num_cols, strategy="none", seed=C.SEED):
        self.name, self.params, self.strategy, self.seed = name, dict(params), strategy, seed
        self.cat_cols, self.num_cols = list(cat_cols), list(num_cols)
        kind = PREP_KIND[name]
        if strategy == "smote" and kind in ("onehot", "native"):
            kind = "impute_onehot"          # SMOTE cannot interpolate NaN: imputed inputs for the SMOTE variant
        self.prep = Prep(kind, cat_cols, num_cols)
        self.info: dict = {}

    def fit(self, X: pd.DataFrame, y, groups=None, n_iter: int | None = None):
        if self.strategy not in ("none", "balanced", "smote"):
            raise ValueError(self.strategy)
        t0 = time.perf_counter()
        y = np.asarray(y).astype(int)
        es = self.name in BOOSTED and n_iter is None
        if es:
            if groups is None:
                raise ValueError("early stopping needs groups for the grouped inner hold-out")
            itr, iva = D.inner_es_split(np.asarray(groups), self.seed)
        else:
            itr, iva = np.arange(len(y)), None
        self.prep.fit(X.iloc[itr])
        Xt, yt = self.prep.transform(X.iloc[itr]), y[itr]
        sw = compute_sample_weight("balanced", yt) if self.strategy == "balanced" else None
        if self.strategy == "smote":
            from imblearn.over_sampling import SMOTENC
            nb = self.prep.n_binary_columns()
            n_ind = Xt.shape[1] - nb - len(self.num_cols)        # missing indicators sit after the numerics
            cats = list(range(nb)) + list(range(Xt.shape[1] - n_ind, Xt.shape[1]))
            Xt, yt = SMOTENC(categorical_features=cats, random_state=self.seed).fit_resample(Xt, yt)
        self.est = estimator(self.name, self.params, n_iter, self.seed, self.cat_cols, self.num_cols, es)
        kw = {} if sw is None else {"sample_weight": sw}
        if self.name == "catboost":
            kw["cat_features"] = list(range(len(self.cat_cols)))
        if es:
            Xv, yv = self.prep.transform(X.iloc[iva]), y[iva]
            if self.name == "xgboost":
                self.est.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False, **kw)
                best = int(self.est.best_iteration) + 1
            elif self.name == "lightgbm":
                from lightgbm import early_stopping
                self.est.fit(Xt, yt, eval_set=[(Xv, yv)], eval_metric="binary_logloss",
                             callbacks=[early_stopping(C.ES_ROUNDS, verbose=False)], **kw)
                best = int(self.est.best_iteration_)
            else:
                self.est.fit(Xt, yt, eval_set=(Xv, yv), early_stopping_rounds=C.ES_ROUNDS, use_best_model=True, **kw)
                best = int(self.est.get_best_iteration()) + 1
            self.info["best_iteration"] = best
        else:
            self.est.fit(Xt, yt, **kw)
            if n_iter is not None:
                self.info["best_iteration"] = int(n_iter)
        self.info.update({"fit_seconds": round(time.perf_counter() - t0, 2), "n_fit_rows": int(len(itr)),
                          "n_es_rows": 0 if iva is None else int(len(iva)), "n_after_resampling": int(len(yt))})
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.prep.transform(X[self.cat_cols + self.num_cols])
        if self.name == "xgboost" and "best_iteration" in self.info and self.est.early_stopping_rounds:
            return self.est.predict_proba(Xt, iteration_range=(0, self.info["best_iteration"]))[:, 1]
        return self.est.predict_proba(Xt)[:, 1]


def suggest(trial, name: str) -> dict:
    """Optuna search spaces, fixed before tuning. Boosted-tree iteration counts are set by early stopping."""
    f, i, c = trial.suggest_float, trial.suggest_int, trial.suggest_categorical
    if name == "logistic_regression":
        return {"C": f("C", 1e-4, 1e2, log=True)}
    if name == "decision_tree":
        return {"max_depth": i("max_depth", 2, 14), "min_samples_leaf": i("min_samples_leaf", 5, 2000, log=True),
                "criterion": c("criterion", ["gini", "entropy"]), "ccp_alpha": f("ccp_alpha", 1e-7, 1e-3, log=True)}
    if name == "xgboost":
        return {"max_depth": i("max_depth", 2, 10), "learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "subsample": f("subsample", 0.5, 1.0), "colsample_bytree": f("colsample_bytree", 0.4, 1.0),
                "min_child_weight": f("min_child_weight", 1.0, 100.0, log=True),
                "reg_lambda": f("reg_lambda", 1e-3, 10.0, log=True)}
    if name == "lightgbm":
        return {"num_leaves": i("num_leaves", 8, 256, log=True), "learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "min_child_samples": i("min_child_samples", 10, 500, log=True), "subsample": f("subsample", 0.5, 1.0),
                "colsample_bytree": f("colsample_bytree", 0.4, 1.0), "reg_lambda": f("reg_lambda", 1e-3, 10.0, log=True)}
    if name == "catboost":
        return {"depth": i("depth", 4, 8), "learning_rate": f("learning_rate", 0.02, 0.3, log=True),
                "l2_leaf_reg": f("l2_leaf_reg", 1.0, 10.0, log=True)}
    if name == "ebm":
        return {"learning_rate": f("learning_rate", 0.005, 0.1, log=True), "interactions": i("interactions", 0, 10),
                "max_leaves": i("max_leaves", 2, 4), "min_samples_leaf": i("min_samples_leaf", 2, 100, log=True),
                "max_bins": c("max_bins", [64, 128, 256])}
    raise ValueError(name)
