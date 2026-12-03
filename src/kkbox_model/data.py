"""Data access for KKBox modelling: approved tables, feature sets, temporal roles and grouped folds.

The prepared tables are read-only inputs (never rewritten). Feature transformations here are stateless
(log1p of listening_trend for the sensitivity analysis), so they cannot leak information between rows.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.kkbox_model import config as C


@lru_cache(maxsize=2)
def _load(table: str) -> pd.DataFrame:
    return pd.read_parquet(C.TABLES[table])


def load(table: str = "primary", roles: str | list[str] | None = None) -> pd.DataFrame:
    """Rows of the approved table, optionally restricted to a role group ('tune', 'validation', 'refit', 'test')
    or an explicit list of role values. Returns a copy with a fresh RangeIndex."""
    d = _load(table)
    if roles is not None:
        r = C.ROLES[roles] if isinstance(roles, str) else roles
        d = d[d.role.isin(r)]
    return d.reset_index(drop=True).copy()


def feature_columns(feature_set: str = "49") -> tuple[list[str], list[str]]:
    """(categorical, numeric) model inputs in dictionary order. '49' = primary (no member features), '53' = all."""
    feats = {"49": C.PRIMARY_FEATURES, "53": C.ALL_FEATURES}[feature_set]
    cat = [f for f in feats if f in C.CATEGORICAL]
    return cat, [f for f in feats if f not in C.CATEGORICAL]


def make_xy(df: pd.DataFrame, feature_set: str = "49", trend: str = "raw") -> tuple[pd.DataFrame, np.ndarray]:
    cat, num = feature_columns(feature_set)
    X = df[cat + num].copy()
    if trend == "log1p":
        X[C.TREND] = np.log1p(X[C.TREND].astype(float))
    elif trend != "raw":
        raise ValueError(trend)
    return X, df[C.TARGET].astype(int).to_numpy()


def cv_folds(df: pd.DataFrame, n_splits: int = C.CV_FOLDS, seed: int = C.SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """StratifiedGroupKFold on the given rows (tuning cohorts); a user (msno) is never on both sides of a fold."""
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = df[C.TARGET].astype(int).to_numpy()
    return [(tr, va) for tr, va in sgk.split(np.zeros(len(df)), y, groups=df.msno.to_numpy())]


def inner_es_split(groups: np.ndarray, seed: int = C.SEED) -> tuple[np.ndarray, np.ndarray]:
    """Grouped inner hold-out for early stopping, drawn from a TRAINING fold only."""
    gss = GroupShuffleSplit(n_splits=1, test_size=C.ES_INNER_FRACTION, random_state=seed)
    tr, va = next(gss.split(np.zeros(len(groups)), groups=groups))
    return tr, va


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def customer_value(df: pd.DataFrame, horizon_months: float) -> np.ndarray:
    """Hypothetical value of retaining a user (plan section E): last plan price per day x 365 x H/12.
    Uses only features known at the cutoff. A free last plan (list price 0) gives value 0."""
    price = df["last_list_price"].astype(float).to_numpy()
    days = df["last_plan_days"].astype(float).to_numpy()
    per_day = np.divide(price, days, out=np.zeros_like(price), where=days > 0)
    return per_day * 365.0 * horizon_months / 12.0
