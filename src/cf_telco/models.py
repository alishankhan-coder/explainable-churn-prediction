"""Frozen decision functions and the DiCE-facing wrapper.

Authority: every reported prediction comes from ``Frozen.p_dec`` - the frozen pipeline's ``predict_proba`` followed
by the frozen calibrator (identity for EBM and LR, Platt for CatBoost), compared with the frozen threshold using the
frozen rule (flagged if p >= t; a counterfactual is valid only if p < t).

The rescaling below exists ONLY because dice_ml 0.12 overrides stopping_threshold > 0.5 with 0.25 for target class 0
(explainer_base.py, misc_init). It changes neither the threshold nor any stored prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from src.cf_telco import config as C
from src.cf_telco import features as F
from src.xai_telco import core


@dataclass
class Frozen:
    name: str
    pipe: object
    calibrator: object
    threshold: float

    def p_dec(self, X: pd.DataFrame) -> np.ndarray:
        X = X[F.feature_names()]
        return np.asarray(self.calibrator.transform(self.pipe.predict_proba(X)[:, 1]), dtype=float)

    def flagged(self, X) -> np.ndarray:
        return self.p_dec(X) >= self.threshold


@lru_cache(maxsize=None)
def load(name: str) -> Frozen:
    fm = core.load_model(name)          # verifies the frozen-configuration hash
    return Frozen(name, fm.pipe, fm.calibrator, float(fm.threshold))


def rescale(p, t) -> np.ndarray:
    """Monotone map with rescale(t) = 0.5:  sigma(logit(p) - logit(t)).  p' <= 0.5  <=>  p <= t."""
    p = np.clip(np.asarray(p, dtype=float), C.P_CLIP, 1 - C.P_CLIP)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) - np.log(t / (1 - t)))))


class DiceWrapper:
    """sklearn-style object for dice_ml (backend='sklearn').

    For rows that are candidates for the current query customer (all immutable and derived features equal to the
    customer's), derived features are rebuilt with the price-consistency layer before scoring. Any other row (e.g.
    training rows DiCE scores to build its KD-tree) is scored as is. Output: [[1 - p', p']] with p' = rescale(p_dec)."""

    def __init__(self, frozen: Frozen, cd_rule: str):
        self.frozen, self.cd_rule, self.x0 = frozen, cd_rule, None
        self.n_calls = 0
        self.n_scored = 0          # rows actually sent to the frozen pipeline (cache misses)
        self._cache: dict[tuple, float] = {}

    def set_query(self, x0: pd.Series):
        self.x0 = x0

    def _is_candidate(self, X: pd.DataFrame) -> np.ndarray:
        m = np.ones(len(X), dtype=bool)
        for f in C.IMMUTABLE + C.DERIVED:
            if f in C.CONTINUOUS:
                # DiCE rounds continuous features to the training data's decimal precision (2 dp), e.g.
                # ChargesDeviation -9.150000000000091 -> -9.15; rows are rebuilt from x0's exact values anyway.
                m &= np.isclose(X[f].astype(float).to_numpy(), float(self.x0[f]), rtol=0, atol=0.006)
            else:
                m &= X[f].astype(str).to_numpy() == str(self.x0[f])
        return m

    def prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        names = F.feature_names()
        X = pd.DataFrame({f: (X[f].astype(float).to_numpy() if f in C.CONTINUOUS else X[f].astype(str).to_numpy())
                          for f in names}, columns=names)
        if self.x0 is not None:
            m = self._is_candidate(X)
            if m.any():
                R = F.rebuild(X, self.x0, self.cd_rule)          # column-wise; applied to candidate rows only
                for f in C.DERIVED:
                    X[f] = np.where(m, R[f].to_numpy(), X[f].to_numpy())
        return X

    def p_dec_cached(self, X: pd.DataFrame) -> np.ndarray:
        """Frozen decision probability with memoisation by the full feature row (pipelines are deterministic)."""
        keys = list(X.itertuples(index=False, name=None))
        miss = [i for i, k in enumerate(keys) if k not in self._cache]
        if miss:
            uniq = list(dict.fromkeys(keys[i] for i in miss))
            p = self.frozen.p_dec(pd.DataFrame(uniq, columns=X.columns))
            self._cache.update(zip(uniq, p.tolist()))
            self.n_scored += len(uniq)
        return np.array([self._cache[k] for k in keys], dtype=float)

    def predict_proba(self, X) -> np.ndarray:
        self.n_calls += 1
        p = rescale(self.p_dec_cached(self.prepare(pd.DataFrame(X))), self.frozen.threshold)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
