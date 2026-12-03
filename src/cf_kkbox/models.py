"""Frozen decision functions and the DiCE-facing wrapper.

Authority: every reported prediction comes from src.xai_kkbox.core.FrozenModel.p (the frozen FittedModel's
predict_proba; KKBox calibrators are identity), compared with the frozen threshold (flagged if p >= t; a counterfactual
is valid only if p < t).

DiCE searches over the three action features only (as categorical strings). The wrapper turns each DiCE row into the
user's full 49-feature vector (features.rebuild: immutable features from the user, derived features recomputed) and
scores it. A combination outside the user's feasible action space (an unsupported set-up, method 41 proposed, a
disabled auto-renew, an unobserved price) is scored as p = 1, i.e. never valid: feasibility is enforced inside the
search ("feasibility first") and re-checked independently afterwards (features.check).
The output rescaling (cf_telco.models.rescale; reused) exists only because dice_ml 0.12 overrides
stopping_threshold > 0.5; it changes neither the threshold nor any stored prediction.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.cf_kkbox import config as C
from src.cf_kkbox import features as F
from src.cf_telco.models import rescale
from src.xai_kkbox import core


def fmt(v) -> str:
    """Canonical string of an action-feature value (DiCE categorical level)."""
    return f"{float(v):g}"


@lru_cache(maxsize=None)
def load(name: str) -> core.FrozenModel:
    return core.load_model(name)          # verify_frozen() runs once on first use


def p_rows(name: str, Z: np.ndarray) -> np.ndarray:
    return np.asarray(load(name).p(np.asarray(Z, dtype=float)), dtype=float) if len(Z) else np.empty(0)


class DiceWrapper:
    """sklearn-style object for dice_ml (backend='sklearn'). Input columns: C.ACTION_FEATURES as strings."""

    def __init__(self, name: str):
        self.name = name
        self.threshold = float(load(name).threshold)
        self.z0 = self.config = None
        self.feasible: set = set()
        self._cache: dict[tuple, float] = {}
        self.n_calls = self.n_scored = 0

    def set_query(self, z0: np.ndarray, config: str):
        self.z0, self.config = np.asarray(z0, dtype=float), config
        S = F.scenarios(self.z0, config)
        self.feasible = set(map(tuple, S[["ar", "m", "amt"]].to_numpy(dtype=float)))
        self._cache = {}

    def p_dec(self, X: pd.DataFrame) -> np.ndarray:
        keys = [tuple(float(v) for v in r) for r in X[C.ACTION_FEATURES].itertuples(index=False, name=None)]
        miss = list(dict.fromkeys(k for k in keys if k not in self._cache))
        if miss:
            ok = [k for k in miss if k in self.feasible]
            if ok:
                p = p_rows(self.name, np.vstack([F.rebuild(self.z0, *k) for k in ok]))
                self._cache.update(zip(ok, p.tolist()))
                self.n_scored += len(ok)
            self._cache.update({k: 1.0 for k in miss if k not in self.feasible})
        return np.array([self._cache[k] for k in keys], dtype=float)

    def predict_proba(self, X) -> np.ndarray:
        self.n_calls += 1
        p = rescale(self.p_dec(pd.DataFrame(X)), self.threshold)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
