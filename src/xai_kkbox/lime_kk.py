"""LIME for KKBox with realistic handling of missing values and categories.

Why an adapter: lime's quartile discretizer cannot handle NaN, and KKBox has numerics with 18-24% structural
missingness (e.g. no listening in the window). Zero or sentinel imputation would create unrealistic inputs.

Representation (equivalent to lime's own discretize_continuous=True, plus an explicit "missing" bin):
  * numeric feature with <= LIME_MAX_UNIQUE_AS_BINS distinct development values: one bin per value;
  * other numerics: bins split at the (unique) development quartiles;
  * every numeric gets its own "missing" bin; the categorical keeps its levels, with <NA> as a level.
All features are then passed to lime as categorical bin codes. lime samples bin codes from their development
frequencies and builds the usual interpretable binary representation ("x_j is in the instance's bin").
To SCORE a perturbed sample, each column is mapped back to a real value: the instance's own value where the sample
keeps the instance's bin, otherwise a value drawn from the development rows in the sampled bin (NaN for the missing
bin). No value is ever invented. The weight of feature j is lime's ridge coefficient for "x_j in the instance's
bin" on the churn-probability scale.
"""
from __future__ import annotations

import numpy as np

from src.xai_kkbox import config as X
from src.xai_kkbox import core


class Binner:
    def fit(self, Zs: np.ndarray):
        self.cuts, self.kind, self.levels, self.pools, self.labels = [], [], [], [], []
        for j, name in enumerate(core.NAMES):
            col = Zs[:, j]
            v = col[~np.isnan(col)]
            if j < core.N_CAT:
                lev = np.unique(v)
                self.kind.append("cat")
                self.levels.append(lev)
                self.cuts.append(None)
                codes = self._cat_codes(col, lev)
                labels = [f"{name} = {int(x)}" for x in lev] + [f"{name} = other", f"{name} missing"]
            else:
                u = np.unique(v)
                if len(u) <= X.LIME_MAX_UNIQUE_AS_BINS:
                    cuts = (u[:-1] + u[1:]) / 2
                    labels = [f"{name} = {_fmt(x)}" for x in u]
                    self.kind.append("discrete")
                else:
                    cuts = np.unique(np.percentile(v, [25, 50, 75]))
                    lab = [f"{name} <= {_fmt(cuts[0])}"]
                    lab += [f"{_fmt(a)} < {name} <= {_fmt(b)}" for a, b in zip(cuts[:-1], cuts[1:])]
                    lab += [f"{name} > {_fmt(cuts[-1])}"]
                    labels = lab
                    self.kind.append("quartile")
                labels = labels + [f"{name} missing"]
                self.cuts.append(cuts)
                self.levels.append(None)
                codes = self._num_codes(col, cuts)
            self.labels.append(labels)
            self.pools.append({int(c): col[codes == c] for c in np.unique(codes)})
        return self

    @staticmethod
    def _cat_codes(col, lev):
        out = np.full(len(col), len(lev), dtype=int)                 # "other" (level unseen in development)
        ok = ~np.isnan(col)
        idx = np.searchsorted(lev, col[ok])
        idx = np.clip(idx, 0, max(len(lev) - 1, 0))
        hit = lev[idx] == col[ok]
        o = out[ok]
        o[hit] = idx[hit]
        out[ok] = o
        out[np.isnan(col)] = len(lev) + 1                              # missing
        return out

    @staticmethod
    def _num_codes(col, cuts):
        out = np.searchsorted(cuts, np.nan_to_num(col), side="left").astype(int)
        out[np.isnan(col)] = len(cuts) + 1                             # missing bin
        return out

    def transform(self, Z: np.ndarray) -> np.ndarray:
        B = np.empty(Z.shape, dtype=int)
        for j in range(Z.shape[1]):
            B[:, j] = (self._cat_codes(Z[:, j], self.levels[j]) if self.kind[j] == "cat"
                       else self._num_codes(Z[:, j], self.cuts[j]))
        return B

    def decode(self, S: np.ndarray, z: np.ndarray, b: np.ndarray, rng) -> np.ndarray:
        """Bin-code samples -> real feature values (instance value where the bin is kept, else a development draw)."""
        S = np.asarray(np.round(S), dtype=int)
        out = np.empty(S.shape)
        for j in range(S.shape[1]):
            col = S[:, j]
            keep = col == b[j]
            out[keep, j] = z[j]
            for c in np.unique(col[~keep]):
                m = (col == c) & ~keep
                pool = self.pools[j].get(int(c))
                if pool is None or len(pool) == 0:
                    raise ValueError(f"no development values for {core.NAMES[j]} bin {c}")
                out[m, j] = rng.choice(pool, m.sum(), replace=True)
        return out

    def categorical_names(self) -> dict:
        return {j: self.labels[j] for j in range(len(self.labels))}


def _fmt(x) -> str:
    return f"{x:.4g}"


def explainer(binner: Binner, B_dev: np.ndarray, seed: int):
    from lime.lime_tabular import LimeTabularExplainer
    return LimeTabularExplainer(B_dev.astype(float), mode="classification", feature_names=core.NAMES,
                                categorical_features=list(range(len(core.NAMES))),
                                categorical_names=binner.categorical_names(), class_names=["stay", "churn"],
                                discretize_continuous=False, random_state=seed)


def explain(model: core.FrozenModel, binner: Binner, ex, z: np.ndarray, row_seed: int):
    """One LIME explanation of February row values z. Returns (weights[49], intercept, local_pred, r2, model_p)."""
    b = binner.transform(z[None, :])[0]
    rng = np.random.default_rng(row_seed)

    def fn(S):
        return model.proba2(binner.decode(S, z, b, rng))

    e = ex.explain_instance(b.astype(float), fn, labels=(1,), num_features=len(z), num_samples=X.LIME_NUM_SAMPLES)
    w = np.zeros(len(z))
    for j, v in e.as_map()[1]:
        w[j] = v
    return w, float(e.intercept[1]), float(np.ravel(e.local_pred)[0]), float(e.score), float(model.p(z[None, :])[0])
