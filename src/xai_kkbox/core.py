"""Shared machinery: verified read-only loading of the frozen KKBox models, the common 49-feature matrix, data roles
(fixed once in ``design``), correlated feature groups and ranking metrics.

Common feature space. Every frozen KKBox model is ``FittedModel`` = preprocessing (fitted on Aug-Dec 2016) +
estimator, scored from a DataFrame of the 49 ORIGINAL features. All explanations work on a float matrix Z with the
same 49 columns (categorical ``last_payment_method`` as its integer code, missing = NaN). ``to_frame`` restores the
exact input dtypes (Int64 categorical with <NA>), so ``FrozenModel.p(Z)`` reproduces ``predict_proba`` exactly
(tested). Attributions are therefore always per original feature: one-hot columns and missing indicators are never
explained separately.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from src.kkbox_model import config as KC
from src.kkbox_model import data as KD
from src.kkbox_model import run as KR
from src.utils.paths import PROJECT_ROOT
from src.xai_kkbox import config as X
from src.xai_telco.core import kendall_abs, pairwise, sign_agreement, top_k, topk_overlap  # noqa: F401 (re-export)

LABEL = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "catboost": "CatBoost", "ebm": "EBM"}
CAT, NUM = KD.feature_columns("49")
NAMES = CAT + NUM
N_CAT = len(CAT)
assert len(NAMES) == X.N_FEATURES


# --------------------------------------------------------------------------- frozen models (read-only, verified)
@lru_cache(maxsize=1)
def verified() -> dict:
    """Verify the 7 approved input tables and the 13 frozen artefacts (6 models, 6 calibrators, configuration)."""
    n_in, n_art = KR.verify_inputs(), KR.verify_frozen()
    return {"inputs_verified": n_in, "frozen_artefacts_verified": n_art,
            "frozen": json.loads(KR.FROZEN.read_text())}


def to_frame(Z) -> pd.DataFrame:
    Z = np.asarray(Z, dtype=float)
    df = pd.DataFrame(Z, columns=NAMES)
    for c in CAT:
        v = df[c].to_numpy()
        df[c] = pd.array(np.where(np.isnan(v), pd.NA, np.round(v)), dtype="Int64")
    return df


def to_Z(X_df: pd.DataFrame) -> np.ndarray:
    Z = np.empty((len(X_df), len(NAMES)))
    for j, c in enumerate(NAMES):
        Z[:, j] = X_df[c].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    return Z


@dataclass
class FrozenModel:
    name: str
    fm: object           # src.kkbox_model.models.FittedModel
    calibrator: object
    threshold: float

    def p(self, Z):
        return self.calibrator.transform(self.fm.predict_proba(to_frame(Z)))

    def multi(self, Z):
        """(n, 2): probability and its logit - one call, so both scales share the same samples."""
        p = self.p(Z)
        pc = np.clip(p, X.LOGIT_EPS, 1 - X.LOGIT_EPS)
        return np.column_stack([p, np.log(pc / (1 - pc))])

    def proba2(self, Z):            # LIME interface
        p = self.p(Z)
        return np.column_stack([1 - p, p])


def load_model(name: str, stage: str = "final") -> FrozenModel:
    """stage 'final' = frozen Aug-Dec models (primary); 'validation' = Aug-Oct models, used ONLY in the separate
    December diagnostic (december.py)."""
    fz = verified()["frozen"]
    e = fz["models"][name]
    d = KR.FINAL if stage == "final" else KR.VAL_MODELS
    fm = joblib.load(d / f"{name}.joblib")
    cal = joblib.load(PROJECT_ROOT / e["calibrator_file"])
    assert fm.cat_cols + fm.num_cols == NAMES
    threads = int(os.environ.get("XAI_KKBOX_THREADS", "0"))
    if threads and name in ("xgboost", "lightgbm"):
        fm.est.set_params(n_jobs=threads)       # in-memory prediction threads only (file untouched; output identical)
    return FrozenModel(name, fm, cal, e["threshold"])


# --------------------------------------------------------------------------- data
@lru_cache(maxsize=1)
def datasets() -> dict:
    """Development (Aug-Dec 2016 = final models' fit data) and February 2017 matrices."""
    verified()
    dev = KD.load("primary", "refit").reset_index(drop=True)
    feb = KD.load("primary", "test").reset_index(drop=True)
    Xd, yd = KD.make_xy(dev)
    Xf, yf = KD.make_xy(feb)
    seen = feb.msno.isin(set(dev.msno)).to_numpy()
    return {"Z_dev": to_Z(Xd), "y_dev": yd, "dev_cohort": dev.cohort.to_numpy(),
            "Z_feb": to_Z(Xf), "y_feb": yf, "feb_msno": feb.msno.to_numpy(), "feb_seen": seen}


# --------------------------------------------------------------------------- associations and groups
def association_matrix(Zs: np.ndarray) -> pd.DataFrame:
    """|Spearman| between numerics (pairwise complete); correlation ratio (eta) for categorical x numeric."""
    df = pd.DataFrame(Zs, columns=NAMES)
    A = df[NUM].corr(method="spearman").abs()
    A = A.reindex(index=NAMES, columns=NAMES)
    for c in CAT:
        g = df[c].fillna(-1)
        for n in NUM:
            ok = df[n].notna()
            x, gc = df.loc[ok, n], g[ok]
            if x.std() == 0:
                v = 0.0
            else:
                grp = x.groupby(gc)
                v = float(np.sqrt(((grp.mean() - x.mean()) ** 2 * grp.size()).sum() / ((x - x.mean()) ** 2).sum()))
            A.loc[c, n] = A.loc[n, c] = v
        A.loc[c, c] = 1.0
    return A.fillna(0.0)


def feature_groups(A: pd.DataFrame, threshold: float = X.GROUP_THRESHOLD) -> dict[str, list[str]]:
    dist = 1 - A.to_numpy()
    np.fill_diagonal(dist, 0)
    Zl = linkage(squareform(np.clip(dist, 0, None), checks=False), method="average")
    lab = fcluster(Zl, t=1 - threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for f, g in zip(A.index, lab):
        groups.setdefault(int(g), []).append(f)
    return {(m[0] if len(m) == 1 else "grp_" + m[0]): m for m in groups.values()}


# --------------------------------------------------------------------------- design (data roles, fixed upfront)
def design() -> dict:
    out = X.OUT / "design.json"
    if out.exists():
        return json.loads(out.read_text())
    d = datasets()
    rng = np.random.default_rng(X.SEED)
    bg = np.sort(rng.choice(len(d["Z_dev"]), X.BACKGROUND_N, replace=False))
    dev_sample = np.sort(rng.choice(len(d["Z_dev"]), X.DEV_SAMPLE_N, replace=False))
    seen, y = d["feb_seen"], d["y_feb"]
    common = []
    for s in (True, False):
        for lab in (1, 0):
            pool = np.where((seen == s) & (y == lab))[0]
            common += list(rng.choice(pool, X.COMMON_PER_CELL, replace=False))
    common = np.sort(np.array(common))
    glob, weights = [], {}
    for s in (True, False):
        pool = np.where(seen == s)[0]
        glob += list(rng.choice(pool, X.GLOBAL_PER_STRATUM, replace=False))
        weights["seen" if s else "unseen"] = len(pool) / X.GLOBAL_PER_STRATUM
    glob = np.sort(np.array(glob))
    explained = np.union1d(glob, common)
    # showcase users from the common set, chosen with the reference model's frozen output and threshold only
    ref = load_model(X.REFERENCE)
    p = ref.p(d["Z_feb"][common])
    yc, sc = y[common], seen[common]
    show = {"TP_highest_risk": common[np.argmax(np.where(yc == 1, p, -1))],
            "FP_highest_risk": common[np.argmax(np.where(yc == 0, p, -1))],
            "FN_lowest_risk_seen": common[np.argmin(np.where((yc == 1) & sc, p, 2))],
            "TP_highest_risk_unseen": common[np.argmax(np.where((yc == 1) & ~sc, p, -1))],
            "borderline": common[np.argmin(np.abs(p - ref.threshold))]}
    A = association_matrix(d["Z_dev"][dev_sample])
    groups = feature_groups(A)
    res = {"created": pd.Timestamp.now().isoformat(timespec="seconds"),
           "population": "February 2017 cohort (frozen test set), 85,663 users",
           "background_rows_dev": bg.tolist(), "dev_sample_rows": dev_sample.tolist(),
           "global_rows_feb": glob.tolist(), "global_stratum_weights": weights,
           "common_rows_feb": common.tolist(), "explained_rows_feb": explained.tolist(),
           "common_cells": {"seen_churn": X.COMMON_PER_CELL, "seen_stay": X.COMMON_PER_CELL,
                            "unseen_churn": X.COMMON_PER_CELL, "unseen_stay": X.COMMON_PER_CELL},
           "showcase_rows_feb": {k: int(v) for k, v in show.items()},
           "showcase_msno": {k: str(d["feb_msno"][v]) for k, v in show.items()},
           "groups": groups, "group_threshold": X.GROUP_THRESHOLD, "features": NAMES}
    X.OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(X.OUT / "feature_association_matrix.csv")
    out.write_text(json.dumps(res, indent=2))
    return res


def global_weights(des: dict) -> np.ndarray:
    """Population weight of each global-sample row (inverse sampling fraction within its seen/unseen stratum)."""
    d = datasets()
    rows = np.array(des["global_rows_feb"])
    w = des["global_stratum_weights"]
    return np.where(d["feb_seen"][rows], w["seen"], w["unseen"])


def explained_index(des: dict, rows) -> np.ndarray:
    """Positions of February rows `rows` inside the explained-row array (SHAP main output order)."""
    ex = np.array(des["explained_rows_feb"])
    pos = np.searchsorted(ex, rows)
    assert (ex[pos] == np.asarray(rows)).all()
    return pos
