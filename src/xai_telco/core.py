"""Shared machinery: frozen-model loading (read-only), the common encoded feature space, data roles,
correlated feature groups and ranking-comparison metrics.

Common feature space. Every frozen pipeline is encode -> adapt -> model. The encode step is a per-column
bijection (category -> integer code; numerics unchanged) fitted on the same training+validation rows for all six
models, so the encoded 19-column matrix identifies the 19 ORIGINAL features one-to-one. All explanations,
perturbations and maskings operate on this matrix and score it with the remaining frozen steps (``pipe[1:]``),
which reproduces ``pipe.predict_proba`` exactly. Hence one-hot columns are never explained separately.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2_contingency, kendalltau, spearmanr
from sklearn.model_selection import train_test_split

from src.telco_corrected import data as D
from src.telco_corrected import run_test as T
from src.xai_telco import config as X

LABEL = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "catboost": "CatBoost", "ebm": "EBM"}


@lru_cache(maxsize=1)
def frozen_config() -> dict:
    return T.verify_freeze()          # checks the SHA-256 of the frozen configuration and calibrators


def feature_names() -> list[str]:
    cats, nums = D.feature_columns(frozen_config()["variant"])
    return cats + nums


N_CAT = len(D.CAT_COLS)


@dataclass
class FrozenModel:
    name: str
    pipe: object
    calibrator: object
    threshold: float
    path: str

    @property
    def rest(self):
        return self.pipe[1:]

    def p_raw(self, Z):
        return self.rest.predict_proba(np.asarray(Z, dtype=float))[:, 1]

    def multi(self, Z):
        """(n, 3) array: p_raw, logit(p_raw), p_cal - one call, so all scales share the same samples."""
        p = self.p_raw(Z)
        pc = np.clip(p, X.LOGIT_EPS, 1 - X.LOGIT_EPS)
        return np.column_stack([p, np.log(pc / (1 - pc)), self.calibrator.transform(p)])

    def proba2(self, Z):            # LIME interface, raw probability
        p = self.p_raw(Z)
        return np.column_stack([1 - p, p])

    def proba2_cal(self, Z):        # LIME interface, calibrated probability
        p = self.calibrator.transform(self.p_raw(Z))
        return np.column_stack([1 - p, p])


def load_model(name: str) -> FrozenModel:
    fz = frozen_config()
    e = fz["models"][name]
    path = T.model_file(name, fz["variant"], e["strategy"])
    obj = joblib.load(path)
    assert obj["frozen_configuration_sha256"] == T.sha256(T.FROZEN)
    cal = joblib.load(T.FROZEN_CAL)[name]
    return FrozenModel(name, obj["pipeline"], cal, e["threshold"], str(path.relative_to(T.C.OUT_MODELS.parents[1])))


@lru_cache(maxsize=1)
def datasets():
    """Encoded matrices (shared by all models; asserted identical encoders) and raw frames."""
    fz = frozen_config()
    s = D.load_splits(verify_legacy=True)
    trv = pd.concat([s["train"], s["val"]], ignore_index=True)
    Xtrv, ytrv = D.make_xy(trv, fz["variant"])
    Xte, yte = D.make_xy(s["test"], fz["variant"])
    encs = [load_model(m).pipe.named_steps["encode"] for m in X.MODELS]
    for e in encs[1:]:
        assert all((a == b).all() for a, b in zip(e.enc_.categories_, encs[0].enc_.categories_))
    enc = encs[0]
    return {"Z_trv": enc.transform(Xtrv), "y_trv": ytrv.to_numpy(), "Z_test": enc.transform(Xte),
            "y_test": yte.to_numpy(), "X_test": Xte, "X_trv": Xtrv, "test_ids": s["test"].customerID.to_numpy(),
            "levels": {c: list(lv) for c, lv in zip(D.CAT_COLS, enc.enc_.categories_)}}


def decode(Z) -> pd.DataFrame:
    """Encoded matrix -> readable frame (category names)."""
    d = datasets()
    df = pd.DataFrame(np.asarray(Z), columns=feature_names())
    for c in D.CAT_COLS:
        df[c] = [d["levels"][c][int(round(v))] for v in df[c]]
    return df


# --------------------------------------------------------------------------- association / groups
def association_matrix(Xraw: pd.DataFrame) -> pd.DataFrame:
    cats, nums = D.CAT_COLS, [c for c in Xraw.columns if c not in D.CAT_COLS]
    F = cats + nums

    def cramers_v(a, b):
        t = pd.crosstab(a, b)
        chi2 = chi2_contingency(t, correction=False)[0]
        return float(np.sqrt(chi2 / t.values.sum() / max(1, min(t.shape) - 1)))

    def eta(c, x):
        g = x.groupby(c)
        return float(np.sqrt(((g.mean() - x.mean()) ** 2 * g.size()).sum() / ((x - x.mean()) ** 2).sum()))

    A = pd.DataFrame(np.eye(len(F)), F, F)
    for i, a in enumerate(F):
        for b in F[i + 1:]:
            if a in cats and b in cats:
                v = cramers_v(Xraw[a], Xraw[b])
            elif a in cats or b in cats:
                c, n = (a, b) if a in cats else (b, a)
                v = eta(Xraw[c].astype(str), Xraw[n].astype(float))
            else:
                v = abs(spearmanr(Xraw[a], Xraw[b])[0])
            A.loc[a, b] = A.loc[b, a] = v
    return A


GROUP_NAMES = {"PhoneService": "grp_phone", "InternetService": "grp_internet_services_charges",
               "Contract": "grp_contract_tenure"}


def feature_groups(A: pd.DataFrame, threshold: float = X.GROUP_THRESHOLD) -> dict[str, list[str]]:
    dist = 1 - A.to_numpy()
    np.fill_diagonal(dist, 0)
    Zl = linkage(squareform(np.clip(dist, 0, None), checks=False), method="average")
    lab = fcluster(Zl, t=1 - threshold, criterion="distance")
    groups = {}
    for f, g in zip(A.index, lab):
        groups.setdefault(int(g), []).append(f)
    named = {}
    for members in groups.values():
        key = members[0] if len(members) == 1 else GROUP_NAMES.get(members[0], "grp_" + members[0])
        named[key] = members
    return named


# --------------------------------------------------------------------------- design (data roles, fixed upfront)
def design() -> dict:
    out = X.OUT / "design.json"
    if out.exists():
        return json.loads(out.read_text())
    d = datasets()
    rng = np.random.default_rng(X.SEED)
    bg_idx = np.sort(rng.choice(len(d["Z_trv"]), X.BACKGROUND_N, replace=False))
    common_idx, _ = train_test_split(np.arange(len(d["y_test"])), train_size=X.COMMON_N, random_state=X.SEED,
                                     stratify=d["y_test"])
    common_idx = np.sort(common_idx)
    # showcase customers (chosen with the reference model's frozen calibrated output and threshold, not with
    # any explanation): highest-risk churner (TP), highest-risk non-churner (FP), lowest-risk churner (FN) and the
    # customer closest to the decision threshold
    ref = load_model("catboost")
    p = ref.calibrator.transform(ref.p_raw(d["Z_test"][common_idx]))
    y = d["y_test"][common_idx]
    show = {"TP_highest_risk": int(common_idx[np.argmax(np.where(y == 1, p, -1))]),
            "FP_highest_risk": int(common_idx[np.argmax(np.where(y == 0, p, -1))]),
            "FN_lowest_risk": int(common_idx[np.argmin(np.where(y == 1, p, 2))]),
            "borderline": int(common_idx[np.argmin(np.abs(p - ref.threshold))])}
    A = association_matrix(d["X_trv"])
    groups = feature_groups(A)
    res = {"created": pd.Timestamp.now().isoformat(timespec="seconds"),
           "background_rows_trainval": bg_idx.tolist(), "common_test_rows": common_idx.tolist(),
           "common_test_customerIDs": d["test_ids"][common_idx].tolist(),
           "common_churners": int(y.sum()), "showcase_test_rows": show,
           "showcase_customerIDs": {k: str(d["test_ids"][v]) for k, v in show.items()},
           "groups": groups, "group_threshold": X.GROUP_THRESHOLD, "features": feature_names()}
    X.OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(X.OUT / "feature_association_matrix.csv")
    out.write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------- ranking comparison metrics
def top_k(v, k):
    return set(np.argsort(-np.abs(np.asarray(v)), kind="stable")[:k])


def topk_overlap(a, b, k=X.TOP_K) -> float:
    return len(top_k(a, k) & top_k(b, k)) / k


def kendall_abs(a, b) -> float:
    t = kendalltau(np.abs(a), np.abs(b)).statistic          # tau-b on absolute attributions
    return float(t) if np.isfinite(t) else np.nan


def sign_agreement(a, b, k=X.TOP_K) -> float:
    """Share of features in the intersection of both top-k sets whose attribution signs agree."""
    inter = sorted(top_k(a, k) & top_k(b, k))
    if not inter:
        return np.nan
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.sign(a[inter]) == np.sign(b[inter])))


def pairwise(rows: list, fn) -> float:
    vals = [fn(rows[i], rows[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))]
    return float(np.nanmean(vals))
