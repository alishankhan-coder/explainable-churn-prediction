"""Read-only loaders for the dashboard.

Design rules (presentation layer only):
- Every function reads SAVED artefacts produced by the completed project phases. Nothing is trained, scored,
  explained or generated here, and nothing is written.
- This module deliberately does NOT import anything from ``src`` (no model loading, no verification side effects),
  and never touches the raw KKBox ``user_logs.csv``. The largest file read is the 62 MB KKBox model table, and only
  the February 2017 rows of it.
- Missing files raise ``ArtefactMissing`` with the path, so the UI can show a clear message instead of failing.

Paths are relative to the project root (``CHURN_PROJECT_ROOT`` overrides it, e.g. for tests).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CHURN_PROJECT_ROOT", Path(__file__).resolve().parents[1]))

DATASETS = ("telco", "kkbox")
DATASET_LABEL = {"telco": "IBM Telco", "kkbox": "KKBox"}
MODELS = ("catboost", "ebm", "logistic_regression", "xgboost", "lightgbm", "decision_tree")
PRIMARY_MODELS = ("catboost", "ebm", "logistic_regression")   # the three models with counterfactuals
MODEL_LABEL = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree", "xgboost": "XGBoost",
               "lightgbm": "LightGBM", "catboost": "CatBoost", "ebm": "EBM"}
FORBIDDEN_KKBOX_METHOD = 41

PATHS = {
    "telco": {
        "metrics": "outputs/metrics/telco_corrected/test/test_final_metrics.csv",
        "predictions": "outputs/metrics/telco_corrected/test/test_predictions.parquet",
        "raw": "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "xai_design": "outputs/xai/telco/design.json",
        "global_importance": "outputs/xai/telco/tables/global_importance.csv",
        "shap": "outputs/xai/telco/{model}/shap_test.npz",
        "lime": "outputs/xai/telco/{model}/lime_common.npz",
        "lime_conditions": "outputs/xai/telco/{model}/lime_conditions_run0.json",
        "agreement": "outputs/xai/telco/tables/agreement_local_shap_lime.csv",
        "stability": "outputs/xai/telco/tables/stability_local.csv",
        "cf_design": "outputs/cf/telco/design.json",
        "cf": "outputs/cf/telco/full/counterfactuals.csv",
        "cf_strict": "outputs/cf/telco/full/support_sensitivity/cf_strict_support.csv",
        "cf_enum": "outputs/cf/telco/full/enumeration_summary.csv",
    },
    "kkbox": {
        "metrics": "outputs/metrics/kkbox/test/metrics_february_all.csv",
        "metrics_seen": "outputs/metrics/kkbox/test/metrics_february_seen.csv",
        "metrics_unseen": "outputs/metrics/kkbox/test/metrics_february_unseen.csv",
        "predictions": "outputs/metrics/kkbox/test/test_predictions.parquet",
        "features": "data/samples/kkbox_model_primary.parquet",
        "xai_design": "outputs/xai/kkbox/design.json",
        "global_importance": "outputs/xai/kkbox/tables/global_importance.csv",
        "shap": "outputs/xai/kkbox/{model}/shap_main.npz",
        "lime": "outputs/xai/kkbox/{model}/lime_common.npz",
        "lime_fit": "outputs/xai/kkbox/tables/lime_local_fit.csv",
        "agreement": "outputs/xai/kkbox/tables/agreement_local_shap_lime.csv",
        "stability": "outputs/xai/kkbox/tables/stability_local.csv",
        "cf_manifest": "outputs/cf/kkbox/sample_manifest.csv",
        "cf": "outputs/cf/kkbox/full/counterfactuals.csv",
        "cf_enum": "outputs/cf/kkbox/enumeration/summary_approved.csv",
    },
}
KKBOX_TEST_COHORT = 201702


class ArtefactMissing(FileNotFoundError):
    """A saved artefact the dashboard needs is not present."""


def path(dataset: str, key: str, **fmt) -> Path:
    return ROOT / PATHS[dataset][key].format(**fmt)


def _need(p: Path) -> Path:
    if not p.exists():
        raise ArtefactMissing(f"Saved artefact not found: {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    return p


def _csv(p: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(_need(p), **kw)


def _json(p: Path):
    return json.loads(_need(p).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- 1. overview
def metrics(dataset: str, subset: str = "all") -> pd.DataFrame:
    """Saved final test metrics, one row per model (values exactly as stored)."""
    key = "metrics" if subset == "all" else f"metrics_{subset}"
    df = _csv(path(dataset, key))
    keep = ["model", "pr_auc", "roc_auc", "f1", "brier", "ece", "recall_top10", "precision_top10", "threshold",
            "mean_pred", "prevalence"]
    df = df[[c for c in keep if c in df.columns]].copy()
    if dataset == "telco" and "pr_auc_lo" in _csv(path(dataset, key), nrows=1).columns:
        ci = _csv(path(dataset, key))[["model", "pr_auc_lo", "pr_auc_hi"]]
        df = df.merge(ci, on="model", how="left")
    return df.reset_index(drop=True)


def thresholds(dataset: str) -> dict[str, float]:
    m = metrics(dataset)
    return dict(zip(m.model, m.threshold.astype(float)))


# --------------------------------------------------------------------------- 2. customer explorer
def predictions(dataset: str) -> pd.DataFrame:
    """Saved frozen test-cohort predictions in a common long-free layout:
    columns ``row`` (index used by every other artefact), ``customer``, ``y`` and ``p__<model>``."""
    df = pd.read_parquet(_need(path(dataset, "predictions")))
    if dataset == "telco":
        out = pd.DataFrame({"row": np.arange(len(df)), "customer": df["customerID"].astype(str), "y": df["y"]})
        for m in MODELS:
            out[f"p__{m}"] = df[f"p__{m}"].astype(float)       # calibrated where the model is calibrated (CatBoost)
        out["segment"] = "test"
    else:
        out = pd.DataFrame({"row": np.arange(len(df)), "customer": df["msno"].astype(str), "y": df["is_churn"]})
        for m in MODELS:
            out[f"p__{m}"] = df[f"p_{m}"].astype(float)
        out["segment"] = np.where(df["seen_in_development"], "seen", "unseen")
    return out


def short_id(dataset: str, customer: str) -> str:
    """KKBox user IDs are already hashed; shorten them for display."""
    return customer if dataset == "telco" else f"{customer[:10]}…"


def risk_band(p: float, threshold: float) -> str:
    return "Flagged as likely churner (p ≥ frozen threshold)" if p >= threshold else "Not flagged (p < frozen threshold)"


def feature_values(dataset: str) -> pd.DataFrame:
    """Feature values of the test cohort, indexed by ``row`` and in the explained feature order.
    Telco: from the raw file (joined by customerID); ChargesDeviation is derived with the project's formula.
    KKBox: the February 2017 rows of the approved model table (same row order as the saved predictions)."""
    feats = xai_design(dataset)["features"]
    pred = predictions(dataset)
    if dataset == "telco":
        raw = _csv(path("telco", "raw"))
        raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"].replace(" ", "0"), errors="coerce").fillna(0.0)
        raw["ChargesDeviation"] = raw["TotalCharges"] - raw["tenure"] * raw["MonthlyCharges"]
        df = pred[["row", "customer"]].merge(raw, left_on="customer", right_on="customerID", how="left")
        return df.set_index("row")[feats]
    df = pd.read_parquet(_need(path("kkbox", "features")), columns=["msno", "cohort"] + feats,
                         filters=[("cohort", "==", KKBOX_TEST_COHORT)]).reset_index(drop=True)
    if len(df) != len(pred) or not (df["msno"].to_numpy() == pred["customer"].to_numpy()).all():
        raise ArtefactMissing("KKBox February feature rows do not align with the saved predictions")
    df.index.name = "row"
    return df[feats]


# --------------------------------------------------------------------------- 3. explainability
def xai_design(dataset: str) -> dict:
    return _json(path(dataset, "xai_design"))


def global_shap(dataset: str, model: str, top: int = 10) -> pd.DataFrame:
    """Saved global mean |SHAP| on the churn-probability scale (KKBox: population-weighted), top features."""
    g = _csv(path(dataset, "global_importance"))
    col = "shap_p_raw" if dataset == "telco" else "shap_p"
    g = g[g.model == model][["feature", col]].rename(columns={col: "mean_abs_shap"})
    return g.sort_values("mean_abs_shap", ascending=False).head(top).reset_index(drop=True)


def local_rows(dataset: str) -> list[int]:
    """Test rows that have BOTH saved local SHAP and saved LIME explanations (the common set)."""
    d = xai_design(dataset)
    return list(d["common_test_rows"] if dataset == "telco" else d["common_rows_feb"])



def _feature_of_condition(cond: str, feats: list[str]) -> str | None:
    hits = [f for f in feats if re.search(rf"(^|[\s<>=]){re.escape(f)}($|[\s<>=])", cond)]
    return max(hits, key=len) if hits else None


def local_explanation(dataset: str, model: str, row: int) -> dict:
    """Saved SHAP and LIME (run 0) for one customer of the common set, plus local fit, agreement and stability."""
    feats = xai_design(dataset)["features"]
    common = local_rows(dataset)
    if row not in common:
        raise ArtefactMissing("No saved local SHAP/LIME explanation for this customer (not in the common set)")
    i = common.index(row)

    s = np.load(_need(path(dataset, "shap", model=model)))
    srows = list(s["rows"])
    if row not in srows:
        raise ArtefactMissing("No saved SHAP explanation for this customer")
    j = srows.index(row)
    # Churn-probability scale of the score shown in the dashboard: Telco scale 2 = p_cal (identical to p_raw for the
    # five uncalibrated models; CatBoost's Platt-calibrated probability), KKBox scale 0 = p (no KKBox calibration).
    k = 2 if dataset == "telco" else 0
    shap = pd.DataFrame({"feature": feats, "shap": s["values"][j, :, k]})
    base, pred = float(s["base"][j, k]), float(s["pred"][j, k])

    lz = np.load(_need(path(dataset, "lime", model=model)))
    lime = pd.DataFrame({"feature": feats, "lime_weight": lz["runs"][0, i, :]})
    r2 = float(lz["r2"][0, i])
    lime["condition"] = lime["feature"]
    if dataset == "telco":
        cp = path("telco", "lime_conditions", model=model)
        if cp.exists():
            conds = _json(cp)[i]
            m = {_feature_of_condition(c, feats): c for c in conds}
            lime["condition"] = [m.get(f, f) for f in feats]

    ag = _csv(path(dataset, "agreement"))
    ag = ag[(ag.model == model) & (ag.lime_variant == "LIME run 0")]
    ag = ag[ag.row == row] if dataset == "telco" else ag[ag.i == i]
    st = _csv(path(dataset, "stability"))
    st = st[(st.model == model) & (st[("cust" if dataset == "telco" else "i")] == i)]
    st = st[["source", "top5_overlap", "kendall_tau", "sign_stability_top5"]].reset_index(drop=True)
    return {"shap": shap, "base": base, "pred": pred, "lime": lime, "lime_r2": r2,
            "agreement": ag.iloc[0].to_dict() if len(ag) else None, "stability": st}


# --------------------------------------------------------------------------- 4. counterfactuals
def cf_customers(dataset: str) -> pd.DataFrame:
    """The saved counterfactual sample (100 customers per dataset)."""
    pred = predictions(dataset)
    if dataset == "telco":
        d = _json(path("telco", "cf_design"))
        rows = list(d["sample_test_rows"])
        out = pred.set_index("row").loc[rows, ["customer"]].reset_index()
        out["group"] = "month-to-month"
        return out
    m = _csv(path("kkbox", "cf_manifest"))
    return pd.DataFrame({"row": m.feb_row.astype(int), "customer": m.msno.astype(str),
                         "group": m.status.astype(str) + np.where(m.seen, " · seen", " · unseen")})


def cf_summary(dataset: str, model: str, config: str, row: int) -> dict | None:
    """Exact-enumeration summary for this customer (does any valid scenario exist? best achievable risk)."""
    e = _csv(path(dataset, "cf_enum"))
    key = "row" if dataset == "telco" else "feb_row"
    e = e[(e[key] == row) & (e.model == model) & (e.config == config)]
    return e.iloc[0].to_dict() if len(e) else None


def cf_scenarios(dataset: str, model: str, config: str, row: int) -> pd.DataFrame:
    """Distinct saved DiCE counterfactuals for one customer (pooled over the saved genetic seeds and random search),
    with recorded risk, feasibility and support. KKBox rows are ordered by observed set-up frequency (support), as
    recommended in the project's counterfactual report; any proposal mentioning payment method 41 is removed."""
    cf = _csv(path(dataset, "cf"))
    cf = cf[(cf.model == model) & (cf.config == config) & (cf.row == row)].copy()
    if cf.empty:
        return cf
    cf["search"] = cf["method"].astype(str) + np.where(cf["method"] == "genetic", " seed " + cf["seed"].astype(str), "")
    if dataset == "telco":
        st = _csv(path("telco", "cf_strict"))
        keys = ["model", "config", "method", "seed", "row", "cf_idx"]
        cf = cf.merge(st[keys + ["strict_support", "tenure"]], on=keys, how="left")
        cf["change"] = cf["new_values"].astype(str)
        agg = {"n_changed": "first", "p_cf": "first", "margin": "first", "feasible": "all", "minimal": "first",
               "valid_all_three": "first", "support_contract_tenure": "first", "strict_support": "first",
               "knn_ratio": "first", "d_monthly_charges": "first", "contract_changed": "first",
               "realistic_candidate": "first", "tenure": "first", "search": lambda s: ", ".join(sorted(set(s)))}
        out = cf.groupby("change", as_index=False).agg(agg)
        return out.sort_values(["n_changed", "p_cf"]).reset_index(drop=True)
    cf["change"] = cf["proposal"].astype(str)
    cf = cf[~cf["change"].str.contains(rf"last_payment_method={FORBIDDEN_KKBOX_METHOD}(?!\d)", regex=True)]
    agg = {"actionability": "first", "n_groups": "first", "p_cf": "first", "margin": "first", "feasible": "all",
           "minimal": "first", "valid_all_three": "first", "robust_all": "first", "support_setup": "first",
           "support_full": "first", "knn_ratio": "first", "search": lambda s: ", ".join(sorted(set(s)))}
    out = cf.groupby("change", as_index=False).agg(agg)
    return out.sort_values(["support_setup", "p_cf"], ascending=[False, True]).reset_index(drop=True)


KKBOX_NO_SOLUTION = {
    "cancelled": "The last transaction is a cancellation. It is immutable, so no action is permitted.",
    "no_space": "No supported alternative subscription set-up exists for this user (rule: ≥ 20 development users).",
    "no_valid": "Alternative set-ups exist, but none moves this model's risk below its frozen threshold.",
}


def kkbox_no_solution_reason(summary: dict) -> str | None:
    if summary is None or bool(summary.get("solution_exists")):
        return None
    if bool(summary.get("cancelled")):
        return KKBOX_NO_SOLUTION["cancelled"]
    if int(summary.get("n_space", 0)) == 0:
        return KKBOX_NO_SOLUTION["no_space"]
    return KKBOX_NO_SOLUTION["no_valid"]
