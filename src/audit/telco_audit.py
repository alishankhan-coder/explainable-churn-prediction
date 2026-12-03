"""IBM Telco read-only audit (Phase 0/1, Part D).

* Profiles the raw file and the existing processed train/test split.
* Re-executes the split logic of src/prepare_telco.py *in memory* and checks
  that it reproduces the saved CSVs exactly (nothing is written to data/).
* Screens for target leakage (ID columns, single-feature AUC, cross-split duplicates).
* Loads the six existing saved models and recomputes the metrics in
  outputs/telco_model_metrics.csv WITHOUT retraining or overwriting anything.

Output: outputs/reports/audit_data/telco_audit.json
Run:    python -m src.audit.telco_audit
"""
from __future__ import annotations

import io
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.utils.paths import AUDIT_DIR, OUTPUTS_DIR, PROCESSED_DIR, TELCO_RAW, ensure_dirs

SEED = 42


def profile(df: pd.DataFrame, target="Churn") -> dict:
    obj = df.select_dtypes(include=["object", "string", "str"]).columns
    blanks = {c: int((df[c].astype(str).str.strip() == "").sum()) for c in obj}
    y = df[target]
    pos = (y == "Yes").sum() if y.dtype != "int64" else int(y.sum())
    return {"rows": len(df), "columns": df.shape[1], "features": df.shape[1] - 1 - int("customerID" in df),
            "nulls": int(df.isna().sum().sum()), "blank_strings": {k: v for k, v in blanks.items() if v},
            "duplicate_rows": int(df.duplicated().sum()),
            "duplicate_rows_excluding_id": int(df.drop(columns=[c for c in ["customerID"] if c in df]).duplicated().sum()),
            "positives": int(pos), "churn_rate": round(float(pos / len(df)), 5),
            "imbalance_ratio_neg_per_pos": round(float((len(df) - pos) / pos), 3)}


def reproduce_split(raw: pd.DataFrame):
    """Exact copy of the logic in src/prepare_telco.py (kept unchanged), run in memory."""
    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df = df.drop_duplicates(subset=["customerID"]).drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["Churn"])
    rt = lambda d: pd.read_csv(io.StringIO(d.to_csv(index=False)))  # same CSV round-trip as saved files
    return rt(tr), rt(te)


def single_feature_auc(df: pd.DataFrame, y: pd.Series) -> dict:
    out = {}
    for c in df.columns:
        x = df[c]
        if x.dtype.kind in "if":
            s = x.astype(float)
        else:  # in-sample category churn rate: an optimistic screening score, fine for leakage detection
            s = x.map(y.groupby(x).mean())
        a = roc_auc_score(y, s)
        out[c] = round(float(max(a, 1 - a)), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def main():
    ensure_dirs()
    res = {}
    raw = pd.read_csv(TELCO_RAW)
    res["raw"] = profile(raw)
    res["raw"]["dtypes"] = raw.dtypes.astype(str).to_dict()
    res["raw"]["duplicate_customerID"] = int(raw.customerID.duplicated().sum())
    tc_blank = raw.TotalCharges.astype(str).str.strip() == ""
    res["raw"]["TotalCharges_blank_tenure_values"] = sorted(raw.loc[tc_blank, "tenure"].unique().tolist())
    res["raw"]["category_levels"] = {c: sorted(raw[c].unique().tolist()) for c in raw.columns
                                     if raw[c].dtype.kind not in "if" and c not in ["customerID", "TotalCharges"]}

    train = pd.read_csv(PROCESSED_DIR / "telco_train.csv")
    test = pd.read_csv(PROCESSED_DIR / "telco_test.csv")
    res["train"], res["test"] = profile(train), profile(test)
    res["processed_columns"] = train.columns.tolist()
    res["customerID_in_processed"] = "customerID" in train.columns

    # reproducibility
    rtr, rte = reproduce_split(raw)
    res["split_reproducible"] = {"train_identical": bool(rtr.equals(train)), "test_identical": bool(rte.equals(test))}

    # cross-split duplicates (identical feature vectors in train and test)
    feats = [c for c in train.columns if c != "Churn"]
    key = lambda d: pd.util.hash_pandas_object(d[feats], index=False)
    tr_keys = set(key(train))
    te_dup = key(test).isin(tr_keys)
    res["test_rows_with_identical_features_in_train"] = int(te_dup.sum())
    merged = test[te_dup.values].merge(train, on=feats, suffixes=("_test", "_train"))
    res["cross_split_duplicate_label_conflicts"] = int((merged.Churn_test != merged.Churn_train).sum())

    # leakage screening
    y = train.Churn
    res["single_feature_auc_train"] = single_feature_auc(train[feats], y)
    implied = train.tenure * train.MonthlyCharges
    res["TotalCharges_vs_tenure_x_monthly_corr"] = round(float(np.corrcoef(train.TotalCharges, implied)[0, 1]), 4)
    res["numeric_correlations_train"] = train[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]].corr().round(3).to_dict()
    res["churn_rate_by_group_train"] = {c: train.groupby(c).Churn.mean().round(4).to_dict()
                                        for c in ["gender", "SeniorCitizen", "Contract", "InternetService", "PaymentMethod"]}

    # existing models: reload + recompute metrics (no retraining, no overwrite)
    Xte, yte = test.drop(columns="Churn"), test.Churn
    existing = pd.read_csv(OUTPUTS_DIR / "telco_model_metrics.csv").set_index("model")
    models = {}
    for p in sorted(OUTPUTS_DIR.glob("*_telco.joblib")):
        name = p.name.replace("_telco.joblib", "")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pipe = joblib.load(p)
            prob = pipe.predict_proba(Xte)[:, 1]
        est = pipe.named_steps["model"]
        k = int(np.ceil(0.10 * len(prob)))
        top = np.argsort(prob)[-k:]
        recomputed = {"roc_auc": roc_auc_score(yte, prob), "pr_auc": average_precision_score(yte, prob),
                      "f1_at_0_5": f1_score(yte, (prob >= .5).astype(int)), "brier_score": brier_score_loss(yte, prob),
                      "recall_top_10pct": float(yte.iloc[top].sum() / yte.sum())}
        diff = max(abs(recomputed[m] - existing.loc[name, m]) for m in recomputed)
        params = est.get_params() if hasattr(est, "get_params") else {}
        cw = params.get("class_weight", params.get("scale_pos_weight", params.get("auto_class_weights")))
        models[name] = {"file_bytes": p.stat().st_size, "estimator": type(est).__name__,
                        "class_weighting": str(cw), "metrics_recomputed": {m: round(v, 5) for m, v in recomputed.items()},
                        "max_abs_diff_vs_saved_metrics": float(diff),
                        "positives_in_top10pct": int(yte.iloc[top].sum()), "top10pct_size": k,
                        "mean_predicted_prob_test": round(float(prob.mean()), 4),
                        "load_warnings": sorted({str(x.message)[:150] for x in w})}
    res["existing_models"] = models
    res["existing_profit_column_values"] = existing["estimated_top10_profit_assumptions"].unique().tolist()
    (AUDIT_DIR / "telco_audit.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
