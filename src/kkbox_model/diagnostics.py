"""Descriptive diagnostics of the CV -> December (and, after the single test run, February) shift.

Segment = active auto-renew subscriber (last transaction auto-renew and not a cancellation) vs everyone else.
Reports churn rate per cohort/segment and, for scored cohorts, the reference model's PR-AUC/ROC-AUC per segment.
Purely descriptive: nothing here feeds back into any model, threshold or calibration choice.

Usage: python -m src.kkbox_model.diagnostics [--with-test]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.kkbox_model import config as C
from src.kkbox_model import data as D

OUT = C.OUT_METRICS / "diagnostics"


def segment(df: pd.DataFrame) -> pd.Series:
    return np.where((df.last_is_auto_renew == 1) & (df.last_txn_is_cancel == 0), "auto_renew_active", "other")


def main():
    with_test = "--with-test" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    roles = ["tuning_train", "refit_only", "validation"] + (["test"] if with_test else [])
    d = D.load("primary", roles).copy()
    d["segment"] = segment(d)
    rates = (d.groupby(["cohort", "segment"]).is_churn.agg(n="size", churn_rate="mean").reset_index())
    rates["share_of_cohort"] = rates.n / rates.groupby("cohort").n.transform("sum")
    churners = d[d.is_churn == 1].groupby(["cohort", "segment"]).size().rename("churners").reset_index()
    rates = rates.merge(churners, on=["cohort", "segment"], how="left")
    rates["share_of_churners"] = rates.churners / rates.groupby("cohort").churners.transform("sum")
    rates.to_csv(OUT / "segment_churn_rates.csv", index=False)
    print(rates.round(4).to_string(index=False))
    a = d[d.segment == "auto_renew_active"]
    pm = (a.groupby(["last_payment_method", "cohort"]).is_churn.agg(n="size", churn_rate="mean").reset_index())
    pm.to_csv(OUT / "auto_renew_churn_by_payment_method.csv", index=False)
    big = pm.groupby("last_payment_method").n.transform("sum") > 2000
    print((pm[big].pivot(index="last_payment_method", columns="cohort", values="churn_rate") * 100).round(2))

    ref = __import__("json").loads((C.OUT_METRICS / "validation" / "reference_model.json").read_text())["reference_model"]
    scored = [("december", C.OUT_METRICS / "validation" / "validation_predictions.parquet", "validation")]
    if with_test:
        scored.append(("february", C.OUT_METRICS / "test" / "test_predictions.parquet", "test"))
    rows = []
    for name, f, role in scored:
        p = pd.read_parquet(f)
        x = D.load("primary", role).reset_index(drop=True)
        if not (x.msno.values == p.msno.values).all():
            raise RuntimeError(f"row order mismatch for {name}")
        seg = segment(x)
        y = x.is_churn.astype(int).to_numpy()
        for s in ["all", "auto_renew_active", "other"]:
            m = np.ones(len(y), bool) if s == "all" else seg == s
            for model in C.MODELS:
                pm = p[f"p_{model}"].to_numpy()[m]
                rows.append({"set": name, "segment": s, "model": model, "n": int(m.sum()), "prevalence": y[m].mean(),
                             "pr_auc": average_precision_score(y[m], pm), "roc_auc": roc_auc_score(y[m], pm),
                             "mean_pred": pm.mean(), "is_reference": model == ref})
    perf = pd.DataFrame(rows)
    perf.to_csv(OUT / "segment_performance.csv", index=False)
    print(perf[perf.is_reference].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
