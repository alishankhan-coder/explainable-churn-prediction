"""Corrected Telco modelling, FINAL TEST stage (Step 5, approved 2026-11-12). Run the stages in order:

  freeze   Record the six final configurations (variant, features, preprocessing, hyperparameters,
           calibration, thresholds, profit assumptions, seeds, bootstrap protocol) in
           frozen_configuration.json and frozen_calibrators.joblib, plus a SHA-256 of both. Thresholds and
           the CatBoost Platt calibrator come from the TRAINING-ONLY out-of-fold predictions saved in the
           validation stage (5-fold CV on the 4,507-row training split); no validation or test label is used.
           Refuses to overwrite an existing freeze.
  refit    Refit the six frozen configurations on training + validation (5,634 rows) with the frozen
           hyperparameters. Saved under outputs/models/telco_corrected/final/ (new files only).
  test     ONE-TIME scoring of the test set. Verifies the freeze hashes first and refuses to run twice.
           Writes predictions; all metrics, CIs and figures are computed from the saved predictions.
  report   Metrics, paired bootstrap CIs, confusion matrices, profit scenario, tables (no model fitting,
           re-runnable; reads the saved test predictions).

Usage: python -m src.telco_corrected.run_test --stage freeze|refit|test|report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.telco_corrected import config as C
from src.telco_corrected import data as D
from src.telco_corrected import metrics as M
from src.telco_corrected.pipelines import build_pipeline
from src.telco_corrected.run_validation import EVAL_DIR, key

FINAL_MODELS = C.OUT_MODELS / "final"
TEST_DIR = C.OUT_METRICS / "test"
FROZEN = C.OUT_METRICS / "frozen_configuration.json"
FROZEN_CAL = C.OUT_METRICS / "frozen_calibrators.joblib"
FROZEN_HASH = C.OUT_METRICS / "frozen_configuration.sha256"
TEST_PRED = TEST_DIR / "test_predictions.parquet"
REFERENCE_MODEL = "catboost"     # pre-specified comparator = best validation model (not chosen on test)
TIMING_REPEATS = 3


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_file(m, variant, strategy):
    return FINAL_MODELS / f"{m}__{variant}__{strategy}__seed{C.SEED}__trainval.joblib"


# --------------------------------------------------------------------------- freeze
def freeze():
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN.name} already exists; the configuration is frozen and is not rewritten.")
    dec = json.loads((C.OUT_METRICS / "decision_final.json").read_text())
    var = dec["variant"]
    cats, nums = D.feature_columns(var)
    models, cals = {}, {}
    train, _ = _train_val()
    _, ytr = D.make_xy(train, var)
    for m in C.MODELS:
        d = dec["per_model"][m]
        k = key(m, var, d["strategy"])
        saved = joblib.load(C.OUT_MODELS / f"{k}__seed{C.SEED}.joblib")
        oof = saved["oof_train"]
        assert len(oof) == len(ytr) and saved["fitted_on"].startswith("training split only")
        cal = saved["calibrators"][d["calibration"]]
        # the calibrator must be reproducible from the training-only OOF predictions
        refit_cal = M.Calibrator(d["calibration"]).fit(oof, ytr)
        assert np.allclose(refit_cal.transform(oof), cal.transform(oof))
        thr = M.best_f1_threshold(ytr, cal.transform(oof))
        val_thr = {r["calibration"]: r["threshold"] for r in json.loads((EVAL_DIR / f"{k}.json").read_text())}
        assert abs(thr - val_thr[d["calibration"]]) < 1e-12, "threshold differs from the validation stage"
        entry = {"strategy": d["strategy"], "calibration": d["calibration"], "hyperparameters": d["params"],
                 "threshold": thr, "threshold_objective": "max F1 on calibrated training-only OOF predictions",
                 "oof_rows": int(len(oof)), "oof_pr_auc": float(M.average_precision_score(ytr, cal.transform(oof)))}
        if d["calibration"] == "sigmoid":
            lr = cal.model_
            entry["platt"] = {"coef_on_logit": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}
        models[m] = entry
        cals[m] = cal
    frozen = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "status": "Frozen before any final-test scoring. Must not change after test results are seen.",
        "variant": var, "categorical_features": cats, "numeric_features": nums,
        "feature_note": "ChargesDeviation = TotalCharges - tenure * MonthlyCharges (row-wise, no fitted statistic); "
                        "SeniorCitizen treated as categorical",
        "preprocessing": "Pipeline: OrdinalEncoder fitted in fit() -> model adapter (one-hot + scaling for LR; "
                         "one-hot for DT/XGBoost/LightGBM; native categoricals for CatBoost and EBM). "
                         "No resampling, no class weights (strategy 'none' for all six).",
        "training_data": "training + validation splits (5,634 rows); test rows never used for fitting, "
                         "preprocessing, calibration or thresholds",
        "calibration_and_threshold_source": "training-only out-of-fold predictions saved in the validation stage "
                                            "(StratifiedKFold(5, shuffle, seed 42) on the 4,507-row training split). "
                                            "Calibrators and thresholds are applied unchanged to the refitted models.",
        "models": models, "seed": C.SEED, "top_pct": C.TOP_PCT, "calibration_bins": C.CAL_BINS,
        "profit_defaults": C.PROFIT_DEFAULTS, "profit_grid": C.PROFIT_GRID,
        "bootstrap": {"n_boot": C.N_BOOT, "seed": C.SEED, "type": "percentile; rows resampled with replacement; "
                      "the same resampled rows are used for every model (paired)"},
        "reference_model_for_paired_comparisons": REFERENCE_MODEL,
        "reference_reason": "highest validation PR-AUC point estimate (pre-specified; not chosen on test)",
        "metrics": ["roc_auc", "pr_auc", "f1", "precision", "recall", "recall_top10", "precision_top10",
                    "brier", "ece", "confusion_matrix", "ev_top", "ev_random_expected", "label_value_top"],
    }
    C.OUT_METRICS.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(frozen, indent=2))
    joblib.dump(cals, FROZEN_CAL)
    FROZEN_HASH.write_text(f"{sha256(FROZEN)}  {FROZEN.name}\n{sha256(FROZEN_CAL)}  {FROZEN_CAL.name}\n")
    print(json.dumps({m: {k_: v for k_, v in e.items() if k_ != "hyperparameters"} for m, e in models.items()},
                     indent=2))


def verify_freeze() -> dict:
    lines = dict(reversed(line.split("  ")) for line in FROZEN_HASH.read_text().splitlines())
    for p in (FROZEN, FROZEN_CAL):
        if sha256(p) != lines[p.name]:
            raise SystemExit(f"{p.name} changed after freezing")
    return json.loads(FROZEN.read_text())


def _train_val():
    s = D.load_splits(verify_legacy=True)
    return s["train"], s["val"]


# --------------------------------------------------------------------------- refit (train + val)
def refit():
    fz = verify_freeze()
    train, val = _train_val()
    trval = pd.concat([train, val], ignore_index=True)
    X, y = D.make_xy(trval, fz["variant"])
    cats, nums = fz["categorical_features"], fz["numeric_features"]
    FINAL_MODELS.mkdir(parents=True, exist_ok=True)
    rows = []
    for m, e in fz["models"].items():
        out = model_file(m, fz["variant"], e["strategy"])
        if out.exists():
            raise SystemExit(f"{out.name} exists; not overwritten")
        fits = []
        for _ in range(TIMING_REPEATS):
            pipe = build_pipeline(m, e["strategy"], e["hyperparameters"], cats, nums, C.SEED)
            t0 = time.perf_counter()
            pipe.fit(X, y)
            fits.append(time.perf_counter() - t0)
        joblib.dump({"pipeline": pipe, "model": m, "variant": fz["variant"], "strategy": e["strategy"],
                     "hyperparameters": e["hyperparameters"], "seed": C.SEED,
                     "fitted_on": f"training + validation splits ({len(X)} rows)",
                     "frozen_configuration_sha256": sha256(FROZEN)}, out)
        rows.append({"model": m, "rows": len(X), "fit_seconds_median": round(float(np.median(fits)), 3),
                     "fit_seconds_all": [round(f, 3) for f in fits], "threads": 1})
        print(rows[-1], flush=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TEST_DIR / "refit_timing.csv", index=False)


# --------------------------------------------------------------------------- one-time test scoring
def score_test():
    fz = verify_freeze()
    if TEST_PRED.exists():
        raise SystemExit("The test set has already been scored once; predictions exist. Not re-scoring.")
    cals = joblib.load(FROZEN_CAL)
    splits = D.load_splits(verify_legacy=True)
    test = splits["test"]
    overlap = set(test.customerID) & (set(splits["train"].customerID) | set(splits["val"].customerID))
    Xte, yte = D.make_xy(test, fz["variant"])
    out = {"customerID": test.customerID.to_numpy(), "y": yte.to_numpy(),
           "MonthlyCharges": test.MonthlyCharges.to_numpy()}
    timing = []
    for m, e in fz["models"].items():
        pipe = joblib.load(model_file(m, fz["variant"], e["strategy"]))["pipeline"]
        ts = []
        for _ in range(TIMING_REPEATS):
            t0 = time.perf_counter()
            raw = pipe.predict_proba(Xte)[:, 1]
            ts.append(time.perf_counter() - t0)
        out[f"raw__{m}"] = raw
        out[f"p__{m}"] = cals[m].transform(raw)
        timing.append({"model": m, "predict_ms_per_1000_median": round(float(np.median(ts)) / len(Xte) * 1e6, 3)})
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_parquet(TEST_PRED, index=False)
    pd.DataFrame(timing).to_csv(TEST_DIR / "test_predict_timing.csv", index=False)
    log = {"scored_at": datetime.now().isoformat(timespec="seconds"), "test_rows": len(test),
           "test_churners": int(yte.sum()), "frozen_configuration_sha256": sha256(FROZEN),
           "customer_overlap_with_train_val": len(overlap),
           "note": "single scoring run of the final corrected models; earlier provisional legacy models scored this "
                   "test set on 2026-11-08 (separate, superseded evaluation)"}
    (TEST_DIR / "test_scoring_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


# --------------------------------------------------------------------------- metrics from saved predictions
def metric_set(y, p, thr, value, d):
    yhat = (p >= thr).astype(int)
    r = M.evaluate(y, p, thr, C.TOP_PCT, C.CAL_BINS)
    r["precision"] = precision_score(y, yhat, zero_division=0)
    r["recall"] = recall_score(y, yhat, zero_division=0)
    ev = M.expected_value_top(p, value, d["offer_success_rate"], d["offer_cost"], d["target_pct"])
    lv = M.label_value_top(y, p, value, d["offer_success_rate"], d["offer_cost"], d["target_pct"])
    r.update({"ev_top": ev["ev_top"], "ev_random_expected": ev["ev_random_expected"],
              "ev_uplift_vs_random": ev["ev_uplift_vs_random"], "label_value_top": lv["value_top"],
              "label_value_random_expected": lv["value_random_expected"]})
    return r


BOOT_METRICS = ["roc_auc", "pr_auc", "f1", "precision", "recall", "recall_top10", "precision_top10", "brier", "ece",
                "ev_top", "ev_uplift_vs_random", "label_value_top"]


def report():
    fz = verify_freeze()
    P = pd.read_parquet(TEST_PRED)
    y = P.y.to_numpy()
    d = fz["profit_defaults"]
    value = M.customer_value(P.MonthlyCharges, d["horizon_months"])
    models = list(fz["models"])
    thr = {m: fz["models"][m]["threshold"] for m in models}
    point = {m: metric_set(y, P[f"p__{m}"].to_numpy(), thr[m], value, d) for m in models}
    # paired bootstrap: identical row resamples for every model
    rng = np.random.default_rng(fz["bootstrap"]["seed"])
    boot = {m: {k: [] for k in BOOT_METRICS} for m in models}
    n_used = 0
    for _ in range(fz["bootstrap"]["n_boot"]):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        n_used += 1
        for m in models:
            r = metric_set(y[i], P[f"p__{m}"].to_numpy()[i], thr[m], value[i], d)
            for k in BOOT_METRICS:
                boot[m][k].append(r[k])
    rows = []
    for m in models:
        r = {"model": m, "calibration": fz["models"][m]["calibration"], **point[m]}
        for k in BOOT_METRICS:
            r[f"{k}_lo"], r[f"{k}_hi"] = np.percentile(boot[m][k], [2.5, 97.5])
        tn, fp, fn, tp = confusion_matrix(y, (P[f"p__{m}"] >= thr[m]).astype(int)).ravel()
        r.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp, "n_boot_used": n_used})
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(TEST_DIR / "test_final_metrics.csv", index=False)
    # paired differences vs the pre-specified reference (model minus reference)
    ref = REFERENCE_MODEL
    diffs = []
    for m in models:
        if m == ref:
            continue
        for k in ("pr_auc", "roc_auc", "brier", "f1", "recall_top10"):
            dd = np.array(boot[m][k]) - np.array(boot[ref][k])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            diffs.append({"model": m, "reference": ref, "metric": k,
                          "diff_model_minus_reference": point[m][k] - point[ref][k], "lo": lo, "hi": hi,
                          "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    pd.DataFrame(diffs).to_csv(TEST_DIR / "test_paired_vs_reference.csv", index=False)
    # validation vs test (shift check; descriptive)
    val = pd.read_csv(C.OUT_METRICS / "validation_final_configurations.csv").set_index("model")
    vt = pd.DataFrame([{"model": m, **{f"{k}_val": val.loc[m, k] for k in ("roc_auc", "pr_auc", "f1", "brier",
                                                                           "recall_top10", "mean_pred")},
                        **{f"{k}_test": point[m][k] for k in ("roc_auc", "pr_auc", "f1", "brier",
                                                              "recall_top10", "mean_pred")}} for m in models])
    vt.to_csv(TEST_DIR / "validation_vs_test.csv", index=False)
    # profit grid on test (descriptive only; defaults were frozen beforehand, nothing is selected from this)
    grid = []
    for m in models:
        p = P[f"p__{m}"].to_numpy()
        for c in fz["profit_grid"]["offer_cost"]:
            for s_ in fz["profit_grid"]["offer_success_rate"]:
                for h in fz["profit_grid"]["horizon_months"]:
                    for q in fz["profit_grid"]["target_pct"]:
                        v = M.customer_value(P.MonthlyCharges, h)
                        ev = M.expected_value_top(p, v, s_, c, q)
                        lv = M.label_value_top(y, p, v, s_, c, q)
                        grid.append({"model": m, "offer_cost": c, "offer_success_rate": s_, "horizon_months": h,
                                     "target_pct": q, **ev, "label_value_top": lv["value_top"],
                                     "label_value_random_expected": lv["value_random_expected"]})
    pd.DataFrame(grid).to_csv(TEST_DIR / "test_profit_sensitivity.csv", index=False)
    # calibration-curve table
    cc = []
    for m in models:
        for b, mp, obs, n in M.calibration_curve(y, P[f"p__{m}"], C.CAL_BINS):
            cc.append({"model": m, "bin": int(b), "mean_pred": mp, "observed_rate": obs, "n": int(n)})
    pd.DataFrame(cc).to_csv(TEST_DIR / "test_calibration_curves.csv", index=False)
    cols = ["model", "roc_auc", "pr_auc", "pr_auc_lo", "pr_auc_hi", "f1", "precision", "recall", "recall_top10",
            "brier", "ece", "mean_pred", "tp", "fp", "fn", "tn", "ev_top", "label_value_top"]
    print(res[cols].round(4).to_string(index=False))
    print(pd.DataFrame(diffs).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["freeze", "refit", "test", "report"])
    a = ap.parse_args()
    {"freeze": freeze, "refit": refit, "test": score_test, "report": report}[a.stage]()


if __name__ == "__main__":
    main()
