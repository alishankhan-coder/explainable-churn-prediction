"""Corrected Telco modelling, validation stage only (Step 5). The FINAL TEST SET IS NEVER SCORED HERE.

Stages (each resumable; results are checkpointed per study / configuration):
  tune1      Optuna tuning, 6 models x 2 variants, strategy 'none'
  eval1      OOF + calibration + validation metrics for the tune1 configurations
  variant    apply the pre-registered variant rule (config.DECISION_RULES['variant'])
  tune2      Optuna tuning on the selected variant, strategies 'balanced' and 'smotenc'
  eval2      as eval1 for the tune2 configurations
  final      imbalance + calibration decisions, best model, CIs, profit scenario, tables, figures
Usage: python -m src.telco_corrected.run_validation --stage tune1 [--models catboost ebm]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

from src.telco_corrected import config as C
from src.telco_corrected import data as D
from src.telco_corrected import metrics as M
from src.telco_corrected.pipelines import build_pipeline, suggest

STUDY_DIR = C.OUT_METRICS / "studies"
EVAL_DIR = C.OUT_METRICS / "evaluations"
CV_JOBS = 5


def key(model, variant, strategy):
    return f"{model}__{variant}__{strategy}"


def cv_splitter():
    return StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)


def train_val():
    """Only the training and validation frames leave this function; the test frame is used solely
    for the split check and the ID manifest."""
    splits = D.load_splits(verify_legacy=True)
    C.OUT_METRICS.mkdir(parents=True, exist_ok=True)
    man = C.OUT_METRICS / "telco_split_manifest.csv"
    if not man.exists():
        D.split_manifest(splits).to_csv(man, index=False)
        summary = {k: {"rows": len(v), "churn": int(v.Churn.sum()), "prevalence": round(v.Churn.mean(), 5),
                       "share_of_total": round(len(v) / sum(len(s) for s in splits.values()), 4)}
                   for k, v in splits.items()}
        (C.OUT_METRICS / "telco_split_summary.json").write_text(json.dumps(summary, indent=2))
    return splits["train"], splits["val"]


# --------------------------------------------------------------------------- tuning
def tune(model, variant, strategy, train):
    out = STUDY_DIR / f"{key(model, variant, strategy)}.json"
    if out.exists():
        print(f"skip (done) {out.name}", flush=True)
        return json.loads(out.read_text())
    X, y = D.make_xy(train, variant)
    cats, nums = D.feature_columns(variant)
    cv = cv_splitter()

    def objective(trial):
        pipe = build_pipeline(model, strategy, suggest(trial, model), cats, nums, C.SEED)
        return float(np.mean(cross_val_score(pipe, X, y, cv=cv, scoring="average_precision", n_jobs=CV_JOBS)))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    t0 = time.time()
    study.optimize(objective, n_trials=C.N_TRIALS)
    res = {"model": model, "variant": variant, "strategy": strategy, "n_trials": C.N_TRIALS,
           "cv": f"StratifiedKFold({C.CV_FOLDS}, shuffle, seed {C.SEED}) on training split",
           "objective": "mean CV PR-AUC (average precision)", "best_value": study.best_value,
           "best_params": study.best_params, "seconds": round(time.time() - t0, 1),
           "trials": [{"number": t.number, "value": t.value, "params": t.params,
                       "seconds": t.duration.total_seconds()} for t in study.trials]}
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"tuned {out.name}: CV PR-AUC {study.best_value:.4f} in {res['seconds']} s", flush=True)
    return res


# --------------------------------------------------------------------------- evaluation (validation only)
def evaluate_config(model, variant, strategy, train, val):
    k = key(model, variant, strategy)
    out = EVAL_DIR / f"{k}.json"
    if out.exists():
        return json.loads(out.read_text())
    params = json.loads((STUDY_DIR / f"{k}.json").read_text())["best_params"]
    Xtr, ytr = D.make_xy(train, variant)
    Xva, yva = D.make_xy(val, variant)
    cats, nums = D.feature_columns(variant)
    pipe = build_pipeline(model, strategy, params, cats, nums, C.SEED)
    oof = cross_val_predict(pipe, Xtr, ytr, cv=cv_splitter(), method="predict_proba", n_jobs=CV_JOBS)[:, 1]
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    raw = pipe.predict_proba(Xva)[:, 1]
    pred_s = time.perf_counter() - t0
    value = M.customer_value(val["MonthlyCharges"], C.PROFIT_DEFAULTS["horizon_months"])
    rows, cals, preds = [], {}, {}
    for cm in C.CALIBRATIONS:
        cal = M.Calibrator(cm).fit(oof, ytr)
        p_val, p_oof = cal.transform(raw), cal.transform(oof)
        thr = M.best_f1_threshold(ytr, p_oof)
        r = {"key": k, "model": model, "variant": variant, "strategy": strategy, "calibration": cm,
             **M.evaluate(yva, p_val, thr, C.TOP_PCT, C.CAL_BINS),
             "oof_pr_auc": float(M.average_precision_score(ytr, p_oof)),
             "fit_seconds": round(fit_s, 3), "predict_ms_per_1000": round(1000 * pred_s / len(Xva) * 1000, 3)}
        ev = M.expected_value_top(p_val, value, C.PROFIT_DEFAULTS["offer_success_rate"],
                                  C.PROFIT_DEFAULTS["offer_cost"], C.PROFIT_DEFAULTS["target_pct"])
        lv = M.label_value_top(yva, p_val, value, C.PROFIT_DEFAULTS["offer_success_rate"],
                               C.PROFIT_DEFAULTS["offer_cost"], C.PROFIT_DEFAULTS["target_pct"])
        r.update({f"ev_{a}": b for a, b in ev.items()})
        r.update({f"labelval_{a}": b for a, b in lv.items() if a != "k"})
        rows.append(r)
        cals[cm] = cal
        preds[cm] = p_val
    C.OUT_MODELS.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "calibrators": cals, "params": params, "oof_train": oof,
                 "seed": C.SEED, "fitted_on": "training split only (64%)", "variant": variant,
                 "strategy": strategy, "model": model},
                C.OUT_MODELS / f"{model}__{variant}__{strategy}__seed{C.SEED}.joblib")
    pd.DataFrame({"customerID": val["customerID"], "y": yva, **{f"p_{cm}": preds[cm] for cm in preds}}).to_parquet(
        EVAL_DIR / f"{k}__val_predictions.parquet", index=False)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"evaluated {k}: val PR-AUC (uncal) {rows[0]['pr_auc']:.4f}, fit {fit_s:.1f} s", flush=True)
    return rows


def val_preds(k):
    return pd.read_parquet(EVAL_DIR / f"{k}__val_predictions.parquet")


# --------------------------------------------------------------------------- decisions
def decide_variant():
    pa, pb = [], []
    for m in C.MODELS:
        a, b = val_preds(key(m, "A_TotalCharges", "none")), val_preds(key(m, "B_ChargesDeviation", "none"))
        assert (a.customerID == b.customerID).all()
        y = a.y.to_numpy()
        pa.append(a.p_none.to_numpy())
        pb.append(b.p_none.to_numpy())
    d_pr = M.paired_bootstrap_diff(y, pa, pb, M.average_precision_score, C.N_BOOT, C.SEED)
    d_br = M.paired_bootstrap_diff(y, pa, pb, M.brier_score_loss, C.N_BOOT, C.SEED)
    d_roc = M.paired_bootstrap_diff(y, pa, pb, M.roc_auc_score, C.N_BOOT, C.SEED)
    if d_pr[1] > 0:
        choice, reason = "B_ChargesDeviation", "CI of mean PR-AUC difference (B - A) is above 0"
    elif d_pr[2] < 0:
        choice, reason = "A_TotalCharges", "CI of mean PR-AUC difference (B - A) is below 0"
    elif d_br[0] <= 0.002:
        choice, reason = ("B_ChargesDeviation", "PR-AUC difference CI includes 0 (no performance evidence either "
                          "way); B chosen for lower collinearity, Brier not worse by more than 0.002")
    else:
        choice, reason = "A_TotalCharges", "PR-AUC CI includes 0 but B's Brier is worse by more than 0.002"
    dec = {"rule": C.DECISION_RULES["variant"], "choice": choice, "reason": reason,
           "mean_diff_B_minus_A": {"pr_auc": d_pr, "brier": d_br, "roc_auc": d_roc},
           "note": "tuples are (point estimate, 2.5%, 97.5%) over 1000 paired bootstrap resamples of validation rows"}
    (C.OUT_METRICS / "decision_variant.json").write_text(json.dumps(dec, indent=2))
    print(json.dumps(dec, indent=2), flush=True)
    return choice


def selected_variant():
    return json.loads((C.OUT_METRICS / "decision_variant.json").read_text())["choice"]


ORDER_STRAT = {"none": 0, "balanced": 1, "smotenc": 2}
ORDER_CAL = {"none": 0, "sigmoid": 1, "isotonic": 2}


def pick(df, metric, higher_better, tie, order, col):
    best = df[metric].max() if higher_better else df[metric].min()
    ok = df[(df[metric] >= best - tie)] if higher_better else df[(df[metric] <= best + tie)]
    return ok.assign(_o=ok[col].map(order)).sort_values("_o").iloc[0]


def final(train, val):
    allrows = pd.DataFrame([r for f in sorted(EVAL_DIR.glob("*.json")) for r in json.loads(f.read_text())])
    allrows.to_csv(C.OUT_METRICS / "validation_all_configurations.csv", index=False)
    var = selected_variant()
    decisions, finals = {}, []
    for m in C.MODELS:
        unc = allrows[(allrows.model == m) & (allrows.variant == var) & (allrows.calibration == "none")]
        s = pick(unc, "pr_auc", True, 0.005, ORDER_STRAT, "strategy")
        cand = allrows[(allrows.model == m) & (allrows.variant == var) & (allrows.strategy == s.strategy)]
        c = pick(cand, "brier", False, 0.001, ORDER_CAL, "calibration")
        decisions[m] = {"strategy": s.strategy, "calibration": c.calibration,
                        "val_pr_auc_by_strategy": unc.set_index("strategy").pr_auc.round(4).to_dict(),
                        "val_brier_by_calibration": cand.set_index("calibration").brier.round(5).to_dict(),
                        "params": json.loads((STUDY_DIR / f"{key(m, var, s.strategy)}.json").read_text())["best_params"]}
        finals.append(c)
    fin = pd.DataFrame(finals).reset_index(drop=True)
    # bootstrap CIs on validation for the final configurations
    for i, r in fin.iterrows():
        p = val_preds(r.key)
        y, pc = p.y.to_numpy(), p[f"p_{r.calibration}"].to_numpy()
        for name, fn in (("pr_auc", M.average_precision_score), ("roc_auc", M.roc_auc_score),
                         ("brier", M.brier_score_loss)):
            lo, hi = M.bootstrap_ci(y, pc, fn, C.N_BOOT, C.SEED)
            fin.loc[i, f"{name}_lo"], fin.loc[i, f"{name}_hi"] = lo, hi
    best = fin.sort_values("pr_auc", ascending=False).iloc[0]
    fin["indistinguishable_from_best"] = fin.pr_auc_hi >= best.pr_auc_lo
    fin.drop(columns="_o", errors="ignore").to_csv(C.OUT_METRICS / "validation_final_configurations.csv", index=False)
    # profit scenario sensitivity on VALIDATION (model-based EV only; no assumption is selected from it)
    grid = []
    for _, r in fin.iterrows():
        p = val_preds(r.key)
        pc = p[f"p_{r.calibration}"].to_numpy()
        mc = val.set_index("customerID").loc[p.customerID, "MonthlyCharges"].to_numpy()
        for c in C.PROFIT_GRID["offer_cost"]:
            for s_ in C.PROFIT_GRID["offer_success_rate"]:
                for h in C.PROFIT_GRID["horizon_months"]:
                    for q in C.PROFIT_GRID["target_pct"]:
                        ev = M.expected_value_top(pc, M.customer_value(mc, h), s_, c, q)
                        grid.append({"model": r.model, "offer_cost": c, "offer_success_rate": s_,
                                     "horizon_months": h, "target_pct": q, **ev})
    pd.DataFrame(grid).to_csv(C.OUT_METRICS / "validation_profit_sensitivity.csv", index=False)
    dec = {"variant": var, "per_model": decisions, "best_validation_model": best.model,
           "best_validation_key": best.key, "best_validation_calibration": best.calibration,
           "rules": C.DECISION_RULES, "seed": C.SEED, "profit_defaults": C.PROFIT_DEFAULTS}
    (C.OUT_METRICS / "decision_final.json").write_text(json.dumps(dec, indent=2, default=str))
    print(fin[["model", "strategy", "calibration", "roc_auc", "pr_auc", "pr_auc_lo", "pr_auc_hi", "f1",
               "recall_top10", "brier", "ece", "mean_pred", "prevalence", "ev_ev_top",
               "ev_ev_random_expected", "indistinguishable_from_best"]].to_string(index=False), flush=True)
    print(json.dumps({k: v for k, v in dec.items() if k != "rules"}, indent=2, default=str))


def retime(train, val, repeats: int = 3):
    """Quiet-machine timing of the final configurations: median of ``repeats`` fits on the training
    split (single-threaded models) and median prediction time on validation. Run with no other jobs."""
    dec = json.loads((C.OUT_METRICS / "decision_final.json").read_text())
    var = dec["variant"]
    Xtr, ytr = D.make_xy(train, var)
    Xva, _ = D.make_xy(val, var)
    cats, nums = D.feature_columns(var)
    rows = []
    for m, d in dec["per_model"].items():
        fits, preds_ = [], []
        for _ in range(repeats):
            pipe = build_pipeline(m, d["strategy"], d["params"], cats, nums, C.SEED)
            t0 = time.perf_counter()
            pipe.fit(Xtr, ytr)
            fits.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            pipe.predict_proba(Xva)
            preds_.append(time.perf_counter() - t0)
        rows.append({"model": m, "strategy": d["strategy"], "fit_seconds_median": round(float(np.median(fits)), 3),
                     "predict_ms_per_1000_median": round(float(np.median(preds_)) / len(Xva) * 1e6, 3),
                     "repeats": repeats, "threads": 1})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(C.OUT_METRICS / "validation_timing_quiet.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["tune1", "eval1", "variant", "tune2", "eval2", "final", "timing"])
    ap.add_argument("--models", nargs="*", default=C.MODELS)
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning, module="optuna")
    train, val = train_val()
    if a.stage == "tune1":
        for m in a.models:
            for v in C.VARIANTS:
                tune(m, v, "none", train)
    elif a.stage == "eval1":
        for m in a.models:
            for v in C.VARIANTS:
                evaluate_config(m, v, "none", train, val)
    elif a.stage == "variant":
        decide_variant()
    elif a.stage == "tune2":
        v = selected_variant()
        for m in a.models:
            for s in ("balanced", "smotenc"):
                tune(m, v, s, train)
    elif a.stage == "eval2":
        v = selected_variant()
        for m in a.models:
            for s in ("balanced", "smotenc"):
                evaluate_config(m, v, s, train, val)
    elif a.stage == "final":
        final(train, val)
    elif a.stage == "timing":
        retime(train, val)


if __name__ == "__main__":
    main()
