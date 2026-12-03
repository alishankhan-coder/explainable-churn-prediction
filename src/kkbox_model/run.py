"""KKBox modelling orchestrator (after tuning).

Stages (python -m src.kkbox_model.run <stage>):
  calibrate    OOF calibration decision + OOF F1 thresholds + iteration counts (Aug-Oct OOF only)
  validate     fit on Aug-Oct with the selected configuration; score December 2016 (validation)
  freeze       write the frozen configuration (+ SHA-256), refit on Aug-Dec 2016, save final models + hashes
  test         score February 2017 ONCE (refuses if test predictions already exist)
  sensitivity  supplementary analyses A-E (only after the February evaluation has been written)
February never feeds back into any choice: thresholds, calibrators, hyperparameters, features and the reference
model are all fixed before the test stage runs, and the test stage verifies their hashes first.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")

import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.kkbox_model import config as C  # noqa: E402
from src.kkbox_model import data as D  # noqa: E402
from src.kkbox_model import evaluate as E  # noqa: E402
from src.kkbox_model import models as M  # noqa: E402
from src.kkbox_model import tune as T  # noqa: E402
from src.telco_corrected import metrics as TM  # noqa: E402
from src.utils.paths import PROJECT_ROOT  # noqa: E402

DEV = C.OUT_MODELS / "dev"
VAL_MODELS = C.OUT_MODELS / "validation"
FINAL = C.OUT_MODELS / "final"
OOF_DIR = C.OUT_METRICS / "oof"
VAL_DIR = C.OUT_METRICS / "validation"
TEST_DIR = C.OUT_METRICS / "test"
SENS_DIR = C.OUT_METRICS / "sensitivity"
FROZEN = C.OUT_METRICS / "frozen_configuration.json"
FROZEN_SHA = C.OUT_METRICS / "frozen_configuration.sha256"
FINAL_SHA = C.OUT_METRICS / "final_artifacts_sha256.txt"
INPUT_SHA = PROJECT_ROOT / "outputs/reports/run_logs/kkbox_model_input_sha256.txt"
TEST_PRED = TEST_DIR / "test_predictions.parquet"


def rel(p) -> str:
    return os.path.relpath(p, PROJECT_ROOT).replace("\\", "/")


def verify_inputs() -> int:
    n = 0
    for line in INPUT_SHA.read_text().splitlines():
        h, p = line.split(" *", 1)
        if D.sha256(PROJECT_ROOT / p) != h:
            raise RuntimeError(f"input table changed: {p}")
        n += 1
    return n


def best(model: str) -> dict:
    return json.loads((T.STUDY_DIR / f"{model}_best.json").read_text())


def n_iter_from(iters) -> int | None:
    iters = [i for i in iters if i is not None]
    return int(round(float(np.mean(iters)))) if iters else None


def dev_config() -> dict:
    return json.loads((DEV / "dev_configuration.json").read_text())


def cols(X):
    return [c for c in X.columns if c in C.CATEGORICAL], [c for c in X.columns if c not in C.CATEGORICAL]


# --------------------------------------------------------------------------- calibrate (OOF only)
def calibrate():
    idx = T.tuning_index()
    y, folds = idx[C.TARGET].astype(int).to_numpy(), idx.fold.to_numpy()
    DEV.mkdir(parents=True, exist_ok=True)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    cfg, rows = {}, []
    for m in C.MODELS:
        b = best(m)
        oof = np.load(T.STUDY_DIR / m / f"trial_{b['best_trial']:03d}_oof.npy")
        if len(oof) != len(y) or not np.isfinite(oof).all():
            raise RuntimeError(f"incomplete OOF predictions for {m}")
        dec = E.calibration_decision(y, oof, folds)
        cal = TM.Calibrator(dec["method"]).fit(oof, y)
        p_cal = cal.transform(oof)
        thr = E.oof_threshold(y, p_cal)
        joblib.dump(cal, DEV / f"{m}_calibrator.joblib")
        pd.DataFrame({**{c: idx[c] for c in ["msno", "cohort", C.TARGET, "fold"]}, "p_oof": oof, "p_oof_cal": p_cal}
                     ).to_parquet(OOF_DIR / f"{m}_oof.parquet", index=False)
        ms = E.metric_set(y, p_cal, thr)
        cfg[m] = {"params": b["params"], "best_trial": b["best_trial"], "cv_pr_auc_mean": b["cv_pr_auc_mean"],
                  "fold_pr_auc": b["fold_pr_auc"], "best_iterations": b["best_iterations"],
                  "n_iter": n_iter_from(b["best_iterations"]) if m in M.BOOSTED else None,
                  "calibration": dec["method"], "threshold": thr, "threshold_source": "OOF Aug-Oct (F1-max)",
                  "calibrator_file": rel(DEV / f"{m}_calibrator.joblib")}
        rows.append({"model": m, **dec, "threshold": thr, **{f"oof_{k}": v for k, v in ms.items()}})
        print(f"[calibrate] {m}: {dec['method']} (Brier {dec['oof_brier_none']:.5f} -> "
              f"{dec['oof_brier_platt_crossfit']:.5f}, ECE {dec['oof_ece_none']:.4f} -> "
              f"{dec['oof_ece_platt_crossfit']:.4f}); threshold {thr:.4f}", flush=True)
    (DEV / "dev_configuration.json").write_text(json.dumps(cfg, indent=2))
    pd.DataFrame(rows).to_csv(C.OUT_METRICS / "calibration_threshold_oof.csv", index=False)
    # calibration curves on OOF (before / after)
    curves = []
    for m in C.MODELS:
        o = pd.read_parquet(OOF_DIR / f"{m}_oof.parquet")
        for col, lab in [("p_oof", "uncalibrated"), ("p_oof_cal", "adopted")]:
            for b_, mp, fr, n in TM.calibration_curve(o[C.TARGET], o[col], C.CAL_BINS):
                curves.append({"model": m, "set": "OOF", "version": lab, "bin": int(b_), "mean_pred": mp,
                               "observed": fr, "n": int(n)})
    pd.DataFrame(curves).to_csv(C.OUT_METRICS / "calibration_curves_oof.csv", index=False)


# --------------------------------------------------------------------------- shared fitting
def fit_config(m, params, n_iter, X, y, groups=None, strategy="none"):
    cat, num = cols(X)
    return M.FittedModel(m, params, cat, num, strategy=strategy).fit(X, y, groups=groups, n_iter=n_iter)


def evaluate_set(name, df, y, preds, thr, reference, out_dir, n_boot=C.N_BOOT, value=True):
    """Point metrics, bootstrap CIs (shared draws; paired diffs vs reference) and value grid for one cohort."""
    out_dir.mkdir(parents=True, exist_ok=True)
    met = pd.DataFrame([{"set": name, "model": m, **E.metric_set(y, p, thr[m])} for m, p in preds.items()])
    t0 = time.perf_counter()
    ci = E.bootstrap(y, preds, thr, reference, n_boot=n_boot)
    ci.insert(0, "set", name)
    print(f"[{name}] bootstrap {n_boot} draws in {time.perf_counter() - t0:.0f} s", flush=True)
    curves = [{"set": name, "model": m, "bin": int(b), "mean_pred": mp, "observed": fr, "n": int(n)}
              for m, p in preds.items() for b, mp, fr, n in TM.calibration_curve(y, p, C.CAL_BINS)]
    met.to_csv(out_dir / f"metrics_{name}.csv", index=False)
    ci.to_csv(out_dir / f"bootstrap_{name}.csv", index=False)
    pd.DataFrame(curves).to_csv(out_dir / f"calibration_curves_{name}.csv", index=False)
    if value:
        G = E.value_grid(df, y, preds)
        G.to_csv(out_dir / f"value_grid_{name}.csv", index=False)
        E.reference_value(G).to_csv(out_dir / f"value_reference_{name}.csv", index=False)
    return met, ci


# --------------------------------------------------------------------------- validate (December)
def validate():
    verify_inputs()
    cfg = dev_config()
    dt, dv = D.load("primary", "tune"), D.load("primary", "validation")
    Xt, yt = D.make_xy(dt)
    Xv, yv = D.make_xy(dv)
    VAL_MODELS.mkdir(parents=True, exist_ok=True)
    preds, thr, fit_rows = {}, {}, []
    for m in C.MODELS:
        c = cfg[m]
        fm = fit_config(m, c["params"], c["n_iter"], Xt, yt)
        cal = joblib.load(PROJECT_ROOT / c["calibrator_file"])
        preds[m] = cal.transform(fm.predict_proba(Xv))
        thr[m] = c["threshold"]
        joblib.dump(fm, VAL_MODELS / f"{m}.joblib")
        fit_rows.append({"model": m, **fm.info})
        print(f"[validate] {m}: fitted in {fm.info['fit_seconds']} s", flush=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"msno": dv.msno, "cohort": dv.cohort, C.TARGET: yv, **{f"p_{m}": p for m, p in preds.items()}}
                 ).to_parquet(VAL_DIR / "validation_predictions.parquet", index=False)
    ap = {m: E.metric_set(yv, p, thr[m])["pr_auc"] for m, p in preds.items()}
    reference = max(ap, key=ap.get)
    met, ci = evaluate_set("december", dv, yv, preds, thr, reference, VAL_DIR)
    pd.DataFrame(fit_rows).to_csv(VAL_DIR / "fit_info.csv", index=False)
    # CV vs validation comparison (base-rate shift)
    idx = T.tuning_index()
    comp = []
    for m in C.MODELS:
        o = pd.read_parquet(OOF_DIR / f"{m}_oof.parquet")
        r = met[met.model == m].iloc[0]
        comp.append({"model": m, "cv_pr_auc_mean_fold": cfg[m]["cv_pr_auc_mean"],
                     "oof_pr_auc_pooled": E.average_precision_score(o[C.TARGET], o.p_oof_cal),
                     "oof_prevalence": float(idx[C.TARGET].mean()), "dec_pr_auc": r.pr_auc,
                     "dec_prevalence": r.prevalence,
                     "oof_lift_pr_auc_over_prevalence": E.average_precision_score(o[C.TARGET], o.p_oof_cal)
                     / idx[C.TARGET].mean(), "dec_lift_pr_auc_over_prevalence": r.pr_auc / r.prevalence,
                     "oof_roc_auc": E.roc_auc_score(o[C.TARGET], o.p_oof_cal), "dec_roc_auc": r.roc_auc,
                     "oof_brier": E.brier_score_loss(o[C.TARGET], o.p_oof_cal), "dec_brier": r.brier,
                     "oof_mean_pred": float(o.p_oof_cal.mean()), "dec_mean_pred": r.mean_pred})
    pd.DataFrame(comp).to_csv(VAL_DIR / "cv_vs_december.csv", index=False)
    (VAL_DIR / "reference_model.json").write_text(json.dumps(
        {"reference_model": reference, "rule": C.DECISION_RULES["best_model"], "december_pr_auc": ap}, indent=2))
    print(met[["model", "pr_auc", "roc_auc", "f1", "recall_top10", "brier"]].round(4).to_string(), flush=True)
    print("reference model:", reference, flush=True)


# --------------------------------------------------------------------------- freeze + refit
def freeze():
    if FROZEN.exists():
        raise SystemExit("frozen configuration already exists; refusing to overwrite")
    n_in = verify_inputs()
    cfg = dev_config()
    ref = json.loads((VAL_DIR / "reference_model.json").read_text())["reference_model"]
    FINAL.mkdir(parents=True, exist_ok=True)
    import catboost, interpret, lightgbm, optuna, sklearn, xgboost  # noqa: E401
    frozen = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "decision_rules": C.DECISION_RULES,
              "reference_model": ref, "feature_set": "49 (primary; member features excluded, D4.5)",
              "features": sum(D.feature_columns("49"), []), "listening_trend": "raw",
              "refit_roles": C.ROLES["refit"], "refit_cohorts": [201608, 201609, 201610, 201611, 201612],
              "test_cohort": 201702, "gap_cohort_unused": 201701, "seed": C.SEED,
              "input_sha256_file": rel(INPUT_SHA), "inputs_verified": n_in,
              "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                           "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                           "catboost": catboost.__version__, "interpret": interpret.__version__,
                           "optuna": optuna.__version__},
              "models": {m: {k: cfg[m][k] for k in ("params", "n_iter", "calibration", "threshold", "best_trial",
                                                    "cv_pr_auc_mean")} for m in C.MODELS}}
    for m in C.MODELS:
        dst = FINAL / f"{m}_calibrator.joblib"
        joblib.dump(joblib.load(PROJECT_ROOT / cfg[m]["calibrator_file"]), dst)
        frozen["models"][m]["calibrator_file"] = rel(dst)
        frozen["models"][m]["calibrator_sha256"] = D.sha256(dst)
    FROZEN.write_text(json.dumps(frozen, indent=2))
    FROZEN_SHA.write_text(f"{D.sha256(FROZEN)} *{rel(FROZEN)}\n")
    print(f"[freeze] configuration frozen at {frozen['created']}", flush=True)
    d = D.load("primary", "refit")
    X, y = D.make_xy(d)
    lines, info = [], []
    for m in C.MODELS:
        c = frozen["models"][m]
        fm = fit_config(m, c["params"], c["n_iter"], X, y)
        joblib.dump(fm, FINAL / f"{m}.joblib")
        info.append({"model": m, **fm.info})
        print(f"[refit] {m}: {fm.info['fit_seconds']} s on {len(y)} rows", flush=True)
    for p in sorted(FINAL.glob("*.joblib")) + [FROZEN]:
        lines.append(f"{D.sha256(p)} *{rel(p)}")
    FINAL_SHA.write_text("\n".join(lines) + "\n")
    pd.DataFrame(info).to_csv(C.OUT_METRICS / "final_fit_info.csv", index=False)


def verify_frozen() -> int:
    h, p = FROZEN_SHA.read_text().split(" *", 1)
    if D.sha256(PROJECT_ROOT / p.strip()) != h:
        raise RuntimeError("frozen configuration changed")
    n = 0
    for line in FINAL_SHA.read_text().splitlines():
        h, p = line.split(" *", 1)
        if D.sha256(PROJECT_ROOT / p) != h:
            raise RuntimeError(f"final artefact changed: {p}")
        n += 1
    return n


# --------------------------------------------------------------------------- test (February, once)
def test():
    if TEST_PRED.exists():
        raise SystemExit("February 2017 has already been scored; refusing to re-score")
    n_in, n_art = verify_inputs(), verify_frozen()
    frozen = json.loads(FROZEN.read_text())
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    d = D.load("primary", "test")
    X, y = D.make_xy(d)
    dev_users = set(D.load("primary", "refit").msno)
    seen = d.msno.isin(dev_users).to_numpy()
    preds, thr = {}, {}
    for m in C.MODELS:
        fm = joblib.load(FINAL / f"{m}.joblib")
        cal = joblib.load(PROJECT_ROOT / frozen["models"][m]["calibrator_file"])
        preds[m] = cal.transform(fm.predict_proba(X))
        thr[m] = frozen["models"][m]["threshold"]
    pd.DataFrame({"msno": d.msno, "cohort": d.cohort, C.TARGET: y, "seen_in_development": seen,
                  **{f"p_{m}": p for m, p in preds.items()}}).to_parquet(TEST_PRED, index=False)
    (TEST_DIR / "test_run.json").write_text(json.dumps(
        {"scored_at": started, "rows": int(len(y)), "positives": int(y.sum()), "seen": int(seen.sum()),
         "unseen": int((~seen).sum()), "inputs_verified": n_in, "frozen_artefacts_verified": n_art,
         "reference_model": frozen["reference_model"],
         "disclosure": "February prevalence (3.50%) was reported descriptively in kkbox_feature_report.md before "
                       "modelling; it informed no modelling decision."}, indent=2))
    ref = frozen["reference_model"]
    evaluate_set("february_all", d, y, preds, thr, ref, TEST_DIR)
    for name, mask in [("february_seen", seen), ("february_unseen", ~seen)]:
        evaluate_set(name, d[mask].reset_index(drop=True), y[mask], {m: p[mask] for m, p in preds.items()}, thr,
                     ref, TEST_DIR, value=False)
    print(pd.read_csv(TEST_DIR / "metrics_february_all.csv")[["model", "pr_auc", "roc_auc", "f1", "recall_top10",
                                                             "brier"]].round(4).to_string(), flush=True)


# --------------------------------------------------------------------------- sensitivity analyses
def _variant(tag, table, feature_set, trend, strategy, models, feb: bool, finalise: bool = True):
    """Same methodology as the primary analysis with the PRIMARY tuned hyperparameters: grouped-CV OOF on Aug-Oct
    (early-stopping iterations re-derived), OOF calibration rule + OOF threshold, fit Aug-Oct -> December,
    and (if feb) refit Aug-Dec -> February. Supplementary; never feeds back into the primary configuration."""
    out = SENS_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    done = out / "variant_done.json"
    if done.exists():
        print(f"[{tag}] already complete", flush=True)
        return
    cfg = dev_config()
    dt = D.load(table, "tune")
    Xt, yt = D.make_xy(dt, feature_set, trend)
    folds = D.cv_folds(dt)
    fold_id = np.full(len(yt), -1)
    for k, (_, va) in enumerate(folds):
        fold_id[va] = k
    dv = D.load(table, "validation")
    Xv, yv = D.make_xy(dv, feature_set, trend)
    if feb:
        dr, dte = D.load(table, "refit"), D.load(table, "test")
        Xr, yr = D.make_xy(dr, feature_set, trend)
        Xte, yte = D.make_xy(dte, feature_set, trend)
    rows, pv, pte = [], {}, {}
    for m in models:
        f = out / f"{m}.json"
        if f.exists():
            r = json.loads(f.read_text())
        else:
            t0 = time.perf_counter()
            oof, aps, iters, _ = T.cross_validate(m, cfg[m]["params"], Xt, yt, dt.msno.to_numpy(), folds, strategy)
            dec = E.calibration_decision(yt, oof, fold_id)
            cal = TM.Calibrator(dec["method"]).fit(oof, yt)
            thr = E.oof_threshold(yt, cal.transform(oof))
            n_iter = n_iter_from(iters) if m in M.BOOSTED else None
            fm = fit_config(m, cfg[m]["params"], n_iter, Xt, yt, strategy=strategy)
            p_v = cal.transform(fm.predict_proba(Xv))
            np.save(out / f"{m}_dec.npy", p_v)
            r = {"variant": tag, "model": m, "cv_pr_auc_mean": float(np.mean(aps)), "fold_pr_auc": aps,
                 "n_iter": n_iter, "calibration": dec["method"], "threshold": thr,
                 "dec": E.metric_set(yv, p_v, thr)}
            if feb:
                fr = fit_config(m, cfg[m]["params"], n_iter, Xr, yr, strategy=strategy)
                p_t = cal.transform(fr.predict_proba(Xte))
                np.save(out / f"{m}_feb.npy", p_t)
                r["feb"] = E.metric_set(yte, p_t, thr)
            r["seconds"] = round(time.perf_counter() - t0, 1)
            f.write_text(json.dumps(r, indent=2, default=float))
            print(f"[{tag}] {m}: CV {r['cv_pr_auc_mean']:.4f}  Dec PR-AUC {r['dec']['pr_auc']:.4f}"
                  + (f"  Feb PR-AUC {r['feb']['pr_auc']:.4f}" if feb else "") + f"  ({r['seconds']} s)", flush=True)
        pv[m] = np.load(out / f"{m}_dec.npy")
        if feb:
            pte[m] = np.load(out / f"{m}_feb.npy")
        rows.append(r)
    if not finalise:   # first pass (fast models only): per-model JSON checkpoints written, summary deferred
        return
    flat = []
    for r in rows:
        base = {k: r[k] for k in ("variant", "model", "cv_pr_auc_mean", "n_iter", "calibration", "threshold")}
        for s in ("dec", "feb"):
            if s in r:
                flat.append({**base, "set": s, **r[s]})
    pd.DataFrame(flat).to_csv(out / "metrics.csv", index=False)
    done.write_text(json.dumps({"variant": tag, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))


def _paired_vs_primary(tag, models, sets):
    """Paired bootstrap (variant - primary) for PR-AUC and Brier on the same users and labels."""
    out = SENS_DIR / tag
    res = []
    for s in sets:
        if s == "dec":
            P = pd.read_parquet(VAL_DIR / "validation_predictions.parquet")
        else:
            P = pd.read_parquet(TEST_PRED)
        y = P[C.TARGET].to_numpy()
        for m in models:
            preds = {"primary": P[f"p_{m}"].to_numpy(), "variant": np.load(out / f"{m}_{s}.npy")}
            b = E.bootstrap(y, preds, {"primary": .5, "variant": .5}, "primary", metrics=["pr_auc", "brier"])
            for _, r in b[b.model == "variant"].iterrows():
                res.append({"variant": tag, "set": s, "model": m, "metric": r.metric,
                            "diff_variant_minus_primary": r.diff_vs_ref_mean, "lo": r.diff_lo, "hi": r.diff_hi,
                            "ci_includes_0": r.tied_with_ref})
    pd.DataFrame(res).to_csv(out / "paired_vs_primary.csv", index=False)


def official_benchmark():
    """D. Official train.csv labels (the official Feb-2017 cohort) as a SECONDARY benchmark for the frozen
    February predictions, on the users present in both. Not the same target as the reconstructed labels."""
    from src.utils.paths import KKBOX_FILES
    out = SENS_DIR / "D_official_labels"
    out.mkdir(parents=True, exist_ok=True)
    P = pd.read_parquet(TEST_PRED)
    off = pd.read_csv(KKBOX_FILES["train"], dtype={"msno": str, "is_churn": "int8"})
    off = off.drop_duplicates("msno")
    J = P.merge(off.rename(columns={"is_churn": "official"}), on="msno", how="inner")
    frozen = json.loads(FROZEN.read_text())
    summ = {"feb_rows": int(len(P)), "official_rows_total": int(len(off)), "overlap": int(len(J)),
            "overlap_share_of_feb": len(J) / len(P),
            "label_agreement_on_overlap": float((J.official == J[C.TARGET]).mean()),
            "reconstructed_churn_on_overlap": float(J[C.TARGET].mean()),
            "official_churn_on_overlap": float(J.official.mean()),
            "official_1_reconstructed_0": int(((J.official == 1) & (J[C.TARGET] == 0)).sum()),
            "official_0_reconstructed_1": int(((J.official == 0) & (J[C.TARGET] == 1)).sum())}
    rows = []
    for m in C.MODELS:
        t = frozen["models"][m]["threshold"]
        for lab, yy in [("reconstructed", J[C.TARGET].to_numpy()), ("official", J.official.to_numpy())]:
            rows.append({"model": m, "labels": lab, **E.metric_set(yy, J[f"p_{m}"].to_numpy(), t)})
    pd.DataFrame(rows).to_csv(out / "metrics_overlap.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print("[D] ", json.dumps(summ), flush=True)


def original_only_compare():
    """C. Label-construction difference on December between the two label versions (same users)."""
    out = SENS_DIR / "C_original_only"
    a = D.load("primary", "validation")[["msno", C.TARGET]]
    b = D.load("original_only", "validation")[["msno", C.TARGET]]
    J = a.merge(b, on="msno", suffixes=("_primary", "_original"), how="outer", indicator=True)
    s = {"dec_primary_rows": int(len(a)), "dec_original_rows": int(len(b)),
         "in_both": int((J._merge == "both").sum()),
         "label_differs": int((J[f"{C.TARGET}_primary"] != J[f"{C.TARGET}_original"])[J._merge == "both"].sum()),
         "primary_churn": float(a[C.TARGET].mean()), "original_churn": float(b[C.TARGET].mean())}
    (out / "label_comparison_december.json").write_text(json.dumps(s, indent=2))


def sensitivity():
    if not (TEST_DIR / "metrics_february_all.csv").exists():
        raise SystemExit("run the February test stage first")
    T.keep_awake()
    # Pass 1: every model except EBM (whose Aug-Dec refit alone takes ~1.8 h) for A-C, then E; pass 2 adds EBM.
    fast = [m for m in C.MODELS if m != "ebm"]
    _variant("A_53_features", "primary", "53", "raw", "none", fast, feb=True, finalise=False)
    _variant("B_log1p_trend", "primary", "49", "log1p", "none", fast, feb=True, finalise=False)
    _variant("C_original_only", "original_only", "49", "raw", "none", fast, feb=False, finalise=False)
    original_only_compare()
    official_benchmark()
    for s in ("balanced", "smote"):
        _variant(f"E_{s}", "primary", "49", "raw", s, ["logistic_regression", "lightgbm"], feb=True)
        _paired_vs_primary(f"E_{s}", ["logistic_regression", "lightgbm"], ["dec", "feb"])
    _variant("A_53_features", "primary", "53", "raw", "none", C.MODELS, feb=True)
    _paired_vs_primary("A_53_features", C.MODELS, ["dec", "feb"])
    _variant("B_log1p_trend", "primary", "49", "log1p", "none", C.MODELS, feb=True)
    _paired_vs_primary("B_log1p_trend", C.MODELS, ["dec", "feb"])
    _variant("C_original_only", "original_only", "49", "raw", "none", C.MODELS, feb=False)


def main():
    stage = sys.argv[1]
    T.keep_awake()
    {"calibrate": calibrate, "validate": validate, "freeze": freeze, "test": test,
     "sensitivity": sensitivity}[stage]()


if __name__ == "__main__":
    main()
