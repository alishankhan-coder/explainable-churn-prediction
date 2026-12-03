"""Evaluation helpers: metric sets, shared-draw bootstrap CIs and paired differences, the OOF calibration
decision, OOF thresholds and the hypothetical retention-value grid. Reuses src.telco_corrected.metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

from src.kkbox_model import config as C
from src.kkbox_model import data as D
from src.telco_corrected import metrics as TM

EPS = 1e-6


# --------------------------------------------------------------------------- point metrics
def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Logistic recalibration of y on logit(p): slope 1 / intercept 0 = perfectly calibrated (weak calibration)."""
    lp = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def metric_set(y, p, threshold: float) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    slope, icpt = calibration_slope_intercept(y, p)
    r = TM.evaluate(y, p, threshold, C.TOP_PCT, C.CAL_BINS)
    r.update({"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn), "tp": int(tp), "fp": int(fp),
              "tn": int(tn), "fn": int(fn), "n": int(len(y)), "positives": int(y.sum()),
              "calibration_in_the_large": float(p.mean() - y.mean()), "calibration_slope": slope,
              "calibration_intercept": icpt})
    return r


BOOT_METRICS = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score, "brier": brier_score_loss,
                "recall_top10": lambda y, p: TM.recall_at_top(y, p, C.TOP_PCT)}


def _f1_at(t):
    def f(y, p):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        return 2 * tp / max(1, pred.sum() + y.sum())
    return f


def bootstrap(y, preds: dict[str, np.ndarray], thresholds: dict[str, float], reference: str | None,
              n_boot: int = C.N_BOOT, seed: int = C.SEED, metrics: list[str] | None = None) -> pd.DataFrame:
    """Row (= user) bootstrap with the SAME draws for every model: per-model 95% CIs and paired differences
    (model - reference). Each cohort has one row per user, so resampling rows resamples users.
    `metrics` restricts the set (default: pr_auc, roc_auc, brier, recall_top10 and f1)."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    names = list(preds)
    keep = metrics or list(BOOT_METRICS) + ["f1"]
    fns = {k: v for k, v in BOOT_METRICS.items() if k in keep}
    use_f1 = "f1" in keep
    vals = {(m, k): [] for m in names for k in list(fns) + (["f1"] if use_f1 else [])}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        yi = y[i]
        if yi.min() == yi.max():
            continue
        for m in names:
            pi = preds[m][i]
            for k, fn in fns.items():
                vals[(m, k)].append(fn(yi, pi))
            if use_f1:
                vals[(m, "f1")].append(_f1_at(thresholds[m])(yi, pi))
    rows = []
    for m in names:
        for k in list(fns) + (["f1"] if use_f1 else []):
            v = np.asarray(vals[(m, k)])
            r = {"model": m, "metric": k, "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
            if reference is not None and m != reference:
                dlt = v - np.asarray(vals[(reference, k)])
                r.update({"diff_vs_ref_mean": float(dlt.mean()), "diff_lo": float(np.percentile(dlt, 2.5)),
                          "diff_hi": float(np.percentile(dlt, 97.5)),
                          "tied_with_ref": bool(np.percentile(dlt, 2.5) <= 0 <= np.percentile(dlt, 97.5))})
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- OOF calibration + threshold
def calibration_decision(y, p_oof, folds: np.ndarray) -> dict:
    """Pre-registered rule (config.DECISION_RULES['calibration']): cross-fitted Platt on OOF predictions."""
    y, p = np.asarray(y).astype(int), np.asarray(p_oof, dtype=float)
    p_cf = np.empty_like(p)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        p_cf[te] = TM.Calibrator("sigmoid").fit(p[tr], y[tr]).transform(p[te])
    b0, b1 = brier_score_loss(y, p), brier_score_loss(y, p_cf)
    e0, e1 = TM.ece(y, p, C.CAL_BINS), TM.ece(y, p_cf, C.CAL_BINS)
    adopt = (b1 <= b0 * 0.99) and (e1 < e0)
    return {"method": "sigmoid" if adopt else "none", "oof_brier_none": b0, "oof_brier_platt_crossfit": b1,
            "oof_brier_rel_change": (b1 - b0) / b0, "oof_ece_none": e0, "oof_ece_platt_crossfit": e1,
            "oof_mean_pred": float(p.mean()), "oof_prevalence": float(y.mean())}


def oof_threshold(y, p_cal) -> float:
    return TM.best_f1_threshold(np.asarray(y).astype(int), np.asarray(p_cal, dtype=float))


# --------------------------------------------------------------------------- retention value (hypothetical)
def value_grid(df: pd.DataFrame, y, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Model-based EV and label-based hypothetical value of targeting the top-q% vs random targeting.
    Offer cost = share x median customer value of the scored cohort. NOT causal; s and c are assumptions."""
    rows = []
    g = C.PROFIT_GRID
    for h in g["horizon_months"]:
        v = D.customer_value(df, h)
        med = float(np.median(v))
        for s in g["offer_success_rate"]:
            for cs in g["offer_cost_share"]:
                c = cs * med
                for q in g["target_pct"]:
                    for m, p in preds.items():
                        ev = TM.expected_value_top(p, v, s, c, q)
                        lv = TM.label_value_top(y, p, v, s, c, q)
                        rows.append({"model": m, "horizon_months": h, "offer_success_rate": s,
                                     "offer_cost_share": cs, "offer_cost": c, "median_value": med,
                                     "target_pct": q, **ev, **{k: lv[k] for k in ("value_top", "value_random_expected")},
                                     "value_uplift_vs_random": lv["value_top"] - lv["value_random_expected"]})
    return pd.DataFrame(rows)


def reference_value(G: pd.DataFrame) -> pd.DataFrame:
    r = C.PROFIT_REFERENCE
    m = np.ones(len(G), dtype=bool)
    for k, v in r.items():
        m &= np.isclose(G[k], v)
    return G[m].reset_index(drop=True)
