"""Validation-stage figures for the corrected Telco pipeline (reads saved outputs; no model fitting).

Run after `run_validation --stage final`: python -m src.telco_corrected.figures
All figures use VALIDATION data only. Series colours follow the fixed categorical slot order.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.telco_corrected import config as C
from src.telco_corrected import metrics as M
from src.telco_corrected.run_validation import EVAL_DIR, key
from src.utils import plotting as PL
from src.utils.paths import FIGURES_DIR

OUT = FIGURES_DIR / "telco_corrected"
LABEL = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "catboost": "CatBoost", "ebm": "EBM"}
VAR_LABEL = {"A_TotalCharges": "A: TotalCharges", "B_ChargesDeviation": "B: ChargesDeviation"}
STRAT_LABEL = {"none": "No adjustment", "balanced": "Class weighting", "smotenc": "SMOTENC (in-fold)"}
CAL_LABEL = {"none": "Uncalibrated", "sigmoid": "Platt (sigmoid)", "isotonic": "Isotonic"}


def preds(k):
    return pd.read_parquet(EVAL_DIR / f"{k}__val_predictions.parquet")


def dot_panel(ax, rows, series, labels, metric_fn, xlabel, offsets):
    ypos = np.arange(len(C.MODELS))[::-1]
    for j, s in enumerate(series):
        pts, los, his = [], [], []
        for m in C.MODELS:
            p = preds(rows(m, s))
            y, pr = p.y.to_numpy(), p.p_none.to_numpy()
            pts.append(metric_fn(y, pr))
            lo, hi = M.bootstrap_ci(y, pr, metric_fn, 300, C.SEED)
            los.append(lo)
            his.append(hi)
        pts, los, his = map(np.array, (pts, los, his))
        ax.errorbar(pts, ypos + offsets[j], xerr=[pts - los, his - pts], fmt="o", color=PL.CATEGORICAL[j],
                    ecolor=PL.CATEGORICAL[j], elinewidth=1.4, capsize=0, markersize=6, label=labels[s],
                    markeredgecolor=PL.SURFACE, markeredgewidth=1.5)
    ax.set_yticks(ypos, [LABEL[m] for m in C.MODELS])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def fig_variants():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (fn, lab) in zip(axes, [(M.average_precision_score, "PR-AUC (higher is better)"),
                                   (M.brier_score_loss, "Brier score (lower is better)")]):
        dot_panel(ax, lambda m, v: key(m, v, "none"), C.VARIANTS, VAR_LABEL, fn, lab, [0.12, -0.12])
    PL.titled(axes[0], "TotalCharges variants on validation",
              "Tuned models, no imbalance adjustment, uncalibrated; bars = 95% bootstrap CI (n = 1,127)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    return PL.save(fig, OUT / "telco_val_variant_comparison.png")


def fig_imbalance(variant):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    dot_panel(axes[0], lambda m, s: key(m, variant, s), C.STRATEGIES, STRAT_LABEL, M.average_precision_score,
              "PR-AUC (higher is better)", [0.18, 0, -0.18])
    ypos = np.arange(len(C.MODELS))[::-1]
    prev = None
    for j, s in enumerate(C.STRATEGIES):
        mp = []
        for m in C.MODELS:
            p = preds(key(m, variant, s))
            mp.append(p.p_none.mean())
            prev = p.y.mean()
        axes[1].plot(mp, ypos + [0.18, 0, -0.18][j], "o", color=PL.CATEGORICAL[j], label=STRAT_LABEL[s],
                     markeredgecolor=PL.SURFACE, markeredgewidth=1.5)
    axes[1].axvline(prev, color=PL.INK_2, lw=1, ls="--")
    axes[1].text(prev, 0.01, f"  observed churn rate {prev:.3f}", color=PL.INK_2, fontsize=8.5, ha="left",
                 va="bottom", transform=axes[1].get_xaxis_transform())
    axes[1].set_xlabel("Mean predicted churn probability (uncalibrated)")
    axes[1].grid(axis="y", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    PL.titled(axes[0], "Imbalance strategies on validation", f"Variant {VAR_LABEL[variant]}; each strategy tuned "
                                                             "separately; bars = 95% bootstrap CI")
    return PL.save(fig, OUT / "telco_val_imbalance_comparison.png")


def fig_calibration(decisions, variant):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), C.MODELS):
        s = decisions[m]["strategy"]
        p = preds(key(m, variant, s))
        ax.plot([0, 1], [0, 1], color=PL.BASELINE, lw=1, label="Perfect calibration")
        for j, cm in enumerate(C.CALIBRATIONS):
            cc = M.calibration_curve(p.y, p[f"p_{cm}"], C.CAL_BINS)
            ax.plot(cc[:, 1], cc[:, 2], "-o", color=PL.CATEGORICAL[j], lw=1.8, markersize=4,
                    label=CAL_LABEL[cm] + (" (selected)" if cm == decisions[m]["calibration"] else ""))
        ax.set_title(f"{LABEL[m]} · {STRAT_LABEL[s].lower()}", fontsize=10)
        ax.legend(loc="upper left", fontsize=7.5)
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("Mean predicted probability (bin)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed churn rate (bin)")
    fig.suptitle("Calibration on validation (10 equal-width bins); calibrators fitted on out-of-fold training "
                 "predictions", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return PL.save(fig, OUT / "telco_val_calibration_curves.png")


def fig_profit(fin):
    fig, ax = plt.subplots(figsize=(8, 4))
    ypos = np.arange(len(C.MODELS))[::-1]
    f = fin.set_index("model").loc[C.MODELS]
    ax.plot(f.ev_ev_top, ypos + 0.12, "o", color=PL.CATEGORICAL[0], label="Top 10% by predicted risk",
            markeredgecolor=PL.SURFACE, markeredgewidth=1.5)
    ax.plot(f.ev_ev_random_expected, ypos - 0.12, "o", color=PL.CATEGORICAL[1],
            label="Random 10% (expectation)", markeredgecolor=PL.SURFACE, markeredgewidth=1.5)
    ax.axvline(0, color=PL.BASELINE, lw=1)
    ax.set_yticks(ypos, [LABEL[m] for m in C.MODELS])
    ax.grid(axis="y", visible=False)
    d = C.PROFIT_DEFAULTS
    ax.set_xlabel("Hypothetical expected value, validation set (currency units)")
    PL.titled(ax, "Retention scenario: expected value of targeting (not causal)",
              f"EV = sum(p x s x V - c); s = {d['offer_success_rate']}, c = {d['offer_cost']:.0f}, "
              f"V = MonthlyCharges x {d['horizon_months']}; calibrated p of each final model")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return PL.save(fig, OUT / "telco_val_expected_value.png")


def main():
    PL.apply_style()
    dec = json.loads((C.OUT_METRICS / "decision_final.json").read_text())
    fin = pd.read_csv(C.OUT_METRICS / "validation_final_configurations.csv")
    for p in (fig_variants(), fig_imbalance(dec["variant"]), fig_calibration(dec["per_model"], dec["variant"]),
              fig_profit(fin)):
        print(p)


if __name__ == "__main__":
    main()
