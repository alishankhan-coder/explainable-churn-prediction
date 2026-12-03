"""Final-test figures for the corrected Telco pipeline. Reads the saved test outputs only (no model fitting,
no re-scoring). Run after `run_test --stage report`: python -m src.telco_corrected.figures_test
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.telco_corrected import config as C
from src.telco_corrected import metrics as M
from src.telco_corrected.figures import LABEL
from src.telco_corrected.run_test import FROZEN, REFERENCE_MODEL, TEST_DIR, TEST_PRED
from src.utils import plotting as PL
from src.utils.paths import FIGURES_DIR

OUT = FIGURES_DIR / "telco_corrected"


def fig_metrics(res, vt):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    ypos = np.arange(len(C.MODELS))[::-1]
    r = res.set_index("model").loc[C.MODELS]
    v = vt.set_index("model").loc[C.MODELS]
    for ax, (k, lab) in zip(axes, [("pr_auc", "PR-AUC (higher is better)"), ("roc_auc", "ROC-AUC (higher is better)"),
                                   ("brier", "Brier score (lower is better)")]):
        ax.errorbar(r[k], ypos + 0.1, xerr=[r[k] - r[f"{k}_lo"], r[f"{k}_hi"] - r[k]], fmt="o",
                    color=PL.CATEGORICAL[0], elinewidth=1.4, capsize=0, markersize=7, label="Test (95% bootstrap CI)",
                    markeredgecolor=PL.SURFACE, markeredgewidth=1.5)
        ax.plot(v[f"{k}_val"], ypos - 0.18, "D", color=PL.CATEGORICAL[1], markersize=5,
                markeredgecolor=PL.SURFACE, markeredgewidth=1.2, label="Validation (point estimate)")
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [LABEL[m] for m in C.MODELS])
    PL.titled(axes[0], "Final test performance of the six frozen configurations",
              "Refit on train + validation; test n = 1,409 (374 churners); scored once")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    return PL.save(fig, OUT / "telco_test_metrics.png")


def fig_paired(diff):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    others = [m for m in C.MODELS if m != REFERENCE_MODEL]
    ypos = np.arange(len(others))[::-1]
    for ax, (k, lab) in zip(axes, [("pr_auc", "PR-AUC difference (model - CatBoost)"),
                                   ("brier", "Brier difference (model - CatBoost; lower is better)")]):
        d = diff[diff.metric == k].set_index("model").loc[others]
        ax.axvline(0, color=PL.BASELINE, lw=1)
        ax.errorbar(d.diff_model_minus_reference, ypos, xerr=[d.diff_model_minus_reference - d.lo,
                                                              d.hi - d.diff_model_minus_reference],
                    fmt="o", color=PL.CATEGORICAL[0], elinewidth=1.4, capsize=0, markersize=7,
                    markeredgecolor=PL.SURFACE, markeredgewidth=1.5)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [LABEL[m] for m in others])
    PL.titled(axes[0], "Paired comparison with the pre-specified reference (CatBoost)",
              "Same 1,000 bootstrap resamples of test customers for every model; bars = 95% CI")
    return PL.save(fig, OUT / "telco_test_paired_vs_catboost.png")


def fig_calibration(P, fz):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), sharex=True, sharey=True)
    y = P.y.to_numpy()
    for ax, m in zip(axes.ravel(), C.MODELS):
        cc = M.calibration_curve(y, P[f"p__{m}"], C.CAL_BINS)
        ax.plot([0, 1], [0, 1], color=PL.BASELINE, lw=1, label="Perfect calibration")
        ax.plot(cc[:, 1], cc[:, 2], "-o", color=PL.CATEGORICAL[0], lw=1.8, markersize=4, label="Test")
        for _, mp, obs, n in cc:
            ax.annotate(f"{int(n)}", (mp, obs), textcoords="offset points", xytext=(5, -9), fontsize=6.5,
                        color=PL.MUTED)
        cal = {"none": "uncalibrated", "sigmoid": "Platt", "isotonic": "isotonic"}[fz["models"][m]["calibration"]]
        ax.set_title(f"{LABEL[m]} · {cal}", fontsize=10)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("Mean predicted probability (bin)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed churn rate (bin)")
    fig.suptitle("Calibration on the final test set (10 equal-width bins; grey numbers = customers per bin)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return PL.save(fig, OUT / "telco_test_calibration_curves.png")


def fig_confusion(res):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
    r = res.set_index("model")
    for ax, m in zip(axes.ravel(), C.MODELS):
        cm = np.array([[r.loc[m, "tn"], r.loc[m, "fp"]], [r.loc[m, "fn"], r.loc[m, "tp"]]])
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap=PL.SEQUENTIAL, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                share = cm[i, j] / cm[i].sum()
                ax.text(j, i, f"{cm[i, j]}\n({share:.0%} of row)", ha="center", va="center", fontsize=9,
                        color="white" if share > 0.55 else PL.INK)
        ax.set_xticks([0, 1], ["Pred. retained", "Pred. churn"])
        ax.set_yticks([0, 1], ["Retained", "Churned"])
        ax.set_title(f"{LABEL[m]} · threshold {r.loc[m, 'threshold']:.3f}", fontsize=10)
        ax.grid(False)
    fig.suptitle("Confusion matrices on the final test set at the frozen F1 thresholds (rows = actual outcome)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return PL.save(fig, OUT / "telco_test_confusion_matrices.png")


def fig_value(res, fz):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    ypos = np.arange(len(C.MODELS))[::-1]
    r = res.set_index("model").loc[C.MODELS]
    for ax, (top, rnd, lab) in zip(axes, [("ev_top", "ev_random_expected", "Model-based expected value"),
                                          ("label_value_top", "label_value_random_expected",
                                           "Label-based value (observed churners)")]):
        ax.errorbar(r[top], ypos + 0.12, xerr=[r[top] - r[f"{top}_lo"], r[f"{top}_hi"] - r[top]], fmt="o",
                    color=PL.CATEGORICAL[0], elinewidth=1.4, capsize=0, markersize=7,
                    markeredgecolor=PL.SURFACE, markeredgewidth=1.5, label="Top 10% by predicted risk (95% CI)")
        ax.plot(r[rnd], ypos - 0.12, "o", color=PL.CATEGORICAL[1], markeredgecolor=PL.SURFACE,
                markeredgewidth=1.5, label="Random 10% (expectation)")
        ax.axvline(0, color=PL.BASELINE, lw=1)
        ax.set_xlabel(f"{lab}, test set (currency units)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [LABEL[m] for m in C.MODELS])
    d = fz["profit_defaults"]
    PL.titled(axes[0], "Hypothetical retention scenario on the test set (not causal)",
              f"s = {d['offer_success_rate']}, c = {d['offer_cost']:.0f}, V = MonthlyCharges x "
              f"{d['horizon_months']}, k = 141 customers; assumptions frozen before scoring")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    return PL.save(fig, OUT / "telco_test_expected_value.png")


def main():
    PL.apply_style()
    fz = json.loads(FROZEN.read_text())
    res = pd.read_csv(TEST_DIR / "test_final_metrics.csv")
    vt = pd.read_csv(TEST_DIR / "validation_vs_test.csv")
    diff = pd.read_csv(TEST_DIR / "test_paired_vs_reference.csv")
    P = pd.read_parquet(TEST_PRED)
    for p in (fig_metrics(res, vt), fig_paired(diff), fig_calibration(P, fz), fig_confusion(res), fig_value(res, fz)):
        print(p)


if __name__ == "__main__":
    main()
