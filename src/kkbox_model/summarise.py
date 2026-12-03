"""Summary tables and figures from the saved KKBox modelling outputs (no model fitting, no re-scoring).

Usage: python -m src.kkbox_model.summarise
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.kkbox_model import config as C
from src.kkbox_model import run as R
from src.kkbox_model import tune as T
from src.utils import plotting as PL

TAB = C.OUT_METRICS / "tables"
COL = {m: PL.CATEGORICAL[i] for i, m in enumerate(C.MODELS)}


def _ci(set_dir, name):
    b = pd.read_csv(set_dir / f"bootstrap_{name}.csv")
    return b.pivot(index="model", columns="metric", values=["lo", "hi"])


def model_comparison() -> pd.DataFrame:
    rows = []
    sets = [("december", R.VAL_DIR), ("february_all", R.TEST_DIR), ("february_seen", R.TEST_DIR),
            ("february_unseen", R.TEST_DIR)]
    for name, d in sets:
        f = d / f"metrics_{name}.csv"
        if not f.exists():
            continue
        met = pd.read_csv(f)
        ci = _ci(d, name)
        b = pd.read_csv(d / f"bootstrap_{name}.csv")
        for _, r in met.iterrows():
            row = {"set": name, "model": r.model}
            for k in ["pr_auc", "roc_auc", "f1", "precision", "recall", "recall_top10", "precision_top10", "brier",
                      "ece", "calibration_in_the_large", "calibration_slope", "mean_pred", "prevalence", "threshold",
                      "tp", "fp", "tn", "fn", "n", "positives"]:
                row[k] = r[k]
            for k in ["pr_auc", "roc_auc", "f1", "recall_top10", "brier"]:
                row[f"{k}_lo"], row[f"{k}_hi"] = ci.loc[r.model, ("lo", k)], ci.loc[r.model, ("hi", k)]
            pr = b[(b.model == r.model) & (b.metric == "pr_auc")].iloc[0]
            row["pr_auc_tied_with_reference"] = pr.get("tied_with_ref", np.nan)
            row["pr_auc_diff_vs_reference"] = pr.get("diff_vs_ref_mean", np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def tuning_summary() -> pd.DataFrame:
    rows = []
    cfg = R.dev_config()
    for m in C.MODELS:
        b = R.best(m)
        t = pd.read_csv(T.STUDY_DIR / f"{m}_trials.csv")
        c = t[t.state == "COMPLETE"]
        rows.append({"model": m, "trials_complete": len(c), "trials_failed": int((t.state == "FAIL").sum()),
                     "budget": C.N_TRIALS[m], "best_trial": b["best_trial"], "cv_pr_auc_best": b["cv_pr_auc_mean"],
                     "cv_pr_auc_median_trial": float(c.value.median()), "cv_pr_auc_worst_trial": float(c.value.min()),
                     "fold_pr_auc_best": json.dumps([round(x, 4) for x in b["fold_pr_auc"]]),
                     "tuning_hours": round(b["tuning_seconds"] / 3600, 2), "n_iter": cfg[m]["n_iter"],
                     "calibration": cfg[m]["calibration"], "threshold": cfg[m]["threshold"],
                     "best_params": json.dumps(b["params"])})
    return pd.DataFrame(rows)


def sensitivity_summary() -> pd.DataFrame:
    rows = []
    for d in sorted(R.SENS_DIR.glob("*")):
        f = d / "metrics.csv"
        if not f.exists():
            continue
        m = pd.read_csv(f)
        pv = d / "paired_vs_primary.csv"
        P = pd.read_csv(pv) if pv.exists() else None
        for _, r in m.iterrows():
            row = {k: r[k] for k in ["variant", "model", "set", "cv_pr_auc_mean", "calibration", "threshold",
                                     "pr_auc", "roc_auc", "f1", "recall_top10", "brier", "mean_pred", "prevalence"]}
            if P is not None:
                for met in ("pr_auc", "brier"):
                    q = P[(P.model == r.model) & (P.set == r.set) & (P.metric == met)]
                    if len(q):
                        row[f"d_{met}"] = q.diff_variant_minus_primary.iloc[0]
                        row[f"d_{met}_lo"], row[f"d_{met}_hi"] = q.lo.iloc[0], q.hi.iloc[0]
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def fig_performance(MC: pd.DataFrame):
    PL.apply_style()
    cfg = R.dev_config()
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    x = np.arange(len(C.MODELS))
    spec = [("CV (Aug-Oct, grouped)", None, "s", -0.24), ("December 2016 (validation)", "december", "o", 0.0),
            ("February 2017 (test)", "february_all", "D", 0.24)]
    for lab, s, mk, off in spec:
        if s is None:
            v = np.array([cfg[m]["cv_pr_auc_mean"] for m in C.MODELS])
            ax.plot(x + off, v, mk, color=PL.MUTED, ms=6, label=lab, markeredgecolor=PL.SURFACE)
            continue
        g = MC[MC.set == s].set_index("model").reindex(C.MODELS)
        if g.pr_auc.isna().all():
            continue
        for i, m in enumerate(C.MODELS):
            ax.errorbar(x[i] + off, g.pr_auc[m], yerr=[[g.pr_auc[m] - g.pr_auc_lo[m]], [g.pr_auc_hi[m] - g.pr_auc[m]]],
                        fmt=mk, color=COL[m], ecolor=COL[m], elinewidth=1.3, ms=6, markeredgecolor=PL.SURFACE,
                        markeredgewidth=1.2, label=lab if i == 0 else None)
    ax.set_xticks(x, [C.LABEL[m] for m in C.MODELS])
    ax.set_ylabel("PR-AUC")
    ax.grid(axis="x", visible=False)
    prev = MC.groupby("set").prevalence.first()
    oof_prev = float(T.tuning_index()[C.TARGET].mean())
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="none", marker=mk, color=PL.MUTED, ms=6, label=lab) for lab, _, mk, _ in spec]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.0, 0.52), fontsize=8, ncol=3, frameon=False)
    sub = (f"Marker shape = evaluation set; colour = model; bars = 95% bootstrap CI. Churn rate: CV {oof_prev:.1%}, "
           f"Dec {prev.get('december', np.nan):.1%}, Feb {prev.get('february_all', np.nan):.1%} "
           "(PR-AUC depends on the base rate)")
    PL.titled(ax, "KKBox: PR-AUC by model across evaluation sets", sub)
    return PL.save(fig, C.OUT_FIG / "kkbox_pr_auc_cv_dec_feb.png")


def fig_calibration():
    """Reliability curves on prediction deciles (equal-count bins, for readability; ECE uses equal-width bins)."""
    PL.apply_style()
    sets = [("December 2016", R.VAL_DIR / "validation_predictions.parquet"),
            ("February 2017", R.TEST_PRED)]
    sets = [s for s in sets if s[1].exists()]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.8 * len(sets), 4.3), squeeze=False)
    lo, hi = 5e-4, 1.0
    for ax, (lab, f) in zip(axes[0], sets):
        P = pd.read_parquet(f)
        y = P[C.TARGET].to_numpy()
        for m in C.MODELS:
            p = P[f"p_{m}"].to_numpy()
            q = pd.qcut(p, 10, labels=False, duplicates="drop")
            g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").mean()
            ax.plot(g.p.clip(lo), g.y.clip(lo), "-o", color=COL[m], lw=1.6, ms=4, label=C.LABEL[m],
                    markeredgecolor=PL.SURFACE)
        ax.plot([lo, hi], [lo, hi], color=PL.BASELINE, lw=1, ls="--", label="Perfect calibration")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{lab} (churn {y.mean():.1%})", fontsize=10)
        ax.set_xlabel("Mean predicted probability per decile (log)")
    axes[0][0].set_ylabel("Observed churn rate per decile (log)")
    axes[0][-1].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("KKBox: calibration of the frozen pipelines (OOF-decided calibration applied)", x=0.01, y=1.04,
                 ha="left", fontsize=11, fontweight="semibold")
    fig.text(0.01, 0.985, "Deciles of predicted risk; log axes. December's lowest deciles sit far above the diagonal: "
             "the auto-renew (payment method 41) churn spike the models scored as near-zero risk.",
             ha="left", fontsize=8, color=PL.INK_2)
    fig.tight_layout()
    return PL.save(fig, C.OUT_FIG / "kkbox_calibration_dec_feb.png")


def fig_sensitivity(S: pd.DataFrame):
    PL.apply_style()
    s = S.dropna(subset=["d_pr_auc"]) if "d_pr_auc" in S else S.iloc[0:0]
    if s.empty:
        return None
    var_lab = {"A_53_features": "A: + member features (53)", "B_log1p_trend": "B: log1p(listening_trend)",
               "E_balanced": "E: balanced class weights", "E_smote": "E: SMOTE(NC)"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    keys = [(v, m) for v in var_lab for m in C.MODELS if ((s.variant == v) & (s.model == m)).any()]
    ypos = np.arange(len(keys))[::-1]
    for ax, st, lab in zip(axes, ["dec", "feb"], ["December 2016", "February 2017"]):
        for yv, (v, m) in zip(ypos, keys):
            r = s[(s.variant == v) & (s.model == m) & (s.set == st)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(r.d_pr_auc, yv, xerr=[[r.d_pr_auc - r.d_pr_auc_lo], [r.d_pr_auc_hi - r.d_pr_auc]], fmt="o",
                        color=COL[m], ecolor=COL[m], ms=5, elinewidth=1.3, markeredgecolor=PL.SURFACE)
        ax.axvline(0, color=PL.INK_2, lw=1)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("Δ PR-AUC (variant − primary), paired 95% CI")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, [f"{var_lab[v]} · {C.LABEL[m]}" for v, m in keys], fontsize=7.5)
    fig.suptitle("KKBox supplementary sensitivity analyses (primary hyperparameters reused)", x=0.01, y=1.02,
                 ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return PL.save(fig, C.OUT_FIG / "kkbox_sensitivity.png")


def fig_value():
    f = R.TEST_DIR / "value_grid_february_all.csv"
    if not f.exists():
        return None
    PL.apply_style()
    G = pd.read_csv(f)
    ref = json.loads(R.FROZEN.read_text())["reference_model"]
    g = G[(G.model == ref) & (G.horizon_months == 12) & np.isclose(G.target_pct, 0.10)]
    piv = g.pivot(index="offer_cost_share", columns="offer_success_rate", values="value_top") / 1e6
    upl = g.pivot(index="offer_cost_share", columns="offer_success_rate", values="value_uplift_vs_random") / 1e6
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    lim = np.abs(piv.to_numpy()).max()
    im = ax.imshow(piv.to_numpy(), cmap=PL.DIVERGING.reversed(), vmin=-lim, vmax=lim, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ink = PL.SURFACE if abs(piv.iat[i, j]) > 0.6 * lim else PL.INK
            ax.text(j, i, f"{piv.iat[i, j]:+.2f}\n(vs random {upl.iat[i, j]:+.2f})", ha="center", va="center",
                    fontsize=7.5, color=ink)
    ax.set_xticks(range(piv.shape[1]), [f"{v:.0%}" for v in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [f"{v:.0%}" for v in piv.index])
    ax.set_xlabel("Assumed offer success rate s")
    ax.set_ylabel("Offer cost (share of median V)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Net value, million NTD")
    PL.titled(ax, f"Hypothetical net value of targeting the top 10% ({C.LABEL[ref]}, Feb 2017, H = 12 months)",
              "Assumption-driven scenario, not a causal estimate. Brackets: gain over random targeting of the same size")
    return PL.save(fig, C.OUT_FIG / "kkbox_value_reference.png")


def fig_shift():
    """Churn rate by cohort: active auto-renew users of payment method 41, other active auto-renew users, others."""
    f = C.OUT_METRICS / "diagnostics" / "auto_renew_churn_by_payment_method.csv"
    r = C.OUT_METRICS / "diagnostics" / "segment_churn_rates.csv"
    if not (f.exists() and r.exists()):
        return None
    PL.apply_style()
    pm, sr = pd.read_csv(f), pd.read_csv(r)
    pm["grp"] = np.where(pm.last_payment_method == 41, "m41", "rest")
    pm["churners"] = pm.n * pm.churn_rate
    a = pm.groupby(["cohort", "grp"])[["n", "churners"]].sum()
    a = (a.churners / a.n).unstack()
    o = sr[sr.segment == "other"].set_index("cohort").churn_rate
    cohorts = sorted(set(a.index) | set(o.index))
    lab = {201608: "Aug 16", 201609: "Sep 16", 201610: "Oct 16", 201611: "Nov 16", 201612: "Dec 16", 201702: "Feb 17"}
    x = np.arange(len(cohorts))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(x, a.reindex(cohorts).m41 * 100, "-o", color=PL.CATEGORICAL[0], lw=2, ms=6,
                 markeredgecolor=PL.SURFACE, label="Auto-renew, payment method 41")
    axes[0].plot(x, a.reindex(cohorts).rest * 100, "-o", color=PL.CATEGORICAL[1], lw=2, ms=6,
                 markeredgecolor=PL.SURFACE, label="Auto-renew, other methods")
    axes[0].set_ylabel("Churn rate (%)")
    axes[0].set_title("Active auto-renew subscribers (~87% of each cohort)", fontsize=10)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].plot(x, o.reindex(cohorts) * 100, "-o", color=PL.CATEGORICAL[2], lw=2, ms=6, markeredgecolor=PL.SURFACE)
    axes[1].set_title("All other subscribers (~13% of each cohort)", fontsize=10)
    for ax in axes:
        ax.set_xticks(x, [lab.get(c, str(c)) for c in cohorts])
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
        ax.axvspan(3.5, 4.5, color=PL.BASELINE, alpha=0.18, lw=0)
    fig.suptitle("KKBox: December 2016 churn spike confined to auto-renew payment method 41 (shaded = validation)",
                 x=0.01, y=1.02, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return PL.save(fig, C.OUT_FIG / "kkbox_december_shift.png")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    MC = model_comparison()
    MC.to_csv(TAB / "model_comparison.csv", index=False)
    TS = tuning_summary()
    TS.to_csv(TAB / "tuning_summary_best_params.csv", index=False)
    S = sensitivity_summary()
    S.to_csv(TAB / "sensitivity_summary.csv", index=False)
    figs = [fig_performance(MC), fig_calibration(), fig_sensitivity(S), fig_value(), fig_shift()]
    print("tables:", sorted(p.name for p in TAB.glob("*.csv")))
    print("figures:", [str(f) for f in figs if f])


if __name__ == "__main__":
    main()
