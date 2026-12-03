"""Phase 4 figures (reads saved outputs; the only model access is reading the EBM's fitted shape functions)."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import plotting as PL
from src.xai_telco import config as X
from src.xai_telco import core
from src.xai_telco.analysis import TAB, load

LABEL = core.LABEL
MCOL = {m: PL.CATEGORICAL[i] for i, m in enumerate(X.MODELS)}
METH = {"SHAP": PL.CATEGORICAL[0], "LIME": PL.CATEGORICAL[1], "Permutation": PL.CATEGORICAL[2]}
RANDOM = PL.MUTED


def save(fig, name):
    return PL.save(fig, X.FIG / name)


def feature_order(G):
    """Features ordered by mean SHAP rank across the six models (most important first)."""
    return G.groupby("feature").rank_shap_p_raw.mean().sort_values().index.tolist()


# --------------------------------------------------------------------------- global
def fig_global_small_multiples(G, col, title, sub, fname, xlabel, err=None):
    order = feature_order(G)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 9), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, m in zip(axes.ravel(), X.MODELS):
        g = G[G.model == m].set_index("feature").loc[order]
        ax.barh(y, g[col].clip(lower=0), height=0.62, color=MCOL[m])
        if err is not None:
            ax.errorbar(g[col].clip(lower=0), y, xerr=g[err], fmt="none", ecolor=PL.INK_2, elinewidth=0.9)
        ax.set_title(LABEL[m] + ("  (primary)" if m in X.PRIMARY else ""), fontsize=10)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_yticks(y, order)
    axes[1, 0].set_yticks(y, order)
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=12, fontweight="semibold")
    fig.text(0.01, 0.968, sub, fontsize=9, color=PL.INK_2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    return save(fig, fname)


def fig_beeswarm(R, model, d):
    S = R[model]["shap"][:, :, 0]
    names = core.feature_names()
    order = np.argsort(np.abs(S).mean(0))
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    rng = np.random.default_rng(0)
    Zt = d["Z_test"]
    for pos, j in enumerate(order):
        v = S[:, j]
        jit = rng.uniform(-0.28, 0.28, len(v))
        if j >= core.N_CAT:              # numeric: colour = within-feature value percentile (sequential ramp)
            pc = pd.Series(Zt[:, j]).rank(pct=True).to_numpy()
            sc = ax.scatter(v, pos + jit, c=pc, cmap=PL.SEQUENTIAL, s=5, linewidths=0, vmin=0, vmax=1)
        else:                             # categorical: no meaningful order -> neutral colour
            ax.scatter(v, pos + jit, color=PL.MUTED, s=5, linewidths=0, alpha=0.7)
    ax.axvline(0, color=PL.BASELINE, lw=1)
    ax.set_yticks(range(len(order)), [names[j] + ("" if j >= core.N_CAT else " (cat.)") for j in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP value on predicted churn probability (raw model output)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("Numeric feature value (percentile; low -> high)", fontsize=8.5)
    PL.titled(ax, f"{LABEL[model]}: SHAP values for all 1,409 test customers",
              "Grey = categorical feature (levels unordered); see dependence plots for per-level effects")
    return save(fig, f"shap_beeswarm_{model}.png")


def fig_dependence(R, model, d, G):
    S = R[model]["shap"][:, :, 0]
    names = core.feature_names()
    Xt = core.decode(d["Z_test"])
    top = G[G.model == model].sort_values("rank_shap_p_raw").feature.head(6).tolist()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for ax, f in zip(axes.ravel(), top):
        j = names.index(f)
        if j >= core.N_CAT:
            ax.scatter(Xt[f], S[:, j], s=6, color=MCOL[model], alpha=0.55, linewidths=0)
            ax.set_xlabel(f)
        else:
            lv = sorted(Xt[f].unique(), key=lambda v: S[Xt[f].to_numpy() == v, j].mean())
            data = [S[Xt[f].to_numpy() == v, j] for v in lv]
            ax.boxplot(data, vert=False, widths=0.5, showfliers=False,
                       medianprops={"color": PL.INK}, boxprops={"color": MCOL[model]},
                       whiskerprops={"color": MCOL[model]}, capprops={"color": MCOL[model]})
            ax.set_yticks(range(1, len(lv) + 1), [f"{v} (n={len(x)})" for v, x in zip(lv, data)], fontsize=8)
            ax.set_xlabel(f"SHAP value of {f}")
            ax.grid(axis="y", visible=False)
        ax.axhline(0, color=PL.BASELINE, lw=1) if j >= core.N_CAT else ax.axvline(0, color=PL.BASELINE, lw=1)
        ax.set_title(f, fontsize=10)
    axes[0, 0].set_ylabel("SHAP value (probability)")
    fig.suptitle(f"{LABEL[model]}: SHAP dependence for its six most important features (test set)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    return save(fig, f"shap_dependence_{model}.png")


def fig_local_showcase(R, d, des):
    names = core.feature_names()
    paths = []
    rows = des["common_test_rows"]
    for case, row in des["showcase_test_rows"].items():
        xr = core.decode(d["Z_test"][[row]]).iloc[0]
        ci = rows.index(row)
        fig, axes = plt.subplots(len(X.PRIMARY), 2, figsize=(12, 3.3 * len(X.PRIMARY)))
        for r_, m in enumerate(X.PRIMARY):
            s = R[m]["shap"][row, :, 0]
            li = R[m]["lime"][0][ci]
            p = R[m]["pred"][row]
            for c_, (vals, meth) in enumerate(((s, "SHAP"), (li, "LIME (run 0)"))):
                ax = axes[r_, c_]
                top = np.argsort(-np.abs(vals))[:8][::-1]
                ax.barh(range(8), vals[top], color=[PL.CHURNED if v > 0 else PL.RETAINED for v in vals[top]],
                        height=0.6)
                lab = [f"{names[j]} = {xr[names[j]]:.1f}" if j >= core.N_CAT else f"{names[j]} = {xr[names[j]]}"
                       for j in top]
                ax.set_yticks(range(8), lab, fontsize=8)
                ax.axvline(0, color=PL.BASELINE, lw=1)
                ax.grid(axis="y", visible=False)
                ax.set_title(f"{LABEL[m]} · {meth}  (p = {p[0]:.3f}"
                             + (f", calibrated {p[2]:.3f}" if m == "catboost" else "") + ")", fontsize=9.5)
        axes[-1, 0].set_xlabel("SHAP value (change in churn probability vs background average)")
        axes[-1, 1].set_xlabel("LIME weight (local linear model on churn probability)")
        y = int(d["y_test"][row])
        fig.suptitle(f"Local explanations, customer {des['showcase_customerIDs'][case]} ({case.replace('_', ' ')}; "
                     f"actual: {'churned' if y else 'stayed'})  ·  orange = pushes towards churn, blue = away",
                     x=0.01, ha="left", fontsize=11, fontweight="semibold")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        paths.append(save(fig, f"local_shap_lime_{case}.png"))
    return paths


# --------------------------------------------------------------------------- EBM shape functions
def fig_ebm_shapes(d):
    fm = core.load_model("ebm")
    ebm = fm.pipe.named_steps["model"].estimator_
    names = core.feature_names()
    gl = ebm.explain_global()
    nums = names[core.N_CAT:]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, f in zip(axes, nums):
        dd = gl.data(names.index(f))
        edges, sc = np.asarray(dd["names"], dtype=float), np.asarray(dd["scores"])
        lo, hi = np.asarray(dd["lower_bounds"]), np.asarray(dd["upper_bounds"])
        ax.step(edges[:-1], sc, where="post", color=MCOL["ebm"], lw=2)
        ax.fill_between(edges[:-1], lo, hi, step="post", color=MCOL["ebm"], alpha=0.18, linewidth=0)
        ax.axhline(0, color=PL.BASELINE, lw=1)
        ax.set_xlabel(f)
        ax.set_title(f, fontsize=10)
    axes[0].set_ylabel("Term score (log-odds of churn)")
    fig.suptitle("EBM shape functions, numeric features (band = EBM outer-bag uncertainty)", x=0.01, ha="left",
                 fontsize=11, fontweight="semibold")
    fig.tight_layout()
    p1 = save(fig, "ebm_shape_numeric.png")
    lv = d["levels"]
    cats = names[:core.N_CAT]
    imp = np.asarray(ebm.term_importances())
    cats = sorted(cats, key=lambda f: -imp[names.index(f)])
    fig, axes = plt.subplots(4, 4, figsize=(14, 11), sharex=True)
    for ax, f in zip(axes.ravel(), cats):
        dd = gl.data(names.index(f))
        labs = [lv[f][int(float(c))] for c in dd["names"]]
        sc, lo, hi = map(np.asarray, (dd["scores"], dd["lower_bounds"], dd["upper_bounds"]))
        y = np.arange(len(labs))
        ax.errorbar(sc, y, xerr=[sc - lo, hi - sc], fmt="o", color=MCOL["ebm"], elinewidth=1.4, capsize=0,
                    markeredgecolor=PL.SURFACE, markeredgewidth=1.2)
        ax.axvline(0, color=PL.BASELINE, lw=1)
        ax.set_yticks(y, labs, fontsize=7.5)
        ax.set_ylim(-0.6, len(labs) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{f} (importance {imp[names.index(f)]:.3f})", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Term score (log-odds)")
    fig.suptitle("EBM shape functions, categorical features (ordered by EBM term importance; bars = outer-bag "
                 "uncertainty)", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return [p1, save(fig, "ebm_shape_categorical.png")]


# --------------------------------------------------------------------------- permutation
def fig_perm_grouped(R, des):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    groups = {g: fs for g, fs in des["groups"].items() if len(fs) > 1}
    rows = []
    for m in X.MODELS:
        P = R[m]["perm"]
        mean = P.groupby("unit").drop_average_precision.mean()
        for g, fs in groups.items():
            rows.append((m, g, mean[g], mean[fs].clip(lower=0).sum()))
    df = pd.DataFrame(rows, columns=["model", "group", "joint", "sum_individual"])
    gl = list(groups)
    width = 0.13
    for i, m in enumerate(X.MODELS):
        g = df[df.model == m].set_index("group").loc[gl]
        x = np.arange(len(gl)) + (i - 2.5) * width
        ax.bar(x, g.joint, width * 0.9, color=MCOL[m], label=LABEL[m])
        ax.plot(x, g.sum_individual, "_", color=PL.INK, markersize=9, mew=2)
    ax.plot([], [], "_", color=PL.INK, markersize=9, mew=2, label="Sum of individual importances")
    ax.set_xticks(range(len(gl)), [g.replace("grp_", "").replace("_", " ") for g in gl])
    ax.set_ylabel("PR-AUC drop on test (mean of 30 repeats)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8.5)
    PL.titled(ax, "Grouped vs individual permutation importance",
              "Bars: group columns permuted jointly; tick: sum of single-feature importances")
    return save(fig, "permutation_grouped_vs_individual.png")


# --------------------------------------------------------------------------- agreement / stability / faithfulness
def fig_agreement():
    s = pd.read_csv(TAB / "agreement_local_shap_lime_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    y = np.arange(len(X.MODELS))[::-1]
    for ax, (c, lab) in zip(axes, [("top5_overlap", "Top-5 overlap"), ("kendall_tau", "Kendall tau-b (19 features)"),
                                   ("sign_agree_top5", "Sign agreement (shared top-5)")]):
        for j, v in enumerate(["LIME run 0", "LIME mean of 10 runs"]):
            g = s[s.lime_variant == v].set_index("model").loc[X.MODELS]
            ax.errorbar(g[c], y + (0.12 if j == 0 else -0.12), xerr=[g[c] - g[c + "_lo"], g[c + "_hi"] - g[c]],
                        fmt="o", color=PL.CATEGORICAL[j], elinewidth=1.4, capsize=0, label=f"SHAP vs {v}",
                        markeredgecolor=PL.SURFACE, markeredgewidth=1.2)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LABEL[m] for m in X.MODELS])
    PL.titled(axes[0], "Local SHAP-LIME agreement (100 common test customers)", "Mean over customers; bars = 95% CI")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    return save(fig, "agreement_local_shap_lime.png")


def fig_cross_model():
    cm = pd.read_csv(TAB / "agreement_cross_model.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (meth, lab) in zip(axes, [("shap_p_raw", "SHAP"), ("lime_run0", "LIME"), ("perm_ap_drop", "Permutation")]):
        M = pd.DataFrame(np.eye(6), X.MODELS, X.MODELS)
        for _, r in cm[cm.method == meth].iterrows():
            M.loc[r.model_a, r.model_b] = M.loc[r.model_b, r.model_a] = r.kendall_tau
        ax.imshow(M.to_numpy(), cmap=PL.SEQUENTIAL, vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                v = M.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else PL.INK)
        short = [LABEL[m].replace("Logistic regression", "LR").replace("Decision tree", "DT") for m in X.MODELS]
        ax.set_xticks(range(6), short, rotation=40, ha="right")
        ax.set_yticks(range(6), short)
        ax.grid(False)
        ax.set_title(f"{lab}: global ranking agreement", fontsize=10)
    fig.suptitle("Cross-model agreement of global feature rankings (Kendall tau-b over 19 features)", x=0.01,
                 ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return save(fig, "agreement_cross_model.png")


def fig_stability():
    s = pd.read_csv(TAB / "stability_local_summary.csv")
    srcs = ["SHAP explainer seed", "SHAP background bootstrap", "LIME seed"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    y = np.arange(len(X.MODELS))[::-1]
    for ax, (c, lab) in zip(axes, [("top5_overlap", "Top-5 overlap between runs"),
                                   ("kendall_tau", "Kendall tau-b between runs"),
                                   ("sign_stability_top5", "Sign stability (top-5 features)")]):
        for j, src in enumerate(srcs):
            g = s[s.source == src].set_index("model").loc[X.MODELS]
            ax.errorbar(g[c], y + [0.18, 0, -0.18][j], xerr=[g[c] - g[c + "_lo"], g[c + "_hi"] - g[c]], fmt="o",
                        color=PL.CATEGORICAL[j], elinewidth=1.4, capsize=0, label=src,
                        markeredgecolor=PL.SURFACE, markeredgewidth=1.2)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LABEL[m] for m in X.MODELS])
    PL.titled(axes[0], "Local explanation stability across 10 repeated runs",
              "100 common test customers; mean of pairwise comparisons; bars = 95% CI over customers")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    return save(fig, "stability_local.png")


def fig_global_rank_intervals(G):
    r = pd.read_csv(TAB / "stability_global_ranks.csv")
    order = feature_order(G)
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, m in zip(axes, X.PRIMARY):
        g = r[r.model == m].set_index("feature").loc[order]
        ax.errorbar(g.rank_median, y, xerr=[g.rank_median - g.rank_p2_5, g.rank_p97_5 - g.rank_median], fmt="o",
                    color=MCOL[m], elinewidth=1.6, capsize=0, markeredgecolor=PL.SURFACE, markeredgewidth=1.2)
        ax.set_xlim(0.5, 19.5)
        ax.invert_xaxis()
        ax.set_xlabel("Global SHAP rank (1 = most important)")
        ax.set_title(LABEL[m], fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, order)
    fig.suptitle("Global SHAP rank variability: 200 bootstrap resamples of the 1,409 test customers "
                 "(dot = median, bar = 95% interval)", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save(fig, "stability_global_rank_intervals.png")


def fig_faithfulness():
    s = pd.read_csv(TAB / "faithfulness_local_summary.csv")
    s = s[s.k.astype(str).isin(["1", "3", "5"])].copy()
    s["k"] = s.k.astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True)
    meths = [("shap_local", "SHAP (local)"), ("lime_local", "LIME (local)"), ("perm_global", "Permutation (global)")]
    for ax, m in zip(axes.ravel(), X.MODELS):
        g = s[s.model == m]
        for j, (mth, lab) in enumerate(meths):
            h = g[g.method == mth].sort_values("k")
            ax.plot(h.k + (j - 1) * 0.08, h.mean_abs_change, "-o", color=PL.CATEGORICAL[j], label=lab,
                    markeredgecolor=PL.SURFACE, markeredgewidth=1.2)
        h = g[g.method == "shap_local"].sort_values("k")
        ax.plot(h.k, h.random_mean_abs_change, "--o", color=RANDOM, label="Random k features (50 sets)")
        ax.set_title(LABEL[m], fontsize=10)
        ax.set_xticks([1, 3, 5])
    for ax in axes[1]:
        ax.set_xlabel("k features removed (replaced by training-data donor values)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean |change in p| per customer")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Local faithfulness: removing the top-k explained features vs k random features "
                 "(100 common test customers, 30 donor draws each)", x=0.01, ha="left", fontsize=11,
                 fontweight="semibold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return save(fig, "faithfulness_local.png")


def fig_faithfulness_global():
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharey=False)
    for ax, m in zip(axes.ravel(), X.MODELS):
        Gl = pd.read_csv(X.OUT / m / "faithfulness_global.csv")
        for i, k in enumerate(X.FAITH_K):
            rnd = Gl[(Gl.method == "random") & (Gl.k == k)].groupby("features").drop_average_precision.mean()
            ax.scatter(np.full(len(rnd), i) + np.random.default_rng(k).uniform(-0.15, 0.15, len(rnd)), rnd,
                       s=10, color=RANDOM, alpha=0.6, linewidths=0, label="Random k features" if i == 0 else None)
            for j, (mth, lab) in enumerate([("shap_global", "SHAP"), ("perm_global", "Permutation"),
                                            ("lime_global", "LIME")]):
                v = Gl[(Gl.method == mth) & (Gl.k == k)].drop_average_precision.mean()
                ax.plot(i + 0.25 + 0.08 * j, v, "D", color=PL.CATEGORICAL[j], markersize=6,
                        label=lab if i == 0 else None, markeredgecolor=PL.SURFACE, markeredgewidth=1)
        ax.set_xticks(range(len(X.FAITH_K)), [f"k = {k}" for k in X.FAITH_K])
        ax.set_title(LABEL[m], fontsize=10)
        ax.axhline(0, color=PL.BASELINE, lw=1)
    for ax in axes[:, 0]:
        ax.set_ylabel("PR-AUC drop on test")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Global faithfulness: PR-AUC drop after replacing the top-k globally ranked features with donor "
                 "values (10 repeats)", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return save(fig, "faithfulness_global.png")


def main():
    PL.apply_style()
    des, d = core.design(), core.datasets()
    R = {m: load(m) for m in X.MODELS}
    G = pd.read_csv(TAB / "global_importance.csv")
    out = [fig_global_small_multiples(G, "shap_p_raw", "Global SHAP importance, all six frozen models",
                                      "Mean |SHAP| on predicted churn probability over 1,409 test customers; "
                                      "features ordered by mean rank across models", "shap_global_all_models.png",
                                      "Mean |SHAP| (probability)"),
           fig_global_small_multiples(G, "perm_ap_drop", "Permutation importance, all six frozen models",
                                      "PR-AUC drop on the test set when one feature is permuted; mean +/- SD over 30 "
                                      "repeats (not causal impact)", "permutation_all_models.png",
                                      "PR-AUC drop", err="perm_ap_drop_sd"),
           fig_global_small_multiples(G, "lime_run0", "Global LIME importance, all six frozen models",
                                      "Mean |LIME weight| over the 100 common test customers (run 0)",
                                      "lime_global_all_models.png", "Mean |LIME weight|")]
    out += [fig_beeswarm(R, m, d) for m in X.MODELS]
    out += [fig_dependence(R, m, d, G) for m in X.PRIMARY]
    out += fig_local_showcase(R, d, des)
    out += fig_ebm_shapes(d)
    out += [fig_perm_grouped(R, des), fig_agreement(), fig_cross_model(), fig_stability(),
            fig_global_rank_intervals(G), fig_faithfulness(), fig_faithfulness_global()]
    for p in out:
        print(p)
    (X.OUT / "figures_index.json").write_text(json.dumps([str(p.name) for p in out], indent=1))


if __name__ == "__main__":
    main()
