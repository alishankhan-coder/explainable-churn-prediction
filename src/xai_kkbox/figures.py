"""KKBox explanation-phase figures (reads saved outputs and tables; the only model access is reading the frozen EBM's
fitted shape functions). With 49 features, global panels show the 20 features with the best mean SHAP rank across
the six models."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import plotting as PL
from src.xai_kkbox import config as X
from src.xai_kkbox import core
from src.xai_kkbox.analysis import TAB, load

LABEL = core.LABEL
MCOL = {m: PL.CATEGORICAL[i] for i, m in enumerate(X.MODELS)}
SRC_COL = {"SHAP explainer seed": PL.CATEGORICAL[0], "SHAP background resample": PL.CATEGORICAL[6],
           "LIME seed": PL.CATEGORICAL[1]}
TOPN = 20


def save(fig, name):
    return PL.save(fig, X.FIG / name)


def order(G, n=TOPN):
    return G.groupby("feature").rank_shap_p.mean().sort_values().index[:n].tolist()


def _suptitle(fig, title, sub=None, top=None, legend_ax=None):
    """Title + subtitle in a fixed-height header (inches, so they never overlap); an optional axes legend is moved
    into the header as one row, so it cannot cover data. `top` is accepted for old call sites and ignored."""
    h = fig.get_figheight()
    fig.suptitle(title, x=0.01, y=1 - 0.08 / h, ha="left", va="top", fontsize=12, fontweight="semibold")
    head = 0.42
    if sub:
        fig.text(0.01, 1 - 0.38 / h, sub, fontsize=8.5, color=PL.INK_2, va="top")
        head = 0.62
    if legend_ax is not None and legend_ax.get_legend() is not None:
        hd, lb = legend_ax.get_legend_handles_labels()
        legend_ax.get_legend().remove()
        fig.legend(hd, lb, loc="upper left", bbox_to_anchor=(0.01, 1 - (head + 0.02) / h), ncol=len(lb),
                   fontsize=8, frameon=False, handlelength=1.5, columnspacing=1.4)
        head += 0.3
    fig.tight_layout(rect=(0, 0, 1, 1 - (head + 0.05) / h))


# --------------------------------------------------------------------------- global
def fig_global(G, col, fname, title, sub, xlabel, err=None):
    PL.apply_style()
    o = order(G)
    fig, axes = plt.subplots(2, 3, figsize=(13, 10), sharey=True)
    y = np.arange(len(o))[::-1]
    for ax, m in zip(axes.ravel(), X.MODELS):
        g = G[G.model == m].set_index("feature").loc[o]
        ax.barh(y, g[col].clip(lower=0), height=0.62, color=MCOL[m])
        if err is not None:
            ax.errorbar(g[col].clip(lower=0), y, xerr=g[err], fmt="none", ecolor=PL.INK_2, elinewidth=0.8)
        ax.set_title(LABEL[m] + ("  (reference)" if m == X.REFERENCE else ""), fontsize=10)
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.grid(axis="y", visible=False)
    for ax in axes[:, 0]:
        ax.set_yticks(y, o, fontsize=8)
    _suptitle(fig, title, sub)
    return save(fig, fname)


def fig_beeswarm(R, des, model=X.REFERENCE, n=15):
    PL.apply_style()
    d = core.datasets()
    g = np.array(des["global_rows_feb"])
    S = R[model]["shap"][core.explained_index(des, g), :, 0]
    Z = d["Z_feb"][g]
    w = core.global_weights(des)
    imp = (np.abs(S) * w[:, None]).sum(0) / w.sum()
    js = np.argsort(imp)[-n:]
    fig, ax = plt.subplots(figsize=(9, 7.8))
    rng = np.random.default_rng(0)
    cmap = PL.SEQUENTIAL
    for pos, j in enumerate(js):
        v, z = S[:, j], Z[:, j]
        jit = rng.uniform(-0.3, 0.3, len(v))
        miss = np.isnan(z)
        if j < core.N_CAT:
            c = np.where(z == 41, 1.0, 0.25)
        else:
            c = pd.Series(z).rank(pct=True).to_numpy()
        ax.scatter(v[~miss], pos + jit[~miss], c=c[~miss], cmap=cmap, vmin=0, vmax=1, s=7, lw=0, alpha=0.85)
        ax.scatter(v[miss], pos + jit[miss], color=PL.MUTED, marker="x", s=9, lw=0.7, alpha=0.8)
    ax.axvline(0, color=PL.INK_2, lw=1)
    ax.set_yticks(range(len(js)), [core.NAMES[j] for j in js], fontsize=8.5)
    ax.set_xlabel("SHAP value (change in churn probability vs background mean)")
    ax.grid(axis="y", visible=False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("Feature value (percentile; method 41 = dark for payment method)", fontsize=8)
    PL.titled(ax, f"{LABEL[model]}: SHAP values, February 2017 global sample (n = {len(g):,})",
              "Grey x = feature missing (e.g. no listening logs). Seen and unseen users sampled 600 each")
    return save(fig, f"shap_beeswarm_{model}.png")


def fig_seen_unseen(G, model=X.REFERENCE, n=15):
    PL.apply_style()
    g = G[G.model == model].set_index("feature")
    o = g.shap_p.sort_values(ascending=False).index[:n][::-1]
    y = np.arange(len(o))
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.barh(y + 0.2, g.loc[o, "shap_p_seen"], 0.38, color=PL.CATEGORICAL[0], label="Seen in Aug-Dec 2016 (n = 600)")
    ax.barh(y - 0.2, g.loc[o, "shap_p_unseen"], 0.38, color=PL.CATEGORICAL[1], label="Unseen (n = 600)")
    ax.set_yticks(y, o, fontsize=8.5)
    ax.set_xlabel("Mean |SHAP| (churn probability)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    PL.titled(ax, f"{LABEL[model]}: global importance for seen vs unseen February users",
              "Unseen users churn at 14.4% vs 2.5%: attributions are larger and led by transaction features")
    return save(fig, f"shap_seen_vs_unseen_{model}.png")


def fig_showcase(R, des, model=X.REFERENCE, n=8):
    PL.apply_style()
    d = core.datasets()
    cases = des["showcase_rows_feb"]
    uniq = list(dict.fromkeys(cases.values()))
    labs = {row: " / ".join(k for k, v in cases.items() if v == row) for row in uniq}
    fig, axes = plt.subplots(1, len(uniq), figsize=(4.3 * len(uniq), 4.6))
    for ax, row in zip(np.atleast_1d(axes), uniq):
        pos = core.explained_index(des, [row])[0]
        S = R[model]["shap"][pos, :, 0]
        z = d["Z_feb"][row]
        js = np.argsort(-np.abs(S))[:n][::-1]
        ax.barh(range(n), S[js], color=[PL.CATEGORICAL[7] if v > 0 else PL.CATEGORICAL[0] for v in S[js]], height=0.6)
        ax.set_yticks(range(n), [f"{core.NAMES[j]} = {'NaN' if np.isnan(z[j]) else f'{z[j]:.4g}'}" for j in js],
                      fontsize=7.5)
        ax.axvline(0, color=PL.INK_2, lw=1)
        ax.grid(axis="y", visible=False)
        p, b = R[model]["pred"][pos, 0], R[model]["base"][pos, 0]
        ax.set_title(f"{labs[row]}\n{'seen' if d['feb_seen'][row] else 'unseen'}, churn = {d['y_feb'][row]}; "
                     f"p = {p:.3f} (base {b:.3f})", fontsize=8.5)
        ax.set_xlabel("SHAP (probability)", fontsize=8)
    _suptitle(fig, f"{LABEL[model]}: local SHAP explanations for showcase February users (top {n} features)",
              "Red = pushes towards churn, blue = towards staying; chosen by frozen score and threshold only",
              top=0.88)
    return save(fig, f"local_showcase_{model}.png")


def fig_ebm_shapes(G, n=6):
    """Shape functions of the frozen EBM for its most important main-effect features (read from the model)."""
    PL.apply_style()
    fm = core.load_model("ebm")
    est = fm.fm.est
    D = core.datasets()
    g = G[G.model == "ebm"].set_index("feature").ebm_term_importance_main.sort_values(ascending=False)
    feats = [f for f in g.index if f != "last_payment_method"][:n]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, f in zip(axes.ravel(), feats):
        t = est.term_names_.index(f)
        j = est.term_features_[t][0]
        edges = np.asarray(est.bins_[j][0])
        sc = np.asarray(est.term_scores_[t])
        vals = sc[1:-1]                                  # [missing, bins..., unknown]; bin i = [edges[i-1], edges[i])
        has_nan = bool(np.isnan(D["Z_dev"][:, core.NAMES.index(f)]).any())
        miss = f"   (missing: {sc[0]:+.2f})" if has_nan else ""
        if len(edges) <= 5:                              # few-valued feature: one bar per observed value
            obs = np.unique(D["Z_dev"][:, core.NAMES.index(f)])
            obs = obs[~np.isnan(obs)]
            pos = np.searchsorted(edges, obs, side="right")
            ax.bar([f"{v:g}" for v in obs], vals[pos], color=MCOL["ebm"], width=0.5)
            ax.set_xlabel("feature value", fontsize=8)
        else:
            step = edges[1] - edges[0]
            x = np.concatenate([[edges[0] - step], edges, [edges[-1] + step]])
            ax.stairs(vals, x[:len(vals) + 1], color=MCOL["ebm"], lw=2, baseline=None)
            q = np.percentile(edges, [1, 99])
            ax.set_xlim(q[0], q[1])
        ax.axhline(0, color=PL.INK_2, lw=0.8)
        ax.set_title(f"{f}{miss}", fontsize=9)
        ax.set_ylabel("log-odds contribution", fontsize=8)
    _suptitle(fig, "Frozen EBM: shape functions of the six most important main effects",
              "Additive log-odds contribution by feature value (x-axis clipped to the 1st-99th percentile of bin edges; "
              "few-valued features as bars)")
    return save(fig, "ebm_shape_functions.png")


# --------------------------------------------------------------------------- agreement / stability / faithfulness
def _dot(ax, df, ycol, x, lo, hi, color):
    y = np.arange(len(df))[::-1]
    ax.errorbar(df[x], y, xerr=[df[x] - df[lo], df[hi] - df[x]], fmt="o", color=color, ms=5, elinewidth=1.3,
                markeredgecolor=PL.SURFACE)
    ax.set_yticks(y, df[ycol])


def fig_agreement():
    PL.apply_style()
    s = pd.read_csv(TAB / "agreement_local_shap_lime_summary.csv")
    s = s[(s.lime_variant == "LIME run 0")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    cells = ["all", "seen_churn", "seen_stay", "unseen_churn", "unseen_stay"]
    off = np.linspace(-0.3, 0.3, len(cells))
    for ax, met, lab in zip(axes, ["top5_overlap", "kendall_tau"], ["Top-5 overlap", "Kendall tau-b (|attribution|)"]):
        for k, c in enumerate(cells):
            g = s[s.cell == c].set_index("model").reindex(X.MODELS)
            y = np.arange(len(X.MODELS))[::-1] + off[k]
            ax.errorbar(g[met], y, xerr=[g[met] - g[met + "_lo"], g[met + "_hi"] - g[met]], fmt="o" if c == "all" else ".",
                        color=PL.INK if c == "all" else PL.CATEGORICAL[k], ms=6 if c == "all" else 5, elinewidth=1,
                        label=c.replace("_", " "))
        ax.set_yticks(np.arange(len(X.MODELS))[::-1], [LABEL[m] for m in X.MODELS])
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[1].legend(fontsize=7.5, loc="lower right")
    _suptitle(fig, "Local SHAP-LIME agreement, 120 February users (LIME run 0; mean, 95% bootstrap CI)",
              "Common set: 30 users per seen/unseen x churn/stay cell", legend_ax=axes[1])
    return save(fig, "agreement_local_shap_lime.png")


def fig_cross_model():
    PL.apply_style()
    c = pd.read_csv(TAB / "agreement_cross_model.csv")
    c = c[c.method == "shap_p"]
    M = pd.DataFrame(np.eye(len(X.MODELS)), X.MODELS, X.MODELS)
    for _, r in c.iterrows():
        M.loc[r.model_a, r.model_b] = M.loc[r.model_b, r.model_a] = r.kendall_tau
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(M.to_numpy(), cmap=PL.SEQUENTIAL, vmin=0, vmax=1)
    for i in range(len(M)):
        for j in range(len(M)):
            v = M.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color=PL.SURFACE if v > 0.7 else PL.INK)
    ax.set_xticks(range(len(M)), [LABEL[m] for m in X.MODELS], rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(M)), [LABEL[m] for m in X.MODELS], fontsize=8.5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Kendall tau-b")
    PL.titled(ax, "Cross-model agreement of global SHAP rankings", "49 features; population-weighted mean |SHAP|")
    return save(fig, "agreement_cross_model.png")


def fig_stability():
    PL.apply_style()
    s = pd.read_csv(TAB / "stability_local_summary.csv")
    s = s[s.cell == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    srcs = list(SRC_COL)
    off = np.linspace(-0.22, 0.22, len(srcs))
    for ax, met, lab in zip(axes, ["top5_overlap", "kendall_tau"], ["Top-5 overlap across 10 runs (pairwise)",
                                                                     "Kendall tau-b across 10 runs (pairwise)"]):
        for k, src in enumerate(srcs):
            g = s[s.source == src].set_index("model").reindex(X.MODELS)
            y = np.arange(len(X.MODELS))[::-1] + off[k]
            ax.errorbar(g[met], y, xerr=[g[met] - g[met + "_lo"], g[met + "_hi"] - g[met]], fmt="o", color=SRC_COL[src],
                        ms=5, elinewidth=1.2, markeredgecolor=PL.SURFACE, label=src)
        ax.set_yticks(np.arange(len(X.MODELS))[::-1], [LABEL[m] for m in X.MODELS])
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].legend(fontsize=7.5, loc="lower left")
    _suptitle(fig, "Local explanation stability, 120 February users (mean, 95% bootstrap CI)",
              "No model is retrained: variation comes only from the explainer seed, the background sample or LIME's seed",
              legend_ax=axes[0])
    return save(fig, "stability_local.png")


def fig_rank_intervals(model=X.REFERENCE):
    PL.apply_style()
    r = pd.read_csv(TAB / "stability_global_ranks.csv")
    r = r[r.model == model].sort_values("rank_full").head(TOPN)
    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    y = np.arange(len(r))[::-1]
    ax.errorbar(r.rank_median, y, xerr=[r.rank_median - r.rank_p2_5, r.rank_p97_5 - r.rank_median], fmt="o",
                color=MCOL[model], ms=5, elinewidth=1.4, markeredgecolor=PL.SURFACE)
    ax.set_yticks(y, r.feature, fontsize=8.5)
    ax.set_xlabel("Global SHAP rank (1 = most important); median and 95% interval")
    ax.grid(axis="y", visible=False)
    PL.titled(ax, f"{LABEL[model]}: global rank uncertainty",
              f"{X.BOOT_GLOBAL} stratified bootstrap resamples of the 1,200-user global sample")
    return save(fig, f"stability_global_rank_intervals_{model}.png")


def fig_faithfulness():
    PL.apply_style()
    s = pd.read_csv(TAB / "faithfulness_local_summary.csv")
    s = s[s.k.astype(str).isin([str(k) for k in X.FAITH_K])].copy()
    s["k"] = s.k.astype(int)
    meths = {"shap_local": ("Local SHAP", PL.CATEGORICAL[0]), "lime_local": ("Local LIME", PL.CATEGORICAL[1]),
             "shap_global": ("Global SHAP", PL.CATEGORICAL[6]), "perm_global": ("Permutation", PL.CATEGORICAL[2])}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    off = np.linspace(-0.27, 0.27, len(meths))
    for ax, k in zip(axes, X.FAITH_K):
        for i, (mk, (lab, col)) in enumerate(meths.items()):
            g = s[(s.k == k) & (s.method == mk)].set_index("model").reindex(X.MODELS)
            y = np.arange(len(X.MODELS))[::-1] + off[i]
            ax.errorbar(g.diff_vs_random, y, xerr=[g.diff_vs_random - g.diff_lo, g.diff_hi - g.diff_vs_random], fmt="o",
                        color=col, ms=4.5, elinewidth=1.1, markeredgecolor=PL.SURFACE, label=lab)
        ax.axvline(0, color=PL.INK_2, lw=1)
        ax.set_title(f"Remove top {k}", fontsize=10)
        ax.set_xlabel("|Δp| beyond random size-matched sets")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(X.MODELS))[::-1], [LABEL[m] for m in X.MODELS])
    axes[-1].legend(fontsize=7.5, loc="lower right")
    _suptitle(fig, "Local faithfulness: prediction change when the top-k features are replaced by real Aug-Dec values",
              "120 February users x 30 donor rows; difference from 50 random feature sets of the same size "
              "(mean, 95% bootstrap CI); > 0 = explanation points at features that matter more than random", legend_ax=axes[-1])
    return save(fig, "faithfulness_local.png")


def fig_faithfulness_global():
    PL.apply_style()
    s = pd.read_csv(TAB / "faithfulness_global_summary.csv")
    s = s[s.method.isin(["shap_global", "perm_global", "lime_global"])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    meths = {"shap_global": ("SHAP", PL.CATEGORICAL[0]), "perm_global": ("Permutation", PL.CATEGORICAL[2]),
             "lime_global": ("LIME (common set)", PL.CATEGORICAL[1])}
    off = np.linspace(-0.22, 0.22, len(meths))
    for ax, k in zip(axes, X.FAITH_K):
        y0 = np.arange(len(X.MODELS))[::-1]
        g0 = s[(s.k == k)].drop_duplicates("model").set_index("model").reindex(X.MODELS)
        ax.barh(y0, g0.random_ap_drop_p95, height=0.8, color=PL.GRID, label="Random sets: 95th percentile")
        for i, (mk, (lab, col)) in enumerate(meths.items()):
            g = s[(s.k == k) & (s.method == mk)].set_index("model").reindex(X.MODELS)
            ax.plot(g.ap_drop, y0 + off[i], "o", color=col, ms=5, markeredgecolor=PL.SURFACE, label=lab)
        ax.set_title(f"Remove top {k} (global ranking)", fontsize=10)
        ax.set_xlabel("PR-AUC drop, all February users")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(X.MODELS))[::-1], [LABEL[m] for m in X.MODELS])
    axes[-1].legend(fontsize=7.5, loc="lower right")
    _suptitle(fig, "Global faithfulness: PR-AUC drop when the globally top-k features are replaced by Aug-Dec values",
              f"85,663 February users, {X.FAITH_GLOBAL_REPEATS} donor draws; grey bar = 95th percentile of 50 random "
              "size-matched sets", legend_ax=axes[-1])
    return save(fig, "faithfulness_global.png")


def fig_lime_fit():
    PL.apply_style()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    data = [np.load(X.OUT / m / "lime_common.npz")["r2"].ravel() for m in X.MODELS]
    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.55, showfliers=False)
    for p, m in zip(bp["boxes"], X.MODELS):
        p.set_facecolor(MCOL[m])
        p.set_alpha(0.7)
    for k in ("medians",):
        for l in bp[k]:
            l.set_color(PL.INK)
    ax.set_yticks(range(1, len(X.MODELS) + 1), [LABEL[m] for m in X.MODELS])
    ax.set_xlabel("LIME surrogate R² (weighted, on its own perturbation sample)")
    ax.grid(axis="y", visible=False)
    PL.titled(ax, "LIME local-fit quality (120 users x 10 seeds per model)",
              "Low R² = the linear surrogate explains little of the model's local behaviour")
    return save(fig, "lime_local_fit_r2.png")


def fig_december():
    f = X.OUT / "december" / "december_cells_mean_shap.csv"
    if not f.exists():
        return None
    PL.apply_style()
    T = pd.read_csv(f)
    s = pd.read_csv(X.OUT / "december" / "december_cells_summary.csv").set_index("cell")
    top = T.groupby("feature").mean_abs_shap_p.mean().sort_values(ascending=False).index[:12][::-1]
    cells = {"A_spike_auto41_churn": ("A: auto-renew, method 41, CHURNED (spike)", PL.CATEGORICAL[7]),
             "B_auto41_stay": ("B: auto-renew, method 41, stayed", PL.CATEGORICAL[0]),
             "C_other_churn": ("C: other churners", PL.CATEGORICAL[3])}
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(top))
    off = {k: o for k, o in zip(cells, (0.27, 0, -0.27))}
    for k, (lab, col) in cells.items():
        g = T[T.cell == k].set_index("feature").loc[top]
        ax.barh(y + off[k], g.mean_shap_p, 0.26, color=col,
                label=f"{lab} - mean p = {s.loc[k, 'mean_p_december_stage']:.3f}")
    ax.axvline(0, color=PL.INK_2, lw=1)
    ax.set_yticks(y, top, fontsize=8.5)
    ax.set_xlabel("Mean SHAP value (probability), December-stage CatBoost (fit Aug-Oct)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", visible=False)
    PL.titled(ax, "December 2016 diagnostic (separate from February): spike churners are explained like loyal users",
              f"{X.DEC_PER_CELL} users per cell; background = Aug-Oct rows. Attributions describe the model, not why users left")
    return save(fig, "december_diagnostic_cells.png")


def main():
    X.FIG.mkdir(parents=True, exist_ok=True)
    des = core.design()
    G = pd.read_csv(TAB / "global_importance.csv")
    R = {m: load(m) for m in X.MODELS}
    figs = [fig_global(G, "shap_p", "global_shap.png", "Global SHAP importance on February 2017 (top 20 of 49 features)",
                       "Population-weighted mean |SHAP| on churn probability; 1,200-user stratified sample (600 seen, "
                       "600 unseen); features ordered by mean rank across models", "Mean |SHAP|"),
            fig_global(G, "perm_ap_drop", "global_permutation.png",
                       "Permutation importance on February 2017 (top 20 by SHAP order)",
                       f"PR-AUC drop, all 85,663 users, mean ± SD of {X.PERM_REPEATS} repeats; correlated features share "
                       "importance (see group table)", "PR-AUC drop", err="perm_ap_drop_sd"),
            fig_beeswarm(R, des), fig_seen_unseen(G), fig_showcase(R, des), fig_ebm_shapes(G), fig_agreement(),
            fig_cross_model(), fig_stability(), fig_rank_intervals(), fig_faithfulness(), fig_faithfulness_global(),
            fig_lime_fit(), fig_december()]
    print("figures:", [str(f.name) for f in figs if f])


if __name__ == "__main__":
    main()
