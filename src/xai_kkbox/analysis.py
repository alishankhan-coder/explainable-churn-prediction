"""KKBox explanation analysis: global importance (population-weighted), method and cross-model agreement, local
SHAP-LIME agreement, stability, faithfulness, correctness checks and LIME fit quality. Reads saved per-model outputs
only (no model scoring). Tables -> outputs/xai/kkbox/tables/. Adapted from src/xai_telco/analysis.py.
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from src.xai_kkbox import config as X
from src.xai_kkbox import core
from src.xai_telco.analysis import boot_ci, ranks_desc

TAB = X.OUT / "tables"
NAMES = core.NAMES


def cell_labels(des) -> np.ndarray:
    d = core.datasets()
    r = np.array(des["common_rows_feb"])
    s = np.where(d["feb_seen"][r], "seen", "unseen")
    c = np.where(d["y_feb"][r] == 1, "churn", "stay")
    return np.char.add(np.char.add(s, "_"), c)


def load(model):
    d = X.OUT / model
    sh, st, li, nat = (np.load(d / f) for f in ("shap_main.npz", "shap_stability.npz", "lime_common.npz", "native.npz"))
    return {"shap": sh["values"], "base": sh["base"], "pred": sh["pred"], "rows": sh["rows"],
            "seed_runs": st["seed_runs"], "bg_runs": st["bg_runs"], "lime": li["runs"], "lime_r2": li["r2"],
            "lime_local_pred": li["local_pred"], "lime_model_p": li["model_p"], "native": nat["values"],
            "ebm_term_importance": nat["term_importance"] if "term_importance" in nat else None,
            "ebm_term_names": nat["term_names"] if "term_names" in nat else None,
            "perm": pd.read_csv(d / "permutation_importance.csv")}


def wmean_abs(S, w):
    return (np.abs(S) * w[:, None]).sum(0) / w.sum()


# --------------------------------------------------------------------------- global importance
def global_importance(R, des):
    gpos = core.explained_index(des, des["global_rows_feb"])
    cpos = core.explained_index(des, des["common_rows_feb"])
    w = core.global_weights(des)
    seen = core.datasets()["feb_seen"][np.array(des["global_rows_feb"])]
    out = []
    for m, r in R.items():
        perm = r["perm"][r["perm"].kind == "feature"].groupby("unit")
        S = r["shap"][gpos]
        cols = {"shap_p": wmean_abs(S[:, :, 0], w), "shap_logit": wmean_abs(S[:, :, 1], w),
                "shap_p_seen": np.abs(S[seen, :, 0]).mean(0), "shap_p_unseen": np.abs(S[~seen, :, 0]).mean(0),
                "shap_p_common": np.abs(r["shap"][cpos, :, 0]).mean(0),
                "lime_run0": np.abs(r["lime"][0]).mean(0), "lime_mean10": np.abs(r["lime"].mean(0)).mean(0),
                "perm_ap_drop": perm.drop_average_precision.mean().reindex(NAMES).to_numpy(),
                "perm_ap_drop_sd": perm.drop_average_precision.std().reindex(NAMES).to_numpy(),
                "perm_roc_drop": perm.drop_roc_auc.mean().reindex(NAMES).to_numpy(),
                "native": wmean_abs(r["native"][gpos], w)}
        if r["ebm_term_importance"] is not None:
            cols["ebm_term_importance_main"] = np.asarray(r["ebm_term_importance"])[:len(NAMES)]
        df = pd.DataFrame(cols, index=NAMES)
        for c in ["shap_p", "shap_logit", "shap_p_seen", "shap_p_unseen", "lime_run0", "perm_ap_drop", "native"]:
            df[f"rank_{c}"] = ranks_desc(df[c].clip(lower=0) if c == "perm_ap_drop" else df[c])
        df.insert(0, "model", m)
        out.append(df.reset_index(names="feature"))
    return pd.concat(out, ignore_index=True)


def ebm_terms(R):
    r = R["ebm"]
    return pd.DataFrame({"term": r["ebm_term_names"], "importance": r["ebm_term_importance"],
                         "is_pair": [" & " in str(t) for t in r["ebm_term_names"]]}).sort_values("importance",
                                                                                              ascending=False)


def directions(R, des):
    """Direction of each feature's effect: Spearman correlation between the feature value and its SHAP value over
    the global sample (NaN rows excluded), plus mean SHAP for rows where the feature is missing."""
    d = core.datasets()
    g = np.array(des["global_rows_feb"])
    gpos = core.explained_index(des, g)
    Z = d["Z_feb"][g]
    rows = []
    for m, r in R.items():
        S = r["shap"][gpos, :, 0]
        for j, f in enumerate(NAMES):
            ok = ~np.isnan(Z[:, j])
            rho = (spearmanr(Z[ok, j], S[ok, j]).statistic if j >= core.N_CAT and ok.sum() > 10
                   and np.std(Z[ok, j]) > 0 and np.std(S[ok, j]) > 0 else np.nan)
            rows.append({"model": m, "feature": f, "spearman_value_vs_shap": rho,
                         "share_missing": float(np.mean(~ok)),
                         "mean_shap_when_missing": float(S[~ok, j].mean()) if (~ok).any() else np.nan})
    return pd.DataFrame(rows)


def global_agreement(G):
    methods = {"SHAP": "shap_p", "SHAP(logit)": "shap_logit", "LIME": "lime_run0", "Permutation": "perm_ap_drop",
               "Native": "native"}
    rows = []
    for m, g in G.groupby("model", sort=False):
        pairs = list(combinations(methods.items(), 2))
        if m == "ebm":
            pairs += [(a, ("EBM term importance", "ebm_term_importance_main")) for a in methods.items()]
        for (a, ca), (b, cb) in pairs:
            va, vb = g[ca].clip(lower=0).to_numpy(), g[cb].clip(lower=0).to_numpy()
            rows.append({"model": m, "method_a": a, "method_b": b, "kendall_tau": core.kendall_abs(va, vb),
                         "top5_overlap": core.topk_overlap(va, vb, 5), "top10_overlap": core.topk_overlap(va, vb, 10)})
    return pd.DataFrame(rows)


def cross_model(G):
    rows = []
    for meth in ["shap_p", "lime_run0", "perm_ap_drop"]:
        P = G.pivot(index="feature", columns="model", values=meth).clip(lower=0)
        for a, b in combinations(X.MODELS, 2):
            rows.append({"method": meth, "model_a": a, "model_b": b, "kendall_tau": core.kendall_abs(P[a], P[b]),
                         "top5_overlap": core.topk_overlap(P[a], P[b], 5),
                         "top10_overlap": core.topk_overlap(P[a], P[b], 10)})
    df = pd.DataFrame(rows)
    summ = df.groupby("method").agg(kendall_mean=("kendall_tau", "mean"), kendall_min=("kendall_tau", "min"),
                                    top5_mean=("top5_overlap", "mean"), top10_mean=("top10_overlap", "mean"))
    return df, summ.reset_index()


# --------------------------------------------------------------------------- local SHAP-LIME agreement
def local_agreement(R, des):
    cpos = core.explained_index(des, des["common_rows_feb"])
    cells = cell_labels(des)
    recs, cases = [], []
    for m, r in R.items():
        S = r["shap"][cpos, :, 0]
        for variant, L in (("LIME run 0", r["lime"][0]), ("LIME mean of 10 runs", r["lime"].mean(0))):
            for i in range(len(cpos)):
                recs.append({"model": m, "lime_variant": variant, "i": i, "cell": cells[i],
                             "top5_overlap": core.topk_overlap(S[i], L[i], 5),
                             "top3_overlap": core.topk_overlap(S[i], L[i], 3),
                             "kendall_tau": core.kendall_abs(S[i], L[i]),
                             "sign_agree_top5": core.sign_agreement(S[i], L[i], 5),
                             "lime_r2": float(r["lime_r2"][0][i])})
        kt = np.array([core.kendall_abs(S[i], r["lime"][0][i]) for i in range(len(cpos))])
        for i in np.argsort(kt)[:3]:
            cases.append({"model": m, "feb_row": des["common_rows_feb"][i], "cell": cells[i], "kendall_tau": kt[i],
                          "shap_top5": ", ".join(f"{NAMES[j]} ({S[i][j]:+.3f})" for j in np.argsort(-np.abs(S[i]))[:5]),
                          "lime_top5": ", ".join(f"{NAMES[j]} ({r['lime'][0][i][j]:+.3f})"
                                                 for j in np.argsort(-np.abs(r["lime"][0][i]))[:5]),
                          "lime_r2": float(r["lime_r2"][0][i])})
    df = pd.DataFrame(recs)
    summ = []
    for keys, g in list(df.groupby(["model", "lime_variant"], sort=False)) + \
            [((m, "LIME run 0", c), g) for (m, c), g in df[df.lime_variant == "LIME run 0"].groupby(["model", "cell"])]:
        s = {"model": keys[0], "lime_variant": keys[1], "cell": keys[2] if len(keys) > 2 else "all"}
        for c in ["top5_overlap", "top3_overlap", "kendall_tau", "sign_agree_top5"]:
            s[c] = g[c].mean()
            s[c + "_lo"], s[c + "_hi"] = boot_ci(g[c])
        summ.append(s)
    return df, pd.DataFrame(summ), pd.DataFrame(cases)


def feature_level_disagreement(G):
    g = G.copy()
    g["rank_diff_lime_minus_shap"] = g.rank_lime_run0 - g.rank_shap_p_common if "rank_shap_p_common" in g else np.nan
    g["rank_shap_common"] = g.groupby("model").shap_p_common.transform(lambda v: ranks_desc(v))
    g["rank_diff_lime_minus_shap"] = g.rank_lime_run0 - g.rank_shap_common
    return g.loc[g.rank_diff_lime_minus_shap.abs() >= 10, ["model", "feature", "rank_shap_common", "rank_lime_run0",
                                                           "rank_diff_lime_minus_shap", "shap_p_common", "lime_run0"]]


# --------------------------------------------------------------------------- stability
def local_stability(R, des):
    groups = des["groups"]
    gid = {f: g for g, fs in groups.items() for f in fs}
    cells = cell_labels(des)
    recs, exch = [], []
    for m, r in R.items():
        sources = {"SHAP explainer seed": r["seed_runs"][..., 0], "SHAP background resample": r["bg_runs"][..., 0],
                   "LIME seed": r["lime"]}
        for src, A in sources.items():                    # [runs, users, features]
            nrun, ncust, _ = A.shape
            for i in range(ncust):
                runs = [A[k, i] for k in range(nrun)]
                mean = A[:, i].mean(0)
                top = np.argsort(-np.abs(mean))[:5]
                rk = np.array([ranks_desc(x) for x in runs])
                recs.append({"model": m, "source": src, "i": i, "cell": cells[i],
                             "top5_overlap": core.pairwise(runs, lambda a, b: core.topk_overlap(a, b, 5)),
                             "top3_overlap": core.pairwise(runs, lambda a, b: core.topk_overlap(a, b, 3)),
                             "kendall_tau": core.pairwise(runs, core.kendall_abs),
                             "sign_stability_top5": float(np.mean([np.mean(np.sign(A[:, i, j]) == np.sign(mean[j]))
                                                                   for j in top])),
                             "rank_sd_top5": float(rk[:, top].std(0).mean())})
                top8 = list(np.argsort(-np.abs(mean))[:8])
                absA = np.abs(A[:, i])
                for a, b in combinations(top8, 2):
                    dd = np.sign(absA[:, a] - absA[:, b])
                    flips = np.mean([dd[k] != dd[l] for k, l in combinations(range(nrun), 2)])
                    same = gid[NAMES[a]] == gid[NAMES[b]] and len(groups[gid[NAMES[a]]]) > 1
                    exch.append({"model": m, "source": src, "pair_type": "within group" if same else "between groups",
                                 "flip_rate": flips})
    df = pd.DataFrame(recs)
    summ = []
    for keys, g in list(df.groupby(["model", "source"], sort=False)) + \
            [((m, s, c), g) for (m, s, c), g in df.groupby(["model", "source", "cell"])]:
        row = {"model": keys[0], "source": keys[1], "cell": keys[2] if len(keys) > 2 else "all", "runs": X.REPEATS,
               "users": g.i.nunique()}
        for c in ["top5_overlap", "top3_overlap", "kendall_tau", "sign_stability_top5", "rank_sd_top5"]:
            row[c] = g[c].mean()
            row[c + "_lo"], row[c + "_hi"] = boot_ci(g[c])
        summ.append(row)
    ex = pd.DataFrame(exch)
    exs = ex.groupby(["model", "source", "pair_type"]).agg(pairs=("flip_rate", "size"),
                                                         flip_rate=("flip_rate", "mean")).reset_index()
    return df, pd.DataFrame(summ), exs


def global_stability(R, des):
    gpos = core.explained_index(des, des["global_rows_feb"])
    w = core.global_weights(des)
    seen = core.datasets()["feb_seen"][np.array(des["global_rows_feb"])]
    rng = np.random.default_rng(X.SEED)
    si, ui = np.where(seen)[0], np.where(~seen)[0]
    boots = [np.concatenate([rng.choice(si, len(si)), rng.choice(ui, len(ui))]) for _ in range(X.BOOT_GLOBAL)]
    rank_rows, summ = [], []
    for m, r in R.items():
        S = np.abs(r["shap"][gpos, :, 0])
        full = (S * w[:, None]).sum(0) / w.sum()
        B = np.array([(S[b] * w[b, None]).sum(0) / w[b].sum() for b in boots])
        rk = np.array([ranks_desc(x) for x in B])
        rf = ranks_desc(full)
        for j, f in enumerate(NAMES):
            rank_rows.append({"model": m, "feature": f, "rank_full": rf[j], "rank_median": np.median(rk[:, j]),
                              "rank_p2_5": np.percentile(rk[:, j], 2.5), "rank_p97_5": np.percentile(rk[:, j], 97.5),
                              "top5_frequency": float(np.mean(rk[:, j] <= 5))})
        summ.append({"model": m, "source": f"SHAP global, stratified bootstrap of the global sample ({X.BOOT_GLOBAL})",
                     "kendall": float(np.mean([core.kendall_abs(b, full) for b in B])),
                     "top5_overlap": float(np.mean([core.topk_overlap(b, full, 5) for b in B]))})
        for src, A in (("SHAP global, background resamples (10, common set)", r["bg_runs"][..., 0]),
                       ("SHAP global, explainer seeds (10, common set)", r["seed_runs"][..., 0]),
                       ("LIME global, seeds (10, common set)", r["lime"])):
            Gs = [np.abs(A[k]).mean(0) for k in range(A.shape[0])]
            summ.append({"model": m, "source": src, "kendall": core.pairwise(Gs, core.kendall_abs),
                         "top5_overlap": core.pairwise(Gs, lambda a, b: core.topk_overlap(a, b, 5))})
        P = r["perm"][r["perm"].kind == "feature"].pivot(index="repeat", columns="unit",
                                                         values="drop_average_precision")[NAMES]
        Ps = [P.iloc[k].clip(lower=0).to_numpy() for k in range(len(P))]
        summ.append({"model": m, "source": f"Permutation importance, single repeats ({X.PERM_REPEATS})",
                     "kendall": core.pairwise(Ps, core.kendall_abs),
                     "top5_overlap": core.pairwise(Ps, lambda a, b: core.topk_overlap(a, b, 5))})
    return pd.DataFrame(rank_rows), pd.DataFrame(summ)


# --------------------------------------------------------------------------- faithfulness
def faithfulness():
    loc_rows, glob_rows = [], []
    for m in X.MODELS:
        L = pd.read_csv(X.OUT / m / "faithfulness_local.csv")
        for k in X.FAITH_K:
            Lk = L[L.k == k]
            r_all = Lk[Lk.method == "random"]
            r_mean = r_all.groupby("row").abs_change.mean()
            for meth in ["shap_local", "lime_local", "shap_global", "perm_global"]:
                e = Lk[Lk.method == meth].set_index("row").abs_change.reindex(r_mean.index)
                diff = e - r_mean
                pct = [float(np.mean(r_all[r_all.row == row].abs_change.to_numpy() < e.loc[row])) for row in e.index]
                lo, hi = boot_ci(diff)
                loc_rows.append({"model": m, "method": meth, "k": k, "mean_abs_change": e.mean(),
                                 "random_mean_abs_change": r_mean.mean(), "diff_vs_random": diff.mean(),
                                 "diff_lo": lo, "diff_hi": hi, "share_users_above_random_mean": float(np.mean(diff > 0)),
                                 "mean_percentile_in_random": float(np.mean(pct)),
                                 "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff != 0) else np.nan})
        G = L[L.method.isin(["shap_top_group", "random_group_size"])]
        rmean = G[G.method == "random_group_size"].groupby("row").abs_change.mean()
        e = G[G.method == "shap_top_group"].set_index("row").abs_change.reindex(rmean.index)
        diff = e - rmean
        lo, hi = boot_ci(diff)
        loc_rows.append({"model": m, "method": "shap_top_group (joint group removal)", "k": "group size",
                         "mean_abs_change": e.mean(), "random_mean_abs_change": rmean.mean(),
                         "diff_vs_random": diff.mean(), "diff_lo": lo, "diff_hi": hi,
                         "share_users_above_random_mean": float(np.mean(diff > 0)), "mean_percentile_in_random": np.nan,
                         "wilcoxon_p": float(wilcoxon(diff).pvalue)})
        Gl = pd.read_csv(X.OUT / m / "faithfulness_global.csv")
        for (meth, k), g in Gl.groupby(["method", "k"]):
            if meth in ("random", "random_group_size"):
                continue
            ctrl = "random" if meth in ("shap_global", "perm_global", "lime_global") else "random_group_size"
            rnd = Gl[(Gl.method == ctrl) & (Gl.k == k)]
            by_set = rnd.groupby("features").drop_average_precision.mean()
            v = g.drop_average_precision.mean()
            glob_rows.append({"model": m, "method": meth, "k": k, "features": g.features.iloc[0], "ap_drop": v,
                              "ap_drop_sd_over_repeats": g.drop_average_precision.std(),
                              "random_ap_drop_mean": by_set.mean(), "random_ap_drop_p95": by_set.quantile(0.95),
                              "share_random_sets_below": float(np.mean(by_set < v)),
                              "mean_abs_change": g.mean_abs_change.mean()})
    return pd.DataFrame(loc_rows), pd.DataFrame(glob_rows)


# --------------------------------------------------------------------------- checks
def correctness(R, des):
    rows = []
    for m, r in R.items():
        add = np.abs(r["shap"].sum(1) + r["base"] - r["pred"]).max()
        sc = 0 if m == "decision_tree" else 1
        S, N = r["shap"][:, :, sc], r["native"]
        info = json.loads((X.OUT / m / "native_info.json").read_text())["kind"]
        rows.append({"model": m, "shap_additivity_max_abs_error": float(add), "native_explainer": info,
                     "compared_scale": ["p", "logit"][sc], "native_vs_shap_max_abs_diff": float(np.abs(S - N).max()),
                     "native_vs_shap_median_abs_diff": float(np.median(np.abs(S - N))),
                     "native_vs_shap_local_kendall_mean": float(np.mean([core.kendall_abs(S[i], N[i])
                                                                         for i in range(len(S))])),
                     "native_vs_shap_global_kendall": core.kendall_abs(np.abs(S).mean(0), np.abs(N).mean(0)),
                     "native_vs_shap_global_top5": core.topk_overlap(np.abs(S).mean(0), np.abs(N).mean(0), 5),
                     "exact_reference": m in ("ebm", "logistic_regression")})
    return pd.DataFrame(rows)


def lime_fit(R, des):
    cells = cell_labels(des)
    rows = []
    for m, r in R.items():
        r2, err = r["lime_r2"], np.abs(r["lime_local_pred"] - r["lime_model_p"])
        for c in ["all"] + sorted(set(cells)):
            msk = np.ones(len(cells), bool) if c == "all" else cells == c
            rows.append({"model": m, "cell": c, "lime_r2_mean": float(r2[:, msk].mean()),
                         "lime_r2_median": float(np.median(r2[:, msk])), "lime_r2_p10": float(np.percentile(r2[:, msk], 10)),
                         "share_r2_below_0_2": float(np.mean(r2[:, msk] < 0.2)),
                         "abs_local_pred_error_mean": float(err[:, msk].mean())})
    return pd.DataFrame(rows)


def scale_comparison(R, des):
    gpos = core.explained_index(des, des["global_rows_feb"])
    w = core.global_weights(des)
    return pd.DataFrame([{"model": m, "global_kendall_p_vs_logit": core.kendall_abs(wmean_abs(r["shap"][gpos, :, 0], w),
                                                                                   wmean_abs(r["shap"][gpos, :, 1], w)),
                          "global_top5_p_vs_logit": core.topk_overlap(wmean_abs(r["shap"][gpos, :, 0], w),
                                                                      wmean_abs(r["shap"][gpos, :, 1], w), 5),
                          "local_kendall_mean": float(np.mean([core.kendall_abs(r["shap"][i, :, 0], r["shap"][i, :, 1])
                                                               for i in range(len(r["shap"]))]))}
                         for m, r in R.items()])


def showcase(R, des):
    d = core.datasets()
    cpos = {row: i for i, row in enumerate(des["common_rows_feb"])}
    out = []
    for lab, row in des["showcase_rows_feb"].items():
        pos = core.explained_index(des, [row])[0]
        z = d["Z_feb"][row]
        for m, r in R.items():
            S = r["shap"][pos, :, 0]
            L = r["lime"][0][cpos[row]]
            out.append({"case": lab, "feb_row": row, "seen": bool(d["feb_seen"][row]), "churn": int(d["y_feb"][row]),
                        "model": m, "p": float(r["pred"][pos, 0]), "base_p": float(r["base"][pos, 0]),
                        "shap_top5": "; ".join(f"{NAMES[j]}={_v(z[j])} ({S[j]:+.3f})" for j in np.argsort(-np.abs(S))[:5]),
                        "lime_top5": "; ".join(f"{NAMES[j]} ({L[j]:+.3f})" for j in np.argsort(-np.abs(L))[:5]),
                        "lime_r2": float(r["lime_r2"][0][cpos[row]])})
    return pd.DataFrame(out)


def _v(x):
    return "NaN" if np.isnan(x) else f"{x:.4g}"


def group_importance(R):
    rows = []
    for m, r in R.items():
        p = r["perm"]
        g = p[p.kind == "group"].groupby("unit").agg(size=("size", "first"), ap_drop=("drop_average_precision", "mean"),
                                                     ap_drop_sd=("drop_average_precision", "std"))
        for u, x in g.iterrows():
            members = p[(p.kind == "feature")]
            rows.append({"model": m, "group": u, "size": int(x["size"]), "group_ap_drop": x.ap_drop,
                         "group_ap_drop_sd": x.ap_drop_sd})
    return pd.DataFrame(rows)


def runtime():
    rows = []
    for m in X.MODELS:
        t = json.loads((X.OUT / m / "timing.json").read_text())
        rows.append({"model": m, **{f"{k}_s": v["seconds"] for k, v in t.items()}})
    return pd.DataFrame(rows)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    des = core.design()
    R = {m: load(m) for m in X.MODELS}
    G = global_importance(R, des)
    G.to_csv(TAB / "global_importance.csv", index=False)
    ebm_terms(R).to_csv(TAB / "ebm_term_importance.csv", index=False)
    directions(R, des).to_csv(TAB / "feature_effect_directions.csv", index=False)
    global_agreement(G).to_csv(TAB / "agreement_global_methods.csv", index=False)
    cm, cms = cross_model(G)
    cm.to_csv(TAB / "agreement_cross_model.csv", index=False)
    cms.to_csv(TAB / "agreement_cross_model_summary.csv", index=False)
    la, las, cases = local_agreement(R, des)
    la.to_csv(TAB / "agreement_local_shap_lime.csv", index=False)
    las.to_csv(TAB / "agreement_local_shap_lime_summary.csv", index=False)
    cases.to_csv(TAB / "disagreement_cases.csv", index=False)
    feature_level_disagreement(G).to_csv(TAB / "disagreement_features.csv", index=False)
    ls, lss, exs = local_stability(R, des)
    ls.to_csv(TAB / "stability_local.csv", index=False)
    lss.to_csv(TAB / "stability_local_summary.csv", index=False)
    exs.to_csv(TAB / "stability_exchange_summary.csv", index=False)
    gr, gs = global_stability(R, des)
    gr.to_csv(TAB / "stability_global_ranks.csv", index=False)
    gs.to_csv(TAB / "stability_global_summary.csv", index=False)
    fl, fg = faithfulness()
    fl.to_csv(TAB / "faithfulness_local_summary.csv", index=False)
    fg.to_csv(TAB / "faithfulness_global_summary.csv", index=False)
    group_importance(R).to_csv(TAB / "group_permutation_importance.csv", index=False)
    correctness(R, des).to_csv(TAB / "correctness_checks.csv", index=False)
    lime_fit(R, des).to_csv(TAB / "lime_local_fit.csv", index=False)
    scale_comparison(R, des).to_csv(TAB / "output_scale_comparison.csv", index=False)
    showcase(R, des).to_csv(TAB / "showcase_local_explanations.csv", index=False)
    runtime().to_csv(TAB / "runtime.csv", index=False)
    print("tables written to", TAB)


if __name__ == "__main__":
    main()
