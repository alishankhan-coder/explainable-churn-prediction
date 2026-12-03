"""Phase 4 analysis: global importance, SHAP-LIME agreement, cross-model agreement, stability, correlated-feature
exchange, faithfulness and output-scale comparisons. Reads the saved per-model outputs only (no model scoring).
Tables -> outputs/xai/telco/tables/.
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, wilcoxon

from src.xai_telco import config as X
from src.xai_telco import core

TAB = X.OUT / "tables"


def boot_ci(v, n=X.N_BOOT, seed=X.SEED):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ranks_desc(v):
    """Rank 1 = most important (by absolute value); ties averaged."""
    return pd.Series(-np.abs(np.asarray(v))).rank(method="average").to_numpy()


def load(model):
    d = X.OUT / model
    sh = np.load(d / "shap_test.npz")
    st = np.load(d / "shap_stability.npz")
    li = np.load(d / "lime_common.npz")
    nat = np.load(d / "native.npz")
    perm = pd.read_csv(d / "permutation_importance.csv")
    return {"shap": sh["values"], "shap_base": sh["base"], "pred": sh["pred"], "seed_runs": st["seed_runs"],
            "bg_runs": st["bg_runs"], "lime": li["runs"], "lime_r2": li["r2"],
            "lime_cal": li["cal_runs"] if "cal_runs" in li else None, "native": nat["values"],
            "ebm_term_importance": nat["term_importance"] if "term_importance" in nat else None, "perm": perm}


# --------------------------------------------------------------------------- global importance
def global_importance(R, names, rows):
    out = []
    for m, r in R.items():
        perm = r["perm"][r["perm"].kind == "feature"].groupby("unit")
        pi_ap = perm.drop_average_precision.mean().reindex(names)
        pi_sd = perm.drop_average_precision.std().reindex(names)
        pi_roc = perm.drop_roc_auc.mean().reindex(names)
        cols = {"shap_p_raw": np.abs(r["shap"][:, :, 0]).mean(0), "shap_logit": np.abs(r["shap"][:, :, 1]).mean(0),
                "shap_p_cal": np.abs(r["shap"][:, :, 2]).mean(0),
                "shap_p_raw_common100": np.abs(r["shap"][rows, :, 0]).mean(0),
                "lime_run0": np.abs(r["lime"][0]).mean(0), "lime_mean10": np.abs(r["lime"].mean(0)).mean(0),
                "perm_ap_drop": pi_ap.to_numpy(), "perm_ap_drop_sd": pi_sd.to_numpy(),
                "perm_roc_drop": pi_roc.to_numpy(), "native": np.abs(r["native"]).mean(0)}
        if r["ebm_term_importance"] is not None:
            cols["ebm_term_importance"] = r["ebm_term_importance"]
        df = pd.DataFrame(cols, index=names)
        for c in ["shap_p_raw", "shap_logit", "lime_run0", "perm_ap_drop", "native"]:
            df[f"rank_{c}"] = ranks_desc(df[c].clip(lower=0) if c == "perm_ap_drop" else df[c])
        df.insert(0, "model", m)
        out.append(df.reset_index(names="feature"))
    return pd.concat(out, ignore_index=True)


def global_agreement(G):
    """Per model: Kendall tau-b and top-5 overlap between global rankings of the different methods."""
    methods = {"SHAP": "shap_p_raw", "LIME": "lime_run0", "Permutation": "perm_ap_drop",
               "Native": "native", "SHAP(logit)": "shap_logit"}
    rows = []
    for m, g in G.groupby("model", sort=False):
        for (a, ca), (b, cb) in combinations(methods.items(), 2):
            va, vb = g[ca].clip(lower=0).to_numpy(), g[cb].clip(lower=0).to_numpy()
            rows.append({"model": m, "method_a": a, "method_b": b, "kendall_tau": core.kendall_abs(va, vb),
                         "top5_overlap": core.topk_overlap(va, vb, 5), "top3_overlap": core.topk_overlap(va, vb, 3)})
        if m == "ebm":
            for a, ca in methods.items():
                va, vb = g[ca].clip(lower=0).to_numpy(), g["ebm_term_importance"].to_numpy()
                rows.append({"model": m, "method_a": a, "method_b": "EBM term importance",
                             "kendall_tau": core.kendall_abs(va, vb), "top5_overlap": core.topk_overlap(va, vb, 5),
                             "top3_overlap": core.topk_overlap(va, vb, 3)})
    return pd.DataFrame(rows)


def cross_model(G):
    rows = []
    for meth in ["shap_p_raw", "lime_run0", "perm_ap_drop"]:
        P = G.pivot(index="feature", columns="model", values=meth).clip(lower=0)
        for a, b in combinations(X.MODELS, 2):
            rows.append({"method": meth, "model_a": a, "model_b": b,
                         "kendall_tau": core.kendall_abs(P[a], P[b]), "top5_overlap": core.topk_overlap(P[a], P[b], 5),
                         "both_primary": a in X.PRIMARY and b in X.PRIMARY})
    df = pd.DataFrame(rows)
    summ = (df.assign(scope="all six").groupby(["method", "scope"]).agg(
        kendall_mean=("kendall_tau", "mean"), kendall_min=("kendall_tau", "min"), top5_mean=("top5_overlap", "mean"))
            .reset_index())
    summ2 = (df[df.both_primary].assign(scope="primary three").groupby(["method", "scope"]).agg(
        kendall_mean=("kendall_tau", "mean"), kendall_min=("kendall_tau", "min"), top5_mean=("top5_overlap", "mean"))
             .reset_index())
    return df, pd.concat([summ, summ2], ignore_index=True)


# --------------------------------------------------------------------------- local SHAP-LIME agreement
def local_agreement(R, rows, names):
    recs, cases = [], []
    for m, r in R.items():
        S = r["shap"][rows, :, 0]
        for variant, L in (("LIME run 0", r["lime"][0]), ("LIME mean of 10 runs", r["lime"].mean(0))):
            for i in range(len(rows)):
                recs.append({"model": m, "lime_variant": variant, "row": rows[i],
                             "top5_overlap": core.topk_overlap(S[i], L[i], 5),
                             "top3_overlap": core.topk_overlap(S[i], L[i], 3),
                             "kendall_tau": core.kendall_abs(S[i], L[i]),
                             "sign_agree_top5": core.sign_agreement(S[i], L[i], 5),
                             "sign_agree_all": float(np.mean(np.sign(S[i]) == np.sign(L[i])))})
        # documented disagreement cases: the 3 customers with the lowest Kendall (LIME run 0)
        kt = np.array([core.kendall_abs(S[i], r["lime"][0][i]) for i in range(len(rows))])
        for i in np.argsort(kt)[:3]:
            cases.append({"model": m, "row": rows[i], "kendall_tau": kt[i],
                          "shap_top5": ", ".join(f"{names[j]} ({S[i][j]:+.3f})" for j in np.argsort(-np.abs(S[i]))[:5]),
                          "lime_top5": ", ".join(f"{names[j]} ({r['lime'][0][i][j]:+.3f})"
                                                 for j in np.argsort(-np.abs(r["lime"][0][i]))[:5]),
                          "lime_r2": float(r["lime_r2"][0][i])})
    df = pd.DataFrame(recs)
    summ = []
    for (m, v), g in df.groupby(["model", "lime_variant"], sort=False):
        s = {"model": m, "lime_variant": v}
        for c in ["top5_overlap", "top3_overlap", "kendall_tau", "sign_agree_top5", "sign_agree_all"]:
            s[c] = g[c].mean()
            s[c + "_lo"], s[c + "_hi"] = boot_ci(g[c])
        summ.append(s)
    return df, pd.DataFrame(summ), pd.DataFrame(cases)


def feature_level_disagreement(G):
    """Features whose global rank differs by >= 5 positions between SHAP and LIME (per model)."""
    g = G.copy()
    g["rank_diff_lime_minus_shap"] = g.rank_lime_run0 - g.rank_shap_p_raw
    return g.loc[g.rank_diff_lime_minus_shap.abs() >= 5, ["model", "feature", "rank_shap_p_raw", "rank_lime_run0",
                                                          "rank_diff_lime_minus_shap", "shap_p_raw", "lime_run0"]]


# --------------------------------------------------------------------------- stability
def local_stability(R, names, groups):
    recs, exch = [], []
    gid = {f: g for g, fs in groups.items() for f in fs}
    for m, r in R.items():
        sources = {"SHAP explainer seed": r["seed_runs"][:, :, :, 0], "SHAP background bootstrap": r["bg_runs"][:, :, :, 0],
                   "LIME seed": r["lime"]}
        if r["lime_cal"] is not None:
            sources["LIME seed (calibrated p)"] = r["lime_cal"]
        for src, A in sources.items():                    # A: [runs, customers, features]
            nrun, ncust, nf = A.shape
            for i in range(ncust):
                runs = [A[k, i] for k in range(nrun)]
                mean = A[:, i].mean(0)
                top = np.argsort(-np.abs(mean))[:5]
                sign_stab = np.mean([np.mean(np.sign(A[:, i, j]) == np.sign(mean[j])) for j in top])
                rk = np.array([ranks_desc(x) for x in runs])
                recs.append({"model": m, "source": src, "cust": i,
                             "top5_overlap": core.pairwise(runs, lambda a, b: core.topk_overlap(a, b, 5)),
                             "top3_overlap": core.pairwise(runs, lambda a, b: core.topk_overlap(a, b, 3)),
                             "kendall_tau": core.pairwise(runs, core.kendall_abs),
                             "sign_stability_top5": sign_stab,
                             "rank_sd_top5": float(rk[:, top].std(0).mean())})
                # correlated-feature exchange: order-flip rate of feature pairs across runs, within vs between groups,
                # restricted to pairs where both features are in this customer's mean top-8
                top8 = list(np.argsort(-np.abs(mean))[:8])
                absA = np.abs(A[:, i])
                for a, b in combinations(top8, 2):
                    d = np.sign(absA[:, a] - absA[:, b])
                    flips = np.mean([d[k] != d[l] for k, l in combinations(range(nrun), 2)])
                    same = gid[names[a]] == gid[names[b]] and len(groups[gid[names[a]]]) > 1
                    c = np.corrcoef(absA[:, a], absA[:, b])[0, 1] if absA[:, a].std() > 0 and absA[:, b].std() > 0 \
                        else np.nan
                    exch.append({"model": m, "source": src, "pair_type": "within group" if same else "between groups",
                                 "flip_rate": flips, "abs_corr_across_runs": c,
                                 "pair": f"{names[a]}~{names[b]}" if names[a] < names[b] else f"{names[b]}~{names[a]}"})
    df = pd.DataFrame(recs)
    summ = []
    for (m, s), g in df.groupby(["model", "source"], sort=False):
        row = {"model": m, "source": s, "runs": X.REPEATS, "customers": g.cust.nunique()}
        for c in ["top5_overlap", "top3_overlap", "kendall_tau", "sign_stability_top5", "rank_sd_top5"]:
            row[c] = g[c].mean()
            row[c + "_lo"], row[c + "_hi"] = boot_ci(g[c])
        summ.append(row)
    ex = pd.DataFrame(exch)
    exs = ex.groupby(["model", "source", "pair_type"]).agg(pairs=("flip_rate", "size"), flip_rate=("flip_rate", "mean"),
                                                         corr_across_runs=("abs_corr_across_runs", "mean")).reset_index()
    return df, pd.DataFrame(summ), exs, ex


def global_stability(R, names, groups):
    rng = np.random.default_rng(X.SEED)
    n = next(iter(R.values()))["shap"].shape[0]
    boots = [rng.integers(0, n, n) for _ in range(X.BOOT_GLOBAL)]
    rank_rows, summ = [], []
    for m, r in R.items():
        S = np.abs(r["shap"][:, :, 0])
        full = S.mean(0)
        B = np.array([S[b].mean(0) for b in boots])
        rk = np.array([ranks_desc(x) for x in B])
        for j, f in enumerate(names):
            rank_rows.append({"model": m, "feature": f, "rank_full": ranks_desc(full)[j],
                              "rank_median": np.median(rk[:, j]), "rank_p2_5": np.percentile(rk[:, j], 2.5),
                              "rank_p97_5": np.percentile(rk[:, j], 97.5),
                              "top5_frequency": float(np.mean(rk[:, j] <= 5))})
        summ.append({"model": m, "source": "SHAP global, bootstrap of test rows (200)",
                     "kendall_vs_full": float(np.mean([core.kendall_abs(b, full) for b in B])),
                     "top5_overlap_vs_full": float(np.mean([core.topk_overlap(b, full, 5) for b in B]))})
        for src, A in (("SHAP global, background bootstrap (10 runs, common 100)", r["bg_runs"][:, :, :, 0]),
                       ("LIME global, seeds (10 runs, common 100)", r["lime"])):
            Gs = [np.abs(A[k]).mean(0) for k in range(A.shape[0])]
            summ.append({"model": m, "source": src, "kendall_pairwise": core.pairwise(Gs, core.kendall_abs),
                         "top5_overlap_pairwise": core.pairwise(Gs, lambda a, b: core.topk_overlap(a, b, 5))})
        P = r["perm"][r["perm"].kind == "feature"].pivot(index="repeat", columns="unit",
                                                         values="drop_average_precision")[names]
        Ps = [P.iloc[k].clip(lower=0).to_numpy() for k in range(len(P))]
        summ.append({"model": m, "source": "Permutation importance, single repeats (30)",
                     "kendall_pairwise": core.pairwise(Ps, core.kendall_abs),
                     "top5_overlap_pairwise": core.pairwise(Ps, lambda a, b: core.topk_overlap(a, b, 5))})
    return pd.DataFrame(rank_rows), pd.DataFrame(summ)


# --------------------------------------------------------------------------- faithfulness
def faithfulness(models):
    loc_rows, glob_rows = [], []
    for m in models:
        L = pd.read_csv(X.OUT / m / "faithfulness_local.csv")
        for k in X.FAITH_K:              # not L.k.unique(): group-masking rows carry k = group size (2, 8)
            Lk = L[L.k == k]
            rand = Lk[Lk.method == "random"].groupby("row").abs_change
            r_mean, r_all = rand.mean(), Lk[Lk.method == "random"]
            for meth in ["shap_local", "lime_local", "shap_global", "perm_global"]:
                e = Lk[Lk.method == meth].set_index("row").abs_change.reindex(r_mean.index)
                diff = e - r_mean
                pct = [float(np.mean(r_all[r_all.row == row].abs_change.to_numpy() < e.loc[row])) for row in e.index]
                loc_rows.append({"model": m, "method": meth, "k": k, "mean_abs_change": e.mean(),
                                 "random_mean_abs_change": r_mean.mean(), "diff_vs_random": diff.mean(),
                                 "diff_lo": boot_ci(diff)[0], "diff_hi": boot_ci(diff)[1],
                                 "share_customers_above_random_mean": float(np.mean(diff > 0)),
                                 "mean_percentile_in_random": float(np.mean(pct)),
                                 "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff != 0) else np.nan})
        G = L[L.method.isin(["shap_top_group", "random_group_size"])]
        rmean = G[G.method == "random_group_size"].groupby("row").abs_change.mean()
        e = G[G.method == "shap_top_group"].set_index("row").abs_change.reindex(rmean.index)
        diff = e - rmean
        loc_rows.append({"model": m, "method": "shap_top_group (joint group masking)", "k": "group size",
                         "mean_abs_change": e.mean(), "random_mean_abs_change": rmean.mean(),
                         "diff_vs_random": diff.mean(), "diff_lo": boot_ci(diff)[0], "diff_hi": boot_ci(diff)[1],
                         "share_customers_above_random_mean": float(np.mean(diff > 0)),
                         "mean_percentile_in_random": np.nan, "wilcoxon_p": float(wilcoxon(diff).pvalue)})
        Gl = pd.read_csv(X.OUT / m / "faithfulness_global.csv")
        for (meth, k), g in Gl.groupby(["method", "k"]):
            if meth in ("random", "random_group_size"):
                continue
            rnd = Gl[(Gl.method == ("random" if meth in ("shap_global", "perm_global", "lime_global")
                                    else "random_group_size")) & (Gl.k == k)]
            rnd_by_set = rnd.groupby("features").drop_average_precision.mean()
            v = g.drop_average_precision.mean()
            glob_rows.append({"model": m, "method": meth, "k": k, "features": g.features.iloc[0],
                              "ap_drop": v, "ap_drop_sd_over_repeats": g.drop_average_precision.std(),
                              "random_ap_drop_mean": rnd_by_set.mean(),
                              "random_ap_drop_p95": rnd_by_set.quantile(0.95),
                              "share_random_sets_below": float(np.mean(rnd_by_set < v)),
                              "mean_abs_change": g.mean_abs_change.mean(),
                              "random_mean_abs_change": rnd.groupby("features").mean_abs_change.mean().mean()})
    return pd.DataFrame(loc_rows), pd.DataFrame(glob_rows)


# --------------------------------------------------------------------------- output-scale comparison
def scale_comparison(R, rows):
    out = []
    for m, r in R.items():
        S = r["shap"]
        out.append({"model": m, "comparison": "global ranking, p_raw vs logit",
                    "kendall_tau": core.kendall_abs(np.abs(S[:, :, 0]).mean(0), np.abs(S[:, :, 1]).mean(0)),
                    "local_kendall_mean": float(np.mean([core.kendall_abs(S[i, :, 0], S[i, :, 1]) for i in rows]))})
        if m == "catboost":
            out.append({"model": m, "comparison": "global ranking, p_raw vs p_cal (Platt)",
                        "kendall_tau": core.kendall_abs(np.abs(S[:, :, 0]).mean(0), np.abs(S[:, :, 2]).mean(0)),
                        "local_kendall_mean": float(np.mean([core.kendall_abs(S[i, :, 0], S[i, :, 2]) for i in rows])),
                        "ratio_mean_abs_pcal_over_praw": float(np.abs(S[:, :, 2]).sum() / np.abs(S[:, :, 0]).sum())})
            L, Lc = r["lime"], r["lime_cal"]
            out.append({"model": m, "comparison": "LIME local, raw vs calibrated probability (run 0)",
                        "local_kendall_mean": float(np.mean([core.kendall_abs(L[0, i], Lc[0, i])
                                                             for i in range(L.shape[1])])),
                        "top5_overlap_mean": float(np.mean([core.topk_overlap(L[0, i], Lc[0, i], 5)
                                                            for i in range(L.shape[1])]))})
    return pd.DataFrame(out)


def native_check(R, names):
    out = []
    for m, r in R.items():
        sc = 0 if m == "decision_tree" else 1
        S, N = r["shap"][:, :, sc], r["native"]
        out.append({"model": m, "native_explainer": json.loads((X.OUT / m / "native_info.json").read_text())["kind"],
                    "compared_scale": ["p_raw", "logit"][sc], "max_abs_diff": float(np.abs(S - N).max()),
                    "local_kendall_mean": float(np.mean([core.kendall_abs(S[i], N[i]) for i in range(len(S))])),
                    "global_kendall": core.kendall_abs(np.abs(S).mean(0), np.abs(N).mean(0)),
                    "global_top5_overlap": core.topk_overlap(np.abs(S).mean(0), np.abs(N).mean(0), 5)})
    return pd.DataFrame(out)


def runtime_table():
    rows = []
    for m in X.MODELS:
        t = json.loads((X.OUT / m / "timing.json").read_text())
        rows.append({"model": m, **{f"{k}_s": v["seconds"] for k, v in t.items()},
                     "peak_rss_mb": max(v.get("peak_rss_mb", 0) for v in t.values())})
    return pd.DataFrame(rows)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    des = core.design()
    names, rows, groups = core.feature_names(), des["common_test_rows"], des["groups"]
    R = {m: load(m) for m in X.MODELS}
    G = global_importance(R, names, rows)
    G.to_csv(TAB / "global_importance.csv", index=False)
    global_agreement(G).to_csv(TAB / "agreement_global_methods.csv", index=False)
    cm, cms = cross_model(G)
    cm.to_csv(TAB / "agreement_cross_model.csv", index=False)
    cms.to_csv(TAB / "agreement_cross_model_summary.csv", index=False)
    la, las, cases = local_agreement(R, rows, names)
    la.to_csv(TAB / "agreement_local_shap_lime.csv", index=False)
    las.to_csv(TAB / "agreement_local_shap_lime_summary.csv", index=False)
    cases.to_csv(TAB / "disagreement_cases.csv", index=False)
    feature_level_disagreement(G).to_csv(TAB / "disagreement_features.csv", index=False)
    ls, lss, exs, ex = local_stability(R, names, groups)
    ls.to_csv(TAB / "stability_local.csv", index=False)
    lss.to_csv(TAB / "stability_local_summary.csv", index=False)
    exs.to_csv(TAB / "stability_exchange_summary.csv", index=False)
    (ex[ex.pair_type == "within group"].groupby(["model", "source", "pair"]).flip_rate.agg(["mean", "size"])
     .reset_index().to_csv(TAB / "stability_exchange_within_group_pairs.csv", index=False))
    gr, gs = global_stability(R, names, groups)
    gr.to_csv(TAB / "stability_global_ranks.csv", index=False)
    gs.to_csv(TAB / "stability_global_summary.csv", index=False)
    fl, fg = faithfulness(X.MODELS)
    fl.to_csv(TAB / "faithfulness_local_summary.csv", index=False)
    fg.to_csv(TAB / "faithfulness_global_summary.csv", index=False)
    scale_comparison(R, rows).to_csv(TAB / "output_scale_comparison.csv", index=False)
    native_check(R, names).to_csv(TAB / "native_explainer_check.csv", index=False)
    runtime_table().to_csv(TAB / "runtime.csv", index=False)
    lime_r2 = pd.DataFrame([{"model": m, "lime_r2_mean": float(r["lime_r2"].mean()),
                             "lime_r2_median": float(np.median(r["lime_r2"]))} for m, r in R.items()])
    lime_r2.to_csv(TAB / "lime_local_fit_r2.csv", index=False)
    print("tables written to", TAB)


if __name__ == "__main__":
    main()
