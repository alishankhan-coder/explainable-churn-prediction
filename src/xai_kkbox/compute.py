"""Per-model explanation computations (seeded, resumable; every result written to outputs/xai/kkbox/<model>/ and
skipped if it already exists). Models are only LOADED and SCORED; nothing is refit.

Population: February 2017 (frozen test cohort). SHAP background, LIME statistics and removal donors come from the
Aug-Dec 2016 development rows (the final models' fit data); February labels are used only where a metric needs them
(permutation importance and global faithfulness = PR-AUC drop), never to build an explanation.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.xai_kkbox import config as X
from src.xai_kkbox import core
from src.xai_kkbox import lime_kk


def _dir(model):
    d = X.OUT / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def _log_time(model, stage, seconds, extra=None):
    f = _dir(model) / "timing.json"
    t = json.loads(f.read_text()) if f.exists() else {}
    t[stage] = {"seconds": round(seconds, 1), **(extra or {})}
    f.write_text(json.dumps(t, indent=2))


# --------------------------------------------------------------------------- SHAP
def shap_values(fm: core.FrozenModel, Z, background, seed: int):
    """Interventional Shapley values over the 49 original features on both output scales (antithetic permutation
    sampling). Returns (values [n, 49, 2], base_values [n, 2])."""
    import shap
    masker = shap.maskers.Independent(background, max_samples=len(background))
    ex = shap.explainers.Permutation(fm.multi, masker, feature_names=core.NAMES, seed=seed)
    e = ex(np.asarray(Z, dtype=float), max_evals=X.SHAP_MAX_EVALS, batch_size=X.SHAP_BATCH, silent=True)
    return np.asarray(e.values), np.asarray(e.base_values)


def run_shap_main(model):
    out = _dir(model) / "shap_main.npz"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    rows = np.array(des["explained_rows_feb"])
    Z, bg = d["Z_feb"][rows], d["Z_dev"][des["background_rows_dev"]]
    t0 = time.perf_counter()
    vals, base = shap_values(fm, Z, bg, X.SEED)
    np.savez_compressed(out, values=vals, base=base, pred=fm.multi(Z), rows=rows)
    _log_time(model, "shap_main", time.perf_counter() - t0, {"rows": len(rows)})


def run_shap_stability(model):
    out = _dir(model) / "shap_stability.npz"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    Zc = d["Z_feb"][des["common_rows_feb"]]
    bg0 = d["Z_dev"][des["background_rows_dev"]]
    t0 = time.perf_counter()
    seed_runs, bg_runs = [], []
    for r in range(X.REPEATS):
        seed_runs.append(shap_values(fm, Zc, bg0, seed=r)[0])                          # explainer seed only
        rng = np.random.default_rng(1000 + r)
        bg = d["Z_dev"][rng.choice(len(d["Z_dev"]), X.BACKGROUND_N, replace=False)]    # fresh background sample
        bg_runs.append(shap_values(fm, Zc, bg, seed=r)[0])
    np.savez_compressed(out, seed_runs=np.stack(seed_runs), bg_runs=np.stack(bg_runs))
    _log_time(model, "shap_stability", time.perf_counter() - t0, {"rows": len(Zc), "repeats": X.REPEATS})


# --------------------------------------------------------------------------- LIME
_BINNER = {}


def binner():
    if "b" not in _BINNER:
        d, des = core.datasets(), core.design()
        Zs = d["Z_dev"][des["dev_sample_rows"]]
        b = lime_kk.Binner().fit(Zs)
        _BINNER["b"], _BINNER["B_dev"] = b, b.transform(Zs)
    return _BINNER["b"], _BINNER["B_dev"]


def run_lime(model):
    out = _dir(model) / "lime_common.npz"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    rows = des["common_rows_feb"]
    b, B_dev = binner()
    t0 = time.perf_counter()
    W = np.zeros((X.REPEATS, len(rows), len(core.NAMES)))
    meta = np.zeros((X.REPEATS, len(rows), 4))                       # intercept, local_pred, r2, model p
    for r in range(X.REPEATS):
        ex = lime_kk.explainer(b, B_dev, seed=r)
        for i, row in enumerate(rows):
            w, icpt, lp, r2, p = lime_kk.explain(fm, b, ex, d["Z_feb"][row], row_seed=10_000 * r + int(row))
            W[r, i], meta[r, i] = w, (icpt, lp, r2, p)
    np.savez_compressed(out, runs=W, intercept=meta[..., 0], local_pred=meta[..., 1], r2=meta[..., 2],
                        model_p=meta[..., 3], rows=np.array(rows))
    _log_time(model, "lime", time.perf_counter() - t0, {"rows": len(rows), "repeats": X.REPEATS})


# --------------------------------------------------------------------------- permutation importance (all February)
def units(des):
    u = {f: [j] for j, f in enumerate(core.NAMES)}
    u.update({g: [core.NAMES.index(f) for f in fs] for g, fs in des["groups"].items() if len(fs) > 1})
    return u


def run_permutation(model):
    out = _dir(model) / "permutation_importance.csv"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    Z, y = d["Z_feb"], d["y_feb"]
    p0 = fm.p(Z)
    base = {"ap": average_precision_score(y, p0), "roc": roc_auc_score(y, p0)}
    rng = np.random.default_rng(X.SEED)
    t0 = time.perf_counter()
    rows = []
    for r in range(X.PERM_REPEATS):
        perm = rng.permutation(len(Z))                  # the same row permutation for every unit in a repeat
        for u, cols in units(des).items():
            Zp = Z.copy()
            Zp[:, cols] = Z[perm][:, cols]              # groups: columns permuted jointly (within-group structure kept)
            p = fm.p(Zp)
            rows.append({"repeat": r, "unit": u, "kind": "group" if u.startswith("grp_") else "feature",
                         "size": len(cols), "drop_average_precision": base["ap"] - average_precision_score(y, p),
                         "drop_roc_auc": base["roc"] - roc_auc_score(y, p)})
    pd.DataFrame(rows).to_csv(out, index=False)
    _log_time(model, "permutation", time.perf_counter() - t0, {"repeats": X.PERM_REPEATS, "rows": len(Z)})


# --------------------------------------------------------------------------- native / model-specific (cross-checks)
def _transformed_column_owner(prep) -> np.ndarray:
    """For a one-hot (+imputation) Prep: original-feature index of every transformed column."""
    n_ohe = len(prep.ohe_.categories_[0])
    owner = [0] * n_ohe                                                   # single categorical = feature 0
    owner += [core.N_CAT + i for i in range(len(core.NUM))]
    if prep.kind.startswith("impute"):
        owner += [core.N_CAT + int(i) for i in prep.imputer_.indicator_.features_]
    return np.array(owner)


def _sum_by_owner(V, owner):
    return np.column_stack([V[:, owner == j].sum(1) for j in range(len(core.NAMES))])


def ebm_exact_interventional(fm: core.FrozenModel, Z, background) -> np.ndarray:
    """EXACT interventional Shapley values of the EBM log-odds (main + pairwise terms) w.r.t. the background:
    main term g(x_i): phi_i = g(x_i) - mean_b g(b_i); pair term g(x_i, x_j) (2-player game, coalitions use the
    background row jointly): phi_i = 1/2[v(i) - v(0)] + 1/2[v(ij) - v(j)], v(i) = mean_b g(x_i, b_j)."""
    est, prep = fm.fm.est, fm.fm.prep
    terms = est.term_features_

    def T(Zm):
        return est.eval_terms(prep.transform(core.to_frame(Zm)))

    Tb = T(background)                                            # [B, terms]
    pair_feats = sorted({f for t in terms if len(t) == 2 for f in t})
    out = np.zeros((len(Z), len(core.NAMES)))
    for n, x in enumerate(np.asarray(Z, dtype=float)):
        Tx = T(x[None, :])[0]
        Ti = {}
        for f in pair_feats:                                      # background rows with feature f set to x_f
            Bf = background.copy()
            Bf[:, f] = x[f]
            Ti[f] = T(Bf).mean(0)
        for t, fs in enumerate(terms):
            if len(fs) == 1:
                out[n, fs[0]] += Tx[t] - Tb[:, t].mean()
            else:
                i, j = fs
                v0, vij = Tb[:, t].mean(), Tx[t]
                vi, vj = Ti[i][t], Ti[j][t]
                out[n, i] += 0.5 * (vi - v0) + 0.5 * (vij - vj)
                out[n, j] += 0.5 * (vj - v0) + 0.5 * (vij - vi)
    return out


def lr_exact(fm: core.FrozenModel, Z, background) -> np.ndarray:
    """EXACT interventional Shapley values of the LR log-odds: the transformed columns of each original feature
    (one-hot / scaled imputed value / scaled missing indicator) depend on that feature only, so the model is
    additive per feature: phi_f = sum_{c of f} coef_c (t_c(x) - mean_b t_c(b))."""
    prep, est = fm.fm.prep, fm.fm.est
    At, Ab = prep.transform(core.to_frame(Z)), prep.transform(core.to_frame(background))
    contrib = (At - Ab.mean(0)) * est.coef_[0]
    return _sum_by_owner(contrib, _transformed_column_owner(prep))


def run_native(model):
    out = _dir(model) / "native.npz"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    rows = np.array(des["explained_rows_feb"])
    Z, bg = d["Z_feb"][rows], d["Z_dev"][des["background_rows_dev"]]
    prep, est = fm.fm.prep, fm.fm.est
    t0 = time.perf_counter()
    extra = {}
    if model == "ebm":
        vals = ebm_exact_interventional(fm, Z, bg)
        kind = "EBM exact interventional Shapley values of the additive log-odds (main + 10 pairwise terms)"
        extra["term_importance"] = np.asarray(est.term_importances())
        extra["term_names"] = np.array(est.term_names_)
    elif model == "logistic_regression":
        vals = lr_exact(fm, Z, bg)
        kind = "LR exact linear attributions on log-odds (coef x (t(x) - mean background t)), summed per feature"
    elif model == "catboost":
        from catboost import Pool
        A = prep.transform(core.to_frame(Z))
        vals = est.get_feature_importance(Pool(A, cat_features=list(range(core.N_CAT))), type="ShapValues")[:, :-1]
        kind = "CatBoost native ShapValues (path-dependent TreeSHAP, raw log-odds)"
    elif model == "xgboost":
        import xgboost as xgb
        A = prep.transform(core.to_frame(Z))
        sv = est.get_booster().predict(xgb.DMatrix(A), pred_contribs=True)[:, :-1]
        vals = _sum_by_owner(sv, _transformed_column_owner(prep))
        kind = "XGBoost pred_contribs (path-dependent TreeSHAP, log-odds) on one-hot input, summed per feature"
    elif model == "lightgbm":
        A = prep.transform(core.to_frame(Z))
        sv = est.predict(A, pred_contrib=True)[:, :-1]
        vals = _sum_by_owner(sv, _transformed_column_owner(prep))
        kind = "LightGBM pred_contrib (path-dependent TreeSHAP, log-odds) on one-hot input, summed per feature"
    else:
        import shap
        A = prep.transform(core.to_frame(Z))
        sv = shap.TreeExplainer(est, feature_perturbation="tree_path_dependent").shap_values(A)
        sv = sv[1] if isinstance(sv, list) else sv
        sv = sv[..., 1] if sv.ndim == 3 else sv
        vals = _sum_by_owner(sv, _transformed_column_owner(prep))
        kind = ("shap.TreeExplainer path-dependent on the imputed one-hot input (probability scale), "
                "summed per feature (incl. missing indicators)")
    np.savez_compressed(out, values=vals, rows=rows, **extra)
    (_dir(model) / "native_info.json").write_text(json.dumps({"kind": kind}, indent=2))
    _log_time(model, "native", time.perf_counter() - t0, {"rows": len(rows)})


# --------------------------------------------------------------------------- faithfulness (feature removal)
def _order(v):
    return list(np.argsort(-np.abs(np.asarray(v)), kind="stable"))


def global_rankings(model):
    """Weighted global |SHAP| (population weights), permutation PR-AUC drop, mean |LIME| (common set)."""
    des = core.design()
    sh = np.load(_dir(model) / "shap_main.npz")
    gpos = core.explained_index(des, des["global_rows_feb"])
    w = core.global_weights(des)
    shap_g = (np.abs(sh["values"][gpos, :, 0]) * w[:, None]).sum(0) / w.sum()
    perm = pd.read_csv(_dir(model) / "permutation_importance.csv")
    perm_g = (perm[perm.kind == "feature"].groupby("unit").drop_average_precision.mean()
              .reindex(core.NAMES).to_numpy())
    lime_g = np.abs(np.load(_dir(model) / "lime_common.npz")["runs"][0]).mean(0)
    return shap_g, perm_g, lime_g


def run_faithfulness_local(model):
    out = _dir(model) / "faithfulness_local.csv"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    rows = des["common_rows_feb"]
    sh = np.load(_dir(model) / "shap_main.npz")["values"][core.explained_index(des, rows), :, 0]
    li = np.load(_dir(model) / "lime_common.npz")["runs"][0]
    shap_g, perm_g, _ = global_rankings(model)
    ranks = {"shap_local": sh, "lime_local": li, "shap_global": np.tile(shap_g, (len(rows), 1)),
             "perm_global": np.tile(perm_g, (len(rows), 1))}
    groups = [[core.NAMES.index(f) for f in fs] for fs in des["groups"].values() if len(fs) > 1]
    Zdev = d["Z_dev"][des["dev_sample_rows"]]
    nf = len(core.NAMES)
    t0 = time.perf_counter()
    res = []
    for i, row in enumerate(rows):
        x = d["Z_feb"][row]
        rng = np.random.default_rng(X.SEED + int(row))
        donors = Zdev[rng.choice(len(Zdev), X.FAITH_DONORS, replace=False)]     # real Aug-Dec rows (NaN kept)
        sets = []
        for k in X.FAITH_K:
            for mth, R in ranks.items():
                sets.append((mth, k, _order(R[i])[:k]))
            for _ in range(X.FAITH_RANDOM_SETS):
                sets.append(("random", k, list(rng.choice(nf, k, replace=False))))
        gtop = max(groups, key=lambda g: np.abs(sh[i][g]).sum())
        sets.append(("shap_top_group", len(gtop), list(gtop)))
        for _ in range(X.FAITH_RANDOM_SETS):
            sets.append(("random_group_size", len(gtop), list(rng.choice(nf, len(gtop), replace=False))))
        big = np.repeat(x[None, :], len(sets) * len(donors), axis=0)
        for j, (_, _, cols) in enumerate(sets):
            blk = big[j * len(donors):(j + 1) * len(donors)]                    # view
            blk[:, cols] = donors[:, cols]
        p = fm.p(big).reshape(len(sets), len(donors)).mean(1)
        p0 = float(fm.p(x[None, :])[0])
        for (mth, k, cols), pm in zip(sets, p):
            res.append({"row": int(row), "method": mth, "k": k, "features": "|".join(core.NAMES[c] for c in cols),
                        "p_orig": p0, "p_masked_mean": float(pm), "abs_change": abs(p0 - float(pm)),
                        "signed_change": float(pm) - p0})
    pd.DataFrame(res).to_csv(out, index=False)
    _log_time(model, "faithfulness_local", time.perf_counter() - t0)


def run_faithfulness_global(model):
    out = _dir(model) / "faithfulness_global.csv"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    shap_g, perm_g, lime_g = global_rankings(model)
    nf = len(core.NAMES)
    Z, y = d["Z_feb"], d["y_feb"]
    p0 = fm.p(Z)
    ap0 = average_precision_score(y, p0)
    rng = np.random.default_rng(X.SEED)
    sets = []
    for k in X.FAITH_K:
        for mth, v in (("shap_global", shap_g), ("perm_global", perm_g), ("lime_global", lime_g)):
            sets.append((mth, k, _order(v)[:k]))
        sets += [("random", k, list(rng.choice(nf, k, replace=False))) for _ in range(X.FAITH_RANDOM_SETS)]
    groups = {g: [core.NAMES.index(f) for f in fs] for g, fs in des["groups"].items() if len(fs) > 1}
    sizes = sorted({len(c) for c in groups.values()})
    for g, c in groups.items():
        sets.append((g, len(c), c))
    for s in sizes:
        sets += [("random_group_size", s, list(rng.choice(nf, s, replace=False))) for _ in range(X.FAITH_RANDOM_SETS)]
    t0 = time.perf_counter()
    res = []
    for r in range(X.FAITH_GLOBAL_REPEATS):
        donors = d["Z_dev"][np.random.default_rng(10_000 + r).choice(len(d["Z_dev"]), len(Z), replace=True)]
        for mth, k, cols in sets:
            Zm = Z.copy()
            Zm[:, cols] = donors[:, cols]
            p = fm.p(Zm)
            res.append({"repeat": r, "method": mth, "k": k, "features": "|".join(core.NAMES[c] for c in cols),
                        "drop_average_precision": ap0 - average_precision_score(y, p),
                        "mean_abs_change": float(np.mean(np.abs(p - p0)))})
    pd.DataFrame(res).to_csv(out, index=False)
    _log_time(model, "faithfulness_global", time.perf_counter() - t0, {"sets": len(sets)})


STAGES = [run_shap_main, run_lime, run_permutation, run_native, run_faithfulness_local, run_faithfulness_global,
          run_shap_stability]


def run_all(model):
    t0 = time.perf_counter()
    for st in STAGES:
        s0 = time.perf_counter()
        st(model)
        print(f"[{model}] {st.__name__} done ({time.perf_counter() - s0:.0f} s)", flush=True)
    return model, time.perf_counter() - t0
