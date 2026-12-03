"""Per-model explanation computations (one worker per model; all single-threaded, seeded, resumable).

Every result is written to outputs/xai/telco/<model>/ and skipped if it already exists.
Models are only LOADED and SCORED; nothing is refit.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.xai_telco import config as X
from src.xai_telco import core


def _dir(model):
    d = X.OUT / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def _log_time(model, stage, seconds, extra=None):
    f = _dir(model) / "timing.json"
    t = json.loads(f.read_text()) if f.exists() else {}
    t[stage] = {"seconds": round(seconds, 1), **(extra or {})}
    f.write_text(json.dumps(t, indent=2))


def _peak_rss_mb():
    import psutil
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)


# --------------------------------------------------------------------------- SHAP
def shap_values(fm: core.FrozenModel, Z, background, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Interventional Shapley values over the 19 original features for the 3 output scales.
    Returns (values [n, 19, 3], base_values [n, 3])."""
    import shap
    masker = shap.maskers.Independent(background, max_samples=len(background))
    ex = shap.explainers.Permutation(fm.multi, masker, feature_names=core.feature_names(), seed=seed)
    e = ex(np.asarray(Z, dtype=float), max_evals=X.SHAP_MAX_EVALS, silent=True)
    return np.asarray(e.values), np.asarray(e.base_values)


def run_shap_main(model):
    out = _dir(model) / "shap_test.npz"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    bg = d["Z_trv"][des["background_rows_trainval"]]
    t0 = time.perf_counter()
    vals, base = shap_values(fm, d["Z_test"], bg, X.SEED)
    secs = time.perf_counter() - t0
    pred = fm.multi(d["Z_test"])
    np.savez_compressed(out, values=vals, base=base, pred=pred, rows=np.arange(len(d["Z_test"])))
    _log_time(model, "shap_test", secs, {"rows": len(d["Z_test"]), "peak_rss_mb": _peak_rss_mb()})


def run_shap_stability(model):
    out = _dir(model) / "shap_stability.npz"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    Zc = d["Z_test"][des["common_test_rows"]]
    bg0 = d["Z_trv"][des["background_rows_trainval"]]
    t0 = time.perf_counter()
    seed_runs, bg_runs = [], []
    for r in range(X.REPEATS):
        seed_runs.append(shap_values(fm, Zc, bg0, seed=r)[0])                       # explainer seed only
        rng = np.random.default_rng(1000 + r)
        bg = d["Z_trv"][rng.choice(len(d["Z_trv"]), X.BACKGROUND_N, replace=True)]  # bootstrap background
        bg_runs.append(shap_values(fm, Zc, bg, seed=r)[0])
    np.savez_compressed(out, seed_runs=np.stack(seed_runs), bg_runs=np.stack(bg_runs))
    _log_time(model, "shap_stability", time.perf_counter() - t0,
              {"rows": len(Zc), "repeats": X.REPEATS, "peak_rss_mb": _peak_rss_mb()})


# --------------------------------------------------------------------------- LIME
def lime_explainer(seed):
    from lime.lime_tabular import LimeTabularExplainer
    d = core.datasets()
    names = core.feature_names()
    return LimeTabularExplainer(
        d["Z_trv"], mode="classification", feature_names=names, categorical_features=list(range(core.N_CAT)),
        categorical_names={i: d["levels"][c] for i, c in enumerate(names[:core.N_CAT])}, class_names=["stay", "churn"],
        discretize_continuous=True, discretizer=X.LIME_DISCRETIZER, sample_around_instance=False, random_state=seed)


def lime_run(fn, Zc, seed):
    ex = lime_explainer(seed)
    W, meta = np.zeros((len(Zc), len(core.feature_names()))), []
    for i, z in enumerate(Zc):
        e = ex.explain_instance(z, fn, labels=(1,), num_features=W.shape[1], num_samples=X.LIME_NUM_SAMPLES)
        for j, w in e.as_map()[1]:
            W[i, j] = w
        meta.append({"intercept": float(e.intercept[1]), "local_pred": float(np.ravel(e.local_pred)[0]),
                     "r2": float(e.score), "conditions": [c for c, _ in e.as_list(label=1)]})
    return W, meta


def run_lime(model):
    out = _dir(model) / "lime_common.npz"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    Zc = d["Z_test"][des["common_test_rows"]]
    t0 = time.perf_counter()
    runs, metas, cal_runs = [], [], []
    for r in range(X.REPEATS):
        W, meta = lime_run(fm.proba2, Zc, seed=r)
        runs.append(W)
        metas.append(meta)
        if model == "catboost":                                       # calibrated-probability scale as well
            cal_runs.append(lime_run(fm.proba2_cal, Zc, seed=r)[0])
    extra = {"cal_runs": np.stack(cal_runs)} if cal_runs else {}
    np.savez_compressed(out, runs=np.stack(runs), r2=np.array([[m["r2"] for m in ms] for ms in metas]),
                        local_pred=np.array([[m["local_pred"] for m in ms] for ms in metas]),
                        intercept=np.array([[m["intercept"] for m in ms] for ms in metas]), **extra)
    (_dir(model) / "lime_conditions_run0.json").write_text(json.dumps([m["conditions"] for m in metas[0]], indent=1))
    _log_time(model, "lime", time.perf_counter() - t0, {"rows": len(Zc), "repeats": X.REPEATS,
                                                         "peak_rss_mb": _peak_rss_mb()})


# --------------------------------------------------------------------------- permutation importance
def run_permutation(model):
    out = _dir(model) / "permutation_importance.csv"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    Z, y = d["Z_test"], d["y_test"]
    names = core.feature_names()
    units = {f: [i] for i, f in enumerate(names)}
    units.update({g: [names.index(f) for f in fs] for g, fs in des["groups"].items() if len(fs) > 1})
    p0 = fm.p_raw(Z)
    base = {"average_precision": average_precision_score(y, p0), "roc_auc": roc_auc_score(y, p0)}
    rng = np.random.default_rng(X.SEED)
    t0 = time.perf_counter()
    rows = []
    for r in range(X.PERM_REPEATS):
        perm = rng.permutation(len(Z))                     # the same row permutation for every unit in a repeat
        for u, cols in units.items():
            Zp = Z.copy()
            Zp[:, cols] = Z[perm][:, cols]                 # groups: columns permuted jointly
            p = fm.p_raw(Zp)
            rows.append({"repeat": r, "unit": u, "kind": "group" if u.startswith("grp_") else "feature",
                         "size": len(cols), "drop_average_precision": base["average_precision"] -
                         average_precision_score(y, p), "drop_roc_auc": base["roc_auc"] - roc_auc_score(y, p)})
    pd.DataFrame(rows).to_csv(out, index=False)
    _log_time(model, "permutation", time.perf_counter() - t0, {"repeats": X.PERM_REPEATS, "units": len(units)})


# --------------------------------------------------------------------------- faithfulness (feature removal)
def rankings_for_faithfulness(model):
    """Feature rankings tested for faithfulness: local SHAP, local LIME (run 0), global SHAP, global permutation."""
    des = core.design()
    sv = np.load(_dir(model) / "shap_test.npz")["values"][:, :, 0]               # p_raw scale
    lime0 = np.load(_dir(model) / "lime_common.npz")["runs"][0]
    perm = pd.read_csv(_dir(model) / "permutation_importance.csv")
    names = core.feature_names()
    pimp = perm[perm.kind == "feature"].groupby("unit").drop_average_precision.mean().reindex(names).to_numpy()
    rows = des["common_test_rows"]
    return {"shap_local": sv[rows], "lime_local": lime0,
            "shap_global": np.tile(np.abs(sv).mean(0), (len(rows), 1)),
            "perm_global": np.tile(pimp, (len(rows), 1))}, np.abs(sv).mean(0), pimp, np.abs(lime0).mean(0)


def _order(v):
    return list(np.argsort(-np.abs(np.asarray(v)), kind="stable"))


def run_faithfulness_local(model):
    out = _dir(model) / "faithfulness_local.csv"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    ranks, *_ = rankings_for_faithfulness(model)
    names = core.feature_names()
    groups = [[names.index(f) for f in fs] for fs in des["groups"].values()]
    shap_local = ranks["shap_local"]
    t0 = time.perf_counter()
    res = []
    for i, row in enumerate(des["common_test_rows"]):
        x = d["Z_test"][row]
        rng = np.random.default_rng(X.SEED + int(row))
        donors = d["Z_trv"][rng.choice(len(d["Z_trv"]), X.FAITH_DONORS, replace=False)]
        sets = []                                                 # (label, method, k, cols)
        for k in X.FAITH_K:
            for mth, R in ranks.items():
                sets.append((mth, k, _order(R[i])[:k]))
            for s in range(X.FAITH_RANDOM_SETS):
                sets.append(("random", k, list(rng.choice(len(names), k, replace=False))))
        # group level: the group with the largest summed |SHAP| (multi-feature groups only) vs size-matched random
        gscore = [(np.abs(shap_local[i][g]).sum(), g) for g in groups if len(g) > 1]
        gtop = max(gscore, key=lambda t: t[0])[1]
        sets.append(("shap_top_group", len(gtop), list(gtop)))
        for s in range(X.FAITH_RANDOM_SETS):
            sets.append(("random_group_size", len(gtop), list(rng.choice(len(names), len(gtop), replace=False))))
        big = np.repeat(x[None, :], len(sets) * len(donors), axis=0)
        for j, (_, _, cols) in enumerate(sets):
            blk = slice(j * len(donors), (j + 1) * len(donors))
            big[blk, :][:, cols] = donors[:, cols]                 # basic slice = view, so this writes into big
        p = fm.p_raw(big).reshape(len(sets), len(donors)).mean(1)
        p0 = float(fm.p_raw(x[None, :])[0])
        for (mth, k, cols), pm in zip(sets, p):
            res.append({"row": int(row), "method": mth, "k": k, "features": "|".join(names[c] for c in cols),
                        "p_orig": p0, "p_masked_mean": float(pm), "abs_change": abs(p0 - float(pm)),
                        "signed_change": float(pm) - p0})
    pd.DataFrame(res).to_csv(out, index=False)
    _log_time(model, "faithfulness_local", time.perf_counter() - t0)


def run_faithfulness_global(model):
    out = _dir(model) / "faithfulness_global.csv"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    _, shap_g, perm_g, lime_g = rankings_for_faithfulness(model)
    names = core.feature_names()
    Z, y = d["Z_test"], d["y_test"]
    p0 = fm.p_raw(Z)
    ap0 = average_precision_score(y, p0)
    rng = np.random.default_rng(X.SEED)
    rand = {k: [list(rng.choice(len(names), k, replace=False)) for _ in range(X.FAITH_RANDOM_SETS)]
            for k in X.FAITH_K}
    groups = {g: [names.index(f) for f in fs] for g, fs in des["groups"].items() if len(fs) > 1}
    rand_g = {len(c): [list(rng.choice(len(names), len(c), replace=False)) for _ in range(X.FAITH_RANDOM_SETS)]
              for c in groups.values()}
    sets = []
    for k in X.FAITH_K:
        for mth, v in (("shap_global", shap_g), ("perm_global", perm_g), ("lime_global", lime_g)):
            sets.append((mth, k, _order(v)[:k]))
        sets += [("random", k, c) for c in rand[k]]
    for g, c in groups.items():
        sets.append((g, len(c), c))
        sets += [("random_group_size", len(c), rc) for rc in rand_g[len(c)]]
    t0 = time.perf_counter()
    res = []
    for r in range(X.FAITH_GLOBAL_REPEATS):
        donors = d["Z_trv"][np.random.default_rng(10_000 + r).choice(len(d["Z_trv"]), len(Z), replace=True)]
        for mth, k, cols in sets:
            Zm = Z.copy()
            Zm[:, cols] = donors[:, cols]
            p = fm.p_raw(Zm)
            res.append({"repeat": r, "method": mth, "k": k, "features": "|".join(names[c] for c in cols),
                        "drop_average_precision": ap0 - average_precision_score(y, p),
                        "mean_abs_change": float(np.mean(np.abs(p - p0)))})
    pd.DataFrame(res).to_csv(out, index=False)
    _log_time(model, "faithfulness_global", time.perf_counter() - t0)


# --------------------------------------------------------------------------- native / intrinsic explainers (checks)
def run_native(model):
    """Supplementary model-specific explanations used as cross-checks:
    EBM  - intrinsic additive term contributions (log-odds) and shape functions;
    LR   - exact linear attributions (log-odds) from the coefficients;
    trees- shap.TreeExplainer (path-dependent, model margin), one-hot columns summed per original feature."""
    out = _dir(model) / "native.npz"
    if out.exists():
        return
    fm, d, des = core.load_model(model), core.datasets(), core.design()
    Zt = d["Z_test"]
    adapt, est = fm.pipe.named_steps["adapt"], fm.pipe.named_steps["model"].estimator_
    A = adapt.transform(Zt)
    names = core.feature_names()
    bg = d["Z_trv"][des["background_rows_trainval"]]
    t0 = time.perf_counter()
    info = {}
    if model == "ebm":
        contrib = est.eval_terms(A)                                     # (n, n_terms) log-odds, terms == features
        assert [est.term_names_[i] for i in range(len(names))] == [f"feature_{i:04d}" for i in range(len(names))] \
            or len(est.term_names_) == len(names)
        bgc = est.eval_terms(adapt.transform(bg))
        vals = contrib - bgc.mean(0)                                   # = interventional SHAP of an additive model
        info["kind"] = "EBM intrinsic term contributions (log-odds), centred on the SHAP background"
        np.savez_compressed(out, values=vals, raw_contrib=contrib, intercept=est.intercept_,
                            term_importance=np.asarray(est.term_importances()))
    elif model == "logistic_regression":
        ct = adapt.ct_
        sizes = [len(c) for c in ct.named_transformers_["cat"].categories_] + [1] * (len(names) - core.N_CAT)
        coef = est.coef_[0]
        At, Ab = A, adapt.transform(bg)
        contrib = (At - Ab.mean(0)) * coef
        edges = np.cumsum([0] + sizes)
        vals = np.column_stack([contrib[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])])
        info["kind"] = "exact linear attributions on log-odds (coef x (x - mean background)), one-hot summed"
        np.savez_compressed(out, values=vals)
    else:
        import shap
        if model == "catboost":
            from catboost import Pool
            pool = Pool(A, cat_features=list(range(core.N_CAT)))
            sv = est.get_feature_importance(pool, type="ShapValues")[:, :-1]
            vals = sv
            info["kind"] = "CatBoost native ShapValues (path-dependent TreeSHAP, raw margin/log-odds)"
        else:
            ex = shap.TreeExplainer(est, feature_perturbation="tree_path_dependent")
            sv = ex.shap_values(A)
            sv = sv[1] if isinstance(sv, list) else sv
            sv = sv[..., 1] if sv.ndim == 3 else sv
            sizes = [len(c) for c in adapt.ct_.named_transformers_["cat"].categories_] + [1] * (len(names) - core.N_CAT)
            edges = np.cumsum([0] + sizes)
            vals = np.column_stack([sv[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:])])
            info["kind"] = ("shap.TreeExplainer path-dependent on the one-hot representation, summed per feature; "
                            + ("probability scale" if model == "decision_tree" else "raw margin (log-odds)"))
        np.savez_compressed(out, values=vals)
    (_dir(model) / "native_info.json").write_text(json.dumps(info, indent=2))
    _log_time(model, "native", time.perf_counter() - t0)


STAGES = [run_shap_main, run_lime, run_permutation, run_native, run_shap_stability, run_faithfulness_local,
          run_faithfulness_global]


def run_all(model):
    t0 = time.perf_counter()
    for st in STAGES:
        s0 = time.perf_counter()
        st(model)
        print(f"[{model}] {st.__name__} done ({time.perf_counter() - s0:.0f} s)", flush=True)
    return model, time.perf_counter() - t0
