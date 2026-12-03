"""Python-environment compatibility smoke test (Phase 0, Part B).

Fits every model family and runs every XAI library on a tiny synthetic
dataset (mixed numeric + string categorical columns, imbalanced target) to
verify that installed packages *work* under the current interpreter, not
merely import. Writes outputs/reports/audit_data/env_smoke_test.json and
environment_pip_freeze.txt. Run:  python -m src.audit.env_smoke_test
"""
from __future__ import annotations

import importlib
import json
import platform
import subprocess
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd

from src.utils.paths import AUDIT_DIR, ensure_dirs

SEED = 42
RESULTS: list[dict] = []


def check(name):
    def deco(fn):
        t0 = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                detail = fn()
                status = "PASS"
            except Exception as e:  # record, never hide
                detail = f"{type(e).__name__}: {e}"
                status = "FAIL"
                traceback.print_exc()
        warn_msgs = sorted({f"{x.category.__name__}: {str(x.message)[:160]}" for x in w})
        RESULTS.append({"check": name, "status": status, "seconds": round(time.time() - t0, 2),
                        "detail": detail, "warnings": warn_msgs[:8]})
        print(f"[{status}] {name} ({time.time()-t0:.1f}s) {detail if status == 'FAIL' else ''}", flush=True)
        return fn
    return deco


def make_data(n=600):
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({
        "tenure": rng.integers(0, 72, n),
        "monthly": rng.normal(65, 30, n).clip(18, 120).round(2),
        "contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .2]),
        "payment": rng.choice(["Electronic check", "Mailed check", "Card"], n),
    })
    logit = -1.5 + 1.6 * (df.contract == "Month-to-month") - 0.03 * df.tenure + 0.01 * df.monthly
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


DF = make_data()
X, y = DF.drop(columns="y"), DF["y"]
NUM, CAT = ["tenure", "monthly"], ["contract", "payment"]


def preprocessor():
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    return ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])


def numeric_matrix():
    from sklearn.preprocessing import OneHotEncoder
    oh = OneHotEncoder(sparse_output=False).fit(X[CAT])
    Xn = np.hstack([X[NUM].to_numpy(float), oh.transform(X[CAT])])
    return Xn, list(NUM) + list(oh.get_feature_names_out(CAT))


FITTED = {}


@check("versions/import")
def _imports():
    mods = ["pandas", "numpy", "sklearn", "xgboost", "lightgbm", "catboost", "interpret", "shap", "lime",
            "dice_ml", "imblearn", "optuna", "streamlit", "scipy", "matplotlib", "seaborn", "joblib", "pyarrow"]
    out = {}
    for m in mods:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", None)
        if v is None:
            from importlib.metadata import version
            v = version({"dice_ml": "dice-ml", "lime": "lime"}.get(m, m))
        out[m] = v
    return out


@check("pandas3 string dtype behaviour")
def _pandas():
    return {"default_str_dtype": str(DF["contract"].dtype), "object_cols_detected":
            DF.select_dtypes(include=["object", "category", "string"]).columns.tolist()}


@check("sklearn LogisticRegression + DecisionTree pipeline")
def _sk():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier
    out = {}
    for nm, est in {"lr": LogisticRegression(max_iter=1000, class_weight="balanced"),
                    "dt": DecisionTreeClassifier(max_depth=4, random_state=SEED)}.items():
        p = Pipeline([("pre", preprocessor()), ("m", est)]).fit(X, y)
        FITTED[nm] = p
        out[nm] = round(roc_auc_score(y, p.predict_proba(X)[:, 1]), 3)
    return {"train_auc": out}


@check("xgboost")
def _xgb():
    from xgboost import XGBClassifier
    Xn, _ = numeric_matrix()
    m = XGBClassifier(n_estimators=50, max_depth=3, random_state=SEED, n_jobs=2).fit(Xn, y)
    FITTED["xgb"] = m
    return {"proba_mean": float(m.predict_proba(Xn)[:, 1].mean().round(3))}


@check("lightgbm")
def _lgb():
    from lightgbm import LGBMClassifier
    Xn, _ = numeric_matrix()
    m = LGBMClassifier(n_estimators=50, num_leaves=8, random_state=SEED, verbosity=-1).fit(Xn, y)
    FITTED["lgb"] = m
    return {"proba_mean": float(m.predict_proba(Xn)[:, 1].mean().round(3))}


@check("catboost (native categorical)")
def _cb():
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(iterations=50, depth=4, random_seed=SEED, verbose=False, allow_writing_files=False,
                           thread_count=2).fit(X, y, cat_features=CAT)
    FITTED["cb"] = m
    return {"proba_mean": float(m.predict_proba(X)[:, 1].mean().round(3))}


@check("interpret EBM (string categoricals) + global/local explanation")
def _ebm():
    from interpret.glassbox import ExplainableBoostingClassifier
    m = ExplainableBoostingClassifier(random_state=SEED, interactions=0, outer_bags=2, max_rounds=200, n_jobs=1)
    m.fit(X, y)
    FITTED["ebm"] = m
    g = m.explain_global().data()
    loc = m.explain_local(X.iloc[:2], y.iloc[:2]).data(0)
    return {"terms": list(g["names"]), "local_keys": sorted(loc.keys())[:6]}


@check("imblearn SMOTE inside CV folds")
def _smote():
    from imblearn.over_sampling import SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.preprocessing import OneHotEncoder
    # SMOTE on one-hot columns creates fractional dummies -> use SMOTE after encoding as numeric test,
    # and SMOTENC on raw mixed columns (the methodologically preferable variant).
    from imblearn.over_sampling import SMOTE
    p1 = ImbPipeline([("pre", preprocessor()), ("smote", SMOTE(random_state=SEED)),
                      ("m", LogisticRegression(max_iter=1000))])
    s1 = cross_val_score(p1, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="roc_auc")
    enc = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT)], remainder="passthrough")
    p2 = ImbPipeline([("smotenc", SMOTENC(categorical_features=[2, 3], random_state=SEED)), ("enc", enc),
                      ("m", LogisticRegression(max_iter=1000))])
    s2 = cross_val_score(p2, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="roc_auc")
    return {"smote_cv_auc": float(s1.mean().round(3)), "smotenc_cv_auc": float(s2.mean().round(3))}


@check("optuna TPE (5 trials, LightGBM CV)")
def _optuna():
    import optuna
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import cross_val_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xn, _ = numeric_matrix()

    def obj(t):
        m = LGBMClassifier(n_estimators=40, num_leaves=t.suggest_int("num_leaves", 4, 32),
                           learning_rate=t.suggest_float("lr", 0.02, 0.3, log=True), random_state=SEED, verbosity=-1)
        return cross_val_score(m, Xn, y, cv=3, scoring="roc_auc").mean()
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=5)
    return {"best": round(st.best_value, 3), "params": st.best_params}


@check("shap TreeExplainer (xgb/lgb/catboost) additivity + plots")
def _shap():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    Xn, names = numeric_matrix()
    out = {}
    for nm in ["xgb", "lgb"]:
        ex = shap.TreeExplainer(FITTED[nm])
        sv = ex(Xn[:50])
        vals = sv.values if sv.values.ndim == 2 else sv.values[..., 1]
        base = np.asarray(sv.base_values).reshape(len(vals), -1)[:, -1]
        margin = FITTED[nm].predict(Xn[:50], output_margin=True) if nm == "xgb" else \
            FITTED[nm].predict(Xn[:50], raw_score=True)
        out[nm + "_max_additivity_err"] = float(np.abs(vals.sum(1) + base - margin).max())
    from catboost import Pool
    ex = shap.TreeExplainer(FITTED["cb"])
    sv = ex.shap_values(Pool(X.iloc[:50], cat_features=CAT))
    out["cb_shape"] = list(np.asarray(sv).shape)
    shap.summary_plot(vals, Xn[:50], feature_names=names, show=False)
    plt.close("all")
    lin = shap.LinearExplainer(FITTED["lr"].named_steps["m"], FITTED["lr"].named_steps["pre"].transform(X))
    out["linear_shape"] = list(np.asarray(lin.shap_values(FITTED["lr"].named_steps["pre"].transform(X.iloc[:5]))).shape)
    return out


@check("lime LimeTabularExplainer")
def _lime():
    from lime.lime_tabular import LimeTabularExplainer
    Xn, names = numeric_matrix()
    ex = LimeTabularExplainer(Xn, feature_names=names, class_names=["stay", "churn"], mode="classification",
                              random_state=SEED, discretize_continuous=True)
    e = ex.explain_instance(Xn[0], FITTED["xgb"].predict_proba, num_features=4, num_samples=500)
    return {"top": [(f, round(w, 3)) for f, w in e.as_list()]}


@check("dice_ml random method, sklearn Pipeline, string categoricals, features_to_vary")
def _dice():
    import dice_ml
    d = dice_ml.Data(dataframe=DF, continuous_features=NUM, outcome_name="y")
    m = dice_ml.Model(model=FITTED["lr"], backend="sklearn")
    exp = dice_ml.Dice(d, m, method="random")
    q = X[FITTED["lr"].predict(X) == 1].iloc[:2]
    cf = exp.generate_counterfactuals(q, total_CFs=2, desired_class="opposite",
                                      features_to_vary=["contract", "payment", "monthly"], random_seed=SEED)
    res = cf.cf_examples_list[0].final_cfs_df
    if res is None or res.empty:
        raise RuntimeError("DiCE returned no counterfactuals")
    unchanged = bool((res["tenure"].astype(float).values == float(q.iloc[0]["tenure"])).all())
    return {"n_cfs": int(len(res)), "immutable_tenure_respected": unchanged}


@check("scipy kendalltau")
def _scipy():
    from scipy.stats import kendalltau
    return {"tau": float(kendalltau([1, 2, 3, 4, 5], [1, 3, 2, 4, 5]).statistic)}


@check("streamlit AppTest headless run")
def _st():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string("import streamlit as st\nimport pandas as pd\nst.title('x')\n"
                             "st.dataframe(pd.DataFrame({'a':[1,2]}))\nst.metric('m', '1%')").run(timeout=60)
    if at.exception:
        raise RuntimeError(str(at.exception))
    return {"title": at.title[0].value}


@check("joblib round-trip of fitted models")
def _joblib():
    import io
    import joblib
    for nm, m in FITTED.items():
        buf = io.BytesIO(); joblib.dump(m, buf); buf.seek(0); joblib.load(buf)
    return {"models": list(FITTED)}


def main():
    ensure_dirs()
    summary = {"python": sys.version, "platform": platform.platform(), "executable_venv": sys.prefix != sys.base_prefix,
               "results": RESULTS, "n_pass": sum(r["status"] == "PASS" for r in RESULTS),
               "n_fail": sum(r["status"] == "FAIL" for r in RESULTS)}
    (AUDIT_DIR / "env_smoke_test.json").write_text(json.dumps(summary, indent=2, default=str))
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (AUDIT_DIR / "environment_pip_freeze.txt").write_text(freeze)
    print(f"\nPASS {summary['n_pass']} / FAIL {summary['n_fail']}")


if __name__ == "__main__":
    main()
