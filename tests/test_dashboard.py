"""Dashboard tests: the presentation layer reads saved results faithfully, never generates or rescores anything,
and degrades gracefully when artefacts are missing. All checks are read-only."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard import data as D

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
SECTIONS = ["1 · Project overview", "2 · Customer explorer", "3 · Explainability", "4 · Counterfactual analysis"]


# --------------------------------------------------------------------------- loaders
def test_metrics_are_the_saved_values():
    t = D.metrics("telco").set_index("model")
    k = D.metrics("kkbox").set_index("model")
    saved_t = pd.read_csv(ROOT / D.PATHS["telco"]["metrics"]).set_index("model")
    saved_k = pd.read_csv(ROOT / D.PATHS["kkbox"]["metrics"]).set_index("model")
    for m, s in [(t, saved_t), (k, saved_k)]:
        for c in ["pr_auc", "roc_auc", "f1", "brier", "threshold"]:
            assert np.array_equal(m.loc[s.index, c].to_numpy(), s[c].to_numpy())
    assert round(t.at["catboost", "pr_auc"], 3) == 0.667 and round(k.at["catboost", "pr_auc"], 3) == 0.448


def test_predictions_cover_frozen_test_cohorts():
    t, k = D.predictions("telco"), D.predictions("kkbox")
    assert len(t) == 1409 and int(t.y.sum()) == 374
    assert len(k) == 85663 and int(k.y.sum()) == 3001
    for df in (t, k):
        assert all(f"p__{m}" in df for m in D.MODELS) and df.row.tolist() == list(range(len(df)))


def test_feature_rows_align_with_predictions():
    tf, kf = D.feature_values("telco"), D.feature_values("kkbox")
    assert tf.shape == (1409, 19) and kf.shape == (85663, 49)
    assert not tf.isna().all(axis=1).any()


@pytest.mark.parametrize("ds", D.DATASETS)
def test_global_shap_top10(ds):
    g = D.global_shap(ds, "catboost")
    assert len(g) == 10 and g.mean_abs_shap.is_monotonic_decreasing
    top = {"telco": "Contract", "kkbox": "last_is_auto_renew"}[ds]
    assert g.feature.iloc[0] == top


@pytest.mark.parametrize("ds", D.DATASETS)
@pytest.mark.parametrize("model", ["catboost", "ebm", "logistic_regression"])
def test_local_explanation_is_saved_and_additive(ds, model):
    pred = D.predictions(ds)
    row = D.local_rows(ds)[0]
    e = D.local_explanation(ds, model, row)
    assert abs(e["base"] + e["shap"].shap.sum() - e["pred"]) < 1e-6         # saved SHAP additivity
    assert abs(e["pred"] - pred.at[row, f"p__{model}"]) < 1e-6               # matches the shown probability
    assert 0 <= e["lime_r2"] <= 1 and len(e["lime"]) == len(e["shap"])
    assert e["agreement"] is not None and not e["stability"].empty


def test_customer_without_local_explanation_reports_missing():
    common = set(D.local_rows("telco"))
    row = next(r for r in range(1409) if r not in common)
    with pytest.raises(D.ArtefactMissing):
        D.local_explanation("telco", "catboost", row)


# --------------------------------------------------------------------------- counterfactuals
def test_cf_samples_are_the_saved_100():
    assert len(D.cf_customers("telco")) == 100 and len(D.cf_customers("kkbox")) == 100


@pytest.mark.parametrize("ds,configs", [("telco", ["C1", "C2", "S1"]), ("kkbox", ["C1", "C2"])])
def test_cf_scenarios_feasible_valid_and_never_method_41(ds, configs):
    rows = D.cf_customers(ds).row.tolist()[:25]
    seen = 0
    for model in D.PRIMARY_MODELS:
        for config in configs:
            for r in rows:
                sc = D.cf_scenarios(ds, model, config, r)
                if sc.empty:
                    continue
                seen += len(sc)
                assert sc.feasible.all() and (sc.margin > 0).all()
                assert not sc.change.str.contains(r"last_payment_method=41(?!\d)").any()
    assert seen > 0


def test_kkbox_scenarios_ordered_by_support_and_canceller_has_reason():
    m = D.cf_customers("kkbox")
    for r in m.row:
        sc = D.cf_scenarios("kkbox", "catboost", "C1", r)
        if len(sc) > 1:
            assert sc.support_setup.is_monotonic_decreasing
            break
    s = D.cf_summary("kkbox", "catboost", "C1", 174)       # a cancelled user in the sample
    assert s is not None and not s["solution_exists"]
    assert D.kkbox_no_solution_reason(s) == D.KKBOX_NO_SOLUTION["cancelled"]


# --------------------------------------------------------------------------- no generation, no raw logs
def test_dashboard_code_never_trains_scores_or_reads_raw_logs():
    for f in [APP, ROOT / "dashboard" / "data.py"]:
        src = f.read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any(m == "src" or m.startswith("src.") for m in imported)
        for banned in ["joblib", "dice_ml", "shap", "lime", "catboost", "sklearn", "interpret"]:
            assert banned not in imported
        code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("#", '"""', "-", "``")))
        for token in [".fit(", "predict_proba", "generate_counterfactuals", "to_csv(", "to_parquet(", "savez",
                      "write_text(", "open("]:
            assert token not in code, (f.name, token)
    # every artefact path the dashboard reads: saved outputs or the small model table, never the raw KKBox logs
    for paths in D.PATHS.values():
        for p in paths.values():
            assert "user_logs" not in p and "kkbox-churn-prediction-challenge" not in p
            assert p.startswith(("outputs/", "data/samples/", "data/raw/WA_Fn-UseC_-Telco"))


# --------------------------------------------------------------------------- app smoke tests
def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(APP), default_timeout=120)


@pytest.mark.parametrize("ds", D.DATASETS)
@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders(ds, section):
    at = _app()
    at.run()
    at.sidebar.radio[0].set_value(section)
    at.sidebar.radio[1].set_value(ds)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title and at.title[0].value                     # the section rendered its heading


@pytest.mark.parametrize("section", SECTIONS)
def test_sections_degrade_gracefully_without_artefacts(section, tmp_path, monkeypatch):
    import streamlit as st
    st.cache_data.clear()
    monkeypatch.setattr(D, "ROOT", tmp_path)                  # an empty project: every artefact is missing
    at = _app()
    at.run()
    at.sidebar.radio[0].set_value(section)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.warning or at.info
    st.cache_data.clear()
