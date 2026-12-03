"""Tests for KKBox modelling (src/kkbox_model). Pre-tuning tests are written before any tuning was run; tests on
saved artefacts are skipped until the corresponding stage has produced them."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.kkbox_model import config as C
from src.kkbox_model import data as D
from src.kkbox_model import models as M
from src.telco_corrected import metrics as TM
from src.utils.paths import PROJECT_ROOT


@pytest.fixture(scope="module")
def tune_df():
    return D.load("primary", "tune")


def _small(n=4000, seed=0):
    """Synthetic frame with the real column set (incl. NaN and categorical codes) for fast fitting tests."""
    rng = np.random.default_rng(seed)
    cat, num = D.feature_columns("53")
    X = pd.DataFrame({c: rng.normal(size=n) for c in num})
    for c in cat:
        X[c] = pd.array(rng.integers(1, 6, n), dtype="Int64")
    X.loc[rng.random(n) < 0.2, "days_since_last_listen"] = np.nan
    X.loc[rng.random(n) < 0.1, "last_payment_method"] = pd.NA
    y = (X.last_is_auto_renew + rng.normal(size=n) > 1.5).astype(int).to_numpy()
    groups = np.array([f"u{i // 2}" for i in range(n)])          # 2 rows per user
    return X, y, groups


# ------------------------------------------------------------------------------------------- features & split
def test_feature_sets():
    cat49, num49 = D.feature_columns("49")
    cat53, num53 = D.feature_columns("53")
    assert len(cat49 + num49) == 49 and len(cat53 + num53) == 53
    assert not set(C.MEMBER_FEATURES) & set(cat49 + num49)
    assert set(C.MEMBER_FEATURES) <= set(cat53 + num53)
    assert cat49 == ["last_payment_method"] and set(cat53) == {"last_payment_method", "city", "registered_via"}
    forbidden = set(C.ID_COLUMNS) | {C.TARGET, "is_churn", "renew_date", "gap_days", "eff_expire", "label_status"}
    assert not forbidden & set(cat53 + num53)


def test_make_xy_excludes_ids_and_target_and_log1p_is_stateless(tune_df):
    X, y = D.make_xy(tune_df.head(500))
    assert list(X.columns) == sum(D.feature_columns("49"), []) and len(y) == 500
    Xl, _ = D.make_xy(tune_df.head(500), trend="log1p")
    assert np.allclose(Xl[C.TREND], np.log1p(X[C.TREND]))
    assert (Xl.drop(columns=C.TREND).equals(X.drop(columns=C.TREND)))
    Xs, _ = D.make_xy(tune_df.head(500).iloc[::-1], trend="log1p")    # row order does not change a row's value
    assert np.allclose(Xs[C.TREND].to_numpy()[::-1], Xl[C.TREND].to_numpy())


def test_temporal_roles_and_gap():
    d = D.load("primary")
    by = d.groupby("role").cohort.unique().apply(sorted).to_dict()
    assert by == {"tuning_train": C.COHORTS["tuning_train"], "refit_only": C.COHORTS["refit_only"],
                  "validation": C.COHORTS["validation"], "test": C.COHORTS["test"]}
    assert 201701 not in set(d.cohort)                                # January gap unused
    assert set(D.load("primary", "tune").cohort) == {201608, 201609, 201610}
    assert set(D.load("primary", "refit").cohort) == {201608, 201609, 201610, 201611, 201612}
    assert set(D.load("primary", "test").cohort) == {201702}
    o = D.load("original_only")
    assert set(o.cohort) == {201608, 201609, 201610, 201611, 201612}  # Feb not eligible under original-only labels


def test_cutoffs_precede_evaluation_cutoffs():
    """Label maturity: every development cohort's outcome window (<= cutoff + 31 + 29 days) ends before the
    cutoff of the cohort it is evaluated on (tuning -> Dec validation; refit -> Feb test)."""
    d = D.load("primary")
    cut = d.groupby("cohort").cutoff.first()
    to_dt = lambda v: pd.Timestamp(str(v))                            # noqa: E731
    end = lambda c: to_dt(cut[c]) + pd.Timedelta(days=31 + 29)        # noqa: E731
    assert all(end(c) <= to_dt(cut[201612]) for c in C.COHORTS["tuning_train"])
    assert all(end(c) <= to_dt(cut[201702]) for c in [201608, 201609, 201610, 201611, 201612])


def test_grouped_folds_never_share_users_and_cover_all_rows(tune_df):
    folds = D.cv_folds(tune_df)
    assert len(folds) == C.CV_FOLDS
    seen = np.zeros(len(tune_df), dtype=int)
    for tr, va in folds:
        assert not set(tune_df.msno.iloc[tr]) & set(tune_df.msno.iloc[va])
        seen[va] += 1
        prev = tune_df.is_churn.iloc[va].mean()
        assert abs(prev - tune_df.is_churn.mean()) < 0.005               # stratified
    assert (seen == 1).all()
    assert all((a[1] == b[1]).all() for a, b in zip(folds, D.cv_folds(tune_df)))   # deterministic


def test_inner_early_stopping_split_is_grouped():
    _, _, g = _small()
    tr, va = D.inner_es_split(g)
    assert not set(g[tr]) & set(g[va]) and len(set(tr) | set(va)) == len(g)


# ------------------------------------------------------------------------------------------- preprocessing
def test_preprocessing_learns_only_from_fit_rows():
    X, y, _ = _small()
    a, b = X.iloc[:2000].copy(), X.iloc[2000:].copy()
    b["days_since_last_listen"] = 1e6                                 # drastically different evaluation rows
    b["last_payment_method"] = pd.array([99] * len(b), dtype="Int64")  # level unseen in fit
    cat, num = D.feature_columns("53")
    p = M.Prep("impute_onehot_scale", cat, num).fit(a)
    j = num.index("days_since_last_listen")
    assert p.imputer_.statistics_[j] == pytest.approx(np.nanmedian(a.days_since_last_listen))
    assert p.scaler_.mean_.shape[0] == len(num) + p.imputer_.indicator_.features_.size
    assert "99" not in p.ohe_.categories_[cat.index("last_payment_method")]
    out = p.transform(b)
    assert np.isfinite(out).all()
    k = list(p.ohe_.categories_[cat.index("last_payment_method")])
    start = sum(len(c) for c in p.ohe_.categories_[:cat.index("last_payment_method")])
    assert (out[:, start:start + len(k)] == 0).all()                    # unseen level -> all-zero one-hot
    p2 = M.Prep("impute_onehot_scale", cat, num).fit(a)
    assert np.array_equal(p2.transform(b), out)                         # unaffected by what is scored


def test_native_prep_keeps_numeric_nan_and_stringifies_categories():
    X, _, _ = _small()
    cat, num = D.feature_columns("49")
    out = M.Prep("native", cat, num).fit(X).transform(X)
    assert out["days_since_last_listen"].isna().sum() == X.days_since_last_listen.isna().sum()
    assert out["last_payment_method"].map(type).eq(str).all() and (out.last_payment_method == "<NA>").any()


@pytest.mark.parametrize("model", C.MODELS)
def test_every_model_fits_predicts_and_round_trips(model, tmp_path):
    import joblib
    X, y, g = _small(3000)
    cat, num = D.feature_columns("49")
    params = {"logistic_regression": {"C": 1.0}, "decision_tree": {"max_depth": 3},
              "xgboost": {"max_depth": 2}, "lightgbm": {"num_leaves": 8}, "catboost": {"depth": 3},
              "ebm": {"interactions": 0, "max_bins": 32}}[model]
    fm = M.FittedModel(model, params, cat, num).fit(X, y, groups=g)
    p = fm.predict_proba(X)
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()
    if model in M.BOOSTED:
        assert fm.info["best_iteration"] >= 1 and fm.info["n_es_rows"] > 0
    joblib.dump(fm, tmp_path / "m.joblib")
    assert np.array_equal(joblib.load(tmp_path / "m.joblib").predict_proba(X), p)


def test_boosted_fixed_iterations_skip_early_stopping():
    X, y, _ = _small(2000)
    cat, num = D.feature_columns("49")
    fm = M.FittedModel("lightgbm", {"num_leaves": 8}, cat, num).fit(X, y, n_iter=17)
    assert fm.info["best_iteration"] == 17 and fm.info["n_es_rows"] == 0 and fm.est.n_estimators == 17


def test_early_stopping_requires_groups():
    X, y, _ = _small(500)
    with pytest.raises(ValueError):
        M.FittedModel("xgboost", {}, *D.feature_columns("49")).fit(X, y)


@pytest.mark.parametrize("strategy", ["balanced", "smote"])
def test_imbalance_strategies_only_change_training(strategy):
    X, y, g = _small(3000)
    cat, num = D.feature_columns("49")
    fm = M.FittedModel("logistic_regression", {"C": 1.0}, cat, num, strategy=strategy).fit(X, y)
    p = fm.predict_proba(X)
    assert p.shape == (len(X),)
    if strategy == "smote":
        assert fm.info["n_after_resampling"] > len(X)
        lg = M.FittedModel("lightgbm", {"num_leaves": 8}, cat, num, strategy="smote").fit(X, y, groups=g)
        assert lg.prep.kind == "impute_onehot"                         # SMOTE variant uses imputed inputs
    with pytest.raises(ValueError):
        M.FittedModel("logistic_regression", {}, cat, num, strategy="other").fit(X, y)


def test_reproducible_fit():
    X, y, g = _small(3000)
    cat, num = D.feature_columns("49")
    for m, p in [("xgboost", {"max_depth": 3}), ("lightgbm", {"num_leaves": 8})]:
        a = M.FittedModel(m, p, cat, num).fit(X, y, groups=g).predict_proba(X)
        b = M.FittedModel(m, p, cat, num).fit(X, y, groups=g).predict_proba(X)
        assert np.array_equal(a, b)


# ------------------------------------------------------------------------------------------- value & metrics
def test_customer_value_formula():
    df = pd.DataFrame({"last_list_price": [149.0, 0.0, 99.0], "last_plan_days": [30.0, 30.0, 0.0]})
    v = D.customer_value(df, 12)
    assert v[0] == pytest.approx(149 / 30 * 365) and v[1] == 0 and v[2] == 0
    assert D.customer_value(df, 6)[0] == pytest.approx(v[0] / 2)


def test_metrics_on_known_values():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .05])
    assert TM.recall_at_top(y, p, 0.10) == pytest.approx(1 / 3)
    assert TM.precision_at_top(y, p, 0.20) == pytest.approx(0.5)
    r = TM.evaluate(y, p, threshold=0.75)
    assert r["f1"] == pytest.approx(2 * 1 / (2 + 3))                   # TP 1, FP 1, FN 2
    assert r["brier"] == pytest.approx(np.mean((p - y) ** 2))


def test_input_tables_unchanged():
    for line in (PROJECT_ROOT / "outputs/reports/run_logs/kkbox_model_input_sha256.txt").read_text().splitlines():
        h, p = line.split(" *", 1)
        assert D.sha256(PROJECT_ROOT / p) == h, p


# ------------------------------------------------------------------------------------------- saved artefacts
from src.kkbox_model import evaluate as E  # noqa: E402
from src.kkbox_model import run as R  # noqa: E402
from src.kkbox_model import tune as T  # noqa: E402


def _need(p):
    if not p.exists():
        pytest.skip(f"{p.name} not produced yet")


def test_bootstrap_paired_difference_is_zero_for_identical_models():
    rng = np.random.default_rng(1)
    y = (rng.random(3000) < 0.1).astype(int)
    p = np.clip(y * 0.3 + rng.random(3000) * 0.7, 0, 1)
    b = E.bootstrap(y, {"a": p, "b": p.copy()}, {"a": .5, "b": .5}, "a", n_boot=50)
    r = b[(b.model == "b") & (b.metric == "pr_auc")].iloc[0]
    assert r.diff_vs_ref_mean == 0 and r.tied_with_ref


def test_calibration_rule_adopts_platt_only_when_it_helps():
    rng = np.random.default_rng(2)
    p_good = 1 / (1 + np.exp(-rng.normal(-3.2, 1.0, 40000)))           # calibrated by construction:
    y = (rng.random(40000) < p_good).astype(int)                        # labels drawn from p
    folds = rng.integers(0, 3, 40000)
    p_bad = np.clip(p_good * 4, 0, 0.999)                               # badly over-predicting
    assert E.calibration_decision(y, p_bad, folds)["method"] == "sigmoid"
    assert E.calibration_decision(y, p_good, folds)["method"] == "none"


def test_oof_predictions_complete_and_grouped():
    idx_f = T.STUDY_DIR / "tuning_index.parquet"
    _need(idx_f)
    idx = pd.read_parquet(idx_f)
    assert len(idx) == len(D.load("primary", "tune")) and set(idx.fold) == {0, 1, 2}
    for k in range(3):
        assert not set(idx.msno[idx.fold == k]) & set(idx.msno[idx.fold != k])
    for m in C.MODELS:
        f = R.OOF_DIR / f"{m}_oof.parquet"
        if not f.exists():
            continue
        o = pd.read_parquet(f)
        assert len(o) == len(idx) and o.p_oof.notna().all() and o.p_oof.between(0, 1).all()
        assert (o.msno.to_numpy() == idx.msno.to_numpy()).all() and (o.fold.to_numpy() == idx.fold.to_numpy()).all()
        b = R.best(m)
        assert np.array_equal(o.p_oof.to_numpy(), np.load(T.STUDY_DIR / m / f"trial_{b['best_trial']:03d}_oof.npy"))


def test_threshold_and_calibrator_provenance_is_oof_only():
    f = R.DEV / "dev_configuration.json"
    _need(f)
    import joblib
    cfg = json.loads(f.read_text())
    idx = T.tuning_index()
    for m in C.MODELS:
        o = pd.read_parquet(R.OOF_DIR / f"{m}_oof.parquet")
        y = o.is_churn.astype(int).to_numpy()
        dec = E.calibration_decision(y, o.p_oof, o.fold.to_numpy())
        assert dec["method"] == cfg[m]["calibration"]
        cal = joblib.load(PROJECT_ROOT / cfg[m]["calibrator_file"])
        ref = TM.Calibrator(cfg[m]["calibration"]).fit(o.p_oof.to_numpy(), y)
        assert np.allclose(cal.transform(o.p_oof.to_numpy()), ref.transform(o.p_oof.to_numpy()))
        assert np.allclose(o.p_oof_cal, cal.transform(o.p_oof.to_numpy()))
        assert cfg[m]["threshold"] == pytest.approx(TM.best_f1_threshold(y, o.p_oof_cal.to_numpy()))
        assert set(o.cohort) == {201608, 201609, 201610}                    # never Dec/Feb
        if m in M.BOOSTED:
            assert cfg[m]["n_iter"] == round(np.mean(R.best(m)["best_iterations"]))


def test_validation_models_reproduce_saved_december_predictions():
    f = R.VAL_DIR / "validation_predictions.parquet"
    _need(f)
    import joblib
    cfg = R.dev_config()
    P = pd.read_parquet(f)
    dv = D.load("primary", "validation")
    assert (P.msno.to_numpy() == dv.msno.to_numpy()).all()
    X, _ = D.make_xy(dv.iloc[:3000])
    for m in C.MODELS:
        fm = joblib.load(R.VAL_MODELS / f"{m}.joblib")
        cal = joblib.load(PROJECT_ROOT / cfg[m]["calibrator_file"])
        assert np.allclose(cal.transform(fm.predict_proba(X)), P[f"p_{m}"].to_numpy()[:3000])


def test_frozen_configuration_and_final_artefacts_hashes():
    _need(R.FROZEN)
    assert R.verify_frozen() == len(C.MODELS) * 2 + 1                       # 6 models + 6 calibrators + config
    fr = json.loads(R.FROZEN.read_text())
    cfg = R.dev_config()
    for m in C.MODELS:
        assert fr["models"][m]["threshold"] == cfg[m]["threshold"]
        assert fr["models"][m]["calibration"] == cfg[m]["calibration"]
    ref = json.loads((R.VAL_DIR / "reference_model.json").read_text())
    assert fr["reference_model"] == ref["reference_model"]
    info = pd.read_csv(C.OUT_METRICS / "final_fit_info.csv")
    assert (info.n_fit_rows == len(D.load("primary", "refit"))).all()       # Aug-Dec only, no Jan/Feb rows


def test_february_scored_once_and_complete():
    _need(R.TEST_PRED)
    P = pd.read_parquet(R.TEST_PRED)
    dt = D.load("primary", "test")
    assert len(P) == len(dt) and (P.msno.to_numpy() == dt.msno.to_numpy()).all()   # no rows removed
    assert P.seen_in_development.sum() + (~P.seen_in_development).sum() == len(P)
    assert (~P.seen_in_development).sum() == 7333
    run = json.loads((R.TEST_DIR / "test_run.json").read_text())
    fr = json.loads(R.FROZEN.read_text())
    assert run["scored_at"] > fr["created"]                                  # frozen before scoring
    with pytest.raises(SystemExit):
        R.test()                                                             # guard refuses a second scoring


def test_february_outputs_unchanged_since_scoring():
    """Hashes recorded after the single test run (file mtimes 2026-11-16 21:51-22:07); outputs must never change."""
    man = PROJECT_ROOT / "outputs" / "reports" / "run_logs" / "kkbox_test_outputs_sha256.txt"
    _need(man)
    lines = [ln.split(" *", 1) for ln in man.read_text().splitlines() if ln.strip()]
    assert len(lines) == 13
    for h, rel in lines:
        assert hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest() == h, rel
    assert sorted(p.name for p in R.TEST_DIR.iterdir()) == sorted(rel.rsplit("/", 1)[1] for _, rel in lines)


def test_sensitivity_variants_complete_and_supplementary():
    _need(R.SENS_DIR / "C_original_only" / "variant_done.json")
    expect = {"A_53_features": (C.MODELS, {"dec", "feb"}), "B_log1p_trend": (C.MODELS, {"dec", "feb"}),
              "C_original_only": (C.MODELS, {"dec"}),
              "E_balanced": (["logistic_regression", "lightgbm"], {"dec", "feb"}),
              "E_smote": (["logistic_regression", "lightgbm"], {"dec", "feb"})}
    for v, (models, sets) in expect.items():
        d = R.SENS_DIR / v
        assert (d / "variant_done.json").exists(), v
        m = pd.read_csv(d / "metrics.csv")
        assert set(m.model) == set(models) and set(m.set) == sets, v
        if v != "C_original_only":
            p = pd.read_csv(d / "paired_vs_primary.csv")
            assert len(p) == len(models) * len(sets) * 2, v                 # pr_auc + brier per model x set
    # B: monotone transform cannot change quantile/bin-based tree models
    for m in ("decision_tree", "xgboost", "lightgbm", "ebm"):
        assert np.allclose(np.load(R.SENS_DIR / "B_log1p_trend" / f"{m}_dec.npy"),
                           pd.read_parquet(R.VAL_DIR / "validation_predictions.parquet")[f"p_{m}"].to_numpy())
    d = json.loads((R.SENS_DIR / "D_official_labels" / "summary.json").read_text())
    assert d["overlap"] <= d["feb_rows"] and 0.95 < d["label_agreement_on_overlap"] <= 1


def test_diagnostics_segment_rates_consistent():
    f = C.OUT_METRICS / "diagnostics" / "segment_churn_rates.csv"
    _need(f)
    r = pd.read_csv(f)
    full = pd.concat([D.load("primary", ro) for ro in ("tune", "refit", "test")]).drop_duplicates(["msno", "cohort"])
    for cohort, g in r.groupby("cohort"):
        c = full[full.cohort == cohort]
        assert g.n.sum() == len(c)
        assert (g.churn_rate * g.n).sum() == pytest.approx(c[C.TARGET].sum())
