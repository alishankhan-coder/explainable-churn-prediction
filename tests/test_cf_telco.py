"""Tests for Phase 5 (src/cf_telco). Written before the pilot."""
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from src.cf_telco import config as C
from src.cf_telco import design as D
from src.cf_telco import evaluate as E
from src.cf_telco import features as F
from src.cf_telco import generate as G
from src.cf_telco import models as M
from src.xai_telco import core


def _row(**over) -> pd.Series:
    """A month-to-month fibre customer on electronic check with no add-ons (modifiable copy of a real test row)."""
    X = core.datasets()["X_test"].reset_index(drop=True)
    cand = X[(X.Contract == "Month-to-month") & (X.InternetService == "Fiber optic") &
             (X.PaymentMethod == "Electronic check") & (X[C.ADDONS] == "No").all(axis=1)]
    x = G.query_frame(int(cand.index[0]))
    for k, v in over.items():
        x[k] = v
    return x


# ------------------------------------------------------------------------------------------- allowed transitions
def test_contract_upgrade_only_transitions():
    assert F.allowed_values(_row(), "C1")["Contract"] == ["Month-to-month", "One year", "Two year"]
    assert F.allowed_values(_row(Contract="One year"), "C1")["Contract"] == ["One year", "Two year"]
    assert "Contract" not in F.allowed_values(_row(Contract="Two year"), "C1")
    assert "Contract" not in F.allowed_values(_row(), "C2")          # Contract fixed in C2


def test_payment_cheque_to_automatic_only():
    assert F.allowed_values(_row(), "C1")["PaymentMethod"] == ["Electronic check"] + C.AUTOMATIC
    assert F.allowed_values(_row(PaymentMethod="Mailed check"), "C1")["PaymentMethod"] == \
        ["Mailed check"] + C.AUTOMATIC
    for auto in C.AUTOMATIC:
        assert "PaymentMethod" not in F.allowed_values(_row(PaymentMethod=auto), "C1")


def test_addon_eligibility_and_direction():
    a = F.allowed_values(_row(), "C1")
    assert all(a[x] == ["No", "Yes"] for x in C.ADDONS)
    assert "TechSupport" not in F.allowed_values(_row(TechSupport="Yes"), "C1")   # never Yes -> No
    no_net = _row(InternetService="No", **{x: "No internet service" for x in C.ADDONS})
    assert not any(x in F.allowed_values(no_net, "C1") for x in C.ADDONS)


def test_immutable_features_never_offered():
    a = F.allowed_values(_row(), "C1")
    assert not set(a) & set(C.IMMUTABLE + C.DERIVED)


# ------------------------------------------------------------------------------------------- feasibility checker
def _cf(x0, cfg="C1", **chg):
    c = x0.copy()
    for k, v in chg.items():
        c[k] = v
    return F.rebuild(pd.DataFrame([c]), x0, C.CONFIGS[cfg]["cd_rule"]).iloc[0]


def test_checker_accepts_allowed_and_rejects_each_violation():
    x0 = _row()
    assert all(F.check(_cf(x0, Contract="Two year", TechSupport="Yes",
                           PaymentMethod="Credit card (automatic)"), x0, "C1").values())
    for f, v in [("tenure", 99.0), ("gender", "Male" if x0.gender == "Female" else "Female"), ("Partner", "Yes"
                 if x0.Partner == "No" else "No"), ("InternetService", "DSL"), ("PaperlessBilling", "No" if
                 x0.PaperlessBilling == "Yes" else "Yes"), ("SeniorCitizen", "1" if x0.SeniorCitizen == "0" else "0")]:
        assert not F.check(_cf(x0, **{f: v}), x0, "C1")["immutable_unchanged"], f
    x1 = _row(Contract="Two year", PaymentMethod="Bank transfer (automatic)", OnlineSecurity="Yes")
    assert not F.check(_cf(x1, Contract="One year"), x1, "C1")["contract_upgrade_only"]
    assert not F.check(_cf(x1, PaymentMethod="Electronic check"), x1, "C1")["payment_cheque_to_auto_only"]
    assert not F.check(_cf(x1, OnlineSecurity="No"), x1, "C1")["addons_no_to_yes_only"]
    assert not F.check(_cf(x0, Contract="One year"), x0, "C2")["non_mutable_unchanged"]   # Contract fixed in C2
    bad = _cf(x0)
    bad["MonthlyCharges"] += 1
    assert not F.check(bad, x0, "C1")["monthly_charges_derived"]
    assert not F.check(_cf(x0, OnlineBackup="No internet service"), x0, "C1")["addons_internet_eligible"]


# ------------------------------------------------------------------------------------------- derived features
def test_price_model_fit_and_derived_monthly_charges():
    pm = F.price_model()
    assert pm["cv_r2"] > 0.99 and pm["cv_mae"] < 1.5
    x0 = _row()
    assert _cf(x0).MonthlyCharges == x0.MonthlyCharges                       # no change -> same price
    one = _cf(x0, TechSupport="Yes")
    assert one.MonthlyCharges == pytest.approx(x0.MonthlyCharges + pm["addon_price"]["TechSupport"], abs=1e-12)
    two = _cf(x0, TechSupport="Yes", StreamingTV="Yes")
    assert two.MonthlyCharges == pytest.approx(x0.MonthlyCharges + pm["addon_price"]["TechSupport"]
                                               + pm["addon_price"]["StreamingTV"], abs=1e-12)
    assert _cf(x0, Contract="Two year", PaymentMethod="Credit card (automatic)").MonthlyCharges == x0.MonthlyCharges


def test_charges_deviation_fixed_and_recomputed():
    x0 = _row()
    fixed = _cf(x0, "C1", TechSupport="Yes")
    assert fixed.ChargesDeviation == x0.ChargesDeviation
    rec = _cf(x0, "S1", TechSupport="Yes")
    total0 = x0.ChargesDeviation + x0.tenure * x0.MonthlyCharges
    assert rec.ChargesDeviation + rec.tenure * rec.MonthlyCharges == pytest.approx(total0, abs=1e-9)  # TotalCharges kept
    assert rec.ChargesDeviation == pytest.approx(x0.ChargesDeviation - x0.tenure *
                                                 F.price_model()["addon_price"]["TechSupport"], abs=1e-9)
    assert F.check(rec, x0, "S1")["charges_deviation_rule"] and not F.check(rec, x0, "C1")["charges_deviation_rule"]


# ------------------------------------------------------------------------------------------- threshold rescaling
def test_rescaling_maps_threshold_to_half_and_preserves_decisions():
    for t in [0.2951, 0.3247, 0.3342]:
        assert M.rescale(t, t) == pytest.approx(0.5, abs=1e-12)
        p = np.linspace(0.001, 0.999, 5001)
        r = M.rescale(p, t)
        assert np.all(np.diff(r) > 0)
        assert np.array_equal(p < t, r < 0.5) and np.array_equal(p <= t, r <= 0.5)


def test_rescaling_does_not_alter_frozen_thresholds_or_predictions():
    fz = core.frozen_config()
    X = core.datasets()["X_test"].iloc[:200]
    for m in C.MODELS:
        f = M.load(m)
        assert f.threshold == fz["models"][m]["threshold"]
        fm = core.load_model(m)
        np.testing.assert_array_equal(f.p_dec(X), fm.calibrator.transform(fm.pipe.predict_proba(X)[:, 1]))
        w = M.DiceWrapper(f, "fixed")
        w.predict_proba(X)
        assert f.threshold == fz["models"][m]["threshold"]
        np.testing.assert_array_equal(f.p_dec(X), fm.calibrator.transform(fm.pipe.predict_proba(X)[:, 1]))


def test_wrapper_rebuilds_candidates_only_and_matches_frozen():
    x0 = _row()
    f = M.load("catboost")
    w = M.DiceWrapper(f, "fixed")
    w.set_query(x0)
    cand = pd.DataFrame([x0, x0]).reset_index(drop=True)     # both rows carry x0's index label otherwise
    cand.loc[1, "TechSupport"] = "Yes"
    assert len(cand) == 2                      # DiCE leaves MonthlyCharges at x0's value
    train = F.train_frame().iloc[:50]
    out = w.predict_proba(pd.concat([cand, train], ignore_index=True))[:, 1]
    expect_cand = M.rescale(f.p_dec(F.rebuild(cand, x0, "fixed")), f.threshold)
    expect_train = M.rescale(f.p_dec(train), f.threshold)       # non-candidate rows: unchanged
    np.testing.assert_allclose(out, np.r_[expect_cand, expect_train], rtol=0, atol=1e-15)
    assert w.prepare(cand).MonthlyCharges.iloc[1] > x0.MonthlyCharges


# ------------------------------------------------------------------------------------------- DiCE patch
def test_fast_label_decode_identical_to_original():
    from src.cf_telco import dice_patch
    exp, _ = G.explainer("catboost", "C1", "genetic")
    names = exp.data_interface.feature_names
    rng = np.random.default_rng(0)
    arr = np.zeros((40, len(names)))
    for i, f in enumerate(names):
        if f in exp.data_interface.categorical_feature_names:
            arr[:, i] = rng.integers(0, len(exp.labelencoder[f].classes_), 40)
        else:
            arr[:, i] = rng.normal(0, 50, 40).round(2)
    a = dice_patch.original()(exp, arr)
    b = dice_patch.fast_label_decode(exp, arr)
    pd.testing.assert_frame_equal(a.astype(str), b.astype(str))
    pd.testing.assert_frame_equal(a.astype(str), dice_patch.fast_label_decode(exp, arr[0]).pipe(
        lambda d: pd.concat([d, b.iloc[1:]], ignore_index=True)).astype(str))
    bad = arr.copy()
    bad[0, names.index("Contract")] = 7
    with pytest.raises(ValueError):
        dice_patch.fast_label_decode(exp, bad)


# ------------------------------------------------------------------------------------------- generation + recheck
@pytest.fixture(scope="module")
def one_run():
    des = D.design()
    row = [r for r in des["sample_test_rows"] if r not in des["pilot_test_rows"]][1]
    rec = G.run_query({"model": "catboost", "config": "C1", "method": "genetic", "seed": 0, "row": row})
    return rec, E.evaluate_record(rec)


def test_generated_counterfactuals_respect_every_rule(one_run):
    rec, (q, rows) = one_run
    assert rec["status"] == "returned" and rows
    x0 = G.query_frame(rec["row"])
    for r in rows:
        assert r["feasible"], r
        assert all(r[k] for k in r if k.startswith("rule__"))
    raw = pd.DataFrame(rec["cfs"])
    for f in C.IMMUTABLE:
        assert (raw[f].astype(str) == str(x0[f])).all() if f not in C.CONTINUOUS else \
            np.allclose(raw[f].astype(float), float(x0[f]), atol=0.006)


def test_reported_predictions_come_from_frozen_pipelines(one_run):
    rec, (q, rows) = one_run
    x0 = G.query_frame(rec["row"])
    cf = F.rebuild(pd.DataFrame(rec["cfs"])[F.feature_names()], x0, "fixed")
    by_idx = {r["cf_idx"]: r for r in rows}
    for m in C.MODELS:
        fm = core.load_model(m)
        p = fm.calibrator.transform(fm.pipe.predict_proba(cf)[:, 1])
        for j, r in by_idx.items():
            assert r[f"p__{m}"] == pytest.approx(p[j], abs=1e-12)
            assert r[f"valid__{m}"] == (p[j] < fm.threshold)
    for r in rows:
        assert r["valid"] == (r["p_cf"] < r["threshold"]) and r["margin"] == pytest.approx(r["threshold"] - r["p_cf"])


# ------------------------------------------------------------------------------------------- plausibility / support
def test_gower_and_support_counts():
    X = F.train_frame()
    x = G.query_frame(0)
    assert E.gower(pd.DataFrame([x]), x)[0] == 0
    y = x.copy()
    y["Contract"] = "Two year" if x.Contract != "Two year" else "One year"
    assert E.gower(pd.DataFrame([y]), x)[0] == pytest.approx(1 / 19)
    manual = ((X.Contract == y.Contract) & ((X.tenure - y.tenure).abs() <= C.SUPPORT_TENURE_WINDOW)).sum()
    assert E.support_contract_tenure(y) == manual
    assert np.sort(E.gower(X, X.iloc[5]))[0] == 0              # a training row is its own nearest neighbour


def test_realistic_candidate_requires_support():
    rows = [{"valid": True, "feasible": True, "mc_in_train_range": True, "support_contract_tenure": 3}]
    assert not (rows[0]["valid"] and rows[0]["feasible"] and rows[0]["mc_in_train_range"]
                and rows[0]["support_contract_tenure"] >= C.MIN_SUPPORT)
    src = inspect.getsource(E.evaluate_record)
    assert "s_ct >= C.MIN_SUPPORT" in src and "realistic_candidate" in src


# ------------------------------------------------------------------------------------------- failures + denominators
def test_no_actionable_features_is_recorded():
    X = core.datasets()["X_test"].reset_index(drop=True)
    full = X[X.PaymentMethod.isin(C.AUTOMATIC) & ((X.InternetService == "No") | (X[C.ADDONS] == "Yes").all(axis=1))]
    rec = G.run_query({"model": "ebm", "config": "C2", "method": "genetic", "seed": 0, "row": int(full.index[0])})
    assert rec["status"] == "no_actionable_features"
    q, rows = E.evaluate_record(rec)
    assert q["outcome"] == "no_actionable_features" and rows == []


def test_pool_records_timeout_crash_and_success_in_order():
    tasks = [{"sleep": 0.1, "id": 0}, {"sleep": 30, "id": 1}, {"sleep": 0.1, "raise": True, "id": 2},
             {"sleep": 0.1, "id": 3}]
    out = G.run_pool(tasks, workers=2, timeout_s=8, fn_name="src.cf_telco.generate.sleep_task")
    assert [r["id"] for r in out] == [0, 1, 2, 3]
    assert [r["status"] for r in out] == ["returned", "timeout", "error", "returned"]


def test_outcome_denominators_include_every_query():
    base = {"model": "ebm", "config": "C1", "method": "genetic", "seed": 0, "n_valid_feasible": 0}
    Q = pd.DataFrame([{**base, "row": i, "gen_status": s, "n_valid_feasible": n}
                      for i, (s, n) in enumerate([("returned", 5), ("returned", 2), ("returned", 0),
                                                  ("none_returned", 0), ("timeout", 0), ("error", 0),
                                                  ("no_actionable_features", 0)])])
    Q["outcome"] = [E.outcome(r) for r in Q.to_dict("records")]
    assert list(Q.outcome) == ["success", "partial", "failed", "failed", "timeout", "error", "no_actionable_features"]
    t = E.outcome_table(Q).iloc[0]
    assert t["queries"] == 7 and t[E.OUTCOMES].sum() == 7
    assert t["share_with_valid_cf"] == pytest.approx(2 / 7)


def test_seed_robustness_counts_one_sided_pairs():
    Q = pd.DataFrame([{"model": "ebm", "config": "C1", "method": m, "seed": s, "row": 1}
                      for m, s in C.RUNS])
    Cf = pd.DataFrame([{"model": "ebm", "config": "C1", "method": "genetic", "seed": 0, "row": 1,
                        "changed": "Contract", "valid": True, "feasible": True}])
    R = E.robustness_runs(Q, Cf)
    assert len(R) == 4 and R.one_sided.sum() == 3 and R.both_valid.sum() == 0


# ------------------------------------------------------------------------------------------- sample design
def test_sample_design_rules():
    des = D.design()
    elig = set(des["eligible_test_rows"])
    assert des["eligible_n"] == 463 and len(des["sample_test_rows"]) == C.SAMPLE_N
    assert set(des["sample_test_rows"]) <= elig and set(des["pilot_test_rows"]) <= set(des["sample_test_rows"])
    common = set(json.loads((core.X.OUT / "design.json").read_text())["common_test_rows"])
    assert set(des["from_phase4_common"]) == elig & common and len(des["from_phase4_common"]) == 35
    X = core.datasets()["X_test"].reset_index(drop=True)
    P = D.margins(X)
    assert P.loc[des["sample_test_rows"], [f"flag__{m}" for m in C.MODELS]].all().all()


def test_sample_selection_does_not_use_outcomes():
    src = inspect.getsource(D.design) + inspect.getsource(D.margins)
    assert "y_test" not in src and "Churn" not in src


# =========================================================================================== P5.1-P5.5 (approved)
from src.cf_telco import enumeration as N  # noqa: E402

PILOT_LOW = 195          # 0410-IPFTY: just above threshold, many valid scenarios


def test_enumeration_space_is_complete_and_feasible():
    x0 = G.query_frame(PILOT_LOW)
    for cfg in ["C1", "C2", "S1"]:
        S = N.space(x0, cfg)
        al = F.allowed_values(x0, cfg)
        assert len(S) == int(np.prod([len(v) for v in al.values()]))
        assert S.key.is_unique and (S.n_changed == 0).sum() == 1          # includes the original exactly once
        for i in range(len(S)):
            assert all(F.check(S.iloc[i][F.feature_names()], x0, cfg).values())


def test_enumeration_scores_with_frozen_pipeline():
    x0 = G.query_frame(PILOT_LOW)
    S = N.space(x0, "C1")
    for m in C.MODELS:
        T = N.score_space(S, x0, m)
        fm = core.load_model(m)
        p = fm.calibrator.transform(fm.pipe.predict_proba(S[F.feature_names()])[:, 1])
        np.testing.assert_allclose(T.p, p, rtol=0, atol=1e-15)
        assert (T.valid == ((p < fm.threshold) & (T.n_changed > 0))).all()


def test_minimality_definition_and_lookup_equals_direct():
    x0 = G.query_frame(PILOT_LOW)
    S = N.space(x0, "C1")
    own = M.load("catboost")
    T = N.score_space(S, x0, "catboost")
    byk = T.set_index("key")
    assert byk.loc["Contract=Two year", "valid"] and byk.loc["Contract=Two year", "minimal"]
    k = "StreamingTV=Yes; Contract=Two year"
    if k in byk.index:                                   # pilot: valid but contains an unnecessary paid add-on
        assert byk.loc[k, "valid"] and not byk.loc[k, "minimal"]
    for i in np.where(T.valid)[0]:
        c = S.iloc[i][F.feature_names()]
        assert E.minimal_direct(c, x0, F.changed_features(c, x0), "fixed", own) == bool(T.minimal.iloc[i])


def test_charges_deviation_range_flagged_not_clipped():
    x0 = G.query_frame(PILOT_LOW).copy()
    x0["tenure"] = 72.0                                   # long tenure magnifies the S1 recomputation
    S = N.space(x0, "S1")
    T = N.score_space(S, x0, "ebm")
    lo, hi = N.cd_range()
    out = ~S.ChargesDeviation.between(lo, hi)
    assert out.any()                                      # some recomputed deviations leave the training range
    assert (~T.in_train_range[out]).all()
    total = x0.ChargesDeviation + x0.tenure * x0.MonthlyCharges
    np.testing.assert_allclose(S.ChargesDeviation + S.tenure * S.MonthlyCharges, total, atol=1e-9)   # not clipped
    assert (N.space(x0, "C1").ChargesDeviation == x0.ChargesDeviation).all()                       # primary: fixed


def test_no_solution_outcome_kept_in_denominators():
    q = {"gen_status": N.NO_SOLUTION_STATUS, "n_valid_feasible": 0}
    assert E.outcome(q) == "no_solution"
    Q = pd.DataFrame([{"model": "ebm", "config": "C2", "method": "genetic", "row": i, "gen_status": s,
                       "n_valid_feasible": n} for i, (s, n) in enumerate([(N.NO_SOLUTION_STATUS, 0), ("returned", 5),
                                                                          ("none_returned", 0)])])
    Q["outcome"] = [E.outcome(r) for r in Q.to_dict("records")]
    t = E.outcome_table(Q).iloc[0]
    assert t["queries"] == 3 and t["no_solution"] == 1 and t["failed"] == 1 and t["success"] == 1


def test_realistic_candidate_is_conjunction_of_five_criteria():
    Cf = pd.read_csv(C.OUT / "pilot" / "validation" / "counterfactuals.csv")
    assert set(E.CRITERIA) <= set(Cf.columns)
    assert (Cf.realistic_candidate == Cf[E.CRITERIA].all(axis=1)).all()
    assert (~Cf.crit_minimal).any()                       # the pilot's redundant add-ons are now caught


def test_pilot_validation_checks():
    chk = json.loads((C.OUT / "pilot" / "validation" / "validation_checks.json").read_text())
    assert chk["dice_valid_in_enumeration"] == 1.0 and chk["minimality_agreement"] == 1.0
    assert chk["pilot_failures"] == chk["pilot_failures_in_no_solution_cells"] == 32
    a, b = chk["pilot_successes_in_solution_cells"].split("/")
    assert a == b


def test_benchmark_marks_enumeration_better_when_dice_finds_nothing():
    Q = pd.DataFrame([{"model": "ebm", "config": "C1", "method": "genetic", "seed": 0, "row": 1, "outcome": "failed"}])
    Cf = pd.DataFrame(columns=["model", "config", "method", "seed", "row", "valid", "feasible", "n_changed", "minimal",
                               "new_values", "p_cf", "gower_to_orig"]).astype({"valid": bool, "feasible": bool})
    O = pd.DataFrame([{"row": 1, "config": "C1", "model": "ebm", "n_space": 10, "n_valid": 2, "n_minimal": 1,
                       "n_realistic": 1, "min_changes": 1, "best_p": 0.1, "min_gower_valid": 0.05,
                       "solution_exists": True}])
    S = pd.DataFrame(columns=["row", "config", "model", "key", "valid", "minimal"]).astype({"valid": bool})
    B = E.benchmark(Q, Cf, O, S)
    assert bool(B.enum_fewer_changes.iloc[0]) and not bool(B.dice_found_valid.iloc[0])


# ------------------------------------------------------------------ supplementary stricter-support sensitivity (2026-11-16)
from src.cf_telco import support_sensitivity as SS  # noqa: E402
from src.utils.paths import PROJECT_ROOT  # noqa: E402

FULL = C.OUT / "full"
SENS = FULL / "support_sensitivity"
PRIMARY_SHA = PROJECT_ROOT / "outputs/reports/run_logs/cf_telco_primary_sha256.txt"


def _ref():
    """Hand-checkable reference population."""
    return pd.DataFrame({
        "Contract":        ["One year"] * 5 + ["Month-to-month", "One year"],
        "InternetService": ["Fiber optic"] * 5 + ["Fiber optic", "DSL"],
        "PaymentMethod":   ["Electronic check"] * 4 + ["Mailed check", "Electronic check", "Electronic check"],
        "tenure":          [4, 10, 16, 17, 10, 10, 10],
    })


def test_strict_counts_exact_match_and_inclusive_tenure_window():
    q = pd.DataFrame({"Contract": ["One year"], "InternetService": ["Fiber optic"],
                      "PaymentMethod": ["Electronic check"], "tenure": [10]})
    # tenure 4, 10, 16 are within +/-6 (inclusive); 17 is not; other rows differ in payment, contract or internet
    assert SS.strict_counts(q, _ref()).tolist() == [3]
    # tenure is a window, not a bin: shifting the profile by one month changes the count
    assert SS.strict_counts(q.assign(tenure=11), _ref()).tolist() == [3]     # 10, 16, 17
    assert SS.strict_counts(q.assign(tenure=3), _ref()).tolist() == [1]      # only 4; |10-3| = 7 > 6
    # each matched category is required
    assert SS.strict_counts(q.assign(Contract="Two year"), _ref()).tolist() == [0]
    assert SS.strict_counts(q.assign(InternetService="DSL"), _ref()).tolist() == [1]
    # the no-Contract variant drops only the Contract match
    assert SS.strict_counts(q, _ref(), keys=("InternetService", "PaymentMethod")).tolist() == [4]


def test_strict_counts_match_the_row_level_definition_on_real_data():
    x = _row()
    for over in [{}, {"Contract": "One year"}, {"Contract": "Two year", "PaymentMethod": C.AUTOMATIC[0]}]:
        y = x.copy()
        for k, v in over.items():
            y[k] = v
        assert SS.strict_counts(pd.DataFrame([y]))[0] == E.support_profile(y)


def test_parse_changes():
    assert SS.parse_changes("TechSupport=Yes; Contract=Two year") == {"TechSupport": "Yes", "Contract": "Two year"}
    assert SS.parse_changes("") == {} and SS.parse_changes(np.nan) == {}


def test_primary_outputs_unchanged_by_sensitivity():
    """Every primary Phase 5 output (records, tables, figures, enumeration) has the hash recorded before the
    supplementary analysis was implemented."""
    import hashlib
    for line in PRIMARY_SHA.read_text().splitlines():
        h, p = line.split(" *", 1)
        assert hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest() == h, p


def test_sensitivity_keeps_primary_classification_and_only_tightens():
    T = pd.read_csv(SENS / "cf_strict_support.csv")
    Cf = pd.read_csv(FULL / "counterfactuals.csv")
    v = Cf[Cf.valid & Cf.feasible].reset_index(drop=True)
    assert len(T) == len(v)
    # primary columns carried through unchanged
    for c in ["realistic_candidate", "crit_support", "support_contract_tenure"]:
        assert (T[c].to_numpy() == v[c].to_numpy()).all(), c
    assert (T.realistic_candidate == (T.crit_valid & T.crit_feasible & T.crit_in_train_range & T.crit_support
                                      & T.crit_minimal)).all()
    # recomputed strict count equals the support_profile stored by the primary run
    assert (T.strict_support == T.support_profile).all()
    assert (T.crit_strict_support == (T.strict_support >= C.MIN_SUPPORT)).all()
    assert (T.realistic_strict == (T.realistic_candidate & T.crit_strict_support)).all()
    assert not (T.realistic_strict & ~T.realistic_candidate).any()          # can only remove, never add
    assert (T.realistic_strict == T.realistic_strict_replace).all()         # add == replace here (primary support 100%)


def test_sensitivity_summary_matches_row_level_table():
    T = pd.read_csv(SENS / "cf_strict_support.csv")
    S = pd.read_csv(SENS / "strict_support_by_model.csv")
    q = pd.read_csv(FULL / "tables" / "cf_quality.csv")
    for (m, cfg), g in T.groupby(["model", "config"]):
        r = S[(S.model == m) & (S.config == cfg) & (S.method == "all")].iloc[0]
        assert r.cfs == len(g)
        assert r.n_zero_matches == (g.strict_support == 0).sum()
        assert r.n_lt10_matches == (g.strict_support < 10).sum()
        assert np.isclose(r.strict_support_pass_rate, (g.strict_support >= 10).mean())
        assert np.isclose(r.realistic_rate_strict, g.realistic_strict.mean())
        for meth, gm in g.groupby("method"):   # primary rate equals the published primary table
            pr = q[(q.model == m) & (q.config == cfg) & (q.method == meth)].share_realistic.iloc[0]
            assert np.isclose(gm.realistic_candidate.mean(), pr)


def test_customer_level_strict_is_subset_of_primary():
    d = pd.read_csv(SENS / "customer_level_strict.csv")
    O = pd.read_csv(FULL / "enumeration_summary.csv")
    assert len(d) == len(O)
    assert not (d.has_realistic_strict & ~d.has_realistic_primary).any()
    assert (d.has_realistic_primary == (d.merge(O, on=["row", "config", "model"]).n_realistic > 0)).all()
