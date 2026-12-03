"""Tests for src.features.kkbox_features (Step 4: feature table and leakage checks).

Mandatory leakage checks 1-10 from the Step-4 approval are marked [L1]..[L10].
Cohort used: Feb 2017 (cutoff T = 2017-01-31).
"""
import inspect

import numpy as np
import pandas as pd
import pytest

from src.data import kkbox_labels as K
from src.features import kkbox_features as F

T = 20170131


def txn(msno, date, expire, cancel=0, price=149, paid=149, days=30, method=41, auto=1, source="v1"):
    return {"msno": msno, "payment_method_id": method, "payment_plan_days": days, "plan_list_price": price,
            "actual_amount_paid": paid, "is_auto_renew": auto, "transaction_date": date,
            "membership_expire_date": expire, "is_cancel": cancel, "source": source}


def log(msno, date, secs=600.0, n100=10, n25=2):
    return {"msno": msno, "date": date, "num_25": n25, "num_50": 0, "num_75": 0, "num_985": 0, "num_100": n100,
            "num_unq": n100 + n25, "total_secs": secs, "secs_flag": 0}


A_ROWS = [
    txn("a", 20160105, 20160204),                                                  # 391 days before T: outside
    txn("a", 20160301, 20160331, auto=0, method=38),                               # first in window (336 d)
    txn("a", 20160505, 20160604, paid=0, auto=0, method=38),                       # gap 35 -> lapse
    txn("a", 20161210, 20170109, paid=129),                                        # gap 189 -> lapse
    txn("a", 20161215, 20170109, paid=129, cancel=1),
    txn("a", 20170109, 20170215, paid=129),                                        # gap 0; last txn
]
B_ROWS = [txn("b", 20170120, 20170220, days=7, price=0, paid=0, auto=0, method=30)]


def prep(rows):
    return K.prepare_transactions(pd.DataFrame(rows))[0]


@pytest.fixture()
def inputs():
    txns = prep(A_ROWS + B_ROWS)
    logs = pd.DataFrame([log("a", 20170131), log("a", 20170102, secs=300.0), log("a", 20161215, secs=100.0)])
    members = pd.DataFrame({"msno": ["a"], "city": [13], "bd": [30], "gender": ["male"], "registered_via": [9],
                            "registration_init_time": [20150101]})
    return txns, logs, members


def feats(inputs, users=("a", "b")):
    txns, logs, members = inputs
    return F.build_cohort_features(201702, list(users), txns, logs, members)


# hand calculation ------------------------------------------------------------------------------------
def test_transaction_features_hand_calculation():
    out, meta = F.aggregate_txn_history(prep(A_ROWS), ["a"], T)
    r = out.set_index("msno").loc["a"]
    paid = np.array([149, 0, 129, 129])
    expected = {"txn_count_365": 5, "txn_count_180": 3, "txn_count_90": 3, "renewal_count_365": 4,
                "cancel_count_365": 1, "cancel_count_180": 1, "days_since_last_txn": 22,
                "days_since_first_txn_365": 336, "days_to_expiry": 15, "last_txn_is_cancel": 0,
                "last_is_auto_renew": 1, "auto_renew_share": 0.6, "last_plan_days": 30, "mean_plan_days": 30,
                "last_list_price": 149, "last_amount_paid": 129, "mean_list_price": 149,
                "mean_amount_paid": paid.mean(), "std_amount_paid": paid.std(), "total_amount_paid": 407,
                "last_discount": 20, "mean_discount": 47.25, "share_free_txn": 0.25,
                "subscription_days_total": 120, "paid_per_plan_day": 407 / 120, "n_payment_methods": 2,
                "n_distinct_plans": 1, "prior_lapses": 2, "mean_renewal_gap": (35 + 189 + 0) / 3,
                "last_payment_method": 41}
    for k, v in expected.items():
        assert r[k] == pytest.approx(v), k
    assert meta["min_date_used"] == 20160301 and meta["max_date_used"] == 20170109


def test_lookback_boundary_364_in_365_out():
    d364 = int((pd.Timestamp(str(T)) - pd.Timedelta(days=364)).strftime("%Y%m%d"))
    d365 = int((pd.Timestamp(str(T)) - pd.Timedelta(days=365)).strftime("%Y%m%d"))
    rows = [txn("u", d365, 20160301), txn("u", d364, 20160301), txn("u", 20170110, 20170210)]
    r = F.aggregate_txn_history(prep(rows), ["u"], T)[0].iloc[0]
    assert r.txn_count_365 == 2 and r.days_since_first_txn_365 == 364


def test_gap_clipping_uses_fixed_bounds():
    rows = [txn("u", 20160210, 20170201, days=366), txn("u", 20160301, 20160331),   # gap -337 -> -90
            txn("u", 20170115, 20170215)]                                            # gap 290
    r = F.aggregate_txn_history(prep(rows), ["u"], T)[0].iloc[0]
    assert r.mean_renewal_gap == pytest.approx((-90 + 290) / 2) and r.prior_lapses == 1


# [L1] [L3] no post-cutoff transaction, no v2 transaction -----------------------------------------------
def test_L1_L3_post_cutoff_and_v2_transactions_do_not_change_features():
    base, meta = F.aggregate_txn_history(prep(A_ROWS), ["a"], T)
    extra = A_ROWS + [txn("a", 20170201, 20170301), txn("a", 20170215, 20170220, cancel=1),          # after T
                      txn("a", 20170110, 20170401, source="v2"), txn("a", 20160901, 20161001, source="v2")]
    got, meta2 = F.aggregate_txn_history(prep(extra), ["a"], T)
    pd.testing.assert_frame_equal(base, got)
    assert meta2["sources_used"] == ["v1"] and meta2["max_date_used"] <= T


# [L2] no post-cutoff log record --------------------------------------------------------------------------
def test_L2_post_cutoff_logs_do_not_change_features(inputs):
    base, m1 = feats(inputs)
    txns, logs, members = inputs
    logs2 = pd.concat([logs, pd.DataFrame([log("a", 20170201, secs=9999.0), log("b", 20170215)])])
    got, m2 = feats((txns, logs2, members))
    pd.testing.assert_frame_equal(base, got)
    assert m2["log_max_date_used"] <= T


def test_log_features_values(inputs):
    r = feats(inputs)[0].set_index("msno")
    assert r.loc["a", "active_days_30"] == 2 and r.loc["a", "total_secs_30"] == 900.0
    assert r.loc["a", "days_since_last_listen"] == 0 and r.loc["a", "has_logs_180"] == 1
    assert r.loc["b", "active_days_180"] == 0 and r.loc["b", "has_logs_180"] == 0
    assert np.isnan(r.loc["b", "days_since_last_listen"]) and np.isnan(r.loc["b", "completion_ratio_90"])


def test_member_features_cutoff_and_missing(inputs):
    txns, logs, _ = inputs
    members = pd.DataFrame({"msno": ["a", "b"], "city": [1, 5], "bd": [0, 0], "gender": [None, None],
                            "registered_via": [7, 9], "registration_init_time": [20150101, 20170301]})
    r = F.member_features(members, ["a", "b", "c"], T).set_index("msno")
    assert r.loc["a", "registration_tenure_days"] == (pd.Timestamp("2017-01-31") - pd.Timestamp("2015-01-01")).days
    assert np.isnan(r.loc["b", "registration_tenure_days"])           # registered after T -> unknown at T
    assert r.loc["c", "has_member_record"] == 0 and pd.isna(r.loc["c", "city"])
    assert "bd" not in r.columns and "gender" not in r.columns         # excluded (approved decision)


# [L4] [L5] no target/provenance features; IDs only for tracking -----------------------------------------
def test_L4_no_target_or_provenance_columns(inputs):
    df = feats(inputs)[0]
    F.check_feature_table(df)
    for col in ["is_churn", "renew_date", "gap_days", "eff_expire", "label_status"]:
        with pytest.raises(AssertionError):
            F.check_feature_table(df.assign(**{col: 0}))


def test_L5_ids_excluded_from_model_inputs(inputs):
    df = feats(inputs)[0]
    X = F.model_inputs(df)
    assert not set(F.ID_COLUMNS) & set(X.columns) and "_last_expire" not in X.columns
    assert list(X.columns) == F.feature_names()


# [L6] cohort membership and cutoffs -------------------------------------------------------------------------
def test_L6_cutoff_and_keys_checked(inputs):
    df = feats(inputs)[0]
    assert (df.cutoff == T).all()
    with pytest.raises(AssertionError):
        F.check_feature_table(df.assign(cutoff=20170228))
    keys = df[["msno", "cohort"]]
    F.check_feature_table(df, expected_keys=keys)
    with pytest.raises(AssertionError):
        F.check_feature_table(df, expected_keys=keys.iloc[:1])


def test_L6_days_to_expiry_matches_label_last_expire():
    labels = K.label_cohort(prep(A_ROWS + B_ROWS), 201702, K.PRIMARY).set_index("msno")
    out = F.aggregate_txn_history(prep(A_ROWS + B_ROWS), ["a", "b"], T)[0].set_index("msno")
    assert (out._last_expire == labels.last_expire.reindex(out.index)).all()


# [L7] one row per user-cohort ------------------------------------------------------------------------------
def test_L7_duplicates_rejected_and_input_duplicates_collapsed(inputs):
    df = feats(inputs, users=("a", "b", "a"))[0]
    assert len(df) == 2
    with pytest.raises(AssertionError):
        F.check_feature_table(pd.concat([df, df.iloc[:1]]))


# [L8] reproducibility ----------------------------------------------------------------------------------------
def test_L8_reproducible_and_order_invariant(inputs):
    base = feats(inputs)[0]
    txns, logs, members = inputs
    for seed in range(3):
        got = F.build_cohort_features(201702, ["b", "a"], txns.sample(frac=1, random_state=seed),
                                      logs.sample(frac=1, random_state=seed), members)[0]
        pd.testing.assert_frame_equal(base, got)


def test_L8_fixed_schema_across_cohorts(inputs):
    txns, logs, members = inputs
    jan_users = F.build_cohort_features(201702, ["b"], txns, logs, members)[0]      # no logs, no member row
    full = feats(inputs)[0]
    assert dict(jan_users.dtypes) == dict(full.dtypes)
    for f, t in F.feature_dtypes().items():
        assert str(full[f].dtype) == t


# [L9] missing values and outliers handled consistently --------------------------------------------------------
def test_L9_declared_missing_and_range_rules(inputs):
    df = feats(inputs)[0]
    F.check_feature_table(df)
    with pytest.raises(AssertionError):                     # never-missing feature with NaN
        F.check_feature_table(df.assign(txn_count_365=np.nan))
    with pytest.raises(AssertionError):                     # ratio outside [0, 1]
        F.check_feature_table(df.assign(skip_ratio_90=1.5))


def test_dictionary_complete_and_unique():
    d = F.feature_dictionary()
    assert d.feature.is_unique
    for col in ["feature", "definition", "source", "window", "type", "missing_handling", "prediction_cutoff"]:
        assert d[col].notna().all() and (d[col].astype(str).str.len() > 0).all()
    assert set(d.type) <= {"numeric", "categorical", "binary"}
    assert not any(s in f for f in d.feature for s in ("gender", "bd", "age"))


# [L10] no target information in feature construction / preprocessing ---------------------------------------
def test_L10_builders_take_no_labels():
    for fn in (F.build_cohort_features, F.aggregate_txn_history, F.member_features):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"labels", "y", "target", "is_churn"}


def test_L10_no_fitted_statistics_feature_values_independent_of_other_users(inputs):
    # a user's features must not change when other users are added (no pooled imputation/scaling)
    alone = feats(inputs, users=("a",))[0].set_index("msno").loc["a"]
    pooled = feats(inputs, users=("a", "b"))[0].set_index("msno").loc["a"]
    pd.testing.assert_series_equal(alone, pooled)
