"""Tests for src.data.kkbox_labels (Step 3: KKBox R30 target module).

Numbering follows the 12 required test areas from the Step-3 approval.
Cohort used throughout: Feb 2017 (cutoff T = 2017-01-31).
"""
import numpy as np
import pandas as pd
import pytest

from src.data import kkbox_labels as K
from src.data.kkbox_labels import ORIGINAL_ONLY, PRIMARY, UNION_HISTORY
from src.utils.paths import SAMPLES_DIR


def txn(msno, date, expire, cancel=0, source="v1", price=149, days=30, method=41):
    return {"msno": msno, "payment_method_id": method, "payment_plan_days": days, "plan_list_price": price,
            "actual_amount_paid": price, "is_auto_renew": 1, "transaction_date": date,
            "membership_expire_date": expire, "is_cancel": cancel, "source": source}


def frame(rows):
    return pd.DataFrame(rows)


def labels(rows, config=PRIMARY, month=201702):
    prepared, _ = K.prepare_transactions(frame(rows))
    return K.label_cohort(prepared, month, config).set_index("msno")


# 1. renewal within the 30-day window -------------------------------------------------------------
def test_01_renewal_within_window():
    lab = labels([txn("u", 20170115, 20170215), txn("u", 20170301, 20170331)])
    r = lab.loc["u"]
    assert r.is_churn == 0 and r.gap_days == 14 and r.label_basis == "renewed_within_30d" and r.label_status == "final"


# 2. no renewal within the window -----------------------------------------------------------------
def test_02_no_renewal():
    lab = labels([txn("u", 20170115, 20170215)])
    r = lab.loc["u"]
    assert r.is_churn == 1 and r.label_basis == "no_renewal_in_window" and r.label_status == "final"
    assert pd.isna(r.renew_date)


# 3. renewal exactly on the boundary (day 29 is inside) --------------------------------------------
def test_03_renewal_on_boundary_day_29():
    lab = labels([txn("u", 20170101, 20170201), txn("u", 20170302, 20170402)])   # 1 Feb + 29 d = 2 Mar
    assert lab.loc["u", "gap_days"] == 29 and lab.loc["u", "is_churn"] == 0


# 4. renewal immediately outside the boundary (day 30) ---------------------------------------------
def test_04_renewal_day_30_is_churn():
    lab = labels([txn("u", 20170101, 20170201), txn("u", 20170303, 20170403)])
    assert lab.loc["u", "is_churn"] == 1
    # the day-30 renewal lies outside the outcome window, so it is not loaded at all
    assert lab.loc["u", "label_basis"] == "no_renewal_in_window" and lab.loc["u", "n_outcome_txn_v1"] == 0


def test_04b_cancel_moves_expiry_so_in_window_renewal_is_late():
    rows = [txn("u", 20170120, 20170220), txn("u", 20170201, 20170205, cancel=1), txn("u", 20170310, 20170410)]
    r = labels(rows).loc["u"]
    assert r.eff_expire == 20170205 and r.cancel_adjusted == 1 and r.gap_days == 33
    assert r.is_churn == 1 and r.label_basis == "renewed_after_30d"


# 5. immature labels where the outcome window is unavailable ----------------------------------------
def test_05_immature_under_original_only():
    rows = [txn("no_renew", 20170115, 20170215),
            txn("renew_feb", 20170115, 20170215), txn("renew_feb", 20170214, 20170314)]
    lab = labels(rows, ORIGINAL_ONLY)
    # v1 ends 2017-02-28 < 15 Feb + 29 d: outcome unknown, never labelled "retained"
    assert lab.loc["no_renew", "label_status"] == "immature" and pd.isna(lab.loc["no_renew", "is_churn"])
    assert lab.loc["no_renew", "label_basis"] == "outcome_window_incomplete"
    # an observed renewal is final even inside an immature cohort
    assert lab.loc["renew_feb", "label_status"] == "final" and lab.loc["renew_feb", "is_churn"] == 0


def test_05b_immature_cohort_excluded_from_build():
    rows = [txn("u", 20170115, 20170215)]
    labs, summary, _ = K.build_labels(frame(rows), [201702], ORIGINAL_ONLY)
    assert labs.empty and not summary.loc[0, "cohort_mature"] and not summary.loc[0, "included"]
    labs, summary, _ = K.build_labels(frame(rows), [201702], PRIMARY)
    assert len(labs) == 1 and summary.loc[0, "cohort_mature"]


# 6. duplicate transactions across original and v2 files -------------------------------------------
def test_06_cross_file_duplicates_keep_v1():
    rows = [txn("u", 20170115, 20170215), txn("u", 20170220, 20170320),
            txn("u", 20170220, 20170320, source="v2"), txn("u", 20170115, 20170215, source="v2")]
    prepared, diag = K.prepare_transactions(frame(rows))
    assert diag["exact_duplicates_dropped"] == 2 and set(prepared.source) == {"v1"}
    r = K.label_cohort(prepared, 201702, PRIMARY).set_index("msno").loc["u"]
    assert r.renew_source == "v1" and r.n_outcome_txn_v1 == 1 and r.n_outcome_txn_v2 == 0


def test_06b_duplicate_order_does_not_matter():
    rows = [txn("u", 20170220, 20170320, source="v2"), txn("u", 20170220, 20170320), txn("u", 20170115, 20170215)]
    prepared, _ = K.prepare_transactions(frame(rows))
    assert prepared.source.tolist().count("v2") == 0


# 7. transactions before subscription expiry -------------------------------------------------------
def test_07_early_renewal_before_expiry():
    lab = labels([txn("u", 20170115, 20170215), txn("u", 20170210, 20170315)])
    assert lab.loc["u", "gap_days"] == -5 and lab.loc["u", "is_churn"] == 0


# 8. transactions after the prediction cutoff ------------------------------------------------------
def test_08_post_cutoff_rows_never_define_cohort_or_expiry():
    rows = [txn("in", 20170115, 20170215), txn("in", 20170201, 20170415),   # Feb 1 is after T
            txn("after_only", 20170201, 20170220)]                        # no history in Jan
    lab = labels(rows)
    assert "after_only" not in lab.index
    assert lab.loc["in", "last_expire"] == 20170215 and lab.loc["in", "is_churn"] == 0


def test_08b_feature_history_excludes_post_cutoff_and_v2():
    rows = [txn("u", 20170115, 20170215), txn("u", 20170131, 20170301),
            txn("u", 20170201, 20170301), txn("u", 20170120, 20170220, source="v2")]
    prepared, _ = K.prepare_transactions(frame(rows))
    h = K.feature_history(prepared, 20170131)
    assert h.transaction_date.max() == 20170131 and set(h.source) == {"v1"} and len(h) == 2


def test_08c_v2_history_rows_ignored_by_primary():
    rows = [txn("v2hist", 20170115, 20170215, source="v2")]   # only evidence of membership is a v2 row
    assert "v2hist" not in labels(rows, PRIMARY).index
    assert "v2hist" in labels(rows, UNION_HISTORY).index


# 9. original-only vs combined-source differences --------------------------------------------------
def test_09_march_renewal_only_in_v2():
    rows = [txn("u", 20170115, 20170215), txn("u", 20170305, 20170405, source="v2")]
    p, o = labels(rows, PRIMARY).loc["u"], labels(rows, ORIGINAL_ONLY).loc["u"]
    assert p.is_churn == 0 and p.renew_source == "v2" and p.n_outcome_txn_v2 == 1
    assert o.label_status == "immature" and pd.isna(o.is_churn)
    assert o.is_churn_if_unobserved_churn == 1      # what a naive v1-only labelling would report


def test_09b_v2_outside_outcome_window_ignored():
    rows = [txn("u", 20170115, 20170215), txn("u", 20170320, 20170420, source="v2")]   # 15 Feb + 29 d = 16 Mar
    r = labels(rows, PRIMARY).loc["u"]
    assert r.is_churn == 1 and r.n_outcome_txn_v2 == 0


# 10. reproducibility --------------------------------------------------------------------------------
def test_10_reproducible_and_order_invariant():
    rows = [txn("a", 20170115, 20170215), txn("a", 20170201, 20170205, cancel=1), txn("a", 20170310, 20170410),
            txn("b", 20170110, 20170210), txn("b", 20170110, 20170111, cancel=1),
            txn("c", 20170102, 20170202), txn("c", 20170220, 20170320, source="v2"),
            txn("c", 20170220, 20170320, price=99)]
    base = labels(rows)
    for seed in range(5):
        shuffled = frame(rows).sample(frac=1, random_state=seed).to_dict("records")
        pd.testing.assert_frame_equal(labels(shuffled), base)
    pd.testing.assert_frame_equal(labels(rows), base)


# 11. missing and invalid dates ------------------------------------------------------------------------
def test_11_invalid_dates():
    rows = [txn("ok", 20170115, 20170215), txn("ok", 20170301, 20170331),
            txn("bad_day", 20170230, 20170315), txn("nan_date", np.nan, 20170215),     # dropped: no valid date
            # last history row has an invalid expiry -> expiry unknown -> excluded as ambiguous
            txn("ambiguous", 20170105, 20170205), txn("ambiguous", 20170120, 19700101, price=99),
            # renewal row with invalid expiry still proves a renewal (gap uses the transaction date)
            txn("renew_bad_exp", 20170115, 20170215), txn("renew_bad_exp", 20170220, 19700101),
            # cancel with invalid expiry is ignored (Scala would move expiry to 1970 and force churn)
            txn("cancel_bad_exp", 20170115, 20170215), txn("cancel_bad_exp", 20170201, 19700101, cancel=1),
            txn("cancel_bad_exp", 20170310, 20170410)]
    prepared, diag = K.prepare_transactions(frame(rows))
    assert diag["rows_dropped_invalid"] == 2 and diag["invalid_transaction_date"] == 2
    assert diag["invalid_expire_date_kept_flagged"] == 3
    lab = K.label_cohort(prepared, 201702, PRIMARY)
    assert lab.attrs["ambiguous_expiry_users_excluded"] == 1 and lab.attrs["invalid_expiry_cancels_ignored"] == 1
    lab = lab.set_index("msno")
    assert set(lab.index) == {"ok", "renew_bad_exp", "cancel_bad_exp"}
    assert lab.loc["renew_bad_exp", "is_churn"] == 0 and lab.loc["renew_bad_exp", "gap_days"] == 5
    assert lab.loc["cancel_bad_exp", "eff_expire"] == 20170215 and lab.loc["cancel_bad_exp", "is_churn"] == 0


def test_11b_unknown_source_and_missing_column_rejected():
    with pytest.raises(ValueError):
        K.prepare_transactions(frame([txn("u", 20170115, 20170215, source="v3")]))
    with pytest.raises(ValueError):
        K.prepare_transactions(frame([txn("u", 20170115, 20170215)]).drop(columns="source"))


# 12. cohort eligibility --------------------------------------------------------------------------------
def test_12_month_bounds():
    assert K.month_bounds(201702) == {"history_start": 20170101, "cutoff": 20170131,
                                      "expiry_start": 20170201, "expiry_end": 20170228}
    assert K.month_bounds(201701)["cutoff"] == 20161231 and K.month_bounds(201701)["history_start"] == 20161201
    assert K.month_bounds(201612)["cutoff"] == 20161130


@pytest.mark.parametrize("month,config,mature", [
    (201702, PRIMARY, True), (201703, PRIMARY, False),          # 28 Feb + 29 = 29 Mar <= 31 Mar; Apr not released
    (201612, ORIGINAL_ONLY, True), (201701, ORIGINAL_ONLY, False), (201702, ORIGINAL_ONLY, False)])
def test_12_cohort_maturity(month, config, mature):
    assert K.cohort_is_mature(month, config.data_end) is mature


def test_12_maturity_exact_boundary():
    # Feb 2017 ends on the 28th; its last possible expiry needs data through 28 Feb + 29 d = 29 Mar
    assert K.cohort_is_mature(201702, 20170329) and not K.cohort_is_mature(201702, 20170328)
    # record level: expiry 10 Feb, no renewal -> final iff data reach 10 Feb + 29 d = 11 Mar
    rows = frame([txn("u", 20170110, 20170210)])
    prepared, _ = K.prepare_transactions(rows)
    for end, status in [(20170311, "final"), (20170310, "immature")]:
        cfg = K.LabelConfig("t", ("v1",), ("v1", "v2"), end)
        assert K.label_cohort(prepared, 201702, cfg).label_status.iloc[0] == status


def test_12_cohort_membership_rules():
    rows = [txn("in", 20170115, 20170215),
            txn("march_expiry", 20170115, 20170310),          # expires in March -> not in Feb cohort
            txn("dec_only", 20161215, 20170215),              # no Jan transaction -> not in Feb cohort
            txn("same_day_cancel", 20170115, 20170215), txn("same_day_cancel", 20170115, 20170116, cancel=1)]
    assert set(labels(rows).index) == {"in"}


def test_config_validation():
    with pytest.raises(ValueError):
        K.LabelConfig("bad", ("v1",), ("v1",), 20170331)     # v1 does not cover March
    with pytest.raises(ValueError):
        K.LabelConfig("bad", ("v9",), ("v1",), 20170228)


# regression: identical to the audited re-implementation of the Scala labeller ---------------------------
@pytest.mark.skipif(not (SAMPLES_DIR / "kkbox_transactions_sample.parquet").exists(), reason="sample not built")
def test_matches_audit_labeller_on_sample():
    from src.audit.kkbox_audit import label_cohort as audit_label
    t = pd.read_parquet(SAMPLES_DIR / "kkbox_transactions_sample.parquet")
    t = t[t.transaction_date >= 20161101]
    old = audit_label(t.drop(columns="source"), 201612)
    prepared, _ = K.prepare_transactions(t)
    new = K.label_cohort(prepared, 201612, UNION_HISTORY).set_index("msno")
    assert set(new.index) == set(old.index)
    assert (new.is_churn.astype(int) == old.is_churn.reindex(new.index)).all()
    assert (new.eff_expire == old.eff_expire.reindex(new.index)).all()
