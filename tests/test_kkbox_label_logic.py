"""Unit tests for the audit re-implementation of WSDMChurnLabeller.scala."""
import pandas as pd
import pytest

from src.audit.kkbox_audit import label_cohort

COLS = ["msno", "payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid",
        "is_auto_renew", "transaction_date", "membership_expire_date", "is_cancel"]


def txn(msno, date, expire, cancel=0, price=149, days=30, method=41):
    return [msno, method, days, price, price, 1, date, expire, cancel]


@pytest.fixture(scope="module")
def feb():
    rows = [
        txn("renew_early", 20170115, 20170215), txn("renew_early", 20170210, 20170315),
        txn("renew_late", 20170115, 20170215), txn("renew_late", 20170320, 20170420),     # gap 33
        txn("no_activity", 20170115, 20170215),
        txn("gap29", 20170101, 20170201), txn("gap29", 20170302, 20170402),               # 1 Feb -> 2 Mar = 29
        txn("gap30", 20170101, 20170201), txn("gap30", 20170303, 20170403),               # 30
        # cancellation in the future window moves the reference expiry earlier (0220 -> 0205)
        txn("cancel_then_late", 20170120, 20170220), txn("cancel_then_late", 20170201, 20170205, cancel=1),
        txn("cancel_then_late", 20170310, 20170410),                                       # 33 from 0205
        txn("march_expiry", 20170115, 20170310),                                           # not Feb cohort
        # same day, same plan: subscription precedes cancellation -> last expiry = cancel's expiry (Jan)
        txn("same_day_cancel", 20170115, 20170215), txn("same_day_cancel", 20170115, 20170116, cancel=1),
        txn("dec_only", 20161215, 20170215),                                               # no Jan txn
    ]
    return label_cohort(pd.DataFrame(rows, columns=COLS), 201702)


def test_cohort_membership(feb):
    assert set(feb.index) == {"renew_early", "renew_late", "no_activity", "gap29", "gap30", "cancel_then_late"}


@pytest.mark.parametrize("user,label", [("renew_early", 0), ("renew_late", 1), ("no_activity", 1),
                                        ("gap29", 0), ("gap30", 1), ("cancel_then_late", 1)])
def test_labels(feb, user, label):
    assert feb.loc[user, "is_churn"] == label


def test_cancel_moves_reference_expiry(feb):
    assert feb.loc["cancel_then_late", "eff_expire"] == 20170205
    assert feb.loc["cancel_then_late", "gap_days"] == 33


def test_feb_cohort_fully_mature(feb):
    assert feb.censored.sum() == 0   # data end 2017-03-31 >= 2017-02-28 + 29 days


def test_march_cohort_censoring():
    rows = [txn("late_march", 20170215, 20170320), txn("early_march", 20170210, 20170301)]
    mar = label_cohort(pd.DataFrame(rows, columns=COLS), 201703)
    assert mar.loc["late_march", "censored"] == 1    # 20 Mar + 29 d = 18 Apr > 31 Mar: unknown outcome
    assert mar.loc["early_march", "censored"] == 0   # 1 Mar + 29 d = 30 Mar <= 31 Mar: churn is final
