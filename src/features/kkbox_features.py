"""KKBox feature table (Step 4): transaction, listening-log and member features per (user, cohort).

Leakage rules enforced here (and re-checked by ``check_feature_table`` and tests/test_kkbox_features.py):
* Transactions: only ``kkbox_labels.feature_history`` rows, i.e. original transactions.csv (v1)
  dated <= cutoff T. v2 rows are never used, whatever their date.
* Logs: only rows dated <= T (``aggregate_log_windows`` discards later rows itself).
* Window w = (T - w days, T]: a row is inside iff 0 <= (T - date).days < w.
* Transaction features use a FIXED 365-day lookback (not "all history"): transactions start on
  2015-01-01, so "all history" would cover 19 months for the Aug-2016 cohort but 25 months for
  Feb-2017 and make counts drift by calendar position alone.
* Labels never enter this module: builders take only a list of cohort users. No statistic is
  fitted on the data (no imputation/scaling/encoding); only fixed, data-independent rules
  (documented per feature) are applied. Imputation and encoding belong inside the model pipeline,
  fitted on training folds only (Step 5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import kkbox_labels as K
from src.features.kkbox_log_features import aggregate_log_windows

TXN_LOOKBACK = 365
LOG_WINDOWS = (30, 90, 180)
GAP_CLIP = (-90, 365)          # fixed clip for renewal gaps (days) before averaging
ID_COLUMNS = ["msno", "cohort", "cutoff"]
FORBIDDEN_SUBSTRINGS = ("churn", "label", "renew_date", "renew_source", "eff_expire", "gap_days",
                        "n_outcome", "data_end", "config", "is_churn")


# --------------------------------------------------------------------------- feature dictionary
def _f(name, group, definition, source, window, kind, missing, lo=None, hi=None, integer=False):
    return {"feature": name, "group": group, "definition": definition, "source": source, "window": window,
            "type": kind, "missing_handling": missing, "valid_min": lo, "valid_max": hi, "integer": integer,
            "nullable": not missing.startswith("never")}


NC = "non-cancel transactions"
TXN_SRC = "transactions.csv (v1 only)"
W365 = "(T-365d, T]"
NEVER = "never missing (cohort users always have >= 1 v1 transaction in month M-1)"


def feature_dictionary() -> pd.DataFrame:
    rows = [
        _f("txn_count_365", "transactions", "number of transactions (renewals and cancellations)", TXN_SRC, W365,
           "numeric", NEVER, 1, None, True),
        _f("txn_count_180", "transactions", "number of transactions", TXN_SRC, "(T-180d, T]", "numeric",
           NEVER, 1, None, True),
        _f("txn_count_90", "transactions", "number of transactions", TXN_SRC, "(T-90d, T]", "numeric",
           NEVER, 0, None, True),
        _f("renewal_count_365", "transactions", f"number of {NC}", TXN_SRC, W365, "numeric", NEVER, 0, None, True),
        _f("cancel_count_365", "transactions", "number of cancellation transactions (is_cancel = 1)", TXN_SRC,
           W365, "numeric", NEVER, 0, None, True),
        _f("cancel_count_180", "transactions", "number of cancellation transactions", TXN_SRC, "(T-180d, T]",
           "numeric", NEVER, 0, None, True),
        _f("days_since_last_txn", "transactions", "T - date of the most recent transaction (days)", TXN_SRC, W365,
           "numeric", NEVER, 0, 364, True),
        _f("days_since_first_txn_365", "transactions",
           "T - date of the earliest transaction inside the lookback (days); saturates at 364", TXN_SRC, W365,
           "numeric", NEVER, 0, 364, True),
        _f("days_to_expiry", "transactions",
           "last_expire - T (days); expiry of the last transaction in official comparator order. Contractual "
           "date known when that transaction was made; equals the label module's last_expire", TXN_SRC, W365,
           "numeric", NEVER, 1, 31, True),
        _f("last_txn_is_cancel", "transactions", "is_cancel of the last transaction (official comparator order)",
           TXN_SRC, W365, "binary", NEVER, 0, 1, True),
        _f("last_is_auto_renew", "transactions", "is_auto_renew of the last transaction", TXN_SRC, W365, "binary",
           NEVER, 0, 1, True),
        _f("auto_renew_share", "transactions", "mean is_auto_renew over all transactions", TXN_SRC, W365,
           "numeric", NEVER, 0, 1),
        _f("last_plan_days", "transactions", "payment_plan_days of the last transaction", TXN_SRC, W365, "numeric",
           NEVER, 0, None, True),
        _f("mean_plan_days", "transactions", f"mean payment_plan_days over {NC}", TXN_SRC, W365, "numeric",
           f"NaN if no {NC}", 0),
        _f("last_list_price", "transactions", "plan_list_price of the last transaction", TXN_SRC, W365, "numeric",
           NEVER, 0, None, True),
        _f("last_amount_paid", "transactions", "actual_amount_paid of the last transaction", TXN_SRC, W365,
           "numeric", NEVER, 0, None, True),
        _f("mean_list_price", "transactions", f"mean plan_list_price over {NC}", TXN_SRC, W365, "numeric",
           f"NaN if no {NC}", 0),
        _f("mean_amount_paid", "transactions", f"mean actual_amount_paid over {NC}", TXN_SRC, W365, "numeric",
           f"NaN if no {NC}", 0),
        _f("std_amount_paid", "transactions", f"population std (ddof=0) of actual_amount_paid over {NC}",
           TXN_SRC, W365, "numeric", f"NaN if no {NC}; 0 for a single one", 0),
        _f("total_amount_paid", "transactions", f"sum of actual_amount_paid over {NC}", TXN_SRC, W365, "numeric",
           NEVER, 0, None, True),
        _f("last_discount", "transactions", "plan_list_price - actual_amount_paid of the last transaction "
           "(negative = paid above list price)", TXN_SRC, W365, "numeric", NEVER, None, None, True),
        _f("mean_discount", "transactions", f"mean (plan_list_price - actual_amount_paid) over {NC}", TXN_SRC,
           W365, "numeric", f"NaN if no {NC}"),
        _f("share_free_txn", "transactions", f"share of {NC} with actual_amount_paid = 0", TXN_SRC, W365,
           "numeric", f"NaN if no {NC}", 0, 1),
        _f("subscription_days_total", "transactions", f"sum of payment_plan_days over {NC}", TXN_SRC, W365,
           "numeric", NEVER, 0, None, True),
        _f("paid_per_plan_day", "transactions", "total_amount_paid / subscription_days_total", TXN_SRC, W365,
           "numeric", "NaN if subscription_days_total = 0", 0),
        _f("n_payment_methods", "transactions", "distinct payment_method_id over all transactions", TXN_SRC, W365,
           "numeric", NEVER, 1, None, True),
        _f("n_distinct_plans", "transactions", f"distinct (payment_plan_days, plan_list_price) over {NC}",
           TXN_SRC, W365, "numeric", NEVER, 0, None, True),
        _f("prior_lapses", "transactions",
           "number of non-cancel transactions dated >= 30 days after the expiry of the preceding transaction "
           "(comparator order); both dates <= T", TXN_SRC, W365, "numeric", NEVER, 0, None, True),
        _f("mean_renewal_gap", "transactions",
           "mean of (renewal date - preceding transaction's expiry) over non-cancel transactions that have a "
           f"preceding transaction with a valid expiry; each gap clipped to {list(GAP_CLIP)} days first",
           TXN_SRC, W365, "numeric", "NaN if no such pair", GAP_CLIP[0], GAP_CLIP[1]),
        _f("last_payment_method", "transactions", "payment_method_id of the last transaction (code, unordered)",
           TXN_SRC, W365, "categorical", NEVER),
    ]
    LOG_SRC = "user_logs.csv (sampled, cleaned; kkbox_user_logs_sample.parquet)"
    no_logs = "0 if no log row in window"
    for w in LOG_WINDOWS:
        win = f"(T-{w}d, T]"
        rows += [
            _f(f"active_days_{w}", "logs", "distinct dates with a log row", LOG_SRC, win, "numeric",
               f"{no_logs}", 0, w, True),
            _f(f"total_secs_{w}", "logs", "sum of total_secs (negative -> NaN, >86,400 capped, NaN ignored)",
               LOG_SRC, win, "numeric", f"{no_logs}", 0, 86400.0 * w),
            _f(f"num_unq_{w}", "logs", "sum of num_unq (daily distinct songs)", LOG_SRC, win, "numeric",
               f"{no_logs}", 0, None, True),
            _f(f"num_songs_{w}", "logs", "sum of num_25 + num_50 + num_75 + num_985 + num_100", LOG_SRC, win,
               "numeric", f"{no_logs}", 0, None, True)]
    rows += [
        _f("completion_ratio_90", "logs", "sum num_100 / sum of all num_* in window", LOG_SRC, "(T-90d, T]",
           "numeric", "NaN if no songs in window", 0, 1),
        _f("skip_ratio_90", "logs", "sum num_25 / sum of all num_* in window", LOG_SRC, "(T-90d, T]", "numeric",
           "NaN if no songs in window", 0, 1),
        _f("secs_per_active_day_30", "logs", "total_secs_30 / active_days_30", LOG_SRC, "(T-30d, T]", "numeric",
           "NaN if active_days_30 = 0", 0, 86400.0),
        _f("listening_trend", "logs", "total_secs in (T-30d, T] / (total_secs in (T-60d, T-30d] + 1)", LOG_SRC,
           "(T-60d, T]", "numeric", "0 if no logs in (T-30d, T]", 0),
        _f("days_since_last_listen", "logs", "T - most recent log date (days)", LOG_SRC, "(T-180d, T]", "numeric",
           "NaN if no log row in window (see has_logs_180)", 0, 179, True),
        _f("active_months_180", "logs", "distinct calendar months with a log row", LOG_SRC, "(T-180d, T]",
           "numeric", f"{no_logs}", 0, 7, True),
        _f("has_logs_180", "logs", "1 if any log row in window; 0 cannot distinguish 'not listening' from "
           "'not recorded' (about 20% of active users have no log rows at all)", LOG_SRC, "(T-180d, T]",
           "binary", "never missing", 0, 1, True),
    ]
    MEM_SRC = "members_v3.csv (snapshot; later than all cutoffs)"
    rows += [
        _f("city", "members", "city code (unordered); snapshot value, may post-date T", MEM_SRC, "static",
           "categorical", "NaN if no member record"),
        _f("registered_via", "members", "registration channel code (unordered); snapshot value", MEM_SRC, "static",
           "categorical", "NaN if no member record"),
        _f("registration_tenure_days", "members", "T - registration_init_time (days)", MEM_SRC, "<= T", "numeric",
           "NaN if no member record, invalid date, or registration after T", 0, None, True),
        _f("has_member_record", "members", "1 if the user appears in members_v3", MEM_SRC, "static", "binary",
           "never missing", 0, 1, True),
    ]
    d = pd.DataFrame(rows)
    d["prediction_cutoff"] = "T = last day of month M-1 (inclusive); no row dated after T"
    return d


def feature_names(kind: str | None = None) -> list[str]:
    d = feature_dictionary()
    return d.feature.tolist() if kind is None else d.loc[d.type == kind, "feature"].tolist()


def model_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """The only columns a model may see: dictionary features, in dictionary order (no IDs, no target)."""
    return df[feature_names()]


# --------------------------------------------------------------------------- transactions
def _days_before(cutoff: int, dates) -> np.ndarray:
    T = pd.Timestamp(str(cutoff))
    return (T - K.to_dt(np.asarray(dates))).dt.days.to_numpy()


def aggregate_txn_history(prepared: pd.DataFrame, users, cutoff: int, lookback: int = TXN_LOOKBACK
                          ) -> tuple[pd.DataFrame, dict]:
    """Transaction features for ``users`` at ``cutoff``. ``prepared`` = output of
    ``kkbox_labels.prepare_transactions`` (may contain v2 and post-cutoff rows; both are excluded)."""
    users = pd.Index(pd.unique(pd.Series(list(users), dtype=object)), name="msno")
    h = K.feature_history(prepared, cutoff)                          # v1 only, <= T
    h = h[h.msno.isin(users)].copy()
    h["days_before"] = _days_before(cutoff, h.transaction_date) if len(h) else np.array([], dtype=int)
    h = h[h.days_before < lookback]
    meta = {"rows_used": int(len(h)), "sources_used": sorted(h.source.unique().tolist()),
            "max_date_used": int(h.transaction_date.max()) if len(h) else None,
            "min_date_used": int(h.transaction_date.min()) if len(h) else None}
    s = K._sorted(h)
    g = s.groupby("msno", sort=False)
    nc = s[s.is_cancel == 0]
    gnc = nc.groupby("msno")
    last = g.tail(1).set_index("msno")
    out = pd.DataFrame(index=users)
    out["txn_count_365"] = g.size()
    out["txn_count_180"] = s[s.days_before < 180].groupby("msno").size()
    out["txn_count_90"] = s[s.days_before < 90].groupby("msno").size()
    out["renewal_count_365"] = gnc.size()
    out["cancel_count_365"] = s[s.is_cancel == 1].groupby("msno").size()
    out["cancel_count_180"] = s[(s.is_cancel == 1) & (s.days_before < 180)].groupby("msno").size()
    out["days_since_last_txn"] = g.days_before.min()
    out["days_since_first_txn_365"] = g.days_before.max()
    T = pd.Timestamp(str(cutoff))
    exp = K.to_dt(last.membership_expire_date.to_numpy()).to_numpy()
    out["days_to_expiry"] = pd.Series((pd.Series(exp) - T).dt.days.to_numpy(), index=last.index)
    out["last_txn_is_cancel"] = last.is_cancel
    out["last_is_auto_renew"] = last.is_auto_renew
    out["auto_renew_share"] = g.is_auto_renew.mean()
    out["last_plan_days"] = last.payment_plan_days
    out["mean_plan_days"] = gnc.payment_plan_days.mean()
    out["last_list_price"] = last.plan_list_price
    out["last_amount_paid"] = last.actual_amount_paid
    out["mean_list_price"] = gnc.plan_list_price.mean()
    out["mean_amount_paid"] = gnc.actual_amount_paid.mean()
    out["std_amount_paid"] = gnc.actual_amount_paid.std(ddof=0)
    out["total_amount_paid"] = gnc.actual_amount_paid.sum()
    out["last_discount"] = last.plan_list_price - last.actual_amount_paid
    out["mean_discount"] = (nc.plan_list_price - nc.actual_amount_paid).groupby(nc.msno).mean()
    out["share_free_txn"] = (nc.actual_amount_paid == 0).groupby(nc.msno).mean()
    out["subscription_days_total"] = gnc.payment_plan_days.sum()
    out["paid_per_plan_day"] = out.total_amount_paid / out.subscription_days_total.replace(0, np.nan)
    out["n_payment_methods"] = g.payment_method_id.nunique()
    out["n_distinct_plans"] = nc.drop_duplicates(["msno", "payment_plan_days", "plan_list_price"]).groupby(
        "msno").size()
    # renewal gaps: each non-cancel txn vs the expiry of the preceding txn (comparator order)
    prev_exp = g.membership_expire_date.shift(1)
    prev_ok = g.expire_valid.shift(1).astype("boolean").fillna(False).astype(bool)
    sel = (s.is_cancel == 0) & prev_exp.notna() & prev_ok
    gaps = pd.Series((K.to_dt(s.transaction_date[sel].to_numpy()).to_numpy()
                      - K.to_dt(prev_exp[sel].astype("int64").to_numpy()).to_numpy()), index=s.msno[sel].to_numpy())
    gaps = pd.to_timedelta(gaps).dt.days
    out["prior_lapses"] = (gaps >= K.RENEWAL_WINDOW_DAYS).groupby(level=0).sum()
    out["mean_renewal_gap"] = gaps.clip(*GAP_CLIP).groupby(level=0).mean()
    out["last_payment_method"] = last.payment_method_id
    zero_fill = ["txn_count_365", "txn_count_180", "txn_count_90", "renewal_count_365", "cancel_count_365",
                 "cancel_count_180", "total_amount_paid", "subscription_days_total", "n_distinct_plans",
                 "prior_lapses"]
    out[zero_fill] = out[zero_fill].fillna(0)
    out["_last_expire"] = last.membership_expire_date      # internal: alignment check with labels, dropped later
    meta["users_without_history"] = int(out.days_since_last_txn.isna().sum())
    return out.reset_index(), meta


# --------------------------------------------------------------------------- members
def member_features(members: pd.DataFrame, users, cutoff: int) -> pd.DataFrame:
    users = pd.Index(pd.unique(pd.Series(list(users), dtype=object)), name="msno")
    m = members.drop_duplicates("msno").set_index("msno").reindex(users)
    out = pd.DataFrame(index=users)
    out["city"] = m.city.astype("Int64")
    out["registered_via"] = m.registered_via.astype("Int64")
    reg = K.to_dt(m.registration_init_time.to_numpy())
    reg = reg.where(reg <= pd.Timestamp(str(cutoff)))
    out["registration_tenure_days"] = (pd.Timestamp(str(cutoff)) - reg).dt.days.to_numpy()
    out["has_member_record"] = m.city.notna().astype("int8").to_numpy()
    return out.reset_index()


# --------------------------------------------------------------------------- one cohort
def build_cohort_features(cohort: int, users, prepared_txn: pd.DataFrame, logs: pd.DataFrame,
                          members: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per user of ``cohort``; ``users`` comes from the label file (msno only, no labels)."""
    cutoff = K.month_bounds(cohort)["cutoff"]
    users = sorted(pd.unique(pd.Series(list(users), dtype=object)))
    txn, meta = aggregate_txn_history(prepared_txn, users, cutoff)
    lg = aggregate_log_windows(logs, users, cutoff, windows=LOG_WINDOWS)
    used = logs[(logs.date <= cutoff) & logs.msno.isin(set(users))]
    used_dates = used.date[_days_before(cutoff, used.date) < max(LOG_WINDOWS)] if len(used) else used.date
    meta["log_rows_used"] = int(len(used_dates))
    meta["log_max_date_used"] = int(used_dates.max()) if len(used_dates) else None
    meta["log_min_date_used"] = int(used_dates.min()) if len(used_dates) else None
    mem = member_features(members, users, cutoff)
    df = txn.merge(lg, on="msno", how="left", validate="one_to_one").merge(mem, on="msno", how="left",
                                                                            validate="one_to_one")
    df.insert(1, "cohort", cohort)
    df.insert(2, "cutoff", cutoff)
    df = df[ID_COLUMNS + feature_names() + ["_last_expire"]]
    df = df.astype(feature_dtypes())        # fixed schema: identical dtypes in every cohort
    return df.sort_values("msno", kind="mergesort").reset_index(drop=True), meta


def feature_dtypes() -> dict:
    """Fixed schema: categorical codes -> nullable Int64; everything else -> float64 (NaN-capable)."""
    d = feature_dictionary()
    return {f: ("Int64" if t == "categorical" else "float64") for f, t in zip(d.feature, d.type)}


# --------------------------------------------------------------------------- checks
def check_feature_table(df: pd.DataFrame, expected_keys: pd.DataFrame | None = None) -> dict:
    """Structural / leakage checks that need only the table. Raises AssertionError on violation."""
    d = feature_dictionary().set_index("feature")
    feats = [c for c in df.columns if c not in ID_COLUMNS and not c.startswith("_")]
    res = {}
    assert feats == d.index.tolist(), "feature columns differ from the dictionary"
    res["feature_columns_match_dictionary"] = True
    bad = [c for c in df.columns if any(s in c.lower() for s in FORBIDDEN_SUBSTRINGS)]
    assert not bad, f"target/provenance-like columns present: {bad}"
    res["no_target_or_provenance_columns"] = True
    assert not set(ID_COLUMNS) & set(model_inputs(df).columns)
    res["ids_excluded_from_model_inputs"] = True
    dup = int(df.duplicated(["msno", "cohort"]).sum())
    assert dup == 0, f"{dup} duplicate (msno, cohort) rows"
    res["duplicate_user_cohort_rows"] = 0
    exp_cut = df.cohort.map(lambda m: K.month_bounds(int(m))["cutoff"])
    assert (df.cutoff == exp_cut).all(), "cutoff does not match cohort"
    res["cutoffs_match_cohorts"] = True
    for f, r in d.iterrows():
        x = df[f]
        if not r.nullable:
            assert x.notna().all(), f"{f} has NaN but is declared never-missing"
        if r.valid_min is not None and not pd.isna(r.valid_min):
            assert (x.dropna() >= r.valid_min).all(), f"{f} below {r.valid_min}"
        if r.valid_max is not None and not pd.isna(r.valid_max):
            assert (x.dropna() <= r.valid_max).all(), f"{f} above {r.valid_max}"
        if r.type == "binary":
            assert set(x.dropna().unique()) <= {0, 1}, f"{f} not binary"
        if r.integer and r.type != "categorical":
            assert (x.dropna() == np.round(x.dropna())).all(), f"{f} not integer-valued"
    res["missing_and_range_rules_respected"] = True
    if expected_keys is not None:
        a = set(map(tuple, df[["msno", "cohort"]].to_numpy()))
        b = set(map(tuple, expected_keys[["msno", "cohort"]].to_numpy()))
        assert a == b, f"feature keys != label keys ({len(a - b)} extra, {len(b - a)} missing)"
        res["keys_match_eligible_labels"] = True
    return res
