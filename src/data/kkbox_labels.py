"""KKBox 30-day non-renewal target (R30) with explicit transaction-source configuration.

This promotes the audited re-implementation of the official ``WSDMChurnLabeller.scala``
(``src.audit.kkbox_audit.label_cohort``) into a production module. The rule is the same; what is
new is explicit source handling, maturity checks, invalid-date handling and per-record provenance.

Definitions (cohort M = calendar month yyyymm of subscription expiry)
-------------------------------------------------------------------
* Prediction cutoff ``T`` = last calendar day of month M-1 (inclusive). Nothing dated after T
  is ever used to define cohort membership or features.
* History window = [first day of M-1, T]. Transactions in it, from the config's
  ``history_sources``, sorted with the official comparator, give ``last_expire`` = expiry of
  the last transaction. The user is in cohort M iff ``last_expire`` falls in month M.
* Outcome window = (T, min(last_expire + 29 days, data_end)], using only the config's
  ``outcome_sources``. Within it, in comparator order:
    - a cancellation before the first non-cancel transaction moves the reference expiry earlier
      (``eff_expire`` = min of last_expire and those cancellations' expiry dates);
    - the first non-cancel transaction is the renewal; gap = renewal date - eff_expire (days).
  Retained (is_churn = 0) iff gap < 30, i.e. renewal dated <= eff_expire + 29 days (day 29 is
  inside, day 30 outside). A renewal *before* expiry gives a negative gap -> retained.
  Transactions after last_expire + 29 days cannot change the label (any renewal there has
  gap >= 30 from eff_expire <= last_expire), so excluding them is equivalent to the Scala rule.
* Maturity: churn is only known once data cover eff_expire + 29 days. A user with no observed
  renewal and data_end < eff_expire + 29 is ``immature`` (is_churn = NA, never "retained").
  A cohort is eligible iff (last day of M) + 29 days <= data_end, which makes every record final.

Source configurations (approved decision, 2026-11-11, Option A)
----------------------------------------------------------------
* ``PRIMARY``: history = original ``transactions.csv`` (v1) only; outcomes = v1 + v2;
  data_end = 2017-03-31.
* ``ORIGINAL_ONLY``: v1 for history and outcomes; data_end = 2017-02-28 (last v1 date).
  Sensitivity version.
* ``UNION_HISTORY``: v1 + v2 for both (as in the Phase-1 audit). Kept only to reproduce the
  audit and for a later v2-history sensitivity analysis; not used for features.
Limitation: a transaction's date does not prove it was available at that date. v2 rows have
undocumented provenance, so they are allowed only in the outcome window (after T), never as history.

Duplicates: exact duplicates (all transaction columns equal) are dropped deterministically,
keeping the v1 copy.

Invalid dates (missing, unparseable, or before 2000, e.g. 1970-01-01 expiries):
* invalid ``transaction_date`` -> the row cannot be placed in time and is dropped (counted);
* invalid ``membership_expire_date`` -> the row is kept with ``expire_valid = False``:
    - if it is the user's last history row (comparator order), the user's expiry is unknown, and
      the user is excluded from the cohort as *ambiguous* and counted. The Scala rule would also
      exclude them, since 1970 falls in no cohort month;
    - in the outcome window a non-cancel row still counts as a renewal, because the gap uses
      only the transaction date;
    - in the outcome window a cancellation with an invalid expiry is ignored and does not move
      the reference expiry. **Deliberate deviation:** the Scala rule would move it to 1970
      and force churn.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass

import numpy as np
import pandas as pd

TXN_COLUMNS = ["msno", "payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid",
               "is_auto_renew", "transaction_date", "membership_expire_date", "is_cancel"]
SOURCE_RANK = {"v1": 0, "v2": 1}
SOURCE_END = {"v1": 20170228, "v2": 20170331}   # verified in kkbox_dataset_audit.md section 4
RENEWAL_WINDOW_DAYS = 30
MIN_VALID_DATE = 20000101


@dataclass(frozen=True)
class LabelConfig:
    name: str
    history_sources: tuple[str, ...]
    outcome_sources: tuple[str, ...]
    data_end: int          # last date (yyyymmdd) for which the outcome sources are complete

    def __post_init__(self):
        for s in self.history_sources + self.outcome_sources:
            if s not in SOURCE_RANK:
                raise ValueError(f"unknown source {s!r}")
        if self.data_end > max(SOURCE_END[s] for s in self.outcome_sources):
            raise ValueError("data_end lies beyond the coverage of the outcome sources")


PRIMARY = LabelConfig("primary", ("v1",), ("v1", "v2"), 20170331)
ORIGINAL_ONLY = LabelConfig("original_only", ("v1",), ("v1",), 20170228)
UNION_HISTORY = LabelConfig("union_history", ("v1", "v2"), ("v1", "v2"), 20170331)
CONFIGS = {c.name: c for c in (PRIMARY, ORIGINAL_ONLY, UNION_HISTORY)}


# --------------------------------------------------------------------------- dates
def to_dt(x) -> pd.Series:
    """yyyymmdd int-like -> datetime64 (NaT if missing/invalid)."""
    s = pd.Series(x)
    num = pd.to_numeric(s, errors="coerce")
    out = pd.to_datetime(num.astype("Int64").astype("string"), format="%Y%m%d", errors="coerce")
    return out.where(num >= MIN_VALID_DATE)


def add_days(yyyymmdd: int, days: int) -> int:
    return int((pd.Timestamp(str(yyyymmdd)) + pd.Timedelta(days=days)).strftime("%Y%m%d"))


def month_bounds(month: int) -> dict:
    """Cutoff and windows for expiry cohort ``month`` (yyyymm)."""
    y, m = divmod(month, 100)
    if not (1 <= m <= 12):
        raise ValueError(f"invalid month {month}")
    py, pm = (y - 1, 12) if m == 1 else (y, m - 1)
    cutoff = py * 10000 + pm * 100 + calendar.monthrange(py, pm)[1]
    return {"history_start": py * 10000 + pm * 100 + 1, "cutoff": cutoff,
            "expiry_start": month * 100 + 1, "expiry_end": month * 100 + calendar.monthrange(y, m)[1]}


def cohort_is_mature(month: int, data_end: int) -> bool:
    """True iff every possible expiry in ``month`` has its full 30-day window observed."""
    return add_days(month_bounds(month)["expiry_end"], RENEWAL_WINDOW_DAYS - 1) <= data_end


# --------------------------------------------------------------------------- preparation
def prepare_transactions(txn: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate, drop invalid-date rows and exact duplicates (keeping v1). Deterministic."""
    missing = [c for c in TXN_COLUMNS + ["source"] if c not in txn.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    bad_src = set(txn.source.unique()) - set(SOURCE_RANK)
    if bad_src:
        raise ValueError(f"unknown source values: {bad_src}")
    t = txn[TXN_COLUMNS + ["source"]].copy()
    n0 = len(t)
    td, ed = to_dt(t.transaction_date.to_numpy()), to_dt(t.membership_expire_date.to_numpy())
    num_ok = t[["payment_method_id", "payment_plan_days", "plan_list_price", "is_cancel"]].notna().all(axis=1).to_numpy()
    valid = td.notna().to_numpy() & num_ok & t.msno.notna().to_numpy()
    t["expire_valid"] = ed.notna().to_numpy()
    diag = {"rows_in": n0,
            "invalid_transaction_date": int(td.isna().sum()),
            "invalid_expire_date_kept_flagged": int((~t.expire_valid[valid]).sum()),
            "invalid_other_fields": int((~num_ok).sum()),
            "rows_dropped_invalid": int((~valid).sum())}
    t = t[valid]
    t["membership_expire_date"] = pd.to_numeric(t.membership_expire_date, errors="coerce").fillna(0)
    t = t.astype({"transaction_date": "int64", "membership_expire_date": "int64", "is_cancel": "int64",
                  "payment_method_id": "int64", "payment_plan_days": "int64", "plan_list_price": "int64"})
    t["_src_rank"] = t.source.map(SOURCE_RANK)
    t = t.sort_values("_src_rank", kind="mergesort")
    n1 = len(t)
    t = t.drop_duplicates(subset=TXN_COLUMNS, keep="first")
    diag["exact_duplicates_dropped"] = int(n1 - len(t))
    diag["rows_out"] = int(len(t))
    diag["rows_out_by_source"] = {k: int(v) for k, v in t.source.value_counts().sort_index().items()}
    return t.reset_index(drop=True), diag


def _sorted(t: pd.DataFrame) -> pd.DataFrame:
    """Official comparator: date asc; same date -> plan signature desc (string comparison as in
    Scala); same signature -> non-cancel before cancel; cancels by expiry desc, renewals by expiry
    asc. Source rank (v1 first) is a final deterministic tie-breaker for identical keys."""
    t = t.copy()
    t["_sig"] = (t.plan_list_price.astype(str) + t.payment_plan_days.astype(str) + t.payment_method_id.astype(str))
    t["_exp_key"] = np.where(t.is_cancel == 1, -t.membership_expire_date, t.membership_expire_date)
    return t.sort_values(["msno", "transaction_date", "_sig", "is_cancel", "_exp_key", "_src_rank"],
                         ascending=[True, True, False, True, True, True], kind="mergesort")


def feature_history(prepared: pd.DataFrame, cutoff: int, sources: tuple[str, ...] = ("v1",)) -> pd.DataFrame:
    """The only transaction rows predictive features may use: dated <= cutoff, from ``sources``
    (default: original transactions.csv only, approved decision)."""
    return prepared[(prepared.transaction_date <= cutoff) & prepared.source.isin(sources)]


# --------------------------------------------------------------------------- labelling
def label_cohort(prepared: pd.DataFrame, month: int, config: LabelConfig = PRIMARY) -> pd.DataFrame:
    """Labels for every cohort-``month`` candidate (incl. immature records), one row per msno."""
    b = month_bounds(month)
    T = b["cutoff"]
    hist = prepared[prepared.source.isin(config.history_sources)
                    & prepared.transaction_date.between(b["history_start"], T)]
    last_row = _sorted(hist).groupby("msno", sort=False).tail(1).set_index("msno")
    ambiguous = ~last_row.expire_valid
    last = last_row.membership_expire_date[~ambiguous]
    cand = last[last.between(b["expiry_start"], b["expiry_end"])].sort_index()

    df = pd.DataFrame({"last_expire": cand.astype("int64")})
    df.index.name = "msno"
    horizon = pd.Series([min(add_days(int(v), RENEWAL_WINDOW_DAYS - 1), config.data_end) for v in df.last_expire],
                        index=df.index)
    fut = prepared[prepared.source.isin(config.outcome_sources) & (prepared.transaction_date > T)
                   & prepared.msno.isin(df.index)]
    fut = fut[fut.transaction_date.to_numpy() <= fut.msno.map(horizon).to_numpy()]
    fut = _sorted(fut)
    fut["_pos"] = fut.groupby("msno").cumcount()
    first_nc = fut[fut.is_cancel == 0].groupby("msno")._pos.min()
    fut = fut.join(first_nc.rename("_first_nc"), on="msno")
    pre_all = fut[(fut.is_cancel == 1) & (fut._first_nc.isna() | (fut._pos < fut._first_nc))]
    pre = pre_all[pre_all.expire_valid]
    min_cancel = pre.groupby("msno").membership_expire_date.min()
    renew = fut[fut._pos == fut._first_nc].set_index("msno")

    df["eff_expire"] = np.minimum(df.last_expire, min_cancel.reindex(df.index).fillna(99999999)).astype("int64")
    df["cancel_adjusted"] = (df.eff_expire < df.last_expire).astype("int8")
    df["renew_date"] = renew.transaction_date.reindex(df.index).astype("Int64")
    df["renew_source"] = renew.source.reindex(df.index)
    gap = (to_dt(df.renew_date.to_numpy()).to_numpy() - to_dt(df.eff_expire.to_numpy()).to_numpy())
    df["gap_days"] = pd.Series(gap, index=df.index).dt.days.astype("Int64")
    counts = fut.groupby(["msno", "source"]).size().unstack(fill_value=0)
    for s in ("v1", "v2"):
        df[f"n_outcome_txn_{s}"] = (counts[s] if s in counts else pd.Series(dtype="int64")).reindex(
            df.index, fill_value=0).astype("int32")

    renewed = df.renew_date.notna().to_numpy()
    within = renewed & (df.gap_days.fillna(10**6).to_numpy() < RENEWAL_WINDOW_DAYS)
    window_end = np.array([add_days(int(v), RENEWAL_WINDOW_DAYS - 1) for v in df.eff_expire], dtype="int64")
    observed_full = window_end <= config.data_end
    df["label_basis"] = np.select([within, renewed, observed_full],
                                  ["renewed_within_30d", "renewed_after_30d", "no_renewal_in_window"],
                                  default="outcome_window_incomplete")
    df["label_status"] = np.where(within | renewed | observed_full, "final", "immature")
    df["is_churn"] = pd.array(np.where(within, 0, 1), dtype="Int8")
    df.loc[df.label_status == "immature", "is_churn"] = pd.NA
    df["is_churn_if_unobserved_churn"] = np.where(within, 0, 1).astype("int8")   # Scala-style, diagnostics only
    df["cohort"], df["cutoff"] = month, T
    df["config"], df["data_end"] = config.name, config.data_end
    out = df.reset_index()
    out.attrs["ambiguous_expiry_users_excluded"] = int(ambiguous.sum())
    out.attrs["invalid_expiry_cancels_ignored"] = int((~pre_all.expire_valid).sum())
    return out


def build_labels(txn: pd.DataFrame, months, config: LabelConfig = PRIMARY,
                 include_immature_cohorts: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Labels for several cohorts. Immature cohorts are excluded unless explicitly requested.
    Returns (labels, cohort_summary, preparation_diagnostics)."""
    prepared, diag = prepare_transactions(txn)
    frames, rows = [], []
    for m in months:
        mature = cohort_is_mature(m, config.data_end)
        lab = label_cohort(prepared, m, config)
        fin = lab[lab.label_status == "final"]
        rows.append({"cohort": m, "config": config.name, "cutoff": month_bounds(m)["cutoff"],
                     "cohort_mature": mature, "included": mature or include_immature_cohorts,
                     "candidates": len(lab), "final": len(fin),
                     "ambiguous_expiry_excluded": lab.attrs.get("ambiguous_expiry_users_excluded", 0),
                     "invalid_expiry_cancels_ignored": lab.attrs.get("invalid_expiry_cancels_ignored", 0), "immature": int((lab.label_status == "immature").sum()),
                     "churn": int(fin.is_churn.sum()), "retained": int((fin.is_churn == 0).sum()),
                     "churn_rate_final": round(float(fin.is_churn.mean()), 5) if len(fin) else np.nan,
                     "churn_rate_if_unobserved_churn": round(float(lab.is_churn_if_unobserved_churn.mean()), 5)
                     if len(lab) else np.nan})
        if mature or include_immature_cohorts:
            frames.append(lab)
    labels = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return labels, pd.DataFrame(rows), diag
