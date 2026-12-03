"""KKBox read-only dataset audit (Phase 0/1, Part C).

Never loads user_logs.csv (30.5 GB) into memory: it is inspected via the
header, the tail, ~300 evenly spaced byte-offset samples and a short timed
chunk read used to estimate the cost of one full streaming pass.

All other large files are scanned in chunks. The script also contains an
*audit-only* Python re-implementation of WSDMChurnLabeller.scala, used to
check whether the official Feb-2017 labels (train.csv) can be reproduced
from the released transactions and to quantify label maturity (censoring)
for other monthly cohorts. It writes no labels or features to data/.

Outputs: outputs/reports/audit_data/kkbox_*.json|csv
Run:     python -u -m src.audit.kkbox_audit
"""
from __future__ import annotations

import io
import json
import time

import numpy as np
import pandas as pd

from src.utils.paths import AUDIT_DIR, KKBOX_FILES, ensure_dirs

CHUNK = 3_000_000
DATA_END = 20170331          # last transaction date present in the release
OUT: dict = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def h(obj) -> np.ndarray:
    """64-bit row/key hash (consistent across files)."""
    return pd.util.hash_pandas_object(obj, index=False).to_numpy()


def to_days(yyyymmdd) -> pd.Series:
    return pd.to_datetime(pd.Series(yyyymmdd).astype("Int64").astype(str), format="%Y%m%d", errors="coerce")


# --------------------------------------------------------------------------- file-level
def file_basics():
    res = {}
    for key, p in KKBOX_FILES.items():
        with open(p, "rb") as f:
            header = f.readline().decode().strip()
            f.seek(-4096, 2)
            tail = f.read().decode(errors="replace")
        last = tail.rstrip("\n").split("\n")[-1]
        ncol = len(header.split(","))
        res[key] = {"path": str(p), "bytes": p.stat().st_size, "header": header.split(","),
                    "ends_with_newline": tail.endswith("\n"), "last_line": last[:120],
                    "last_line_field_count_ok": len(last.split(",")) == ncol}
    OUT["files"] = res
    log("file headers/tails checked")


# --------------------------------------------------------------------------- labels
def label_files():
    lab = {k: pd.read_csv(KKBOX_FILES[k]) for k in ["train", "train_v2", "sample_submission_v2", "sample_submission_zero"]}
    r = {}
    for k, d in lab.items():
        r[k] = {"rows": len(d), "dtypes": d.dtypes.astype(str).to_dict(), "nulls": int(d.isna().sum().sum()),
                "dup_msno": int(d.msno.duplicated().sum()), "is_churn_counts": d.is_churn.value_counts().to_dict(),
                "churn_rate": round(float(d.is_churn.mean()), 5)}
    r["sample_submission_zero_ids_equal_train_v2"] = set(lab["sample_submission_zero"].msno) == set(lab["train_v2"].msno)
    m = lab["train"].merge(lab["train_v2"], on="msno", suffixes=("_feb", "_mar"))
    r["feb_to_mar_transition"] = pd.crosstab(m.is_churn_feb, m.is_churn_mar).to_dict()
    OUT["labels"] = r
    log("label files profiled")
    return {k: set(h(d.msno)) for k, d in lab.items()}, lab


# --------------------------------------------------------------------------- members
def members():
    p = KKBOX_FILES["members_v3"]
    d = pd.read_csv(p, dtype={"city": "int16", "bd": "int32", "registered_via": "int16",
                              "registration_init_time": "int32"})
    reg = to_days(d.registration_init_time)
    r = {"rows": len(d), "dtypes": d.dtypes.astype(str).to_dict(), "memory_mb": round(d.memory_usage(deep=True).sum() / 1e6, 1),
         "dup_msno": int(d.msno.duplicated().sum()), "nulls": d.isna().sum().to_dict(),
         "gender": d.gender.value_counts(dropna=False).to_dict(),
         "bd_zero_share": round(float((d.bd == 0).mean()), 4),
         "bd_plausible_10_80_share": round(float(d.bd.between(10, 80).mean()), 4),
         "bd_min_max": [int(d.bd.min()), int(d.bd.max())],
         "city_top": d.city.value_counts().head(8).to_dict(), "n_city": int(d.city.nunique()),
         "registered_via": d.registered_via.value_counts().to_dict(),
         "registration_range": [str(reg.min().date()), str(reg.max().date())],
         "registration_unparseable": int(reg.isna().sum()),
         "registered_after_2017_01_31": int((d.registration_init_time > 20170131).sum())}
    OUT["members"] = r
    log("members profiled")
    return set(h(d.msno))


# --------------------------------------------------------------------------- transactions
TXN_INT = ["payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid",
           "is_auto_renew", "transaction_date", "membership_expire_date", "is_cancel"]


def scan_transactions(key, keep_from: int):
    p = KKBOX_FILES[key]
    n = 0; nulls = None; mins = {}; maxs = {}; monthly = {}; flags = dict.fromkeys(
        ["expire_before_txn", "expire_19700101", "plan_days_0", "list_price_0", "paid_0", "paid_gt_list",
         "is_cancel_1", "is_auto_renew_1", "expire_after_2018"], 0)
    hashes, users, kept = [], set(), []
    for ch in pd.read_csv(p, chunksize=CHUNK):
        n += len(ch)
        nn = ch.isna().sum(); nulls = nn if nulls is None else nulls + nn
        for c in TXN_INT:
            mins[c] = min(mins.get(c, np.inf), ch[c].min()); maxs[c] = max(maxs.get(c, -np.inf), ch[c].max())
        for mth, cnt in (ch.transaction_date // 100).value_counts().items():
            monthly[int(mth)] = monthly.get(int(mth), 0) + int(cnt)
        flags["expire_before_txn"] += int((ch.membership_expire_date < ch.transaction_date).sum())
        flags["expire_19700101"] += int((ch.membership_expire_date == 19700101).sum())
        flags["plan_days_0"] += int((ch.payment_plan_days == 0).sum())
        flags["list_price_0"] += int((ch.plan_list_price == 0).sum())
        flags["paid_0"] += int((ch.actual_amount_paid == 0).sum())
        flags["paid_gt_list"] += int((ch.actual_amount_paid > ch.plan_list_price).sum())
        flags["is_cancel_1"] += int(ch.is_cancel.sum())
        flags["is_auto_renew_1"] += int(ch.is_auto_renew.sum())
        flags["expire_after_2018"] += int((ch.membership_expire_date > 20180101).sum())
        hashes.append(h(ch))
        users.update(h(ch.msno))
        k = ch[ch.transaction_date >= keep_from]
        if len(k):
            kept.append(k.astype({c: "int32" for c in TXN_INT}))
        log(f"  {key}: {n:,} rows")
    hashes = np.concatenate(hashes)
    uniq = np.unique(hashes)
    OUT.setdefault("transactions", {})[key] = {
        "rows": n, "unique_users": len(users), "nulls": {k: int(v) for k, v in nulls.items()},
        "min": {k: int(v) for k, v in mins.items()}, "max": {k: int(v) for k, v in maxs.items()},
        "exact_duplicate_rows": int(len(hashes) - len(uniq)), "flags": flags,
        "monthly_txn_counts": dict(sorted(monthly.items()))}
    return uniq, users, pd.concat(kept, ignore_index=True)


# --------------------------------------------------------------------------- user logs v2 (full chunked)
LOG_NUM = ["num_25", "num_50", "num_75", "num_985", "num_100", "num_unq", "total_secs"]


def scan_logs_v2():
    p = KKBOX_FILES["user_logs_v2"]
    n = 0; nulls = None; mins = {}; maxs = {}; daily = {}; keyh = []; users = set()
    neg = dict.fromkeys(LOG_NUM, 0); secs_gt_day = 0
    for ch in pd.read_csv(p, chunksize=CHUNK):
        n += len(ch)
        nn = ch.isna().sum(); nulls = nn if nulls is None else nulls + nn
        for c in ["date"] + LOG_NUM:
            mins[c] = min(mins.get(c, np.inf), ch[c].min()); maxs[c] = max(maxs.get(c, -np.inf), ch[c].max())
        for c in LOG_NUM:
            neg[c] += int((ch[c] < 0).sum())
        secs_gt_day += int((ch.total_secs > 86400).sum())
        for d_, cnt in ch.date.value_counts().items():
            daily[int(d_)] = daily.get(int(d_), 0) + int(cnt)
        keyh.append(h(ch[["msno", "date"]])); users.update(h(ch.msno))
        log(f"  user_logs_v2: {n:,} rows")
    keyh = np.concatenate(keyh)
    OUT["user_logs_v2"] = {"rows": n, "unique_users": len(users), "nulls": {k: int(v) for k, v in nulls.items()},
                           "min": {k: float(v) for k, v in mins.items()}, "max": {k: float(v) for k, v in maxs.items()},
                           "negative_counts": neg, "total_secs_gt_86400": secs_gt_day,
                           "duplicate_msno_date_pairs": int(len(keyh) - len(np.unique(keyh))),
                           "daily_counts": dict(sorted(daily.items()))}
    return users


# --------------------------------------------------------------------------- user logs v1 (never fully loaded)
def sample_logs_v1(n_offsets=300, lines_per_offset=1000):
    p = KKBOX_FILES["user_logs"]
    size = p.stat().st_size
    frames, line_bytes, bad = [], [], 0
    with open(p, "rb") as f:
        header = f.readline().decode()
        for k in range(n_offsets):
            f.seek(int(size * k / n_offsets))
            f.readline()  # discard partial line (or, for k=0, the header itself)
            lines = [f.readline() for _ in range(lines_per_offset)]
            lines = [x for x in lines if x]
            line_bytes += [len(x) for x in lines]
            txt = b"".join(lines).decode()
            bad += sum(1 for x in txt.splitlines() if x.count(",") != 8)
            d = pd.read_csv(io.StringIO(header + txt)); d["block"] = k
            frames.append(d)
    s = pd.concat(frames, ignore_index=True)
    est_rows = size / np.mean(line_bytes)
    runs = (s.msno != s.msno.shift()).cumsum()
    within_block_sorted_by_msno = float(s.groupby("block").msno.apply(lambda x: x.is_monotonic_increasing).mean())
    r = {"sampled_rows": len(s), "offsets": n_offsets, "malformed_lines": bad,
         "mean_bytes_per_line": round(float(np.mean(line_bytes)), 2), "estimated_rows": int(est_rows),
         "dtypes": s.drop(columns="block").dtypes.astype(str).to_dict(),
         "nulls": s.isna().sum().drop("block").to_dict(),
         "date_min_max_in_sample": [int(s.date.min()), int(s.date.max())],
         "sample_month_distribution": (s.date // 100).value_counts().sort_index().to_dict(),
         "negative_counts_in_sample": {c: int((s[c] < 0).sum()) for c in LOG_NUM},
         "total_secs_lt_0_share": round(float((s.total_secs < 0).mean()), 6),
         "total_secs_gt_86400_share": round(float((s.total_secs > 86400).mean()), 6),
         "describe": s[LOG_NUM].describe(percentiles=[.01, .5, .99]).round(2).to_dict(),
         "mean_consecutive_rows_per_user_run": round(float(runs.value_counts().mean()), 2),
         "share_blocks_sorted_by_msno": within_block_sorted_by_msno,
         "duplicate_msno_date_in_sample": int(s.duplicated(["msno", "date"]).sum())}
    # timed streaming benchmark on the first ~10M rows
    t = time.time(); nb = 0
    for ch in pd.read_csv(p, chunksize=2_500_000, nrows=10_000_000):
        nb += len(ch)
    secs = time.time() - t
    r["benchmark_rows"] = nb
    r["benchmark_seconds"] = round(secs, 1)
    r["estimated_full_pass_minutes"] = round(secs * est_rows / nb / 60, 1)
    OUT["user_logs_v1"] = r
    log("user_logs.csv sampled + benchmarked")
    return set(h(s.msno))


# --------------------------------------------------------------------------- label reconstruction (audit only)
def _sorted(t: pd.DataFrame) -> pd.DataFrame:
    """Replicates the Scala comparator: date asc; same date -> plan signature desc (string);
    same signature -> non-cancel before cancel; cancels by expiry desc, renewals by expiry asc."""
    t = t.copy()
    t["sig"] = (t.plan_list_price.astype(str) + t.payment_plan_days.astype(str) + t.payment_method_id.astype(str))
    t["exp_key"] = np.where(t.is_cancel == 1, -t.membership_expire_date, t.membership_expire_date)
    return t.sort_values(["msno", "transaction_date", "sig", "is_cancel", "exp_key"],
                         ascending=[True, True, False, True, True], kind="mergesort")


def label_cohort(T: pd.DataFrame, month: int) -> pd.DataFrame:
    """month=yyyymm of expiry. History = previous calendar month, future = everything after it."""
    y, m = divmod(month, 100)
    py, pm = (y - 1, 12) if m == 1 else (y, m - 1)
    h_start, h_end = py * 10000 + pm * 100 + 1, py * 10000 + pm * 100 + 31
    e_start, e_end = month * 100 + 1, month * 100 + 31
    hist = _sorted(T[(T.transaction_date >= h_start) & (T.transaction_date <= h_end)])
    last = hist.groupby("msno", sort=False).membership_expire_date.last()
    cand = last[(last >= e_start) & (last <= e_end)]
    fut = _sorted(T[(T.transaction_date > h_end) & T.msno.isin(cand.index)])
    fut["pos"] = fut.groupby("msno").cumcount()
    first_nc = fut[fut.is_cancel == 0].groupby("msno").pos.min()
    fut = fut.join(first_nc.rename("first_nc"), on="msno")
    pre = fut[(fut.is_cancel == 1) & (fut.first_nc.isna() | (fut.pos < fut.first_nc))]
    min_cancel = pre.groupby("msno").membership_expire_date.min()
    df = pd.DataFrame({"last_expire": cand})
    df["eff_expire"] = np.minimum(df.last_expire, min_cancel.reindex(df.index).fillna(99999999)).astype(int)
    renew = fut[fut.pos == fut.first_nc].set_index("msno").transaction_date
    df["renew_date"] = renew.reindex(df.index)
    eff = to_days(df.eff_expire).values
    ren = to_days(df.renew_date).values
    gap = (pd.Series(ren) - pd.Series(eff)).dt.days.to_numpy()
    df["gap_days"] = gap
    df["is_churn"] = (~(gap < 30)).astype(int)       # NaN (no renewal) -> churn, as in Scala (gap=9999)
    data_end = pd.Timestamp(str(DATA_END))
    # label maturity: churn=1 is only final if data_end >= eff_expire + 29 days
    df["censored"] = ((df.is_churn == 1) & (pd.Series(eff) + pd.Timedelta(days=29) > data_end).to_numpy()).astype(int)
    df["has_future_txn"] = df.index.isin(fut.msno.unique()).astype(int)
    return df


def reconstruct_labels(T: pd.DataFrame, lab: dict):
    cohorts = []
    detail = {}
    for month in [201609, 201610, 201611, 201612, 201701, 201702, 201703]:
        df = label_cohort(T, month)
        row = {"expiry_month": month, "candidates": len(df), "churn_rate_raw": round(df.is_churn.mean(), 4),
               "censored": int(df.censored.sum()), "censored_share": round(df.censored.mean(), 4),
               "churn_rate_mature_only": round(df.loc[df.censored == 0, "is_churn"].mean(), 4),
               "no_future_txn": int((df.has_future_txn == 0).sum())}
        for name, off in [("train", 201702), ("train_v2", 201703)]:
            if month == off:
                o = lab[name].set_index("msno").is_churn
                inter = df.index.intersection(o.index)
                agree = (df.loc[inter, "is_churn"] == o.loc[inter]).mean()
                mature = df.loc[inter][df.loc[inter, "censored"] == 0].index
                cm = pd.crosstab(df.loc[inter, "is_churn"].rename("reconstructed"), o.loc[inter].rename("official"))
                detail[name] = {"official_rows": len(o), "reconstructed_rows": len(df), "intersection": len(inter),
                                "official_not_reconstructed": int(len(o) - len(inter)),
                                "reconstructed_not_official": int(len(df) - len(inter)),
                                "label_agreement_on_intersection": round(float(agree), 5),
                                "label_agreement_mature_subset": round(float(
                                    (df.loc[mature, "is_churn"] == o.loc[mature]).mean()), 5) if len(mature) else None,
                                "confusion_reconstructed_vs_official": {str(k): v for k, v in cm.to_dict().items()},
                                "official_churn_rate_on_missing": round(float(
                                    o.drop(inter).mean()), 4) if len(o) > len(inter) else None}
        cohorts.append(row)
        log(f"  cohort {month}: {row}")
    pd.DataFrame(cohorts).to_csv(AUDIT_DIR / "kkbox_cohort_feasibility.csv", index=False)
    OUT["label_reconstruction"] = {"cohorts": cohorts, "comparison_with_official": detail,
                                   "data_end": DATA_END}


# --------------------------------------------------------------------------- main
def main():
    ensure_dirs()
    file_basics()
    label_sets, lab = label_files()
    mem_users = members()
    v1_hash, v1_users, v1_recent = scan_transactions("transactions", keep_from=20160801)
    log("transactions.csv scanned")
    v2_hash, v2_users, v2_all = scan_transactions("transactions_v2", keep_from=0)
    log("transactions_v2.csv scanned")
    OUT["transactions"]["v2_rows_also_in_v1"] = int(np.isin(v2_hash, v1_hash).sum())
    OUT["transactions"]["v2_rows_dated_before_2017_03"] = int((v2_all.transaction_date < 20170301).sum())
    del v1_hash, v2_hash
    logs2_users = scan_logs_v2(); log("user_logs_v2 scanned")
    logs1_sample_users = sample_logs_v1()

    sets = {"train": label_sets["train"], "train_v2": label_sets["train_v2"],
            "sub_v2": label_sets["sample_submission_v2"], "members": mem_users, "txn_v1": v1_users,
            "txn_v2": v2_users, "logs_v2": logs2_users, "logs_v1_sample": logs1_sample_users}
    cov = {a: {b: round(len(sa & sb) / len(sa), 4) for b, sb in sets.items()} for a, sa in sets.items()}
    OUT["coverage_row_in_col"] = cov
    OUT["set_sizes"] = {k: len(v) for k, v in sets.items()}
    labelled = sets["train"] | sets["train_v2"] | sets["sub_v2"]
    OUT["population"] = {"txn_v1_users_outside_any_label_file": len(sets["txn_v1"] - labelled),
                         "txn_v2_users_outside_any_label_file": len(sets["txn_v2"] - labelled),
                         "logs_v2_users_outside_any_label_file": len(sets["logs_v2"] - labelled),
                         "logs_v1_sample_users_outside_any_label_file_share": round(
                             len(sets["logs_v1_sample"] - labelled) / max(1, len(sets["logs_v1_sample"])), 4)}
    pd.DataFrame(cov).T.to_csv(AUDIT_DIR / "kkbox_user_coverage_matrix.csv")
    log("coverage computed")

    T = pd.concat([v1_recent, v2_all], ignore_index=True).drop_duplicates()
    OUT["label_reconstruction_input_rows"] = len(T)
    reconstruct_labels(T, lab)

    (AUDIT_DIR / "kkbox_audit.json").write_text(json.dumps(OUT, indent=2, default=str))
    log("DONE -> " + str(AUDIT_DIR / "kkbox_audit.json"))


if __name__ == "__main__":
    main()
