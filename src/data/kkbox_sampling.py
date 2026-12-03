"""Deterministic, platform-independent KKBox user sampling and transaction extraction.

Sampling rule (approved decision D1.3)
--------------------------------------
A user ``msno`` is in the sample iff

    int(md5(msno.encode("utf-8")).hexdigest()[:8], 16) % 100 < pct

* Deterministic and identical on every machine / Python process (unlike the
  salted built-in ``hash``).
* Nested: the 5% sample is a subset of the 10% sample.
* User-level: all rows of a sampled user are kept, so per-user labels and
  features are unchanged by sampling.

Sampling universe = all users appearing in transactions.csv or
transactions_v2.csv (cohort eligibility requires a transaction).

Run: python -m src.data.kkbox_sampling   (~2-3 min, reads 1.8 GB of transactions)
Outputs (git-ignored):
  data/samples/kkbox_sample_users.parquet
  data/samples/kkbox_transactions_sample.parquet
  data/samples/kkbox_sampling_metadata.json
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.utils.paths import KKBOX_FILES, SAMPLES_DIR, ensure_dirs

SAMPLE_PCT = 10
HASH_RULE = "int(md5(msno.utf8).hexdigest()[:8], 16) % 100 < pct"
TXN_DTYPES = {"payment_method_id": "int16", "payment_plan_days": "int16", "plan_list_price": "int32",
              "actual_amount_paid": "int32", "is_auto_renew": "int8", "transaction_date": "int32",
              "membership_expire_date": "int32", "is_cancel": "int8"}
TXN_COLUMNS = ["msno"] + list(TXN_DTYPES)


def hash_bucket(msno: str) -> int:
    """Bucket 0-99 for one user id."""
    return int(hashlib.md5(msno.encode("utf-8")).hexdigest()[:8], 16) % 100


def in_sample(msno: str, pct: int = SAMPLE_PCT) -> bool:
    if not 0 <= pct <= 100:
        raise ValueError("pct must be in [0, 100]")
    return hash_bucket(msno) < pct


def sample_mask(ids, pct: int = SAMPLE_PCT) -> np.ndarray:
    """Vectorised membership test for any array-like of ids (hashes each distinct id once)."""
    if not 0 <= pct <= 100:
        raise ValueError("pct must be in [0, 100]")
    ids = pd.Series(np.asarray(ids, dtype=object))
    uniq = pd.unique(ids.astype(str))
    buckets = pd.Series([hash_bucket(u) for u in uniq], index=uniq)
    return (ids.astype(str).map(buckets) < pct).to_numpy()


def _universe() -> pd.Index:
    ids = set()
    for key in ("transactions", "transactions_v2"):
        for ch in pd.read_csv(KKBOX_FILES[key], usecols=["msno"], chunksize=5_000_000):
            ids.update(ch.msno.unique())
    return pd.Index(sorted(ids), name="msno")


def build_sample(pct: int = SAMPLE_PCT, chunksize: int = 3_000_000) -> dict:
    ensure_dirs()
    t0 = time.time()
    universe = _universe()
    users = universe[sample_mask(universe.to_series(), pct)]
    pd.DataFrame({"msno": users}).to_parquet(SAMPLES_DIR / "kkbox_sample_users.parquet", index=False)
    user_set = set(users)

    parts, read = [], {}
    for source in ("transactions", "transactions_v2"):
        n = 0
        for ch in pd.read_csv(KKBOX_FILES[source], dtype=TXN_DTYPES, chunksize=chunksize):
            n += len(ch)
            k = ch[ch.msno.isin(user_set)].copy()
            k["source"] = "v1" if source == "transactions" else "v2"
            parts.append(k)
        read[source] = n
    txn = pd.concat(parts, ignore_index=True)
    before = len(txn)
    txn = txn.drop_duplicates(subset=TXN_COLUMNS, keep="first").reset_index(drop=True)  # v1 kept on ties
    txn.to_parquet(SAMPLES_DIR / "kkbox_transactions_sample.parquet", index=False)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": HASH_RULE, "pct": pct,
        "universe": "distinct msno in transactions.csv U transactions_v2.csv",
        "universe_users": int(len(universe)), "sampled_users": int(len(users)),
        "sampled_share": round(len(users) / len(universe), 5),
        "transaction_rows_read": read, "sampled_rows_before_dedup": int(before),
        "exact_duplicates_removed": int(before - len(txn)), "sampled_rows": int(len(txn)),
        "rows_by_source": txn.source.value_counts().to_dict(),
        "transaction_date_range": [int(txn.transaction_date.min()), int(txn.transaction_date.max())],
        "users_with_transactions": int(txn.msno.nunique()),
        "seconds": round(time.time() - t0, 1),
    }
    (SAMPLES_DIR / "kkbox_sampling_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    print(json.dumps(build_sample(), indent=2))
