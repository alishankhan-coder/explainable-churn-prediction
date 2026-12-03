"""Streaming filter for the 30.5 GB KKBox user_logs.csv (never loaded into memory).

Pipeline
--------
1. ``filter_logs``   - one sequential pass with ``pandas.read_csv(chunksize=...)``.
   Per chunk: strict dtypes (a stray header/garbage line raises instead of being
   silently parsed), date filter ``date_min <= date <= date_max`` (both
   INCLUSIVE, yyyymmdd ints), user filter ``msno in sample_ids``, cleaning of
   ``total_secs`` (see ``clean_chunk``), and an atomic write of
   ``part-<chunk:05d>.parquet``. A manifest records per-chunk statistics and
   the run parameters, so an interrupted run resumes (parameters must match).
2. ``consolidate``   - merges the parts; drops exact duplicate rows (which can
   straddle chunk boundaries); same (msno, date) rows with *different* values
   are summed into one daily record (counts are additive daily usage) and
   counted; writes one sorted parquet file.

Cleaning conventions
--------------------
secs_flag = 0 valid, 1 total_secs < 0 (int64-overflow artefact) -> NaN,
            2 total_secs > 86,400 (more than a day) -> capped at 86,400.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

LOG_COLUMNS = ["msno", "date", "num_25", "num_50", "num_75", "num_985", "num_100", "num_unq", "total_secs"]
COUNT_COLS = ["num_25", "num_50", "num_75", "num_985", "num_100", "num_unq"]
LOG_DTYPES = {"date": "int32", **{c: "int32" for c in COUNT_COLS}, "total_secs": "float64"}
SECONDS_PER_DAY = 86_400.0


def clean_chunk(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    flag = np.zeros(len(df), dtype="int8")
    neg = (df.total_secs < 0).to_numpy()
    big = (df.total_secs > SECONDS_PER_DAY).to_numpy()
    flag[neg], flag[big] = 1, 2
    df.loc[neg, "total_secs"] = np.nan
    df.loc[big, "total_secs"] = SECONDS_PER_DAY
    df["secs_flag"] = flag
    return df, {"secs_negative_to_nan": int(neg.sum()), "secs_capped": int(big.sum())}


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def filter_logs(path: Path, sample_ids, date_min: int, date_max: int, out_dir: Path,
                chunksize: int = 5_000_000, max_rows: int | None = None, resume: bool = True,
                log=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    params = {"source": str(path), "date_min": int(date_min), "date_max": int(date_max),
              "chunksize": int(chunksize), "max_rows": max_rows, "n_sample_ids": len(sample_ids)}
    manifest = {"params": params, "chunks": {}, "complete": False}
    if manifest_path.exists() and resume:
        old = json.loads(manifest_path.read_text())
        if old["params"] != params:
            raise ValueError(f"Existing manifest has different parameters: {old['params']} != {params}")
        manifest = old
    ids = sample_ids if isinstance(sample_ids, (set, frozenset)) else set(sample_ids)
    t0 = time.time()
    reader = pd.read_csv(path, dtype=LOG_DTYPES, chunksize=chunksize, nrows=max_rows)
    for i, ch in enumerate(reader):
        if list(ch.columns) != LOG_COLUMNS:
            raise ValueError(f"Unexpected columns {list(ch.columns)}")
        key = str(i)
        if key in manifest["chunks"] and (out_dir / f"part-{i:05d}.parquet").exists() or \
                key in manifest["chunks"] and manifest["chunks"][key]["rows_kept"] == 0:
            continue  # already processed (resume)
        in_window = (ch.date >= date_min) & (ch.date <= date_max)
        k = ch[in_window]
        k = k[k.msno.isin(ids)]
        k, cstats = clean_chunk(k)
        if len(k):
            _atomic_parquet(k, out_dir / f"part-{i:05d}.parquet")
        manifest["chunks"][key] = {"rows_read": int(len(ch)), "rows_in_window": int(in_window.sum()),
                                   "rows_kept": int(len(k)), "date_min_seen": int(ch.date.min()),
                                   "date_max_seen": int(ch.date.max()), **cstats}
        manifest_path.write_text(json.dumps(manifest, indent=1))
        log(f"chunk {i}: read {len(ch):,} kept {len(k):,} ({time.time() - t0:.0f}s)")
    manifest["complete"] = True
    manifest["seconds_this_run"] = round(time.time() - t0, 1)
    manifest["totals"] = {k: int(sum(c[k] for c in manifest["chunks"].values()))
                          for k in ("rows_read", "rows_in_window", "rows_kept", "secs_negative_to_nan", "secs_capped")}
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


def consolidate(parts_dir: Path, final_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    parts = sorted(Path(parts_dir).glob("part-*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else \
        pd.DataFrame(columns=LOG_COLUMNS + ["secs_flag"])
    n0 = len(df)
    df = df.drop_duplicates(subset=LOG_COLUMNS)
    exact = n0 - len(df)
    dup_key = df.duplicated(["msno", "date"], keep=False)
    conflicting_rows = int(dup_key.sum())
    if conflicting_rows:
        agg = {c: "sum" for c in COUNT_COLS}
        agg["total_secs"] = lambda s: s.sum(min_count=1)
        agg["secs_flag"] = "max"
        merged = df[dup_key].groupby(["msno", "date"], as_index=False).agg(agg)
        merged["total_secs"] = merged.total_secs.clip(upper=SECONDS_PER_DAY)
        df = pd.concat([df[~dup_key], merged], ignore_index=True)
    df = df.sort_values(["msno", "date"], kind="mergesort").reset_index(drop=True)
    df = df.astype({**{c: "int32" for c in COUNT_COLS}, "date": "int32", "secs_flag": "int8"})
    stats = {"rows_in_parts": int(n0), "exact_duplicates_removed": int(exact),
             "conflicting_msno_date_rows": conflicting_rows, "rows_final": int(len(df)),
             "users": int(df.msno.nunique()),
             "date_range": [int(df.date.min()), int(df.date.max())] if len(df) else None}
    if final_path is not None:
        _atomic_parquet(df, Path(final_path))
    return df, stats
