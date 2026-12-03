"""Listening-log features for one KKBox cohort (feature-dictionary items 20-29).

All windows are relative to the cohort's prediction cutoff T (yyyymmdd int,
the last day of month M-1). Window w = (T - w days, T]: dates strictly after
T - w and up to and INCLUDING T. Rows dated after T are discarded before any
computation (leakage guard), so the result is identical whether or not future
rows are present in the input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.kkbox_stream import COUNT_COLS

SONG_COLS = ["num_25", "num_50", "num_75", "num_985", "num_100"]


def to_date(yyyymmdd) -> pd.Series:
    return pd.to_datetime(pd.Series(yyyymmdd).astype(str), format="%Y%m%d")


def aggregate_log_windows(logs: pd.DataFrame, users, cutoff: int, windows=(30, 90, 180)) -> pd.DataFrame:
    """Return one row per user in ``users`` (users without logs get 0 counts / NaN ratios)."""
    T = pd.Timestamp(str(cutoff))
    max_w = max(windows)
    d = logs[(logs.date <= cutoff) & logs.msno.isin(set(users))].copy()   # leakage guard
    d["days_before"] = (T - to_date(d.date)).dt.days.to_numpy() if len(d) else np.array([], dtype=int)
    d = d[d.days_before < max_w]                                         # inside the widest window
    # fixed row order -> identical floating-point sums regardless of input order (bit-reproducible)
    d = d.sort_values(["msno", "date", "total_secs"], kind="mergesort")
    d["songs"] = d[SONG_COLS].sum(axis=1)
    out = pd.DataFrame(index=pd.Index(pd.unique(pd.Series(list(users))), name="msno"))
    for w in windows:
        g = d[d.days_before < w].groupby("msno")
        out[f"active_days_{w}"] = g.date.nunique()
        out[f"total_secs_{w}"] = g.total_secs.sum(min_count=1)
        out[f"num_unq_{w}"] = g.num_unq.sum()
        out[f"num_songs_{w}"] = g.songs.sum()
    g90 = d[d.days_before < 90].groupby("msno")
    songs90 = g90.songs.sum()
    out["completion_ratio_90"] = (g90.num_100.sum() / songs90.replace(0, np.nan))
    out["skip_ratio_90"] = (g90.num_25.sum() / songs90.replace(0, np.nan))
    prev30 = d[(d.days_before >= 30) & (d.days_before < 60)].groupby("msno").total_secs.sum()
    count_cols = [c for c in out.columns if c.split("_")[0] in ("active", "num")]
    out[count_cols] = out[count_cols].fillna(0).astype("int64")
    for w in windows:
        out[f"total_secs_{w}"] = out[f"total_secs_{w}"].fillna(0.0)
    out["secs_per_active_day_30"] = out.total_secs_30 / out.active_days_30.replace(0, np.nan)
    out["listening_trend"] = out.total_secs_30 / (prev30.reindex(out.index).fillna(0.0) + 1.0)
    out["days_since_last_listen"] = d.groupby("msno").days_before.min().reindex(out.index)
    out["active_months_180"] = d.assign(m=d.date // 100).groupby("msno").m.nunique().reindex(out.index).fillna(0).astype("int64")
    out[f"has_logs_{max_w}"] = out[f"active_days_{max_w}"].gt(0).astype("int8")
    return out.reset_index()


__all__ = ["aggregate_log_windows", "COUNT_COLS"]
