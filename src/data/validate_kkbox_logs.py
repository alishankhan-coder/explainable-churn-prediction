"""Post-run validation of the full KKBox user-log pass (read-only).

Checks (kkbox_streaming_plan.md, section 5):
  1. rows_read vs the 392.0 M byte-length estimate (+/-1 %), and vs the manifest's per-chunk sums
  2. every kept date in [DATE_MIN, DATE_MAX]; every msno in the 10 % sample; no (msno, date) duplicates;
     final parquet row count == consolidation stats
  3. cleaning-flag and duplicate counts as shares of rows
  4. kept rows by month vs the monthly distribution of a systematic byte-offset sample of the raw file
     (all users, same window); kept/in-window ratio vs the 10 % user share
Writes outputs/reports/audit_data/kkbox_user_logs_validation.json.
Run: python -m src.data.validate_kkbox_logs
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.build_kkbox_logs import DATE_MAX, DATE_MIN
from src.eda.kkbox_eda import offset_log_sample
from src.utils.paths import AUDIT_DIR, SAMPLES_DIR

ROWS_ESTIMATE = 392.0e6


def main():
    parts_dir = SAMPLES_DIR / "kkbox_user_logs_parts"
    manifest = json.loads((parts_dir / "manifest.json").read_text())
    run = json.loads((parts_dir / "run_report.json").read_text())
    chunks = manifest["chunks"]
    chunk_list = list(chunks.values()) if isinstance(chunks, dict) else chunks
    df = pd.read_parquet(SAMPLES_DIR / "kkbox_user_logs_sample.parquet")
    ids = set(pd.read_parquet(SAMPLES_DIR / "kkbox_sample_users.parquet").msno)

    rows_read = run["rows_read"]
    month = (df.date // 100).astype(int)
    kept_by_month = month.value_counts(normalize=True).sort_index()

    ref = offset_log_sample(n_offsets=300, lines=1000, date_max=DATE_MAX)
    ref = ref[ref.date >= DATE_MIN]
    ref_by_month = (ref.date // 100).astype(int).value_counts(normalize=True).sort_index()
    cmp = pd.DataFrame({"kept_share": kept_by_month, "offset_sample_share": ref_by_month}).fillna(0)
    cmp["abs_diff_pp"] = (cmp.kept_share - cmp.offset_sample_share).abs() * 100

    users_with_logs = df.msno.nunique()
    checks = {
        "rows_read": int(rows_read),
        "rows_read_vs_estimate_pct": round((rows_read / ROWS_ESTIMATE - 1) * 100, 3),
        "rows_read_within_1pct": bool(abs(rows_read / ROWS_ESTIMATE - 1) <= 0.01),
        "manifest_chunks": len(chunk_list),
        "manifest_rows_read_sum_matches": bool(sum(c["rows_read"] for c in chunk_list) == rows_read),
        "manifest_rows_kept_sum_matches": bool(sum(c["rows_kept"] for c in chunk_list) == run["rows_kept"]),
        "final_rows": int(len(df)),
        "final_rows_match_consolidation": bool(len(df) == run["consolidation"]["rows_final"]),
        "date_min": int(df.date.min()), "date_max": int(df.date.max()),
        "all_dates_in_window": bool(df.date.between(DATE_MIN, DATE_MAX).all()),
        "all_msno_in_sample": bool(df.msno.isin(ids).all()),
        "msno_date_duplicates": int(df.duplicated(["msno", "date"]).sum()),
        "users_with_logs": int(users_with_logs),
        "sample_users": len(ids),
        "share_sample_users_with_logs": round(users_with_logs / len(ids), 4),
        "kept_over_in_window": round(run["rows_kept"] / run["rows_in_window"], 5),
        "in_window_over_read": round(run["rows_in_window"] / rows_read, 5),
        "secs_flag_counts": {int(k): int(v) for k, v in df.secs_flag.value_counts().sort_index().items()},
        "secs_nan_share": round(float(df.total_secs.isna().mean()), 8),
        "secs_capped_share": round(float((df.secs_flag == 2).mean()), 8),
        "exact_duplicates_removed": run["consolidation"]["exact_duplicates_removed"],
        "conflicting_msno_date_rows": run["consolidation"]["conflicting_msno_date_rows"],
        "negative_counts": int((df[["num_25", "num_50", "num_75", "num_985", "num_100", "num_unq"]] < 0).sum().sum()),
        "rows_per_user_quantiles": {str(q): float(v) for q, v in
                                    df.groupby("msno").size().quantile([0.1, 0.5, 0.9, 0.99]).items()},
        "offset_reference_rows": int(len(ref)),
        "max_month_share_abs_diff_pp": round(float(cmp.abs_diff_pp.max()), 3),
        "month_share_comparison": {str(k): {c: round(float(v), 5) for c, v in r.items()}
                                   for k, r in cmp.iterrows()},
    }
    out = AUDIT_DIR / "kkbox_user_logs_validation.json"
    out.write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
