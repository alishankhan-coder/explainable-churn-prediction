"""Runner for the KKBox user-log streaming filter.

Benchmark (bounded, safe):
    python -m src.data.build_kkbox_logs --benchmark-rows 20000000 --out <scratch dir>
Full run (30.5 GB, requires explicit confirmation flag):
    python -u -m src.data.build_kkbox_logs --confirm-full

Fixed parameters (documented in outputs/reports/kkbox_streaming_plan.md):
    DATE_MIN = 2016-02-01 (inclusive) - covers the 180-day window (T-180d, T] of the
               earliest cutoff T = 2016-07-31 (window starts 2016-02-02) with 1 day margin
    DATE_MAX = 2017-01-31 (inclusive) - the latest prediction cutoff (Feb-2017 test cohort)
    users    = deterministic 10% md5 sample (data/samples/kkbox_sample_users.parquet)
Peak RSS is sampled every 0.5 s with psutil.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import pandas as pd
import psutil

from src.data.kkbox_stream import consolidate, filter_logs
from src.utils.paths import KKBOX_FILES, SAMPLES_DIR

DATE_MIN, DATE_MAX = 20160201, 20170131
CHUNKSIZE = 5_000_000


class PeakRSS:
    def __init__(self):
        self.peak, self._stop, self.proc = 0, False, psutil.Process()

    def __enter__(self):
        def loop():
            while not self._stop:
                self.peak = max(self.peak, self.proc.memory_info().rss)
                time.sleep(0.5)
        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self.t.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-rows", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--confirm-full", action="store_true")
    a = ap.parse_args()
    if a.benchmark_rows is None and not a.confirm_full:
        ap.error("Full 30.5 GB processing requires --confirm-full (or use --benchmark-rows N).")
    out = a.out or SAMPLES_DIR / "kkbox_user_logs_parts"
    ids = set(pd.read_parquet(SAMPLES_DIR / "kkbox_sample_users.parquet").msno)
    src = KKBOX_FILES["user_logs"]
    t0 = time.time()
    with PeakRSS() as rss:
        m = filter_logs(src, ids, DATE_MIN, DATE_MAX, out, chunksize=CHUNKSIZE, max_rows=a.benchmark_rows)
        t_filter = time.time() - t0
        final = (out / "consolidated.parquet") if a.benchmark_rows else SAMPLES_DIR / "kkbox_user_logs_sample.parquet"
        _, stats = consolidate(out, final)
    parts_bytes = sum(p.stat().st_size for p in out.glob("part-*.parquet"))
    report = {"mode": "benchmark" if a.benchmark_rows else "full", "rows_read": m["totals"]["rows_read"],
              "rows_kept": m["totals"]["rows_kept"], "rows_in_window": m["totals"]["rows_in_window"],
              "filter_seconds": round(t_filter, 1), "total_seconds": round(time.time() - t0, 1),
              "peak_rss_gb": round(rss.peak / 1e9, 2), "parts_bytes": parts_bytes,
              "final_bytes": final.stat().st_size, "consolidation": stats,
              "cleaning": {k: m["totals"][k] for k in ("secs_negative_to_nan", "secs_capped")},
              "file_bytes": src.stat().st_size}
    (out / "run_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
