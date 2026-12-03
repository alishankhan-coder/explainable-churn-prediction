# KKBox user_logs.csv: streaming processing plan

- **Status:** ✅ **executed 2026-11-11** (approved). Actual results: `kkbox_log_pass_report.md`. The estimates below are kept as originally written.
- **Date:** 2026-11-11

## 1. What will run

```
python -u -m src.data.build_kkbox_logs --confirm-full
```

- Without `--confirm-full`, the script refuses to start.
- Code:
  - `src/data/build_kkbox_logs.py` (runner)
  - `src/data/kkbox_stream.py` (filter and consolidation)
- Tests: `tests/test_kkbox_stream.py`, 11 tests, all passing.

The script makes **one sequential pass** over `../kkbox-churn-prediction-challenge/user_logs.csv/user_logs.csv`, reading 5,000,000 rows per chunk with strict data types. For each chunk:

| Step | Rule |
|---|---|
| Date filter | `20160201 ≤ date ≤ 20170131`, **inclusive at both ends** |
| User filter | `msno` is in the deterministic 10% md5 sample (`data/samples/kkbox_sample_users.parquet`, 242,350 users) |
| Clean `total_secs` | values < 0 (int64 overflow) become NaN with `secs_flag = 1`; values > 86,400 are capped at 86,400 with `secs_flag = 2` |
| Write | `data/samples/kkbox_user_logs_parts/part-<chunk>.parquet`. Each file is written to a temporary name and then renamed, so a half-written file can't be mistaken for a finished one. The manifest is updated after every chunk |

The date window was chosen as follows:
- The earliest prediction cutoff is T = 2016-07-31 (the August 2016 training cohort). Its 180-day window is (T − 180 days, T], which is **2016-02-02 to 2016-07-31**. The filter starts on 2016-02-01, one day earlier, as a safety margin.
- The latest cutoff is **2017-01-31** (the February 2017 test cohort).
- Nothing after 2017-01-31 is kept. `user_logs_v2.csv` (March 2017) is not read at all.

**Consolidation** (`consolidate`) runs after the pass:
1. Exact duplicate rows are dropped. These can span chunk boundaries.
2. Rows with the same (`msno`, `date`) but *different* values are summed into one daily record and counted.
3. The output is sorted by (`msno`, `date`) and written to `data/samples/kkbox_user_logs_sample.parquet`.

## 2. Validation done before the full run

| Check | How | Result |
|---|---|---|
| Deterministic sampling | 9 unit tests: independent md5 recomputation, order and chunking invariance, nesting (5% ⊂ 10%), rate | pass. The real sample is 9.989% of 2,426,143 users |
| Chunk boundaries | same synthetic file with `chunksize` 4 vs 1000 (a boundary falls inside a duplicate pair) | identical output |
| Header not treated as a record | rows read = data lines; no `msno == "msno"` row; a header line *inside* a file raises `ValueError` | pass |
| Date filter | rows dated exactly on both boundaries are kept; rows one day outside are dropped | pass |
| Duplicate handling | exact duplicates removed once; conflicting same-day rows summed | pass |
| Cleaning | negative values become NaN and values above 86,400 are capped, each with its flag; valid rows are untouched | pass |
| Resume | a re-run reproduces the totals; changed parameters are refused | pass |
| Aggregation vs. hand calculation | `aggregate_log_windows` on a 9-row example, with boundaries at days 29/30, 89/90 and 179/180 | all 19 features match the hand-calculated values |
| Leakage guard | adding rows dated after the cutoff leaves the features unchanged | pass |
| Sample representativeness | cohort churn rates on the 10% sample vs the full-data audit | within ±0.15 percentage points; 9.97–10.00% of each cohort |

## 3. Bounded benchmark on the real file

The benchmark processed the first 20,000,000 rows (about 5.1% of the file) with the real sample and date window. Output went to the scratchpad and was deleted afterwards.

| Measure | Value |
|---|---|
| Rows read / inside the date window / kept | 20,000,000 / 10,180,076 / 993,776 (4.97%) |
| Filter time | 24.4 s (≈ 0.82 M rows/s, ≈ 64 MB/s) |
| Peak RAM (filter) | **1.27 GB** |
| Part-file size | 28.1 MB per ~1 M kept rows |
| Cleaning | 1 negative `total_secs` set to NaN, 210 values capped |
| Duplicates in this slice | 0 exact, 0 conflicting |
| Consolidation stress test (19.9 M rows; the 1 M-row benchmark output replicated 20×) | **5.0 GB peak RAM**, 60 s |

## 4. Expected requirements for the full run

| Resource | Estimate | Basis |
|---|---|---|
| Rows read | ≈ 392.0 M | byte-length estimate from the audit |
| Rows kept | **≈ 18–20 M**. Point estimate 18.8 M = 392 M × 47.9% (share of the systematic sample inside the window) × 10% | benchmark plus audit sample |
| Users with logs | ≈ 200–230k of the 242k sampled users | benchmark: 113k users in the first 5% of the file |
| Runtime | **≈ 8–10 min filter + ≈ 1 min consolidation**, with an upper bound of about 20 min if the disk is slower than in the benchmark (the first rows may have been in the OS cache) | 24.4 s per 20 M rows |
| Peak RAM | **≈ 5 GB** (consolidation); ≈ 1.3 GB during the pass. The machine has 15.8 GB | measured |
| Disk written (D:, 153 GB free) | ≈ 0.55 GB part files + ≈ 0.4 GB final parquet = **≈ 1 GB** | benchmark compression |
| Disk read | 30.5 GB, sequential, read once | — |
| Interrupt or crash | re-run the same command. Finished chunks are skipped, though they still have to be read and parsed to reach the next chunk | manifest |
| Raw data | read only; nothing is modified | — |

## 5. Checks after the run (automatic and reported)

1. `rows_read` within ±1% of the 392.0 M estimate. The exact count will be recorded.
2. Every kept date is between 20160201 and 20170131; every kept `msno` is in the sample; no (`msno`, `date`) duplicates remain.
3. Counts of cleaning flags and duplicates reported as shares of all rows.
4. Kept-row share by month compared with the systematic sample's monthly distribution.
5. A `run_report.json` is written, and the progress log is updated with the actual (not estimated) figures.

## 6. Open question before feature engineering

`transactions_v2.csv` contains **361,187 rows dated before March 2017 that do not appear in v1**. Of these, 128,916 are dated February 2017 and 32,871 January 2017. Their origin is undocumented: they could be late-recorded transactions or corrections.

Under the approved plan, rows dated ≤ T count as history, which **assumes they were available at the cutoff**. They don't affect the log pass. They do affect transaction features and cohort eligibility. Proposed handling, for decision:
- **(a) Primary:** use the v1 ∪ v2 union, as now. This is also what the official label reproduction needed.
- **(b) Sensitivity analysis:** rebuild the transaction features from v1 only, and report the change in validation metrics and in cohort membership.
