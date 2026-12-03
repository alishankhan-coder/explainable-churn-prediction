# KKBox full user-log pass: report

- **Date:** 2026-11-11
- **Status:** ✅ complete, exit code 0. Work has stopped here, as instructed. The target module, features, modelling and XAI have not been started.
- **Command:** `python -u -m src.data.build_kkbox_logs --confirm-full`
- **Logs:**
  - run: `outputs/reports/run_logs/kkbox_user_logs_full_run.log`
  - post-run validation: `outputs/reports/run_logs/kkbox_user_logs_validation.log`
  - validation results: `outputs/reports/audit_data/kkbox_user_logs_validation.json`

## 1. Execution summary

| | Value |
|---|---|
| Rows read | **392,106,543**, 0.03% above the byte-length estimate of 392.0 M |
| Rows inside the date window (2016-02-01 to 2017-01-31, all users) | 199,593,870 (50.9%) |
| Rows kept (window and 10% sample users) | **19,484,221** (9.76% of in-window rows); the estimate was 18–20 M |
| Users with ≥ 1 log row | 151,807 of 242,350 sampled users (62.6%); see §3.3 |
| Chunks | 79 × 5 M rows; the per-chunk manifest sums match the totals |
| Resume needed | **No**. The pass ran once without interruption |
| Warnings and errors | none (exit 0; no warning or error lines in the log) |

## 2. Resource usage

| Resource | Estimate | **Actual** |
|---|---|---|
| Filter time | 8–10 min | **6.3 min** (376.5 s) |
| Total time, including consolidation | ≤ 20 min | **7.2 min** (432.2 s) |
| Peak RAM (process RSS, sampled every 0.5 s) | ≈ 5 GB | **4.91 GB** (machine has 15.8 GB) |
| Part files | ≈ 0.55 GB | 549.4 MB (79 files) |
| Final parquet | ≈ 0.4 GB | **246.4 MB** |
| Free disk on D: before the run | — | 145 GB |

## 3. Data quality and validation results

### 3.1 Automatic checks

All checks pass:

| Check | Result |
|---|---|
| Rows read within ±1% of the estimate | ✅ (+0.027%) |
| Manifest per-chunk sums equal the reported totals (read and kept) | ✅ |
| Final row count equals the consolidation statistics | ✅ |
| Every date is between 20160201 and 20170131 | ✅ (min 20160201, max 20170131) |
| Every `msno` is in the 10% md5 sample | ✅ |
| (`msno`, `date`) duplicates in the output | ✅ 0 |
| Exact duplicate rows removed / conflicting same-day rows merged | 0 / 0 |
| Negative play counts | 0 |
| `total_secs` < 0 set to NaN (flag 1) | 23 rows (0.0001%) |
| `total_secs` > 86,400 capped (flag 2) | 4,320 rows (0.022%) |
| Kept rows by month vs a systematic byte-offset sample of the raw file (143,587 rows, all users) | largest gap 0.29 percentage points across the 12 months |
| Unit tests after the run | 30/30 pass |

### 3.2 Integrity

- **Raw `user_logs.csv`:** same size (30,514,081,415 B) and same 2017-09-15 timestamp before and after the run; it was only read.
- **Telco files:** the MD5 checksums of the processed Telco files and the legacy metrics are unchanged, and all six legacy `.joblib` models are present.
- **Sampling inputs:** `kkbox_sample_users.parquet` and `kkbox_transactions_sample.parquet` are unchanged (MD5 checked against a pre-run snapshot).
- **Git:** no commit or push was made, and the 82 staged files were not altered. New files are untracked.

### 3.3 Deviation from the estimate: users with logs

The estimate was 200–230k sampled users with logs; the actual count is 151,807.

- **Cause:** the estimate was extrapolated from the first 5% of the file. It was wrong; the data are not faulty.
- **Evidence:**
  - 54,700 sampled users (22.6%) made their last transaction **before 2016-02-01**, and only 5,007 of those have log rows in the window.
  - Among users with a v1 transaction inside the window, **80.2%** have logs.
- **Consequence for features:** about 20% of active users will have no log rows, which matches the coverage pattern already seen in the audit. The planned `has_logs_180` indicator, with zero-filled log aggregates, is therefore necessary. It is an observed characteristic of the data, not a pipeline fault.

## 4. Transaction source methodology (decision of 2026-11-11)

### 4.1 Setup

- **Primary source:** `transactions.csv` (v1).
- **Sensitivity analysis:** v1 plus the eligible `transactions_v2.csv` rows, with the prediction cutoffs applied in the same way.
- **Kept separate:** the two sources are not silently merged. The existing `kkbox_transactions_sample.parquet` already identifies both reproducibly, so no rebuild was needed:
  - **v1 (primary):** `source == "v1"`, 2,151,012 rows. This is exactly the sampled v1 file after exact-duplicate removal.
  - **v1 + v2 (sensitivity):** all rows, 2,294,210. This adds the 143,198 sampled v2 rows that are not in v1. When a row appeared in both files it was tagged v1.
- **Documented limitation:** a transaction's date does not prove that the row was available at that date. The v2 rows dated before March 2017 have undocumented provenance, so v2-based history counts only as a sensitivity analysis.

### 4.2 Finding that needs a decision: v1 does not cover the test cohort's outcome window

`transactions.csv` ends on **2017-02-28**. R30 labels need transactions up to the reference expiry + 29 days. Comparing labels built from v1 only with labels built from v1 + v2 on the 10% sample (`audit_data/kkbox_txn_source_cohort_diagnostic.csv`):

| Cohort (role) | Users, v1 / union | R30 churn, v1 only | R30 churn, v1 + v2 | Labels that disagree |
|---|---|---|---|---|
| Aug 2016 (train) | 77,678 / 77,672 | 3.77% | 3.63% | 101 |
| Sep 2016 (train) | 82,383 / 82,371 | 6.08% | 5.86% | 172 |
| Oct 2016 (train) | 81,223 / 81,208 | 3.49% | 3.20% | 221 |
| Dec 2016 (validation) | 85,784 / 85,771 | 7.95% | 7.59% | 301 |
| Jan 2017 (unused gap) | 84,498 / 84,466 | 4.60% | 4.03% | 452 |
| **Feb 2017 (test)** | 85,663 / 85,628 | **6.86%** | **3.47%** | **2,866** |

What this shows:
- With v1 alone, the Feb-2017 test cohort is effectively **right-censored**. Renewals made in March 2017 appear only in v2, so users who did renew would be labelled as churners.
- The audit's censoring flag does not catch this, because it assumes data run to 2017-03-31.
- Earlier cohorts change by 0.1–0.4 percentage points.

Nothing has been changed yet. The options are:
- **(A) Recommended:** features from v1 only, with history ≤ T, as decided. Outcomes (after T) from v1 + v2, since v2 is the only source covering March 2017, and the outcome is not a model input, so this introduces no feature leakage. The sensitivity analysis then uses v1 + v2 for both features and outcomes.
- **(B)** v1 only for both features and outcomes. The test cohort would then have to move to Jan 2017 (validation Nov 2016, with the 2-month gap), and Jan's labels still shift by 452 users.
- **(C)** v1 only, with every v1 cohort's maturity re-checked against DATA_END = 2017-02-28. That makes Feb 2017 immature and excludes it, which is the same as (B).

## 5. Output files created

| File | Size | Tracked by Git? |
|---|---|---|
| `data/samples/kkbox_user_logs_sample.parquet` (19,484,221 rows, sorted by `msno`, `date`, with `secs_flag`) | 246.4 MB | no (ignored) |
| `data/samples/kkbox_user_logs_parts/part-00000…00078.parquet`, `manifest.json`, `run_report.json` | 549.4 MB | no (ignored) |
| `outputs/reports/run_logs/kkbox_user_logs_full_run.log`, `kkbox_user_logs_validation.log`, `pre_run_sample_md5.txt` | small | untracked, not committed |
| `outputs/reports/audit_data/kkbox_user_logs_validation.json`, `kkbox_txn_source_cohort_diagnostic.csv` | small | untracked, not committed |
| `src/data/validate_kkbox_logs.py` (read-only post-run validation) | — | untracked, not committed |
| This report | — | untracked, not committed |

The part files duplicate the final parquet, and the final parquet is all that later stages need. Deleting them would free 0.55 GB, but this has **not** been done; it is left as a project decision.

## 6. Deviations from the approved plan

1. **Users with logs:** 151,807 against an estimated 200–230k (§3.3). The cause was the estimate; the data are not faulty.
2. **Runtime and size** were better than estimated (7.2 min, 246 MB final parquet).
3. **Transaction methodology changed by decision:** v1 is primary, where the earlier proposal was the union. This exposed the outcome-coverage issue in §4.2, which needs a decision before the target module is built.
4. **Two small diagnostics ran after the pass:** the log-coverage check and the v1 vs union cohort comparison. Both are read-only, run on the 10% sample in seconds, and build no target or feature tables.

## 7. Recommended next implementation step

1. Decide on §4.2 (recommended: **A**).
2. Then do Step 3, the KKBox target module (`src/data/kkbox_labels.py`), promoting the tested `label_cohort`:
   - `transaction_source` as an explicit parameter;
   - `DATA_END` derived from the outcome source;
   - the tests already requested (renew, no renew, renew on expiry, renew within 30 days, incomplete follow-up, duplicate transactions, boundary dates, official vs reconstructed disagreements);
   - a test that the v1-only labels for Feb 2017 are flagged as censored.
3. Step 4, the feature table and leakage test, follows only after Step 3 is approved.
