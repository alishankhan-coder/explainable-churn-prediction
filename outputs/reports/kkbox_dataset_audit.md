# KKBox Churn Prediction Challenge — Dataset Audit

- **Date:** 2026-11-11
- **Scripts (read-only):**
  - `python -u -m src.audit.kkbox_audit`, which ran for 610 s
  - `python -m src.audit.kkbox_label_gap_diagnostics`
- **Machine output:** `outputs/reports/audit_data/`:
  - `kkbox_audit.json`
  - `kkbox_cohort_feasibility.csv`
  - `kkbox_user_coverage_matrix.csv`
  - `kkbox_label_gap_diagnostics.json`
  - logs: `kkbox_audit.log`, and `kkbox_audit_run1_failed.log` from the first run
- **Raw data location:** `../kkbox-churn-prediction-challenge/`. Nothing in it was modified.

Note on the first run: it failed because of a bug in the audit's sampling code, not the data. The first byte-offset sample re-read the header as a data row. This was fixed and fully re-run; all 300 sampled blocks of `user_logs.csv` parse cleanly.

## 1. File inventory

| Key | Path (relative to KKBox root) | Bytes | Rows (excl. header) | Row-count method |
|---|---|---|---|---|
| train | `train.csv/train.csv` | 46,667,771 | 992,931 | exact |
| train_v2 | `train_v2.csv/data/churn_comp_refresh/train_v2.csv` | 45,635,134 | 970,960 | exact |
| sample_submission_zero | `sample_submission_zero.csv/sample_submission_zero.csv` | 45,635,134 | 970,960 | exact |
| sample_submission_v2 | `sample_submission_v2.csv/data/churn_comp_refresh/sample_submission_v2.csv` | 42,651,151 | 907,471 | exact |
| members_v3 | `members_v3.csv/members_v3.csv` | 427,921,437 | 6,769,473 | exact |
| transactions | `transactions.csv/transactions.csv` | 1,729,298,376 | 21,547,746 | exact (chunked) |
| transactions_v2 | `transactions_v2.csv/data/churn_comp_refresh/transactions_v2.csv` | 115,394,513 | 1,431,009 | exact (chunked) |
| user_logs | `user_logs.csv/user_logs.csv` | 30,514,081,415 | **≈ 392.0 M** | estimated: bytes ÷ mean line length (77.83 B, from 300k sampled lines) |
| user_logs_v2 | `user_logs_v2.csv/data/churn_comp_refresh/user_logs_v2.csv` | 1,431,465,728 | 18,396,362 | exact (chunked) |
| labeller | `WSDMChurnLabeller.scala` | 7,050 | — | — |

**Completeness:**
- Every extracted size equals the uncompressed size recorded in its `.7z` header inside the original zip.
- Every file ends with a newline, and its final line has the correct number of fields.

**user_logs.csv was never loaded.** It was inspected only through:
- its header and last 4 KB;
- 300 evenly spaced byte-offset samples of 1,000 lines each;
- a timed 10 M-row streaming read, which took 4.1 s. A parse-only full pass is estimated at ≈ 2.7 min; filtering and aggregation will take longer (≈ 10–25 min estimated, not measured).

## 2. Schemas and data types

| File | Columns (dtype) | Primary key |
|---|---|---|
| train / train_v2 / sample_* | `msno` (str), `is_churn` (int 0/1) | `msno` (0 duplicates in each) |
| members_v3 | `msno` str, `city` int (21 levels), `bd` int (age), `gender` str/NaN, `registered_via` int (18 levels), `registration_init_time` int yyyymmdd | `msno` (0 duplicates) |
| transactions(_v2) | `msno` str, `payment_method_id` int (1–41), `payment_plan_days` int (0–450), `plan_list_price` int (0–2000), `actual_amount_paid` int (0–2000), `is_auto_renew` 0/1, `transaction_date` int yyyymmdd, `membership_expire_date` int yyyymmdd, `is_cancel` 0/1 | none (event log; 3,339 exact duplicate rows in v1, 0 in v2) |
| user_logs(_v2) | `msno` str, `date` int yyyymmdd, `num_25`, `num_50`, `num_75`, `num_985`, `num_100` (songs played to <25%, 25–50%, 50–75%, 75–98.5%, >98.5% of length), `num_unq` (unique songs) int, `total_secs` float | (`msno`, `date`): 0 duplicates in v2 (exact) and in the v1 sample |

**Relationships.** Every file joins on `msno`.

Coverage of the label populations in other files (share of row-set found in column-set; full matrix in `kkbox_user_coverage_matrix.csv`):

| Population | in members | in transactions v1 | in transactions v2 | in user_logs_v2 |
|---|---|---|---|---|
| train (Feb cohort) | 88.3% | 100% | 94.4% | 74.5% |
| train_v2 (Mar cohort) | 88.7% | 99.7% | 96.2% | 77.7% |
| sample_submission_v2 (Apr cohort) | 87.6% | 96.3% | 100% | 77.2% |

The transaction and log files contain many users who are in no label file:
- transactions v1: 1.26 M of 2.36 M users;
- user_logs v1: about 46% of sampled users.

So the released data is **not** limited to the labelled population. That makes it possible to build labelled monthly cohorts ourselves.

## 3. Missing values and anomalies

No column in any file has NaN values, **except `members.gender`, which is 65.4% missing**.

| Issue | Magnitude | Handling proposal |
|---|---|---|
| `members.bd` (age) = 0 | 67.1% of members | set to missing outside 10–80; only 32.8% are plausible |
| `members.bd` range | −7168 … 2016 | as above |
| Labelled users with no members row | 11–12% | add a `has_member_record` flag; leave values missing |
| `members.registration_init_time` after 2017-01-31 | 317,963 rows | the table is a later snapshot (max 2017-04-29); compute tenure only if registration ≤ cutoff, otherwise missing |
| `transactions` with expiry < transaction date | 153,660 (v1), 5,106 (v2) | mostly cancellations. Keep, because the labeller relies on them |
| expiry date = 1970-01-01 | 1,776 (v1) | treat as invalid |
| `payment_plan_days = 0` | 870,124 (v1) | keep, with a flag |
| `plan_list_price = 0` | 1.50 M (v1) | promotional or free. Keep and build discount features |
| `actual_amount_paid > plan_list_price` | 857,422 (v1) | keep. The meaning is unclear and should be documented |
| expiry date after 2018 | 75,879 rows (v2), up to 2036 | multi-year prepaid plans. Legitimate if the transaction date ≤ cutoff |
| exact duplicate transaction rows | 3,339 (v1) | drop exact duplicates |
| `user_logs.total_secs < 0` | 0.016% of sampled v1 rows, minimum −9.22×10¹⁵ (int64 overflow); 0 in v2 | set to missing |
| `total_secs > 86,400` (more than one day of listening in a day) | 0.032% of v1 sample; 4,200 rows in v2 | cap at 86,400 |
| Ordering of user_logs.csv | grouped in short runs per user (mean 5.3 rows), **not sorted** by user or date | rules out reading it user by user; a single filtered pass is required |

## 4. Date coverage

| File | Date column | Range |
|---|---|---|
| transactions v1 | `transaction_date` | 2015-01-01 → **2017-02-28**. Monthly volume 0.57 M → 1.12 M, with no gaps |
| transactions v2 | `transaction_date` | 2015-01-01 → **2017-03-31**. 1.07 M rows in March 2017, plus 361,187 earlier rows, **none of which exactly duplicates a v1 row** |
| transactions | `membership_expire_date` | 1970-01-01 (invalid) → 2036-10-15 |
| user_logs v1 | `date` | 2015-01-01 → **2017-02-28** (sample). Every month from Jan 2015 to Feb 2017 is present at roughly even volume |
| user_logs v2 | `date` | 2017-03-01 → 2017-03-31, all 31 days (575k–609k rows per day) |
| members | `registration_init_time` | 2004-03-26 → 2017-04-29 |

## 5. The official labelling procedure (`WSDMChurnLabeller.scala`)

1. **History:** transactions dated 2017-01-01 to 2017-01-31 (`historyCutoff = 20170131`).
2. Sort each user's history with a custom comparator: transaction date, then plan signature, then renewals before cancellations. Take the **last** row's `membership_expire_date` as `last_expire`.
3. **Cohort:** users whose `last_expire` is between 2017-02-01 and 2017-02-28.
4. **Future:** all transactions after 2017-01-31 (the input file runs to 2017-03-31).
   - No future transaction: churn.
   - Otherwise, walk through the sorted future transactions. A cancellation whose expiry is earlier moves the reference expiry earlier. The first non-cancellation transaction defines `gap = transaction_date − reference expiry` in days.
   - **`gap < 30`: retained. `gap ≥ 30`: churn.**

**Comparison with the specification's definition** ("not renewing within 30 days of the subscription ending"):

| Aspect | Official procedure | Specification | Assessment |
|---|---|---|---|
| Churn rule | no new paid/renewal transaction within 30 days of expiry | same | **Equivalent** in substance |
| Who is labelled | users with a transaction in month M−1 whose resulting expiry falls in month M | not specified | the population definition is the official procedure's choice. It excludes users on long plans who made no transaction in M−1 |
| Cancellation | moves the reference expiry earlier | not specified | adopted, and documented |
| Prediction time | implicit: end of M−1 (end of the history window) | "use only information before the cutoff" | the competition supplied logs up to the end of M+1, which is **leakage** for this research. We will not do that |
| Label maturity | needs transactions up to reference expiry + 29 days | not specified | must be checked explicitly (§6) |

## 6. Can the target be reconstructed?

The Scala procedure was re-implemented in Python (`label_cohort` in `src/audit/kkbox_audit.py`). It has 10 unit tests in `tests/test_kkbox_label_logic.py` covering the comparator, the cancellation rule, the 29/30-day boundary and censoring, and all pass. The input was the union of v1 and v2 transactions, deduplicated: 8.53 M rows from 2016-08-01 onwards.

### 6.1 Reproducing the official February 2017 cohort (train.csv)

| Measure | Value |
|---|---|
| Official users | 992,931 (churn 6.39%) |
| Reconstructed users | 856,144 (churn **3.33%**) |
| Overlap | 856,085 = 99.99% of the reconstructed set, **86.2%** of the official set |
| Label agreement on the overlap | **98.77%** |
| Official 0 / reconstructed 1 | 168 |
| Official 1 / reconstructed 0 | **10,357** |
| Official users that could not be reconstructed | 136,846; official churn rate among them 18.1% |

Diagnostics (`kkbox_label_gap_diagnostics.json`):
- **The 10,357 one-sided disagreements.** 10,308 of them have a renewal transaction in February 2017, at a median of **1 day before** expiry (10th–90th percentile: −5 to 0 days). 89% of those renewal rows are in the *original* `transactions.csv`. Under the published rule these users are clearly retained, yet `train.csv` labels them as churners.
- **The 136,846 missing users.** 105,402 have January transactions, but their computed expiry falls in March (≈ 85k) or January (≈ 14k), not February. Another 31k have no January transaction in the released data.
- **Conclusion:** `train.csv` was not produced by the published script applied to the released transactions. It contains labels that are inconsistent with the released data, so its 6.39% churn rate is not reproducible. The cause cannot be determined from the local files. The existence of a "refresh" (`churn_comp_refresh`, v2) release is consistent with a data correction, but there is no documented source for that, so it should not be claimed as fact.

### 6.2 Monthly cohorts and label maturity

Release data end = 2017-03-31.

| Expiry month | Cohort size | Churn rate | Censored (outcome not yet observable) | Usable |
|---|---|---|---|---|
| Sep 2016 | 825,089 | 5.80% | 0 | ✔ |
| Oct 2016 | 814,166 | 3.24% | 0 | ✔ |
| Nov 2016 | 871,553 | 8.67% | 0 | ✔ |
| Dec 2016 | 858,982 | 7.66% | 0 | ✔ |
| Jan 2017 | 844,756 | 3.93% | 0 | ✔ |
| Feb 2017 | 856,144 | 3.33% | 0 | ✔ |
| Mar 2017 | 853,904 | 3.94% raw | **32,419 (3.8%)** | ✘ — maturity needs April 2017 transactions, which are not released |

- **`train_v2` (the March cohort) cannot be reconstructed reliably.** Labelling it needs transactions up to 29 April 2017. On the mature part of the overlap, agreement with the official labels is 97.8%, but it is unknowable for the censored users.
- Churn rates vary from 3.2% to 8.7% month to month. This indicates **seasonality or drift**, which matters for calibration in a time-based split.

**Answer: yes, a 30-day non-renewal target can be built reliably for the Sep 2016 to Feb 2017 cohorts.** It is deterministic, unit-tested and fully mature. It is *not* identical to the official labels, and that difference must be reported rather than hidden.

## 7. Leakage risks

| Risk | Where | Mitigation |
|---|---|---|
| Activity after the cutoff (competition style) | user_logs_v2 (March), and v1 logs after a cohort's cutoff | features use only rows dated ≤ cutoff T; `user_logs_v2` is not used for features |
| Future transactions | transactions after T, including transactions_v2 | used **only** to build labels |
| Renewals in the expiry month itself | transactions between T and expiry | belong to the label window. Never features |
| Future expiry information | `membership_expire_date` on transactions dated ≤ T | allowed, because it is known when the transaction happens. Only transactions dated ≤ T are used |
| Snapshot attributes | members_v3 (snapshot taken ≥ 2017-04-29) | treat city, registered_via, bd and gender as approximately static. Tenure is computed only if registration ≤ T. Documented as a residual risk |
| Same user in several cohorts | ~80–90% of users recur month to month | time-ordered splits. Within training, CV is **grouped by `msno`** |
| Label-window overlap | a training cohort whose outcomes are only known after the evaluation cutoff | enforce training expiry month ≤ evaluation expiry month − 2 (see the plan) |
| Population defined by the outcome | none: the cohort uses only M−1 transactions | OK |
| Deployment drift | the churn rate varies monthly | report calibration on the test month; no recalibration on the test set |

## 8. Unresolved questions

1. Which target should be primary: the reconstructed 30-day target (recommended), or the official `train.csv` labels as a secondary benchmark? This was a decision for the project (see the plan).
2. Whether gender and age (`bd`) should be used in the KKBox models. They are 65–67% missing and sensitive, and excluding them is recommended.
3. Why `train.csv` differs from the published procedure: unknown; reported as a limitation.
4. Meaning of `actual_amount_paid > plan_list_price` and of the payment method IDs: undocumented.
5. Exact row count of `user_logs.csv`: only estimated (≈ 392.0 M). It will be counted exactly during the Phase 2 filtering pass.
