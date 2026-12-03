# KKBox feature table (Step 4): report

- **Date:** 2026-11-11
- **Status:** ✅ complete. Work has stopped here, as instructed. No model has been trained or tuned, Telco modelling has not started, and no SHAP, LIME or DiCE work has been done.
- **Builder:** `python -m src.features.build_kkbox_features` (≈ 7 min; log in `outputs/reports/run_logs/kkbox_feature_build.log`, exit 0, no warnings).

## 1. Files created and modified

| File | Status | Content |
|---|---|---|
| `src/features/kkbox_features.py` | **new** | transaction and member aggregation, the feature dictionary (single source of truth), fixed schema, `model_inputs()`, `check_feature_table()` |
| `src/features/build_kkbox_features.py` | **new** | builder, real-data leakage checks, quality tables, model-ready tables |
| `tests/test_kkbox_features.py` | **new** | 18 tests: a hand calculation, window and clip boundaries, and leakage checks L1–L10 |
| `src/features/kkbox_log_features.py` | **modified** (1 line) | rows are now sorted (`msno`, `date`, `total_secs`) before summing, so the floating-point sums are bit-for-bit reproducible; values change by < 1.4e-9 s. Its 11 existing tests still pass |
| `data/samples/kkbox_features.parquet` | **new** (git-ignored) | 499,758 rows: IDs (`msno`, `cohort`, `cutoff`), `role` and 53 features. **No labels** |
| `data/samples/kkbox_model_primary.parquet` | **new** (git-ignored) | the features plus the primary `is_churn`; 6 cohorts, 499,758 rows |
| `data/samples/kkbox_model_original_only.parquet` | **new** (git-ignored) | the features plus original-only `is_churn`; Aug–Dec 2016, 414,095 rows |
| `outputs/reports/kkbox_feature_dictionary.csv` | **new** | 53 entries: name, group, definition, source, window, cutoff, type, missing-value handling, valid range |
| `outputs/metrics/kkbox_feature_quality.csv` | **new** | per feature: missing %, cardinality, quantiles, zero share, dominant-value share, zero- and near-zero-variance flags |
| `outputs/metrics/kkbox_feature_quality_by_cohort.csv`, `kkbox_feature_categorical_levels.csv`, `kkbox_feature_drift_train_test.csv`, `kkbox_feature_table_summary.csv` | **new** | per-cohort missingness and medians; categorical levels; descriptive train-vs-test drift; row and churn counts |
| `outputs/reports/audit_data/kkbox_feature_build.json` | **new** | all leakage-check results, per-cohort source dates, user overlap between roles |
| this report; `progress_log.md`; `phase_1_implementation_plan.md` (§C); `README.md` | updated | — |

- **Unchanged:** the target module and its labels, the log-pass outputs, all 79 part files, the six legacy models, and the Telco processed files and metrics (MD5 checksums OK).
- **Git:** no commits; the 82 staged files are untouched.

## 2. Feature list and dictionary

There are **53 features**: 30 transaction, 19 listening-log and 4 member features. By type, 46 are numeric, 4 binary and 3 categorical.

**Notation:**
- T = the cohort's prediction cutoff (the last day of month M−1, inclusive).
- A window (T−w d, T] contains rows with 0 ≤ (T − date) < w days.
- **Transaction source:** original `transactions.csv` (v1) only, rows dated ≤ T.
- **Log source:** the sampled, cleaned `user_logs.csv` (≤ T).
- **Member source:** the `members_v3.csv` snapshot.
- Gender and age (`bd`) are **excluded** (decision D1.4).

**One flagged change to the §C plan.** The "all-history" transaction features use a fixed **365-day lookback** instead: `txn_count_365`, `cancel_count_365`, `days_since_first_txn_365`, and the amounts, plans and lapses computed over 365 days.
- **Why:** v1 starts on 2015-01-01, so "all history" would cover 19 months for the Aug-2016 cohort but 25 months for Feb 2017. Counts would then drift with calendar position alone, which is a built-in difference between training and test.
- **What it affects:** feature windows only. Cohort dates and the target are unchanged.
- **Other differences from §C:**
  - `mean_list_price`, `mean_amount_paid` and `std_amount_paid` were added to meet the brief's "average payment, payment variability and plan-price" items;
  - `share_free_txn` and `last_discount` are kept as planned;
  - nothing else was added.

| # | Feature | Type | Window | Definition | Missing handling | Missing % |
|---|---|---|---|---|---|---|
| 1 | `txn_count_365` | numeric | (T-365d, T] | number of transactions (renewals and cancellations) | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 2 | `txn_count_180` | numeric | (T-180d, T] | number of transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 3 | `txn_count_90` | numeric | (T-90d, T] | number of transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 4 | `renewal_count_365` | numeric | (T-365d, T] | number of non-cancel transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 5 | `cancel_count_365` | numeric | (T-365d, T] | number of cancellation transactions (is_cancel = 1) | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 6 | `cancel_count_180` | numeric | (T-180d, T] | number of cancellation transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 7 | `days_since_last_txn` | numeric | (T-365d, T] | T - date of the most recent transaction (days) | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 8 | `days_since_first_txn_365` | numeric | (T-365d, T] | T - date of the earliest transaction inside the lookback (days); saturates at 364 | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 9 | `days_to_expiry` | numeric | (T-365d, T] | last_expire - T (days); expiry of the last transaction in official comparator order. Contractual date known when that transaction was made; equals the label module's last_expire | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 10 | `last_txn_is_cancel` | binary | (T-365d, T] | is_cancel of the last transaction (official comparator order) | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 11 | `last_is_auto_renew` | binary | (T-365d, T] | is_auto_renew of the last transaction | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 12 | `auto_renew_share` | numeric | (T-365d, T] | mean is_auto_renew over all transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 13 | `last_plan_days` | numeric | (T-365d, T] | payment_plan_days of the last transaction | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 14 | `mean_plan_days` | numeric | (T-365d, T] | mean payment_plan_days over non-cancel transactions | NaN if no non-cancel transactions | 0.00 |
| 15 | `last_list_price` | numeric | (T-365d, T] | plan_list_price of the last transaction | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 16 | `last_amount_paid` | numeric | (T-365d, T] | actual_amount_paid of the last transaction | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 17 | `mean_list_price` | numeric | (T-365d, T] | mean plan_list_price over non-cancel transactions | NaN if no non-cancel transactions | 0.00 |
| 18 | `mean_amount_paid` | numeric | (T-365d, T] | mean actual_amount_paid over non-cancel transactions | NaN if no non-cancel transactions | 0.00 |
| 19 | `std_amount_paid` | numeric | (T-365d, T] | population std (ddof=0) of actual_amount_paid over non-cancel transactions | NaN if no non-cancel transactions; 0 for a single one | 0.00 |
| 20 | `total_amount_paid` | numeric | (T-365d, T] | sum of actual_amount_paid over non-cancel transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 21 | `last_discount` | numeric | (T-365d, T] | plan_list_price - actual_amount_paid of the last transaction (negative = paid above list price) | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 22 | `mean_discount` | numeric | (T-365d, T] | mean (plan_list_price - actual_amount_paid) over non-cancel transactions | NaN if no non-cancel transactions | 0.00 |
| 23 | `share_free_txn` | numeric | (T-365d, T] | share of non-cancel transactions with actual_amount_paid = 0 | NaN if no non-cancel transactions | 0.00 |
| 24 | `subscription_days_total` | numeric | (T-365d, T] | sum of payment_plan_days over non-cancel transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 25 | `paid_per_plan_day` | numeric | (T-365d, T] | total_amount_paid / subscription_days_total | NaN if subscription_days_total = 0 | 0.00 |
| 26 | `n_payment_methods` | numeric | (T-365d, T] | distinct payment_method_id over all transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 27 | `n_distinct_plans` | numeric | (T-365d, T] | distinct (payment_plan_days, plan_list_price) over non-cancel transactions | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 28 | `prior_lapses` | numeric | (T-365d, T] | number of non-cancel transactions dated >= 30 days after the expiry of the preceding transaction (comparator order); both dates <= T | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 29 | `mean_renewal_gap` | numeric | (T-365d, T] | mean of (renewal date - preceding transaction's expiry) over non-cancel transactions that have a preceding transaction with a valid expiry; each gap clipped to [-90, 365] days first | NaN if no such pair | 5.61 |
| 30 | `last_payment_method` | categorical | (T-365d, T] | payment_method_id of the last transaction (code, unordered) | never missing (cohort users always have >= 1 v1 transaction in month M-1) | 0.00 |
| 31 | `active_days_30` | numeric | (T-30d, T] | distinct dates with a log row | 0 if no log row in window | 0.00 |
| 32 | `total_secs_30` | numeric | (T-30d, T] | sum of total_secs (negative -> NaN, >86,400 capped, NaN ignored) | 0 if no log row in window | 0.00 |
| 33 | `num_unq_30` | numeric | (T-30d, T] | sum of num_unq (daily distinct songs) | 0 if no log row in window | 0.00 |
| 34 | `num_songs_30` | numeric | (T-30d, T] | sum of num_25 + num_50 + num_75 + num_985 + num_100 | 0 if no log row in window | 0.00 |
| 35 | `active_days_90` | numeric | (T-90d, T] | distinct dates with a log row | 0 if no log row in window | 0.00 |
| 36 | `total_secs_90` | numeric | (T-90d, T] | sum of total_secs (negative -> NaN, >86,400 capped, NaN ignored) | 0 if no log row in window | 0.00 |
| 37 | `num_unq_90` | numeric | (T-90d, T] | sum of num_unq (daily distinct songs) | 0 if no log row in window | 0.00 |
| 38 | `num_songs_90` | numeric | (T-90d, T] | sum of num_25 + num_50 + num_75 + num_985 + num_100 | 0 if no log row in window | 0.00 |
| 39 | `active_days_180` | numeric | (T-180d, T] | distinct dates with a log row | 0 if no log row in window | 0.00 |
| 40 | `total_secs_180` | numeric | (T-180d, T] | sum of total_secs (negative -> NaN, >86,400 capped, NaN ignored) | 0 if no log row in window | 0.00 |
| 41 | `num_unq_180` | numeric | (T-180d, T] | sum of num_unq (daily distinct songs) | 0 if no log row in window | 0.00 |
| 42 | `num_songs_180` | numeric | (T-180d, T] | sum of num_25 + num_50 + num_75 + num_985 + num_100 | 0 if no log row in window | 0.00 |
| 43 | `completion_ratio_90` | numeric | (T-90d, T] | sum num_100 / sum of all num_* in window | NaN if no songs in window | 20.37 |
| 44 | `skip_ratio_90` | numeric | (T-90d, T] | sum num_25 / sum of all num_* in window | NaN if no songs in window | 20.37 |
| 45 | `secs_per_active_day_30` | numeric | (T-30d, T] | total_secs_30 / active_days_30 | NaN if active_days_30 = 0 | 24.08 |
| 46 | `listening_trend` | numeric | (T-60d, T] | total_secs in (T-30d, T] / (total_secs in (T-60d, T-30d] + 1) | 0 if no logs in (T-30d, T] | 0.00 |
| 47 | `days_since_last_listen` | numeric | (T-180d, T] | T - most recent log date (days) | NaN if no log row in window (see has_logs_180) | 18.20 |
| 48 | `active_months_180` | numeric | (T-180d, T] | distinct calendar months with a log row | 0 if no log row in window | 0.00 |
| 49 | `has_logs_180` | binary | (T-180d, T] | 1 if any log row in window; 0 cannot distinguish 'not listening' from 'not recorded' (about 20% of active users have no log rows at all) | never missing | 0.00 |
| 50 | `city` | categorical | static | city code (unordered); snapshot value, may post-date T | NaN if no member record | 12.94 |
| 51 | `registered_via` | categorical | static | registration channel code (unordered); snapshot value | NaN if no member record | 12.94 |
| 52 | `registration_tenure_days` | numeric | <= T | T - registration_init_time (days) | NaN if no member record, invalid date, or registration after T | 12.94 |
| 53 | `has_member_record` | binary | static | 1 if the user appears in members_v3 | never missing | 0.00 |

**Rules applied before modelling.** They are fixed and data-independent, so no statistic is fitted on any cohort:
- `total_secs` cleaning, inherited from the log pass;
- renewal gaps clipped to [−90, 365] days before averaging;
- a fixed dtype schema (float64; categorical codes as Int64).

**Left to the Step-5 pipeline**, fitted on training folds only: imputation, encoding of the categorical codes, scaling, and any transformation.

## 3. Row counts per cohort

| Cohort | Role | Cutoff T | Rows (= users) | Primary churn | Primary rate | Original-only churn (rate) |
|---|---|---|---|---|---|---|
| Aug 2016 | tuning-train | 2016-07-31 | 77,678 | 2,827 | 3.64% | 2,928 (3.77%) |
| Sep 2016 | tuning-train | 2016-08-31 | 82,383 | 4,840 | 5.88% | 5,012 (6.08%) |
| Oct 2016 | tuning-train | 2016-09-30 | 81,223 | 2,611 | 3.21% | 2,832 (3.49%) |
| Nov 2016 | refit only | 2016-10-31 | 87,027 | 7,583 | 8.71% | 7,872 (9.05%) |
| Dec 2016 | **validation** | 2016-11-30 | 85,784 | 6,523 | 7.60% | 6,824 (7.96%) |
| Feb 2017 | **test** | 2017-01-31 | 85,663 | 3,001 | 3.50% | — (not eligible under v1) |
| **Total** | | | **499,758** | 27,385 | | 414,095 rows (Aug–Dec) |

**Feature rows vs eligible target records:**
- The feature keys equal the primary label keys **exactly** for these six cohorts: 0 feature rows without a label and 0 labels without features.
- Exclusions are by design only:
  - Jan 2017 (84,498 labelled users) is the unused temporal gap;
  - Mar 2017 is not eligible (immature);
  - the users excluded as ambiguous in Step 3 are not in the label file, so they get no features.
- **Users:** 114,882 distinct users, of whom 91,108 appear in more than one cohort.

## 4. Missingness and data quality

**Missing values.** Every missing value is either declared or structural; none is unexpected.

| Feature(s) | Missing % | Reason |
|---|---|---|
| `completion_ratio_90`, `skip_ratio_90` | 20.37 | no songs in the 90 days before T |
| `secs_per_active_day_30` | 24.08 | no active day in the 30 days before T |
| `days_since_last_listen` | 18.20 | no log row in the 180-day window (`has_logs_180 = 0`) |
| `city`, `registered_via`, `registration_tenure_days` | 12.94 | no `members_v3` record (`has_member_record = 0`). Also 2 members registered after their cutoff, so their tenure is missing |
| `mean_renewal_gap` | 5.61 | no renewal with a preceding transaction inside the 365-day window |
| all other 44 features | 0.00 | — |

**Other checks:**
- **Duplicate (user, cohort) rows:** 0.
- **Range and type rules:** all respected: integer-valued counts, binaries in {0, 1}, ratios in [0, 1], `days_to_expiry` in 1–31, `days_since_last_txn` ≤ 30 (every cohort user has a transaction in month M−1).
- **Categorical cardinalities:**
  - `last_payment_method`: 23–24 levels per cohort; top level 41 (60–64%);
  - `city`: 21 levels; top level 1 (55–58%);
  - `registered_via`: 4–5 levels; top level 7 (58–62%).
  - **0 levels appear in validation or test that are absent from the tuning-train cohorts.**
- **Near-constant features:**
  - Dominant value ≥ 95%:
    - `last_txn_is_cancel` (99.56% zero);
    - `last_discount` (99.65% zero);
    - `last_plan_days` (97.78% = 30).
  - The caret-style rule (frequency ratio > 19 and < 10% unique values) flags 10 more:
    - `mean_plan_days`, `std_amount_paid`, `mean_discount`, `share_free_txn`;
    - the six `num_unq_*` / `num_songs_*` counts.
  - Those six counts are false positives: they have a mass at zero (users without logs) plus a continuous tail.
  - **No feature has zero variance, and none was dropped.** Feature selection is a Step-5 decision. A rare value can still carry strong signal: in the Phase-1 EDA, a cancellation as the last transaction meant 56% churn.
- **Drift between training and test** (descriptive only; no decision was taken from it):
  - the largest standardised mean difference is 0.22 (`subscription_days_total`, median 300 → 360 days);
  - transaction counts are about +1 per year;
  - all others are below 0.11.
- **Unexpected issues, documented and not changed:**
  1. **`listening_trend` is extremely heavy-tailed** (p99 ≈ 9.6e4, maximum ≈ 2.0e6). This happens because the planned definition adds only 1 second to the denominator: 5.7% of rows have no listening in the previous 30 days and get ratios above 1,000. The values are correct for the agreed definition, but the definition is badly scaled (see §8).
  2. **Log coverage:** about 18% of rows have no log in 180 days. `has_logs_180 = 0` cannot distinguish "not listening" from "not recorded"; about 20% of users with transactions have no log rows at all (log-pass report §3.3).
  3. **`members_v3` is a later snapshot**, so `city` and `registered_via` may have been updated after T. This is a residual risk; tenure is set to missing when registration is after T.

## 5. Leakage-test results

Every check passed both as **unit tests on synthetic data** (`tests/test_kkbox_features.py`) and as **assertions on the real build** (`kkbox_feature_build.json`). The build aborts and writes nothing if any check fails; that happened twice during development (§8).

| # | Check | Unit test | Real data (6 cohorts) |
|---|---|---|---|
| L1 | No transaction after T | adding v1 rows after T leaves the features identical | the maximum transaction date used equals T exactly for every cohort; rebuilding from an input with **all post-cutoff rows removed** gives identical features |
| L2 | No log record after T | adding logs after T leaves the features identical | the maximum log date used equals T for every cohort |
| L3 | No v2 transaction | adding pre-cutoff v2 rows leaves the features identical | sources used = `["v1"]` in every cohort; rebuilding with **all v2 rows removed** gives identical features |
| L4 | No target or provenance columns | the validator rejects `is_churn`, `renew_date`, `gap_days`, `eff_expire`, `label_status` | the feature columns equal the dictionary; forbidden-name scan passes; labels are joined only into the separate model tables, and provenance stays in the label files |
| L5 | IDs not model inputs | `model_inputs()` excludes `msno`, `cohort`, `cutoff` | ✓ |
| L6 | Cohort membership and cutoffs | wrong cutoff and missing keys are rejected; `days_to_expiry` agrees with the label module's `last_expire` | keys equal the label keys (0 / 0); `cutoff == month_bounds(cohort)` for every row; the feature-side last expiry equals the label `last_expire` for **all 499,758 rows** |
| L7 | One row per user and cohort | duplicate users in the input collapse; duplicate rows are rejected | 0 duplicates |
| L8 | Reproducible | 3 shuffled rebuilds are identical; fixed schema across cohorts | Aug-2016 and Feb-2017 rebuilds from shuffled transactions, logs, members and user order are **bit-for-bit identical** |
| L9 | Consistent missing-value and outlier handling | NaN in a never-missing feature, or a ratio > 1, is rejected | all declared missing-value and range rules hold |
| L10 | No target in preprocessing | no builder has a label, `y` or target parameter; a user's features don't change when other users are added | builders receive only `msno` lists, and the table contains no fitted statistics |

**Tests overall: 76/76 pass:** 58 earlier and 18 new, run with pandas FutureWarnings treated as errors.

## 6. No v2 records in predictive features

- Transaction features read only `kkbox_labels.feature_history()` (v1, ≤ T).
- The real-data perturbation check (L3) proves zero influence: each cohort's transaction features are identical with and without the 143,198 v2 rows in the input.
- Member and log features don't use transactions at all.
- v2 enters the project **only** through the primary labels' outcome window, which is after T.

## 7. Labels and feature cutoffs are aligned

For every cohort:
- the features use only data ≤ T;
- the target's outcome window starts strictly after T;
- the cohort is defined by the same v1 history (`last_expire` matches row for row).

The cutoffs are:

| Cohort | T (features ≤) | Outcome window |
|---|---|---|
| Aug 2016 | 2016-07-31 | (2016-07-31, last_expire + 29 d], ending ≤ 2016-09-29 |
| Sep 2016 | 2016-08-31 | ending ≤ 2016-10-29 |
| Oct 2016 | 2016-09-30 | ending ≤ 2016-11-29 |
| Nov 2016 | 2016-10-31 | ending ≤ 2016-12-29 |
| Dec 2016 | 2016-11-30 | ending ≤ 2017-01-29 |
| Feb 2017 | 2017-01-31 | ending ≤ 2017-03-29 |

## 8. Proposed temporal and grouped validation strategy (for approval in Step 5)

**Temporal roles** (the `role` column):
- **Tuning:** Aug–Oct 2016.
- **Validation:** Dec 2016.
- **Final refit:** Aug–Dec 2016.
- **Test:** Feb 2017, used once. **Unchanged.**

**Why the maturity gap holds** (a training cohort's labels must be known at the evaluation cutoff):
- The Oct-2016 outcome window ends ≤ 2016-11-29, before the validation cutoff of 2016-11-30.
- The Dec-2016 outcome window ends ≤ 2017-01-29, before the test cutoff of 2017-01-31.
- **Nov 2016 is therefore excluded from tuning:** its outcome window runs to 2016-12-29, past the validation cutoff. It is used only in the final refit.

**Grouping:**
- Within tuning (Aug–Oct), cross-validation uses **`GroupKFold` with `groups = msno`**, so a user's rows never sit in both the training and validation folds.
- Users recur heavily: 91,108 of 114,882 users appear in more than one cohort.

**Same users across time:** 72,667 test users also appear in the tuning cohorts, and 76,183 in validation. This is inherent to temporal re-scoring of an existing customer base and is **not leakage**:
- their earlier labels were fully observed before the later cutoff;
- their later features use only data ≤ the later T.

It will be reported. As a robustness check, the proposal is to also report test metrics on the subset of test users who are new to the final refit, meaning not in any Aug–Dec 2016 cohort: 7,333 users. A further 12,996 are absent from the tuning cohorts alone.

**Other details:**
- Bootstraps for stability resample **users**.
- Imputation, encoding, scaling, SMOTE and class weights are fitted inside the training folds only.

**Sensitivity analysis (original-only labels):**
- It uses the common mature cohorts only: train on Aug–Oct original-only labels and validate on the Dec-2016 original-only labels.
- It is **never** mixed with primary labels in the primary experiment.
- Whether a cross-label check (original-only training, primary Feb test) is wanted is a separate decision for Step 5 (target report §6.1).

## 9. Unresolved methodological issues

1. **`listening_trend` definition** (§4, issue 1). Options for Step 5:
   - (a) keep it as is and apply `log1p` inside the pipeline;
   - (b) redefine it as the bounded share secs₃₀ / (secs₃₀ + secs₃₀₋₆₀).
   Either changes the agreed §C definition, so it needs approval. Tree models are unaffected either way.
2. **Correlated feature groups:** `txn_count_*` vs `renewal_count_365`, the log windows 30 ⊂ 90 ⊂ 180, and `num_unq` vs `num_songs` vs `total_secs`. This is expected to lower the stability and agreement of attributions. It is a known property for the XAI analysis, not something fixed here; a grouped-feature attribution analysis could be considered in Phase 4.
3. **Billing-state dominance:** `last_is_auto_renew`, `last_txn_is_cancel`, `days_to_expiry` and plan length are strong pre-cutoff signals (Phase-1 EDA). Explanations may be dominated by contract mechanics rather than engagement, which matters for the "actionability" research question.
4. **Snapshot member attributes** (`city`, `registered_via`): residual risk of post-T updates. Proposal: a Step-5 ablation without the member features.
5. **Log non-coverage:** about 20% of active users have no log rows at all, which `has_logs_180 = 0` mixes with genuinely inactive users.
6. **Mutable vs immutable features for DiCE** (Phase 6). Proposed immutable features: `registration_tenure_days`, `city`, `registered_via`, `has_member_record`, and all historical counts and recency features. Actionable candidates: `last_is_auto_renew`, the plan, price and discount features, and the payment method. To be fixed before Phase 6.
7. **Development notes:** the build aborted twice before succeeding, each time because a guard worked as designed. First, sums of `total_secs` depended on row order at the 1e-9 level; second, column dtypes differed between cohorts. Both were fixed (sorted aggregation, fixed schema) and are now covered by tests.

## 10. Next step (awaiting approval)

Step 5: corrected Telco modelling (validation split, Optuna, imbalance comparison, calibration, corrected profit). KKBox modelling would follow on these tables. No training has been started.

## 11. Decisions from the Step-4 review (approved 2026-11-11)

These are recorded only; the feature tables were **not** rebuilt or modified.

| ID | Decision | Applies in |
|---|---|---|
| D4.1 | Keep all **53 candidate features** | KKBox modelling |
| D4.2 | Keep the fixed **365-day transaction lookback** | — (already implemented) |
| D4.3 | **Grouped cross-validation by user** (`GroupKFold`, groups = `msno`); bootstraps resample users | KKBox tuning and stability |
| D4.4 | Compare the original `listening_trend` with a **`log1p`-transformed** version (transform applied inside the model pipeline) | KKBox modelling |
| D4.5 | **Primary KKBox model excludes the 4 member features** (`city`, `registered_via`, `registration_tenure_days`, `has_member_record`) until their availability at the cutoff is established. Primary model: 49 features | KKBox modelling |
| D4.6 | Keep a separate **sensitivity variant with the member features** (53 features) | KKBox modelling |
| D4.7 | **Missing log records do not necessarily mean zero listening.** `has_logs_180 = 0` mixes inactivity with non-recording (≈ 20% of users with transactions have no log rows), so results must not interpret it as "inactive" | reporting and explanations |
| D4.8 | **Keep correlated feature groups** (overlapping log windows, play counts vs seconds, transaction counts) for the explanation-stability experiments | Phases 4–5 |
| D4.9 | **Define DiCE mutability constraints before** any counterfactual experiment (draft list in §9.6) | Phase 6 |
