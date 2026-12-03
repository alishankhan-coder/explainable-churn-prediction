# Splits, cohorts and churn labels

This summary is taken from the dissertation (Sections 3.2–3.3 and 4.2, Tables 3.1, 4.2 and 4.3) and the code named in each section. The full detail is in the reports listed at the end.

## 1. IBM Telco: customer-level stratified split

| Part | Rows | How it is made |
|---|---:|---|
| Train | 4,507 | Stratified 80/20 split of the pre-existing training file, 64% of all customers (`VAL_SIZE = 0.20`, `SEED = 42` in `src/telco_corrected/config.py`) |
| Validation | 1,127 | 16% of all customers |
| Test | 1,409 (374 churners) | The pre-existing held-out file (20%), reproduced exactly with customer IDs by `src/telco_corrected/data.py` |

- **Tuning:** stratified 5-fold cross-validation on the training split, with 30 Optuna trials per model, variant and strategy.
- **Final models:** refitted on train + validation (5,634 rows) with frozen settings, then scored **once** on the test set. The `run_test --stage test` guard refuses a second run.
- **Leakage controls:**
  - customer IDs are disjoint across splits (tested);
  - all preprocessing is fitted inside the training folds;
  - thresholds and calibrators come from training-only out-of-fold predictions.

**Label:** the supplied `Churn` column (Yes = 1). How it was defined is not documented by the source.

## 2. KKBox: time-ordered monthly cohorts with a reconstructed 30-day label (R30)

### 2.1 Label definition (dissertation Table 4.2; code `src/data/kkbox_labels.py`)

| Element | Definition |
|---|---|
| Cohort M | Users whose last expiry (from the last transaction in month M−1) falls in calendar month M |
| Prediction cutoff T | Last day of month M−1. History up to and including T is used |
| Outcome window | (T, min(last expiry + 29 days, data end)] |
| Reference expiry | The last expiry, moved earlier by any cancellation before the first renewal |
| Target | `is_churn = 0` if renewal date − reference expiry < 30 days. Day 29 counts as retained; day 30 counts as churn |
| Maturity | A label is final only if the data cover reference expiry + 29 days. Immature records are never labelled "retained" |

The reconstruction agrees 98.77% with the official competition labels. The differences, and the right-censoring correction for February (6.86% → 3.50%), are disclosed in dissertation Section 4.2.3 and in `kkbox_target_report.md`. Sensitivity variant D compares against the official labels (`outputs/metrics/kkbox/sensitivity/D_official_labels/`).

### 2.2 Cohorts and roles (dissertation Table 4.3; code `src/kkbox_model/config.py`, `COHORTS`)

| Cohort | Role | Users | Churn rate |
|---|---|---:|---:|
| Aug 2016 | tuning | 77,678 | 3.64% |
| Sep 2016 | tuning | 82,383 | 5.88% |
| Oct 2016 | tuning | 81,223 | 3.21% |
| Nov 2016 | refit only | 87,027 | 8.71% |
| Dec 2016 | validation | 85,784 | 7.60% |
| Jan 2017 | gap (not used) | — | — |
| Feb 2017 | test (scored once) | 85,663 (3,001 churners) | 3.50% |

**Tuning:** `StratifiedGroupKFold(3)` on Aug–Oct, grouped by user, so that no user appears in both training and validation folds.

**Final models:** refitted on Aug–Dec 2016 with frozen settings, then scored once on February 2017. The `kkbox_model.run test` guard refuses to re-score.

**Users** are a deterministic 10% hash-based sample (`src/data/kkbox_sampling.py`). The 30.5 GB `user_logs.csv` is streamed and filtered to that sample (`src/data/kkbox_stream.py`), and is never loaded whole.

**Leakage controls:** features use only data dated ≤ T, and labels use only the outcome window after T. Ten automated checks, L1–L10, are in `src/features/kkbox_features.py` and `tests/test_kkbox_features.py` (dissertation Section 4.2.5).

## 3. Explanation and counterfactual samples (dissertation Sections 3.6–3.7)

| Sample | Telco | KKBox |
|---|---|---|
| SHAP | All 1,409 test customers | 1,315 February users: the union of 600 seen + 600 unseen users and the 120-user common set (5 in both) |
| LIME and local comparison ("common set") | 100 test customers, stratified on the test label (27 churners) | 120 users, 30 in each seen/unseen × churn/stay cell (stratified on the test label) |
| Counterfactuals | 100 customers: 35 eligible common-set customers plus 65 drawn at random, stratified by InternetService × payment group | 100 users: 24 eligible common-set users plus 76 drawn at random, stratified by seen/unseen × current set-up |

The sample designs are saved before any result: `outputs/xai/telco/design.json`, `outputs/xai/kkbox/design.json`, `outputs/cf/telco/design.json` and `outputs/cf/kkbox/design.json` (the KKBox `sample_manifest.csv`, which lists user ids, is not in the public repository).

## 4. Detailed reports (in `outputs/reports/`)

- `telco_dataset_audit.md`, `telco_corrected_validation_report.md`, `telco_corrected_test_report.md`
- `kkbox_dataset_audit.md`, `kkbox_streaming_plan.md`, `kkbox_log_pass_report.md`, `kkbox_target_report.md`, `kkbox_feature_report.md`, `kkbox_modelling_report.md`
