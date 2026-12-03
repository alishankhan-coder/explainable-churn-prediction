# KKBox target module (Step 3): report

- **Date:** 2026-11-11
- **Status:** ✅ complete. Work has stopped here, as instructed. Step 4 (feature table), Telco modelling, training and XAI have **not** been started.
- **Approved decision:** Option A. Predictive history comes from the original `transactions.csv` (v1) only; outcomes come from v1 plus eligible v2 records; an original-only label version is kept for sensitivity analysis.

## 1. Files created or modified

| File | Type | Notes |
|---|---|---|
| `src/data/kkbox_labels.py` | **new** | target module: configs, preparation, cohort labelling, maturity, provenance, `feature_history` guard |
| `src/data/build_kkbox_labels.py` | **new** | builds both label versions on the 10% sample and compares them |
| `tests/test_kkbox_labels.py` | **new** | 28 tests, covering the 12 required areas, exact boundaries and a regression check against the audit labeller |
| `data/samples/kkbox_labels_primary.parquet` | **new** (git-ignored) | 584,256 rows; cohorts Aug 2016 – Feb 2017 |
| `data/samples/kkbox_labels_original_only.parquet` | **new** (git-ignored) | 414,095 rows; cohorts Aug – Dec 2016 (Jan and Feb are immature under v1) |
| `outputs/metrics/kkbox_label_cohort_summary.csv` | **new** | per cohort × config: eligibility, counts, rates |
| `outputs/metrics/kkbox_label_source_comparison.csv` | **new** | per cohort: changed labels, with reasons |
| `outputs/reports/audit_data/kkbox_label_build.json` | **new** | preparation diagnostics, integrity checks, February 2017 investigation, examples |
| `outputs/reports/run_logs/kkbox_label_build.log` | **new** | build log (exit 0, no warnings) |
| this report; `progress_log.md`; `phase_1_implementation_plan.md` (B2, B6); `README.md` | updated | — |

- **Unchanged:** `src/audit/kkbox_audit.py`, which keeps its `label_cohort` for the audit trail; the six legacy models; the Telco processed files and metrics (MD5 checksums OK); the log-pass outputs and the 549 MB of part files.
- **Git:** no commits; the 82 staged files are untouched.

## 2. Target definition and date-boundary decisions

The rule follows the official `WSDMChurnLabeller.scala`, re-implemented and audited in Phase 1. It is **not** claimed to reproduce the official `train.csv` labels. The Phase-1 audit found 98.77% agreement on the 86.2% of official users it could reconstruct, and showed that `train.csv` is not reproducible from the released data.

| Element | Definition | Boundary |
|---|---|---|
| Cohort M | users whose `last_expire` falls in calendar month M | first to last calendar day of M, inclusive |
| Prediction cutoff T | last calendar day of month M−1 | inclusive: rows dated T are history |
| History window | [first day of M−1, T], **v1 only** in the primary and original-only configs | both ends inclusive |
| `last_expire` | expiry of the last history transaction, using the official comparator order (date ascending; plan signature descending; renewal before cancel; cancels by expiry descending, renewals by expiry ascending), with source rank (v1 first) as a final deterministic tie-break | — |
| Outcome window | (T, min(`last_expire` + 29 days, data_end)] | exclusive of T, inclusive of the end |
| Reference expiry `eff_expire` | `last_expire`, moved earlier by any cancellation dated before the first renewal in the outcome window | — |
| Renewal | the first non-cancel transaction in the outcome window. One made before expiry gives a negative gap and counts as a renewal | — |
| **R30 target** | `is_churn = 0` iff renewal date − `eff_expire` < 30 days; otherwise 1 | day 29 is retained, day 30 is churn |
| Record maturity | a churn label is final only if data_end ≥ `eff_expire` + 29 days; otherwise `is_churn = NA` with `label_status = immature`. An immature record is **never** labelled retained | — |
| Cohort eligibility | (last day of M) + 29 days ≤ data_end. Only eligible cohorts are written | — |

**Why transactions after `last_expire` + 29 days are excluded.** Any renewal there has a gap of at least 30 days from `eff_expire`, because `eff_expire` ≤ `last_expire`, so it cannot change the label. Excluding those rows is therefore equivalent to the Scala rule, and it means no record outside the outcome window can influence a label.

**Source configurations** (`LabelConfig`, frozen and validated):

| Config | History (cohort, expiry) | Outcomes | data_end | Use |
|---|---|---|---|---|
| `PRIMARY` | v1 | v1 + v2 | 2017-03-31 | modelling target |
| `ORIGINAL_ONLY` | v1 | v1 | 2017-02-28 | sensitivity analysis |
| `UNION_HISTORY` | v1 + v2 | v1 + v2 | 2017-03-31 | reproduces the Phase-1 audit; a possible later v2-history sensitivity analysis. **Not** for features |

Per-record **provenance columns**:
- `cohort`, `cutoff`, `config`, `data_end`;
- `last_expire`, `eff_expire`, `cancel_adjusted`;
- `renew_date`, `renew_source` (v1/v2), `gap_days`;
- `n_outcome_txn_v1`, `n_outcome_txn_v2`;
- `label_basis` (`renewed_within_30d`, `renewed_after_30d`, `no_renewal_in_window` or `outcome_window_incomplete`);
- `label_status` (final or immature);
- `is_churn`;
- `is_churn_if_unobserved_churn`, a diagnostic column that reproduces the naive "unobserved = churn" rule.

**Duplicates:** exact duplicates (all nine transaction columns equal) are dropped, keeping the v1 copy. The result is independent of input row order.

**Missing or invalid dates.** Rows with a missing or unparseable transaction date are dropped and counted. An invalid expiry (missing, before 2000, or 1970-01-01) is kept and flagged, then handled by role:
- **On the last history row:** the user's expiry is unknown, so the user is excluded as *ambiguous* and counted.
- **On a renewal:** it still counts as a renewal, because the gap uses only the transaction date.
- **On a cancellation:** it is ignored and does not move the expiry. This is a **deliberate deviation from Scala**, which would move the expiry to 1970 and force churn. It occurred 0 times in the sample cohorts.

A first version of this step dropped every invalid-expiry row. That wrongly discarded two valid renewals in the February cohort, so it was corrected before the outputs reported here were produced.

**Limitation: historical availability.** A transaction's date does not prove the row was available at that date. The v2 rows dated before March 2017 have undocumented provenance, so v2 is never used as history (cohort membership, expiry, features). It is used only in the outcome window, after T, and the original-only labels are kept to measure what that changes.

## 3. Test results

**58/58 tests pass:** 30 pre-existing and 28 new (`tests/test_kkbox_labels.py`).

| # | Required area | Tests |
|---|---|---|
| 1 | Renewal within 30 days | `test_01` (gap 14 → retained) |
| 2 | No renewal | `test_02` |
| 3 | Renewal exactly on the boundary | `test_03` (gap 29 → retained) |
| 4 | Immediately outside the boundary | `test_04` (gap 30 → churn); `test_04b` (a cancellation moves the expiry, so a renewal inside the window becomes late) |
| 5 | Immature labels | `test_05` (record level, original-only); `test_05b` (immature cohort excluded); `test_12_maturity_exact_boundary` (data_end at +29 vs +28 days) |
| 6 | Duplicates across v1 and v2 | `test_06` (v1 copy kept, provenance v1); `test_06b` (input order) |
| 7 | Transactions before expiry | `test_07` (early renewal, gap −5 → retained) |
| 8 | Transactions after the cutoff | `test_08` (never define cohort or expiry); `test_08b` (`feature_history` returns only v1 rows ≤ T); `test_08c` (a v2 history row is ignored by PRIMARY) |
| 9 | Original-only vs combined | `test_09` (a March renewal in v2: PRIMARY retained, ORIGINAL_ONLY immature); `test_09b` (a v2 row beyond the window is ignored) |
| 10 | Reproducibility | `test_10` (5 shuffles plus a repeat run give identical output); the full build also re-runs from shuffled input and confirms identical labels |
| 11 | Missing and invalid dates | `test_11` (dropped rows, ambiguous exclusion, invalid-expiry renewal and cancellation); `test_11b` (unknown source, missing column) |
| 12 | Cohort eligibility | `test_12_month_bounds`; `test_12_cohort_maturity` (5 cases); `test_12_cohort_membership_rules`; `test_config_validation` |
| — | Regression | `test_matches_audit_labeller_on_sample`: identical cohort, `eff_expire` and labels to the audited labeller on the Dec 2016 sample cohort |

**Mutation check:** widening the window to 31 days makes the boundary tests fail, as it should.

## 4. Cohort-level label comparison (10% sample)

Counts are final labels only. "Changed" means users whose primary label differs from what v1 alone gives under the naive rule (unobserved = churn).

| Cohort | Role | Eligible users | Primary churn / non-churn (rate) | Original-only churn / non-churn (rate) | Changed (%) | Reason for every change |
|---|---|---|---|---|---|---|
| Aug 2016 | tuning-train | 77,678 | 2,827 / 74,851 (3.64%) | 2,928 / 74,750 (3.77%) | 101 (0.13%) | renewal only in v2 |
| Sep 2016 | tuning-train | 82,383 | 4,840 / 77,543 (5.88%) | 5,012 / 77,371 (6.08%) | 172 (0.21%) | renewal only in v2 |
| Oct 2016 | tuning-train | 81,223 | 2,611 / 78,612 (3.21%) | 2,832 / 78,391 (3.49%) | 221 (0.27%) | renewal only in v2 |
| Nov 2016 | final refit | 87,027 | 7,583 / 79,444 (8.71%) | 7,872 / 79,155 (9.05%) | 289 (0.33%) | renewal only in v2 |
| Dec 2016 | **validation** | 85,784 | 6,523 / 79,261 (7.60%) | 6,824 / 78,960 (7.96%) | 301 (0.35%) | renewal only in v2 |
| Jan 2017 | unused gap | 84,498 | 3,434 / 81,064 (4.06%) | **not eligible** (42 immature) | 455 (0.54%) | renewal only in v2 |
| Feb 2017 | **test** | 85,663 | 3,001 / 82,662 (3.50%) | **not eligible** (5,874 immature) | 2,873 (3.35%) | 2,413 March renewals and 460 February renewals, all only in v2 |
| Mar 2017 | — | not eligible in either config (3,417 immature under PRIMARY, as expected) | — | — | — | — |

Findings:
- **One direction only.** Every change goes from churn under v1 alone to retained under PRIMARY, and the cause is always a renewal row present only in v2. v2 never turned a retained user into a churner.
- **Size of the effect for Aug–Dec 2016:** 0.13–0.35% of users, which raises the churn rate by 0.13–0.36 percentage points. Every one of these cases is a v2-only renewal dated *within* v1's coverage, which is exactly the class of record whose provenance is undocumented.
- **v2 never enters history:** cohort membership and `last_expire` are identical under PRIMARY and ORIGINAL_ONLY for all 8 cohorts, and every v2 renewal used is dated after its cohort's cutoff (automatic checks, all true). `feature_history()` returns only v1 rows ≤ T, and it is the function Step 4 must use.
- **Immature cohorts are excluded:** Mar 2017 under both configs, and Jan and Feb 2017 under ORIGINAL_ONLY. Every written cohort contains only final records (asserted during the build).
- **Data quality:**
  - 167 sampled rows have an invalid expiry (1970-01-01). They are kept and flagged, and no rows were dropped.
  - Users excluded as ambiguous: 1 in the Aug 2016 history window (Sep cohort), 82 in the Jan 2017 window (Feb cohort) and 38 in the Feb 2017 window (Mar cohort, which is not eligible). The 82 are users whose last January row has an invalid expiry; under Scala they would fall outside the cohort as well.
  - 0 exact duplicates remain in the sample; its 342 within-v1 duplicates were already removed when it was built.

## 5. February 2017 investigation: why 6.86% vs 3.47%, and why 2,866 changed labels

1. **Cause: `transactions.csv` ends on 2017-02-28.** The February cohort's outcome window runs to `last_expire` + 29 days, which is up to 2017-03-29. v1 cannot observe any renewal made in March, so the old v1-only run labelled every March renewer as a churner. The 6.86% was therefore **an artefact of right-censoring, not a churn rate**. The new module flags these records as immature and declares the cohort ineligible under v1.
2. **Exact accounting of the 2,873 changed users** (all go from churn under v1 alone to retained):
   - **2,413** renewed in **March 2017**. Their renewals exist only in v2 (the v2 March data), and v1 cannot cover that month.
   - **460** renewed in **February 2017** with a row present only in v2. These are among the undocumented pre-March v2 rows.
   - Gap distribution: median 26 days, 10th percentile 1 day, maximum 29 days, minimum −21 days (renewal before expiry). The users cluster at gaps of 26–29 days, consistent with renewals falling just inside the 30-day window. That is exactly the period v1 cannot see.
3. **2,866 vs 2,873.** The earlier diagnostic compared a v1-only labelling with a labelling that also used v2 rows **as history**, and counted only users in both cohorts. Seven users had January v2 rows that changed their expiry under the union approach, which dropped them from that cohort. Under the approved design, v2 is never history, so these 7 stay in the cohort. 2,866 + 7 = 2,873, and the other 2,866 changed users are the same in both analyses (verified).
4. **6.86% is reproduced exactly:** the new original-only naive labels equal the audit labeller's v1-only labels for every user, giving 6.857%. The **3.47%** is the old union-history rate. The approved PRIMARY rate is **3.50%** (3,001 of 85,663), which differs only by those 7 users plus the v1-only cohort definition.

Anonymised examples (first 8 characters of `msno`; full records in `kkbox_label_build.json`):

| User | Last v1 transaction → expiry | Renewal row | Primary | Original-only |
|---|---|---|---|---|
| `+5gJ1LrG` | 2017-01-31 → 2017-02-28 | 2017-03-01 (v2) | retained, gap 1 | immature (naive: churn) |
| `+1ZLItT4` | 2017-01-27 → 2017-02-26 | 2017-03-18 (v2) | retained, gap 20 | immature (naive: churn) |
| `+32rANWA` | 2017-01-13 → 2017-02-13 | 2017-03-13 (v2) | retained, gap 28 | immature (naive: churn) |
| `+13SZDXR` | 2017-01-10 → 2017-02-09 | 2017-02-12 (v2 only, a 100-day plan) | retained, gap 3 | immature (naive: churn) |

## 6. Unresolved methodological limitations

1. **The original-only sensitivity analysis cannot cover the test cohort.** Under v1 alone, Jan and Feb 2017 are immature, so the label-source sensitivity can only be measured on the Aug–Dec 2016 cohorts (training and validation). Proposal for decision in Phase 3: train on ORIGINAL_ONLY labels and evaluate on the PRIMARY Feb-2017 labels, which isolates the effect of the training-label source. No other honest v1-only test is possible.
2. **Provenance of v2-only renewals:** 101–460 users per cohort have their renewal recorded only in v2, dated within v1's coverage. If those rows are corrections, PRIMARY is more accurate; if they are artefacts, PRIMARY understates churn by up to 0.36 percentage points. This cannot be settled from the local files.
3. **Official labels are not reproduced.** `train.csv` (6.39%) is not reproducible from the released data (Phase-1 audit). It remains a secondary benchmark only, and no claim of exact reproduction is made.
4. **Population definition inherited from the official rule.** Only users with a transaction in month M−1 can be in cohort M, so users on long plans with no recent transaction are excluded. This shapes who the model applies to.
5. **Users recur across cohorts:** the Aug–Feb cohorts contain repeat users. The approved GroupKFold on `msno` and user-level bootstraps remain necessary.
6. **Sample-based:** labels are built on the 10% sample, the modelling population. Full-data labels were not built; the Phase-1 audit showed sample and full-data cohort rates agree within ±0.15 percentage points.
7. **Invalid-expiry cancellation rule** deviates from Scala (§2). It has no effect in the sample, but it is documented.

## 7. Recommended next step (awaiting approval)

Step 4: the KKBox feature table.
- Transaction features come from `kkbox_labels.feature_history(prepared, cutoff)`, which returns v1 rows ≤ T only.
- Log features come from `kkbox_user_logs_sample.parquet` via `aggregate_log_windows`.
- Member features: `members_v3`, without gender or age.
- Include the automated leakage test, the feature dictionary, sampling metadata, cohort information and the label distribution.
