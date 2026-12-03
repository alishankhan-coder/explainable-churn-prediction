# Phase 1–2 Implementation Plan: Methodology Decisions

- **Status:** PROPOSAL, awaiting approval.
- **Evidence:** `phase_0_audit.md`, `telco_dataset_audit.md`, `kkbox_dataset_audit.md`.
- **Scope:** nothing in this plan has been implemented yet, except the read-only audit scripts.

---

## A. Telco: stratified train / validation / test split

| Set | Construction | Rows | Purpose |
|---|---|---|---|
| **Test** | the **existing** 20% test split (seed 42, stratified), unchanged | 1,409 | final, one-time evaluation |
| **Validation** | 20% of the existing training split (stratified, seed 42) | 1,127 | imbalance-strategy choice, threshold, calibration check, early stopping |
| **Train** | the remainder | 4,507 | fitting; Optuna uses 5-fold stratified CV *within* Train |

Overall proportions: 64 / 16 / 20.

**Why keep the existing test set?**
- It is exactly reproducible.
- No modelling decision has been based on it.
- Changing it would add nothing.

**Honest note:** provisional models were scored on it once (on 2026-11-08). Those scores will not guide any choice and will not be reported.

Implementation details:
- `prepare_telco` will additionally save a **split manifest**, `data/processed/telco_split_manifest.csv` (customerID → train/val/test). The current CSVs dropped the ID.
- A unit test will assert that the new train ∪ val equals the existing train file and that the test set is identical.

Feature decisions to confirm:
- Blank `TotalCharges` (tenure 0) → 0, as now.
- The 22 duplicate profiles are kept.
- **`TotalCharges` vs `tenure × MonthlyCharges` (r = 0.9996).** Recommendation: replace `TotalCharges` with `charge_residual = TotalCharges − tenure × MonthlyCharges`. Collinearity otherwise splits attributions arbitrarily and contaminates the stability and agreement results.

> **Implemented (Step 5, 2026-11-12):** split as above (4,507 / 1,127 / 1,409) in `src/telco_corrected/`.
> - Both TotalCharges variants were compared on validation. **B (ChargesDeviation) was selected on the pre-registered tie rule**; performance was equivalent.
> - Details: `telco_corrected_validation_report.md`.
> - **Final test (2026-11-12, one-time, approved):** the configuration was frozen with SHA-256 hashes, then the models were refit on train + val and scored once on the test set.
>   - Thresholds and the CatBoost Platt calibrator come from training-only OOF predictions.
>   - CatBoost, EBM, XGBoost and LightGBM are tied (PR-AUC 0.658–0.668). LR and the decision tree are significantly worse.
>   - The returning vs unseen subgroup split doesn't apply to Telco (customer overlap = 0); it is deferred to the KKBox test (7,333 to be re-confirmed).
>   - Details: `telco_corrected_test_report.md`.

## B. KKBox: prediction cutoff, target, maturity and split

### B1. Definitions

| Term | Definition |
|---|---|
| Cohort M | users whose `last_expire` (official comparator, computed from their transactions dated in month M−1) falls in calendar month M |
| **Prediction cutoff T_M** | 23:59 on the **last day of month M−1**. All features use only rows dated ≤ T_M |
| **Observation (feature) window** | (T_M − 180 days, T_M] for behavioural features; all history ≤ T_M for lifetime features |
| Reference expiry | `last_expire`, moved earlier by any cancellation made after T_M and before the first renewal (official rule) |
| **Target R30** | 1 if there is no non-cancellation transaction with `transaction_date − reference expiry < 30` days; otherwise 0 |
| **Label-maturity window** | (T_M, reference expiry + 29 days]. A label is valid only if the data extend to reference expiry + 29 days. The data end on 2017-03-31, so cohorts up to **Feb 2017** are fully mature (0 censored) and Mar 2017 is not (3.8% censored) |

Users with an undetermined outcome are **never** labelled as retained. Any immature cohort is excluded as a whole.

### B2. Target choice: primary R30, official labels secondary (DECISION REQUIRED)

- **Primary: R30 reconstructed for every cohort.**
  - It is the same rule as the official procedure, applied consistently to every month.
  - It is tested and mature.
  - It reproduces `train.csv` with 98.77% agreement on the 86.2% of official users it covers.
- **Secondary: official `train.csv` labels**, used only as a robustness benchmark on the Feb-2017 test cohort. The model is trained on R30 and scored against the official labels for the overlapping users, and the difference is reported.
- **Not used:** `train_v2` (cannot be verified or matured) and `sample_submission_*` (no labels).
- **Approved and implemented (2026-11-11):** R30 is primary. The module is `src/data/kkbox_labels.py`; see B6 and `kkbox_target_report.md`.

### B3. Time-based split with label-maturity gap

Rule: a cohort can be used to train a model that will be evaluated on cohort M′ only if its labels were known at T_M′. Because cohort M matures at the latest by the end of month M+1, this requires **M ≤ M′ − 2**.

| Role | Cohorts (expiry month) | Cutoffs T | Est. rows at 10% sample | Est. churn |
|---|---|---|---|---|
| Tuning-train | Aug, Sep, Oct 2016 | 2016-07-31, 08-31, 09-30 | ≈ 250k | ≈ 3–6% |
| **Validation** | **Dec 2016** | 2016-11-30 | ≈ 86k | 7.7% |
| Final refit | Aug – Dec 2016 | | ≈ 420k | |
| **Test (touched once)** | **Feb 2017** | 2017-01-31 | ≈ 86k | 3.3% |
| Unused (gap) | Jan 2017 | | | |

Additional rules:
- Optuna CV inside Tuning-train uses `GroupKFold` on `msno`, because users recur across cohorts.
- Bootstrap samples in the stability experiments resample **users**, not rows.

*Alternative, not recommended:* train Sep–Dec, validate Jan, test Feb. It is simpler, but it has about one month of label-window overlap.

### B4. Sampling strategy (CPU-efficient, reproducible)

- **User-level sample:** a user is kept if `int(md5(msno)[:8], 16) % 100 < 10`, which keeps about 10% of users.
  - This is deterministic and platform-independent; Python's built-in `hash()` would not be, because it is salted per process.
  - All of a sampled user's rows are kept, in every cohort.
- **Labels are unaffected**, because each user's label depends only on that user's own transactions. The same check will be repeated on the sampled Feb cohort as a sanity test against the full-data audit.
- **Compute subsets for explainability**, drawn from the Test cohort and fixed by seed:
  - 1,000 stratified customers for SHAP, LIME, agreement and faithfulness;
  - 200 high-risk customers for DiCE.
- Option if compute becomes tight: model on a 5% sample. This is a documented change, not a silent one.

### B5. Chunked user-log aggregation

1. Build the sampled user set (about 680k IDs) once, from the union of members and transactions IDs.
2. **One streaming pass** over `user_logs.csv` in 5 M-row chunks with compact dtypes. Per chunk:
   - date filter: keep 2016-02-01 ≤ date ≤ 2017-01-31, i.e. 180 days before the earliest cutoff up to the latest cutoff;
   - `msno.isin(sample_set)`;
   - clean: `total_secs < 0` → NaN, values above 86,400 capped;
   - append to `data/samples/kkbox_user_logs_sample.parquet`;
   - checkpoint the chunk index so the run can restart;
   - record exact row counts.
   - Expected output: ≈ 18 M rows, about 0.3–0.5 GB. Runtime: ≈ 10–25 min (estimated, not measured).
   - **Actual (2026-11-11):** 392,106,543 rows read; 19,484,221 kept; 151,807 users; 7.2 min; peak RAM 4.91 GB; 246 MB final parquet. See `kkbox_log_pass_report.md`.
3. Do the same, much more cheaply, for transactions: union v1+v2, drop exact duplicates, keep sampled users, write `kkbox_transactions_sample.parquet`. Each row carries a `source` tag (`v1` / `v2`), so both versions can be selected reproducibly (see B6).
4. Build per-cohort features in memory from the small parquet files, always applying `date ≤ T_M`.
5. `user_logs_v2` is **not read** for features, because every cutoff is ≤ 2017-01-31.

### B6. Transaction source methodology (instruction of 2026-11-11)

- **Primary:** `transactions.csv` (v1), selected as `source == "v1"`.
- **Sensitivity:** v1 plus the eligible `transactions_v2.csv` rows, with the same prediction cutoffs. Not merged silently into the primary data.
- **Limitation:** a row's transaction date does not prove the row was available at that date; the provenance of v2 rows dated before March 2017 is undocumented.
- **Decided (Option A, approved 2026-11-11):** history and features come from v1 only; outcomes come from v1 + v2 records within the outcome window (T, last_expire + 29 days]. An original-only label version is kept for sensitivity analysis; under it, Jan and Feb 2017 are immature and therefore not eligible.
- **Implemented** in `src/data/kkbox_labels.py` (configs `PRIMARY` and `ORIGINAL_ONLY`). Results: `kkbox_target_report.md`.

## C. KKBox feature dictionary (candidate features)

Notation:
- T = prediction cutoff.
- w ∈ {30, 90, 180} days, a window (T − w, T].
- "Txn" = transaction rows with `transaction_date ≤ T`.
- "Logs" = log rows with `date ≤ T`.

**No feature uses any row dated after T.**

> **Implemented (Step 4, 2026-11-11):** 53 features in `src/features/kkbox_features.py`, with the dictionary in `outputs/reports/kkbox_feature_dictionary.csv`.
> - **Changed:** the "_all" transaction features use a fixed 365-day lookback, to avoid calendar-driven drift between cohorts.
> - **Added:** `mean_list_price`, `mean_amount_paid` and `std_amount_paid`.
> - **Source:** transactions come from v1 only.
>
> See `kkbox_feature_report.md`.
>
> **Step-4 review decisions (approved 2026-11-11, D4.1–D4.9; details in `kkbox_feature_report.md` §11):**
> - keep the 53 features and the 365-day lookback;
> - grouped CV by user;
> - compare raw vs `log1p` `listening_trend`;
> - **primary model without the 4 member features** (49 features), plus a sensitivity variant with them;
> - missing logs ≠ zero listening;
> - keep correlated groups for the stability experiments;
> - DiCE mutability to be fixed before Phase 6.

| # | Feature | Source | Calculation | Available at T? |
|---|---|---|---|---|
| 1 | `txn_count_all` | transactions | count of Txn | yes |
| 2 | `txn_count_w` (w = 90, 180) | transactions | count of Txn in window | yes |
| 3 | `renewal_count_all` | transactions | Txn with is_cancel = 0 | yes |
| 4 | `cancel_count_all`, `cancel_count_180` | transactions | Txn with is_cancel = 1 | yes |
| 5 | `last_txn_is_cancel` | transactions | is_cancel of the last Txn (official sort) | yes |
| 6 | `days_since_last_txn` | transactions | T − max transaction_date | yes |
| 7 | `days_since_first_txn` | transactions | T − min transaction_date (left-censored at 2015-01-01) | yes, with a censoring caveat |
| 8 | `days_to_expiry` | transactions | last_expire − T (1–31 by construction) | yes. Contractual date, known when the transaction was made |
| 9 | `last_is_auto_renew`, `auto_renew_share` | transactions | last value / mean over Txn | yes |
| 10 | `last_plan_days`, `mean_plan_days` | transactions | payment_plan_days | yes |
| 11 | `last_list_price`, `last_amount_paid` | transactions | last values | yes |
| 12 | `last_discount`, `mean_discount` | transactions | list_price − amount_paid | yes |
| 13 | `share_free_txn` | transactions | share of Txn with amount_paid = 0 | yes |
| 14 | `total_amount_paid`, `paid_per_plan_day` | transactions | sums / ratio | yes |
| 15 | `last_payment_method` (categorical) | transactions | payment_method_id of the last Txn | yes |
| 16 | `n_payment_methods`, `n_distinct_plans` | transactions | distinct counts | yes |
| 17 | `subscription_days_total` | transactions | sum of plan days of renewals | yes |
| 18 | `prior_lapses` | transactions | number of past gaps ≥ 30 days between an expiry and the next renewal, where **both** events are ≤ T | yes (strictly within history) |
| 19 | `mean_renewal_gap` | transactions | mean of those gaps | yes |
| 20 | `active_days_w` (w = 30, 90, 180) | user_logs | distinct log dates in window | yes |
| 21 | `total_secs_w` | user_logs | Σ total_secs (cleaned) | yes |
| 22 | `secs_per_active_day_30` | user_logs | total_secs_30 / active_days_30 | yes |
| 23 | `num_unq_w`, `num_songs_w` | user_logs | Σ num_unq; Σ of all num_* | yes |
| 24 | `completion_ratio_90` | user_logs | Σ num_100 / Σ all num_* | yes |
| 25 | `skip_ratio_90` | user_logs | Σ num_25 / Σ all num_* | yes |
| 26 | `days_since_last_listen` | user_logs | T − max date (NaN if no logs) | yes |
| 27 | `active_months_180` | user_logs | distinct yyyymm in 180-day window | yes |
| 28 | `listening_trend` | user_logs | total_secs (T−30, T] / ((T−60, T−30] + 1) | yes |
| 29 | `has_logs_180` | user_logs | indicator | yes |
| 30 | `city`, `registered_via` (categorical) | members | as given | ≈ static snapshot; residual risk documented |
| 31 | `registration_tenure_days` | members | T − registration_init_time if registration ≤ T, otherwise NaN | yes |
| 32 | `has_member_record` | members | indicator | yes |
| — | `bd`, `gender` | members | cleaned (age 10–80, else NaN; gender NaN → "unknown") | **excluded from models by default** (65–67% missing, sensitive). Kept for descriptive analysis only, pending a decision |

Each feature will carry a machine-readable entry in `outputs/reports/kkbox_feature_dictionary.csv`. An automated test will assert that the maximum source date used for each cohort is ≤ T.

## D. Fixes for the modelling phase (Phase 3), no code yet

| # | Issue (evidence) | Proposed solution |
|---|---|---|
| 1 | **No validation split** | Telco: §A. KKBox: §B3. Optuna uses CV only inside the training data. Validation is used for imbalance strategy, threshold and calibration checks. Test is used once. |
| 2 | **No hyperparameter tuning** | Optuna TPE (seeded) with a modest budget: about 30 trials for the boosted models and EBM, 15 for LR and DT, using 5-fold stratified CV (Telco) or 3-fold GroupKFold (KKBox). Objective: PR-AUC. Each run's cost will be estimated and reported before it starts. |
| 3 | **Inconsistent imbalance handling.** The `balanced` models overestimate p̂ (0.37–0.42 vs 0.265). | Compare three strategies on **every** model family: (a) no reweighting, plus a threshold tuned on validation; (b) class weighting (`class_weight`, `scale_pos_weight`, `auto_class_weights`, or EBM `sample_weight`); (c) SMOTE (or SMOTENC for raw categoricals) **inside the CV pipeline only**. Report all three. Profit uses probabilities from (a), or probabilities recalibrated on validation, because (b) and (c) distort calibration. |
| 4 | **Incorrect profit.** It is constant at 3,525 and ignores labels. | Two separately labelled quantities (§E). |
| 5 | **Masking with zeros** in `deletion_faithfulness` | Replace masked features with draws from the **training** distribution: marginal sampling per feature, with categoricals sampled as valid levels in the raw feature space and then encoded. Average over R = 30 draws. Compare top-k with random-k masking over many random sets, using a paired test. Optional and cost-reported: a retrain-without-feature (ROAR-style) check on Telco to address the distribution-shift critique. |
| 6 | **DiCE incomplete** | Phase 6: DiCE `random` method on the sklearn Pipeline (verified to work on Py 3.14). Immutable: tenure and demographics (Telco); `registration_tenure_days`, `city` and all historical counts (KKBox). `permitted_range` taken from training quantiles. Evaluate validity, proximity, sparsity, plausibility (kNN distance to real retained customers) and robustness (validity under seed-retrained models). |
| 7 | **Models saved outside `outputs/models/`** | New saves go to `outputs/models/<dataset>/<model>__<strategy>__seed<k>.joblib`, with a JSON metadata file alongside each (params, data hash, versions). The 6 legacy files are **left in place** and listed in `outputs/legacy_manifest.md`; moving them requires approval. |
| 8 | Additional | Metrics module: ROC-AUC, PR-AUC, F1 at the validation-chosen threshold, recall **and precision/lift** at the top 10%, Brier score, calibration curves (10 bins), and bootstrap 95% CIs on test. Unit tests cover all metric and profit functions. |

## E. Estimated retention value (scenario analysis, not revenue)

Notation:
- targeted set S = the top-q% of customers by predicted risk;
- V = customer value if retained;
- c = offer cost per targeted customer;
- s = probability that the offer retains a would-be churner.

1. **Model-based expected value (ex ante, uses predicted probabilities):**
   EV(S) = Σ_{i∈S} ( p̂_i · s · V_i − c )
   - Meaningful only if p̂ is calibrated, so Brier scores and calibration curves are reported alongside.
2. **Label-based hypothetical value (ex post, uses observed test labels):**
   Value(S) = s · Σ_{i∈S} y_i · V_i − c · |S|
   - Compared against random targeting of the same size and against targeting everyone.

Parameters:
- **Telco:** V_i = MonthlyCharges_i × H, with horizon H ∈ {6, 12, 24} months.
- **KKBox:** V_i = last plan price per day × 365 × H/12 (local currency units).
- Grid: c ∈ {small, medium, large} as a share of V, s ∈ {0.05, 0.10, 0.20, 0.30}, q ∈ {5, 10, 20}%.
- Results are shown as heatmaps.

**Stated limitations** (they apply to both quantities):
- Neither quantity establishes causal retention effectiveness.
- s is an assumption, and it is assumed independent of risk, although high-risk customers may respond *least* (Ascarza, 2018).
- Neither dataset records offers or responses.
- Only an A/B test or uplift model could estimate the real effect.

## F. Next implementation steps (after approval)

1. **Phase 1 completion (EDA):**
   - `notebooks/01_telco_eda.ipynb`;
   - `src/data/telco.py` (split and manifest, with tests);
   - KKBox EDA figures from the audit outputs (cohort churn by month, transaction volume, data-quality summary);
   - save figures to `outputs/figures/`.
2. **Phase 2:**
   - `src/data/kkbox_sample.py`: sampled user set, transactions parquet, and the single-pass log filter (≈ 10–25 min; to be confirmed before running);
   - `src/data/kkbox_labels.py`: R30 cohorts, promoted from the audit code with its tests;
   - `src/features/kkbox_features.py`: the dictionary in §C, with the "max date ≤ T" test;
   - `src/features/telco_features.py`.
3. Phase 3 onwards, as in the master plan, using §D and §E.

## G. Decisions required

1. KKBox target: R30 as primary, official `train.csv` as secondary benchmark (§B2)?
2. KKBox split with the 2-month maturity gap (§B3), or the simpler alternative?
3. 10% user sample (§B4)?
4. Exclude `gender` and `bd` from the KKBox models (§C)?
5. Telco: replace `TotalCharges` with `charge_residual` (§A)?
6. Leave the 6 legacy model files in place (§D7)?
7. `git init` the project, and add `!outputs/reports/` to `.gitignore`?
